"""Async upstream client for xall-turbo (llama-server) with SSE streaming & token counting."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import math
import uuid
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlparse

import httpx

from xall_api.config import GatewayConfig

logger = logging.getLogger("xall_api.upstream")
_MAX_ERROR_READ_BYTES = 4096
_LOCAL_ONLY_PAYLOAD_KEYS = frozenset(
    {"chat_template_kwargs", "thinking_budget_tokens", "reasoning_budget_message"}
)


def is_valid_fallback_url(raw_url: str) -> bool:
    """Validate optional cloud fallback URL: HTTPS public hosts or loopback only (blocks metadata/LAN plaintext)."""
    if not raw_url:
        return False
    parsed = urlparse(raw_url.strip())
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        return False
    host = parsed.hostname.lower().strip("[]")
    if host in {"localhost", "127.0.0.1", "::1"}:
        return True
    if parsed.scheme != "https":
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            return False
    except ValueError:
        pass
    return True


def _sanitize_fallback_payload(payload: dict[str, Any], fallback_model: str) -> dict[str, Any]:
    cleaned = {k: v for k, v in payload.items() if k not in _LOCAL_ONLY_PAYLOAD_KEYS}
    cleaned["model"] = fallback_model
    return cleaned


def estimate_text_tokens(text: str) -> int:
    """Fast calibrated BPE token estimate (handles ASCII, code punctuation, Cyrillic & CJK)."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    # Qwen3.5 / Qwen4 BPE averages ~3.6 chars/token for ASCII code/prose and ~1.8 chars/token for Cyrillic/CJK
    return max(1, math.ceil(ascii_chars / 3.6 + non_ascii / 1.8))


class UpstreamError(Exception):
    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


async def _read_bounded_bytes(resp: httpx.Response, max_bytes: int = _MAX_ERROR_READ_BYTES) -> bytes:
    buf = bytearray()
    async for chunk in resp.aiter_bytes():
        remaining = max_bytes - len(buf)
        if remaining <= 0:
            break
        buf.extend(chunk[:remaining])
    return bytes(buf)


class UpstreamClient:
    """HTTPX async client talking to local xall-turbo/xall-ion routers and optional Ollama VRAM guard."""

    def __init__(self, cfg: GatewayConfig, client: httpx.AsyncClient | None = None) -> None:
        self.cfg = cfg
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            follow_redirects=False,
            trust_env=False,
            timeout=httpx.Timeout(
                connect=10.0,
                read=cfg.request_timeout_s,
                write=30.0,
                pool=30.0,
            ),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def health(self) -> dict[str, Any]:
        try:
            r = await self._client.get(f"{self.cfg.upstream_url}/health", timeout=3.0)
            models = await self.list_upstream_models()
            return {"reachable": r.status_code < 500, "status_code": r.status_code, "models": models}
        except httpx.HTTPError as exc:
            err_id = uuid.uuid4().hex[:10]
            logger.warning("[ref=%s] Upstream health probe failed: %s", err_id, type(exc).__name__)
            return {"reachable": False, "error": f"upstream_unreachable (ref={err_id})", "models": []}

    async def list_upstream_models(self) -> list[str]:
        urls = [self.cfg.upstream_url.rstrip("/")]
        if self.cfg.ion_upstream_url:
            ion_url = self.cfg.ion_upstream_url.rstrip("/")
            if ion_url not in urls:
                urls.append(ion_url)
        seen: set[str] = set()
        out: list[str] = []
        for url in urls:
            try:
                r = await self._client.get(f"{url}/v1/models", timeout=3.0)
                if r.status_code != 200:
                    continue
                data = r.json()
                for item in data.get("data") or []:
                    mid = item.get("id")
                    if mid and str(mid) not in seen:
                        seen.add(str(mid))
                        out.append(str(mid))
            except (httpx.HTTPError, ValueError):
                continue
        return out

    async def ensure_ollama_idle(self) -> None:
        """Best-effort unload of any active Ollama model so 8 GB VRAM never double-loads."""
        if not self.cfg.exclusive_vram_guard:
            return
        try:
            r = await self._client.get(f"{self.cfg.ollama_url}/api/ps", timeout=1.5)
            if r.status_code != 200:
                return
            models = (r.json() or {}).get("models") or []
            for m in models:
                name = m.get("name") or m.get("model")
                if name:
                    await self._client.post(
                        f"{self.cfg.ollama_url}/api/generate",
                        json={"model": name, "keep_alive": 0},
                        timeout=3.0,
                    )
        except (httpx.HTTPError, ValueError):
            return

    async def ensure_peer_upstream_idle(self, target_url: str) -> None:
        """Unload any active/sleeping model on the peer llama-server router and wait for VRAM release."""
        if not self.cfg.exclusive_vram_guard or not self.cfg.ion_upstream_url:
            return
        primary = self.cfg.upstream_url.rstrip("/")
        secondary = self.cfg.ion_upstream_url.rstrip("/")
        if primary == secondary:
            return
        peer_url = secondary if target_url.rstrip("/") == primary else primary
        try:
            r = await self._client.get(f"{peer_url}/v1/models", timeout=2.0)
            if r.status_code != 200:
                return
            unloaded_any = False
            for item in (r.json() or {}).get("data") or []:
                status = item.get("status")
                mid = item.get("id")
                state_val = status.get("value") if isinstance(status, dict) else None
                if mid and state_val in {"loaded", "loading", "sleeping"}:
                    await self._client.post(
                        f"{peer_url}/models/unload",
                        json={"model": str(mid)},
                        timeout=8.0,
                    )
                    unloaded_any = True
            if unloaded_any:
                # Wait briefly until peer child process exits and CUDA releases VRAM
                for _ in range(40):
                    await asyncio.sleep(0.25)
                    chk = await self._client.get(f"{peer_url}/v1/models", timeout=2.0)
                    if chk.status_code != 200:
                        break
                    active = [
                        it.get("id")
                        for it in (chk.json() or {}).get("data") or []
                        if isinstance(it.get("status"), dict)
                        and it["status"].get("value") in {"loaded", "loading", "sleeping"}
                    ]
                    if not active:
                        break
        except (httpx.HTTPError, ValueError):
            return

    def _model_upstream_url(self, model: str | None) -> str:
        if model and self.cfg.ion_upstream_url:
            low = model.strip().lower()
            ion_models = {
                self.cfg.ion_model.strip().lower(),
                self.cfg.com_model.strip().lower(),
                self.cfg.nam_model.strip().lower(),
                "xallbi-ion",
                "xallbi-com",
                "xallbi-nam",
                "xallbi-nam-73b",
            }
            if low in ion_models:
                return self.cfg.ion_upstream_url.rstrip("/")
        return self.cfg.upstream_url.rstrip("/")

    async def tokenize_count(self, text: str, model: str | None = None) -> int:
        """Count tokens via xall-turbo /tokenize when available, else fast calibrated estimate."""
        if not text:
            return 0
        try:
            payload: dict[str, Any] = {"content": text, "add_special": False}
            if model:
                payload["model"] = model
            url = self._model_upstream_url(model)
            r = await self._client.post(f"{url}/tokenize", json=payload, timeout=2.0)
            if r.status_code == 200:
                data = r.json()
                tokens = data.get("tokens")
                if isinstance(tokens, list):
                    return len(tokens)
        except (httpx.HTTPError, ValueError):
            return estimate_text_tokens(text)
        return estimate_text_tokens(text)

    def fallback_configured(self) -> bool:
        return bool(
            self.cfg.fallback_url
            and self.cfg.fallback_model
            and is_valid_fallback_url(self.cfg.fallback_url)
        )

    def _fallback_endpoint(self) -> str:
        base = self.cfg.fallback_url.rstrip("/")
        if base.endswith("/v1/chat/completions"):
            return base
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    def _fallback_headers(self) -> dict[str, str]:
        if self.cfg.fallback_api_key:
            return {"Authorization": f"Bearer {self.cfg.fallback_api_key}"}
        return {}

    async def chat_completion(
        self,
        payload: dict[str, Any],
        *,
        used_fallback_out: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = self._model_upstream_url(payload.get("model"))
        await self.ensure_ollama_idle()
        await self.ensure_peer_upstream_idle(url)
        req_payload = {**payload, "stream": False}
        primary_err: UpstreamError | None = None
        try:
            r = await self._client.post(
                f"{url}/v1/chat/completions",
                json=req_payload,
            )
            if r.status_code < 400:
                return r.json()
            err_id = uuid.uuid4().hex[:10]
            snippet = r.text[:400].replace("\n", " ")
            logger.warning("[ref=%s] Upstream HTTP %s: %s", err_id, r.status_code, snippet)
            pub_status = 502 if r.status_code >= 500 else r.status_code
            primary_err = UpstreamError(
                f"Upstream inference backend error (HTTP {r.status_code}, ref={err_id}).",
                status_code=pub_status,
            )
        except httpx.HTTPError as exc:
            err_id = uuid.uuid4().hex[:10]
            logger.warning("[ref=%s] Upstream chat_completion unreachable: %s", err_id, type(exc).__name__)
            primary_err = UpstreamError(
                f"Upstream inference backend unavailable (ref={err_id}).",
                status_code=503,
            )

        if primary_err.status_code in {502, 503, 504} and self.fallback_configured():
            fb_payload = _sanitize_fallback_payload(req_payload, self.cfg.fallback_model)
            fb_url = self._fallback_endpoint()
            logger.warning("Primary local backend failed (%s); escalating to configured fallback model=%s", primary_err.status_code, self.cfg.fallback_model)
            try:
                fb_resp = await self._client.post(fb_url, json=fb_payload, headers=self._fallback_headers())
                if fb_resp.status_code < 400:
                    if used_fallback_out is not None:
                        used_fallback_out["used"] = True
                        used_fallback_out["model"] = self.cfg.fallback_model
                    return fb_resp.json()
                fb_err_id = uuid.uuid4().hex[:10]
                logger.warning("[ref=%s] Fallback HTTP %s", fb_err_id, fb_resp.status_code)
            except httpx.HTTPError as exc:
                fb_err_id = uuid.uuid4().hex[:10]
                logger.warning("[ref=%s] Fallback unreachable: %s", fb_err_id, type(exc).__name__)

        raise primary_err

    async def _iter_sse_from_endpoint(
        self,
        endpoint: str,
        req_payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        try:
            async with self._client.stream(
                "POST",
                endpoint,
                json=req_payload,
                headers=headers,
            ) as resp:
                if resp.status_code >= 400:
                    err_id = uuid.uuid4().hex[:10]
                    raw_err = await _read_bounded_bytes(resp, _MAX_ERROR_READ_BYTES)
                    snippet = raw_err.decode("utf-8", errors="replace")[:400].replace("\n", " ")
                    logger.warning("[ref=%s] Upstream stream HTTP %s: %s", err_id, resp.status_code, snippet)
                    pub_status = 502 if resp.status_code >= 500 else resp.status_code
                    raise UpstreamError(
                        f"Upstream inference stream error (HTTP {resp.status_code}, ref={err_id}).",
                        status_code=pub_status,
                    )
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    if line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        if raw == "[DONE]":
                            break
                        continue
                    try:
                        yield json.loads(raw)
                    except json.JSONDecodeError:
                        continue
        except httpx.HTTPError as exc:
            err_id = uuid.uuid4().hex[:10]
            logger.warning("[ref=%s] Upstream stream transport error: %s", err_id, type(exc).__name__)
            raise UpstreamError(
                f"Upstream inference stream failed (ref={err_id}).",
                status_code=503,
            ) from exc

    async def stream_chat_completion(
        self,
        payload: dict[str, Any],
        *,
        used_fallback_out: dict[str, Any] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        url = self._model_upstream_url(payload.get("model"))
        await self.ensure_ollama_idle()
        await self.ensure_peer_upstream_idle(url)
        req_payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
        emitted_any = False
        try:
            async for chunk in self._iter_sse_from_endpoint(f"{url}/v1/chat/completions", req_payload):
                emitted_any = True
                yield chunk
            return
        except UpstreamError as exc:
            if emitted_any or exc.status_code not in {502, 503, 504} or not self.fallback_configured():
                raise
            logger.warning(
                "Primary local stream failed before first chunk (%s); failing over to fallback model=%s",
                exc.status_code,
                self.cfg.fallback_model,
            )
            fb_payload = _sanitize_fallback_payload(req_payload, self.cfg.fallback_model)
            if used_fallback_out is not None:
                used_fallback_out["used"] = True
                used_fallback_out["model"] = self.cfg.fallback_model
            async for chunk in self._iter_sse_from_endpoint(
                self._fallback_endpoint(),
                fb_payload,
                headers=self._fallback_headers(),
            ):
                yield chunk
