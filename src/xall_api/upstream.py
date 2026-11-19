"""Async upstream client for xall-turbo (llama-server) with SSE streaming & token counting."""

from __future__ import annotations

import json
import math
from collections.abc import AsyncIterator
from typing import Any

import httpx

from xall_api.config import GatewayConfig


def estimate_text_tokens(text: str) -> int:
    """Fast calibrated BPE token estimate (handles ASCII, code punctuation, Cyrillic & CJK)."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    # Qwen3.5 BPE averages ~3.6 chars/token for ASCII code/prose and ~1.8 chars/token for Cyrillic/CJK
    return max(1, math.ceil(ascii_chars / 3.6 + non_ascii / 1.8))


class UpstreamError(Exception):
    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class UpstreamClient:
    """HTTPX async client talking to local xall-turbo (11435) and optional Ollama VRAM guard."""

    def __init__(self, cfg: GatewayConfig, client: httpx.AsyncClient | None = None) -> None:
        self.cfg = cfg
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=10.0,
                read=cfg.request_timeout_s,
                write=30.0,
                pool=30.0,
            )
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
            return {"reachable": False, "error": str(exc), "models": []}

    async def list_upstream_models(self) -> list[str]:
        try:
            r = await self._client.get(f"{self.cfg.upstream_url}/v1/models", timeout=3.0)
            if r.status_code != 200:
                return []
            data = r.json()
            return [str(item.get("id")) for item in (data.get("data") or []) if item.get("id")]
        except (httpx.HTTPError, ValueError):
            return []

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

    async def tokenize_count(self, text: str, model: str | None = None) -> int:
        """Count tokens via xall-turbo /tokenize when available, else fast calibrated estimate."""
        if not text:
            return 0
        try:
            payload: dict[str, Any] = {"content": text, "add_special": False}
            if model:
                payload["model"] = model
            r = await self._client.post(f"{self.cfg.upstream_url}/tokenize", json=payload, timeout=2.0)
            if r.status_code == 200:
                data = r.json()
                tokens = data.get("tokens")
                if isinstance(tokens, list):
                    return len(tokens)
        except (httpx.HTTPError, ValueError):
            return estimate_text_tokens(text)
        return estimate_text_tokens(text)

    async def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        await self.ensure_ollama_idle()
        req_payload = {**payload, "stream": False}
        try:
            r = await self._client.post(
                f"{self.cfg.upstream_url}/v1/chat/completions",
                json=req_payload,
            )
        except httpx.HTTPError as exc:
            raise UpstreamError(f"Upstream xall-turbo unreachable: {exc}", status_code=503) from exc
        if r.status_code >= 400:
            raise UpstreamError(f"Upstream error ({r.status_code}): {r.text[:400]}", status_code=r.status_code)
        return r.json()

    async def stream_chat_completion(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        await self.ensure_ollama_idle()
        req_payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
        try:
            async with self._client.stream(
                "POST",
                f"{self.cfg.upstream_url}/v1/chat/completions",
                json=req_payload,
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise UpstreamError(
                        f"Upstream stream error ({resp.status_code}): {body[:400]}",
                        status_code=resp.status_code,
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
            raise UpstreamError(f"Upstream stream failed: {exc}", status_code=503) from exc
