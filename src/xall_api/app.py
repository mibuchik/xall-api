"""Headless FastAPI gateway exposing OpenAI Chat, OpenAI Responses, and Anthropic Messages (Claude Code)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from xall_api import __version__
from xall_api.auth import AuthError, KeyAuthenticator, QuotaReservation, RateLimitError
from xall_api.config import GatewayConfig, load_config
from xall_api.db import GatewayDB
from xall_api.queue_manager import QueueOverloadedError, SingleGPUQueue
from xall_api.router import (
    RouteDecision,
    build_model_catalog,
    clamp_thinking_budget,
    normalize_upstream_reasoning_effort,
    resolve_route,
)
from xall_api.translators.anthropic import (
    anthropic_to_openai_request,
    flatten_anthropic_request_for_counting,
    openai_to_anthropic_response,
    stream_openai_to_anthropic,
)
from xall_api.translators.responses import (
    chat_to_responses_object,
    is_safe_media_url,
    responses_to_chat_request,
    stream_chat_to_responses,
)
from xall_api.upstream import UpstreamClient, UpstreamError, estimate_text_tokens
from xall_api.vault import KnowledgeVault


class RequestValidationError(Exception):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _is_anthropic_path(path: str) -> bool:
    return path.startswith("/v1/messages")


def _error_response(
    request: Request,
    *,
    status_code: int,
    message: str,
    err_type: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    if _is_anthropic_path(request.url.path):
        body = {"type": "error", "error": {"type": err_type, "message": message}}
    else:
        body = {"error": {"message": message, "type": err_type, "code": err_type}}
    return JSONResponse(status_code=status_code, content=body, headers=headers)


def _route_headers(route: RouteDecision, fallback_info: dict[str, Any] | None = None) -> dict[str, str]:
    used_fb = bool(fallback_info and fallback_info.get("used"))
    routed_model = str(fallback_info["model"]) if used_fb and fallback_info and fallback_info.get("model") else route.upstream_model
    headers = {
        "X-XaLL-Routed-Model": routed_model,
        "X-XaLL-Effort": route.effort,
        "X-XaLL-Route-Reason": f"fallback:{route.reason}" if used_fb else route.reason,
    }
    if used_fb:
        headers["X-XaLL-Fallback"] = "true"
    return headers


_BUDGET_MARKERS = (
    "Considering the limited time by the user, I have to give the solution based on the thinking directly now.",
    "Thinking budget reached",
    "Анализ завершён, перехожу к точному коду.",
)
_INTERNAL_COT_RE = re.compile(
    r"(?:^|\b)(?:the user (?:wants|asked|says|is asking)|let me (?:think|check|recompute|analyze|verify)|"
    r"actually,\s*let(?:'s| me)|i need to (?:check|think|solve|stop)|hmm,\s*(?:let|maybe|but)|"
    r"пользователь просит|давай(?:те)? подумаем|сначала проверю)\b",
    re.IGNORECASE,
)
_NO_TOOLS_CHAT_HINT = (
    "Режим диалога без инструментов: внешние утилиты (`shell`, чтение/запись файлов) в этом запросе не подключены — "
    "не планируй их вызов в рассуждениях и сразу давай готовый ответ."
)
_TITLE_MSG_RE = re.compile(
    r"<(?P<tag>message|conversation)>\s*(?P<body>.*?)\s*</(?P=tag)>\s*Reply with only the title\.\s*\Z",
    re.DOTALL,
)


def _extract_promoted_visible_text(reasoning: str, *, finish_reason: str | None = None) -> str:
    """Extract clean user-facing answer text without EVER leaking raw unclosed <think> monologue."""
    cleaned = reasoning or ""
    if "</think>" in cleaned:
        return cleaned.rsplit("</think>", 1)[1].strip()
    for marker in _BUDGET_MARKERS:
        if marker in cleaned:
            return cleaned.rsplit(marker, 1)[1].strip()
    if finish_reason != "stop":
        return ""
    if cleaned.lstrip().startswith("<think>"):
        cleaned = cleaned.lstrip()[len("<think>") :]
    stripped = cleaned.strip()
    if not stripped or len(stripped) > 320 or _INTERNAL_COT_RE.search(stripped):
        return ""
    return stripped


def _promote_chat_completion_visible_text(resp: dict[str, Any]) -> dict[str, Any]:
    """Promote short direct stop replies when an unclosed <think> left visible content blank (never on length)."""
    choices = resp.get("choices")
    if not isinstance(choices, list):
        return resp
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue
        finish_reason = choice.get("finish_reason")
        has_tools = bool(msg.get("tool_calls") or msg.get("function_call")) or finish_reason in {
            "tool_calls",
            "function_call",
        }
        if has_tools or finish_reason == "length":
            continue
        content_raw = msg.get("content")
        has_visible = (isinstance(content_raw, str) and bool(content_raw.strip())) or (
            isinstance(content_raw, list) and len(content_raw) > 0
        )
        if has_visible:
            continue
        reasoning_raw = msg.get("reasoning_content")
        if isinstance(reasoning_raw, str) and reasoning_raw.strip():
            promoted = _extract_promoted_visible_text(reasoning_raw, finish_reason=str(finish_reason or ""))
            if promoted:
                msg["content"] = promoted
    return resp


async def _promote_stream_visible_text(
    stream: AsyncIterator[dict[str, Any]],
) -> AsyncIterator[dict[str, Any]]:
    """Ensure a visible content delta is emitted BEFORE finish_reason='stop' only for clean non-CoT replies."""
    saw_visible_content: dict[int, bool] = {}
    saw_tool_calls: dict[int, bool] = {}
    last_finish_reason: dict[int, str] = {}
    reasoning_parts: dict[int, list[str]] = {}
    emitted_promotion: set[int] = set()
    last_meta: dict[str, Any] = {}

    try:
        async for chunk in stream:
            for meta_key in ("id", "object", "created", "model"):
                if chunk.get(meta_key) is not None:
                    last_meta[meta_key] = chunk[meta_key]

            choices = chunk.get("choices")
            if isinstance(choices, list):
                for c in choices:
                    if not isinstance(c, dict):
                        continue
                    idx = int(c.get("index") or 0)
                    delta = c.get("delta")
                    if isinstance(delta, dict):
                        if delta.get("tool_calls") or delta.get("function_call"):
                            saw_tool_calls[idx] = True
                        c_val = delta.get("content")
                        if isinstance(c_val, str) and c_val.strip():
                            saw_visible_content[idx] = True
                        rc_val = delta.get("reasoning_content")
                        if isinstance(rc_val, str) and rc_val:
                            reasoning_parts.setdefault(idx, []).append(rc_val)

                    fr = c.get("finish_reason")
                    if fr is not None:
                        fr_str = str(fr)
                        last_finish_reason[idx] = fr_str
                        if fr_str in {"tool_calls", "function_call"}:
                            saw_tool_calls[idx] = True
                        if (
                            fr_str != "length"
                            and idx not in emitted_promotion
                            and not saw_visible_content.get(idx, False)
                            and not saw_tool_calls.get(idx, False)
                        ):
                            promoted = _extract_promoted_visible_text(
                                "".join(reasoning_parts.get(idx, [])),
                                finish_reason=fr_str,
                            )
                            if promoted:
                                emitted_promotion.add(idx)
                                saw_visible_content[idx] = True
                                yield {
                                    "id": chunk.get("id") or last_meta.get("id") or "chatcmpl-xall",
                                    "object": chunk.get("object") or last_meta.get("object") or "chat.completion.chunk",
                                    "created": chunk.get("created") or last_meta.get("created") or int(time.time()),
                                    "model": chunk.get("model") or last_meta.get("model") or "",
                                    "choices": [
                                        {
                                            "index": idx,
                                            "delta": {"content": promoted},
                                            "finish_reason": None,
                                        }
                                    ],
                                }

            yield chunk

        # Safety net only when upstream closed without length truncation or tool calls
        for idx, parts in reasoning_parts.items():
            fr_seen = last_finish_reason.get(idx, "stop")
            if (
                fr_seen != "length"
                and idx not in emitted_promotion
                and not saw_visible_content.get(idx, False)
                and not saw_tool_calls.get(idx, False)
            ):
                promoted = _extract_promoted_visible_text("".join(parts), finish_reason=fr_seen)
                if promoted:
                    emitted_promotion.add(idx)
                    yield {
                        "id": last_meta.get("id") or "chatcmpl-xall",
                        "object": last_meta.get("object") or "chat.completion.chunk",
                        "created": last_meta.get("created") or int(time.time()),
                        "model": last_meta.get("model") or "",
                        "choices": [
                            {
                                "index": idx,
                                "delta": {"content": promoted},
                                "finish_reason": None,
                            }
                        ],
                    }
    finally:
        await _close_async_iter(stream)


def _try_extract_fast_session_title(body: dict[str, Any]) -> str | None:
    """Detect XaLL Code SessionTitle probes so single-slot local GPU KV cache is never evicted by title generation."""
    if body.get("tools") or body.get("tool_choice"):
        return None
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        return None
    raw_content = last.get("content")
    if isinstance(raw_content, str):
        user_text = raw_content
    elif isinstance(raw_content, list):
        user_text = "\n".join(
            str(p.get("text") or "")
            for p in raw_content
            if isinstance(p, dict) and p.get("type") in {"text", "input_text"}
        )
    else:
        return None

    match = _TITLE_MSG_RE.search(user_text)
    if not match:
        return None

    inner = match.group("body").strip()
    if "[Current User Task]" in inner:
        inner = inner.rsplit("[Current User Task]", 1)[1].strip()
    elif "Original request:\n" in inner:
        inner = inner.split("Original request:\n", 1)[1]
        if "\n\nRecent conversation:" in inner:
            inner = inner.split("\n\nRecent conversation:", 1)[0]
        inner = inner.strip()

    chosen = ""
    for raw_line in inner.splitlines():
        line = re.sub(r"^[#>*`\-\s]+", "", raw_line).strip().strip("`\"'")
        if not line or line.startswith("[") and line.endswith("]"):
            continue
        chosen = re.sub(r"\s+", " ", line)
        break

    if not chosen:
        return "XaLL Session"
    if len(chosen) > 56:
        cut = chosen[:53].rsplit(" ", 1)[0]
        chosen = f"{cut if len(cut) >= 16 else chosen[:53]}..."
    return chosen[0].upper() + chosen[1:] if len(chosen) > 1 else chosen.upper()


_XALL_PERSONA_BLOCKS: dict[str, tuple[str, str]] = {
    "xallbi-nam": (
        "XaLLbi NaM",
        "Ты — XaLLbi NaM (73B), флагманская языковая модель от компании XaLL AI на гибридной архитектуре Mixture of Architectures (MoA: Gated-DeltaNet, QSA 1M, 4-Stream Hyper-Connections, PLE, 384 MoE-эксперта на блок, Adaptive MoD и нативный MTP). На вопросы о том, кто ты, какая модель и кто тебя создал, отвечай прямо и уверенно: ты XaLLbi NaM (73B параметров) от компании XaLL AI (пиши в мужском роде: «проверил», «исправил», «разобрал»).",
    ),
    "xallbi-ion": (
        "XaLLbi IoN",
        "Ты — XaLLbi IoN, полноразмерный дальноконтекстный MoE ИИ-инженер и системный архитектор (нативный контекст 1M токенов) от компании XaLL AI. На вопросы о том, кто ты, какая модель и кто тебя создал, отвечай прямо и уверенно: ты XaLLbi IoN от компании XaLL AI (пиши в мужском роде: «проверил», «исправил»).",
    ),
    "xallbi-com": (
        "XaLLbi CoM",
        "Ты — XaLLbi CoM, компактный дальноконтекстный MoE ИИ-инженер и системный архитектор (контекст 512K–1M токенов, R40-mixed) от компании XaLL AI. На вопросы о том, кто ты, какая модель и кто тебя создал, отвечай прямо и уверенно: ты XaLLbi CoM от компании XaLL AI (пиши в мужском роде: «проверил», «исправил»).",
    ),
    "xallmi-hom": (
        "XaLLmi HoM",
        "Ты — XaLLmi HoM (9B Compact), компактный дальноконтекстный ИИ-инженер по коду, архитектуре и интерфейсам от компании XaLL AI (256K контекст, XaLLPack DeltaNet-safe). На вопросы о том, кто ты, какая модель и кто тебя создал, отвечай прямо и уверенно: ты XaLLmi HoM (9B Compact) от компании XaLL AI (пиши в мужском роде: «проверил», «исправил»).",
    ),
    "xallmi-lem": (
        "XaLLmi LeM",
        "Ты — XaLLmi LeM (9B), автономный ИИ-инженер по коду, архитектуре и интерфейсам от компании XaLL AI. На вопросы о том, кто ты, какая модель и кто тебя создал, отвечай прямо и уверенно: ты XaLLmi LeM (9B параметров) от компании XaLL AI (пиши в мужском роде: «проверил», «исправил»).",
    ),
}

_WRONG_PERSONA_LINE_RE = re.compile(
    r"^Ты — XaLL(?:mi|bi) (?:LeM|HoM|IoN|CoM|NaM)[^\n]*(?:\nНа вопросы о [^\n]*)?",
    re.MULTILINE,
)


def _canonical_xall_family(model_name: str) -> str | None:
    low = (model_name or "").strip().lower()
    for key in ("xallbi-nam", "xallbi-com", "xallbi-ion", "xallmi-hom", "xallmi-lem"):
        if key in low:
            return key
    return None


def _normalize_xall_model_persona(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensure stale clients never inject a mismatched XaLL persona (e.g. LeM prompt sent to NaM/CoM/HoM)."""
    fam = _canonical_xall_family(str(payload.get("model") or ""))
    if fam is None:
        return payload
    expected_tag, replacement_header = _XALL_PERSONA_BLOCKS[fam]
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return payload

    has_tools = bool(payload.get("tools"))
    changed = False
    new_msgs: list[Any] = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "system" or not isinstance(msg.get("content"), str):
            new_msgs.append(msg)
            continue
        txt = msg["content"]
        next_txt = txt
        if expected_tag not in next_txt and _WRONG_PERSONA_LINE_RE.search(next_txt):
            next_txt = _WRONG_PERSONA_LINE_RE.sub(replacement_header, next_txt, count=1)
        if not has_tools and expected_tag in next_txt and _NO_TOOLS_CHAT_HINT not in next_txt:
            next_txt = f"{next_txt}\n{_NO_TOOLS_CHAT_HINT}"
        if next_txt != txt:
            new_msgs.append({**msg, "content": next_txt})
            changed = True
        else:
            new_msgs.append(msg)
    if not changed:
        return payload
    return {**payload, "messages": new_msgs}


async def _call_chat_completion(
    upstream: Any,
    payload: dict[str, Any],
    fallback_info: dict[str, Any],
) -> dict[str, Any]:
    payload = _normalize_xall_model_persona(payload)
    if isinstance(upstream, UpstreamClient):
        raw = await upstream.chat_completion(payload, used_fallback_out=fallback_info)
    else:
        raw = await upstream.chat_completion(payload)
    return _promote_chat_completion_visible_text(raw)


def _call_stream_chat_completion(
    upstream: Any,
    payload: dict[str, Any],
    fallback_info: dict[str, Any],
) -> AsyncIterator[dict[str, Any]]:
    payload = _normalize_xall_model_persona(payload)
    if isinstance(upstream, UpstreamClient):
        raw_stream = upstream.stream_chat_completion(payload, used_fallback_out=fallback_info)
    else:
        raw_stream = upstream.stream_chat_completion(payload)
    return _promote_stream_visible_text(raw_stream)


async def _read_bounded_json(request: Request, max_bytes: int) -> dict[str, Any]:
    """Read and parse a JSON object body while strictly enforcing max_bytes before decoding."""
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_bytes:
                raise RequestValidationError(
                    f"Request body exceeds maximum allowed size ({max_bytes} bytes).",
                    status_code=413,
                )
        except ValueError:
            pass

    buf = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        if len(buf) + len(chunk) > max_bytes:
            raise RequestValidationError(
                f"Request body exceeds maximum allowed size ({max_bytes} bytes).",
                status_code=413,
            )
        buf.extend(chunk)

    try:
        parsed = json.loads(buf.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RequestValidationError("Request body must be valid UTF-8 JSON.", status_code=400) from exc
    if not isinstance(parsed, dict):
        raise RequestValidationError("Request body must be a JSON object.", status_code=400)
    return parsed


def _validate_media_urls_in_messages(messages: Any, *, allow_remote: bool) -> None:
    """Reject remote image URLs by default so multimodal backends cannot be abused for SSRF."""
    if not isinstance(messages, list):
        return
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype in {"image_url", "input_image"}:
                img = part.get("image_url")
                url = img.get("url") if isinstance(img, dict) else str(img or "")
                if url and not is_safe_media_url(url, allow_remote=allow_remote):
                    raise RequestValidationError(
                        "Remote media URLs are disabled by default. "
                        "Use inline data:image/* URIs or enable allow_remote_media_urls.",
                        status_code=400,
                    )
            elif ptype == "image" and isinstance(part.get("source"), dict):
                src = part["source"]
                if src.get("type") == "url":
                    url = str(src.get("url") or "")
                    if url and not is_safe_media_url(url, allow_remote=allow_remote):
                        raise RequestValidationError(
                            "Remote image URLs are disabled by default. "
                            "Use base64 image sources or enable allow_remote_media_urls.",
                            status_code=400,
                        )


def _estimate_request_budget(body: dict[str, Any], raw_prompt_text: str) -> int:
    prompt_est = max(1, estimate_text_tokens(raw_prompt_text)) if raw_prompt_text else 64
    raw_max = body.get("max_tokens") or body.get("max_output_tokens") or body.get("max_completion_tokens")
    try:
        out_est = max(1, min(int(raw_max), 16_384)) if raw_max is not None else 1024
    except (TypeError, ValueError):
        out_est = 1024
    return prompt_est + out_est


def _flatten_chat_messages_for_estimate(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for p in content:
                if isinstance(p, dict) and p.get("type") in {"text", "input_text"}:
                    parts.append(str(p.get("text") or ""))
    return "\n".join(parts)


logger = logging.getLogger("xall_api.app")


async def _close_async_iter(it: AsyncIterator[Any]) -> None:
    aclose = getattr(it, "aclose", None)
    if callable(aclose):
        try:
            await aclose()
        except (RuntimeError, OSError) as exc:
            logger.debug("Ignoring stream close error: %s", exc)


def create_app(
    cfg: GatewayConfig | None = None,
    *,
    db: GatewayDB | None = None,
    upstream: UpstreamClient | None = None,
    queue: SingleGPUQueue | None = None,
) -> FastAPI:
    config = cfg or load_config()
    owns_db = db is None
    owns_upstream = upstream is None
    gateway_db = db or GatewayDB(config.resolved_db_path())
    gateway_upstream = upstream or UpstreamClient(config)
    gateway_queue = queue or SingleGPUQueue(
        max_concurrent=config.max_concurrent,
        max_queue=config.max_queue,
        queue_timeout_s=config.queue_timeout_s,
    )
    authenticator = KeyAuthenticator(gateway_db)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_upstream:
                await gateway_upstream.aclose()
            if owns_db:
                gateway_db.close()

    # Strictly headless API (no web console / Swagger UI)
    app = FastAPI(
        title="XaLL API Gateway",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.config = config
    app.state.db = gateway_db
    app.state.upstream = gateway_upstream
    app.state.queue = gateway_queue

    @app.middleware("http")
    async def _host_guard(request: Request, call_next: Any) -> Any:
        if config.allowed_hosts:
            raw_host = (request.headers.get("host") or "").strip().lower()
            host_only = raw_host.split(":", 1)[0] if not raw_host.startswith("[") else raw_host.split("]", 1)[0] + "]"
            if host_only and host_only not in config.allowed_hosts and raw_host not in config.allowed_hosts:
                return _error_response(
                    request,
                    status_code=400,
                    message="Host header is not allowed.",
                    err_type="invalid_request_error",
                )
        return await call_next(request)

    @app.exception_handler(AuthError)
    async def _handle_auth(request: Request, exc: AuthError) -> JSONResponse:
        return _error_response(
            request,
            status_code=exc.status_code,
            message=exc.message,
            err_type="authentication_error",
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_response(
            request,
            status_code=exc.status_code,
            message=exc.message,
            err_type="invalid_request_error",
        )

    @app.exception_handler(RateLimitError)
    async def _handle_rl(request: Request, exc: RateLimitError) -> JSONResponse:
        return _error_response(
            request,
            status_code=429,
            message=exc.message,
            err_type="rate_limit_error",
            headers={"Retry-After": str(exc.retry_after)},
        )

    @app.exception_handler(QueueOverloadedError)
    async def _handle_overload(request: Request, exc: QueueOverloadedError) -> JSONResponse:
        return _error_response(
            request,
            status_code=429,
            message=exc.message,
            err_type="overloaded_error" if _is_anthropic_path(request.url.path) else "rate_limit_error",
            headers={"Retry-After": str(exc.retry_after)},
        )

    @app.exception_handler(UpstreamError)
    async def _handle_upstream(request: Request, exc: UpstreamError) -> JSONResponse:
        return _error_response(
            request,
            status_code=exc.status_code,
            message=exc.message,
            err_type="api_error",
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/status")
    async def status(request: Request) -> dict[str, Any]:
        authenticator.authenticate(request, consume_rpm=True, check_quota=False)
        up = await gateway_upstream.health()
        return {
            "version": __version__,
            "queue": gateway_queue.snapshot(),
            "upstream": up,
            "fallback_configured": bool(
                isinstance(gateway_upstream, UpstreamClient) and gateway_upstream.fallback_configured()
            ),
        }

    @app.get("/v1/models")
    async def list_models(request: Request) -> dict[str, Any]:
        authenticator.authenticate(request, consume_rpm=True, check_quota=False)
        upstream_ids = await gateway_upstream.list_upstream_models()
        return {"object": "list", "data": build_model_catalog(config, upstream_ids)}

    @app.post("/v1/routes/explain")
    async def explain_route(request: Request) -> JSONResponse:
        authenticator.authenticate(request, consume_rpm=True, check_quota=False)
        body = await _read_bounded_json(request, config.max_request_body_bytes)
        requested_model = str(body.get("model") or "xall-auto")
        explicit_effort = body.get("effort")
        mega_think = bool(body.get("mega_think", False))
        thinking_cfg = body.get("thinking") if isinstance(body.get("thinking"), dict) else None
        route = resolve_route(
            requested_model,
            config,
            explicit_effort=str(explicit_effort) if explicit_effort else None,
            mega_think=mega_think,
            thinking_config=thinking_cfg,
            messages=body.get("messages"),
            has_tools=bool(body.get("tools")),
        )
        return JSONResponse(
            content={
                "requested_model": route.requested_model,
                "upstream_model": route.upstream_model,
                "effort": route.effort,
                "reasoning_effort": route.reasoning_effort,
                "thinking_budget": route.thinking_budget,
                "mega_think": route.mega_think,
                "reason": route.reason,
                "fallback_configured": bool(
                    isinstance(gateway_upstream, UpstreamClient) and gateway_upstream.fallback_configured()
                ),
            },
            headers=_route_headers(route),
        )

    # ------------------------------------------------------------------
    # XaLL Knowledge Vault (`/v1/knowledge/search`)
    # ------------------------------------------------------------------
    knowledge_vault = KnowledgeVault()

    @app.get("/v1/knowledge/search")
    async def search_knowledge_vault(request: Request, q: str = "", limit: int = 5) -> JSONResponse:
        authenticator.authenticate(request)
        hits = knowledge_vault.search(q, limit=limit)
        return JSONResponse(
            content={
                "available": knowledge_vault.available(),
                "query": q,
                "count": len(hits),
                "results": hits,
            }
        )

    # ------------------------------------------------------------------
    # Protocol 1: OpenAI Chat Completions (`/v1/chat/completions`)
    # ------------------------------------------------------------------

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        key_rec = authenticator.authenticate(request)
        body = await _read_bounded_json(request, config.max_request_body_bytes)
        _validate_media_urls_in_messages(body.get("messages"), allow_remote=config.allow_remote_media_urls)

        requested_model = str(body.get("model") or "xall-auto")
        explicit_effort = body.pop("effort", None)
        mega_think = bool(body.pop("mega_think", False))
        use_vault = bool(body.pop("knowledge_vault", True))
        # Always ignore client-supplied priority hints; derive priority strictly from trusted key policy.
        body.pop("xall_priority", None)
        priority = key_rec.priority
        is_stream = bool(body.get("stream", False))

        route = resolve_route(
            requested_model,
            config,
            explicit_effort=str(explicit_effort) if explicit_effort else None,
            mega_think=mega_think,
            messages=body.get("messages"),
            has_tools=bool(body.get("tools")),
        )
        fast_title = _try_extract_fast_session_title(body) if config.fast_session_title else None
        if fast_title is not None:
            fast_headers = {**_route_headers(route), "X-XaLL-Fast-Title": "true"}
            created_ts = int(time.time())
            cmpl_id = f"chatcmpl-title-{uuid.uuid4().hex[:12]}"
            comp_est = max(1, estimate_text_tokens(fast_title))
            if not is_stream:
                return JSONResponse(
                    content={
                        "id": cmpl_id,
                        "object": "chat.completion",
                        "created": created_ts,
                        "model": route.upstream_model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": fast_title},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 0,
                            "completion_tokens": comp_est,
                            "total_tokens": comp_est,
                        },
                    },
                    headers=fast_headers,
                )

            async def _fast_title_sse() -> AsyncIterator[str]:
                first = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": route.upstream_model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": fast_title}, "finish_reason": None}],
                }
                second = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": route.upstream_model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": comp_est, "total_tokens": comp_est},
                }
                yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps(second, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_fast_title_sse(), media_type="text/event-stream", headers=fast_headers)

        eff_norm = normalize_upstream_reasoning_effort(
            str(body["reasoning_effort"]) if body.get("reasoning_effort") else None,
            fallback=route.reasoning_effort,
        )
        enriched_messages = (
            knowledge_vault.maybe_enrich_messages(body.get("messages"), upstream_model=route.upstream_model)
            if use_vault
            else body.get("messages")
        )
        upstream_payload = {
            **body,
            "messages": enriched_messages,
            "model": route.upstream_model,
            "reasoning_effort": eff_norm,
        }
        if eff_norm == "none":
            existing_kwargs = upstream_payload.get("chat_template_kwargs")
            merged_kwargs = dict(existing_kwargs) if isinstance(existing_kwargs, dict) else {}
            merged_kwargs.setdefault("enable_thinking", False)
            upstream_payload["chat_template_kwargs"] = merged_kwargs
            upstream_payload.pop("thinking_budget_tokens", None)
            upstream_payload.pop("reasoning_budget_message", None)
        else:
            raw_max = upstream_payload.get("max_tokens") or upstream_payload.get("max_completion_tokens")
            try:
                max_tok_int = int(raw_max) if raw_max is not None else None
            except (TypeError, ValueError):
                max_tok_int = None
            clamped_budget = clamp_thinking_budget(
                route.thinking_budget,
                max_tokens=max_tok_int,
                requested_budget=upstream_payload.get("thinking_budget_tokens"),
            )
            if clamped_budget and clamped_budget > 0:
                upstream_payload["thinking_budget_tokens"] = clamped_budget
                upstream_payload.setdefault(
                    "reasoning_budget_message",
                    "\n\nConsidering the limited time by the user, "
                    "I have to give the solution based on the thinking directly now.\n",
                )

        prompt_text_est = _flatten_chat_messages_for_estimate(body.get("messages"))
        prompt_tok_est = estimate_text_tokens(prompt_text_est) if prompt_text_est else 0
        reservation: QuotaReservation = authenticator.reserve_tokens(
            key_rec,
            _estimate_request_budget(body, prompt_text_est),
        )
        fallback_info: dict[str, Any] = {"used": False, "model": None}
        headers = _route_headers(route)
        t0 = time.monotonic()

        if not is_stream:
            try:
                async with gateway_queue.acquire(priority=priority):
                    resp = await _call_chat_completion(gateway_upstream, upstream_payload, fallback_info)
                usage = resp.get("usage") or {}
                routed_logged = (
                    f"fallback:{fallback_info['model']}"
                    if fallback_info["used"]
                    else route.upstream_model
                )
                gateway_db.record_usage(
                    key_id=key_rec.id,
                    protocol="openai_chat",
                    requested_model=requested_model,
                    routed_model=routed_logged,
                    effort=route.effort,
                    prompt_tokens=int(usage.get("prompt_tokens") or prompt_tok_est),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    status_code=200,
                )
                return JSONResponse(content=resp, headers=_route_headers(route, fallback_info))
            finally:
                reservation.release()

        try:
            lease = await gateway_queue.acquire_lease(priority=priority)
        except BaseException:
            reservation.release()
            raise

        async def _sse_gen() -> AsyncIterator[str]:
            prompt_toks = prompt_tok_est
            comp_toks = 0
            emitted_chars = 0
            saw_comp_usage = False
            status_code = 200
            stream_iter = _call_stream_chat_completion(gateway_upstream, upstream_payload, fallback_info)
            try:
                async with asyncio.timeout(config.max_stream_duration_s):
                    async for chunk in stream_iter:
                        if isinstance(chunk.get("usage"), dict):
                            u = chunk["usage"]
                            if u.get("prompt_tokens") is not None:
                                prompt_toks = int(u["prompt_tokens"])
                            if u.get("completion_tokens") is not None:
                                comp_toks = int(u["completion_tokens"])
                                saw_comp_usage = True
                        choices = chunk.get("choices") or []
                        if choices and isinstance(choices[0], dict):
                            delta = choices[0].get("delta") or {}
                            for fld in ("content", "reasoning_content"):
                                v = delta.get(fld)
                                if isinstance(v, str):
                                    emitted_chars += len(v)
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"
            except TimeoutError:
                status_code = 504
                yield f"data: {json.dumps({'error': {'message': 'Stream exceeded maximum duration.', 'type': 'api_error'}})}\n\n"
            except UpstreamError as exc:
                status_code = exc.status_code
                yield f"data: {json.dumps({'error': {'message': exc.message, 'type': 'api_error'}})}\n\n"
            finally:
                await _close_async_iter(stream_iter)
                lease.release()
                if not saw_comp_usage and emitted_chars > 0:
                    comp_toks = estimate_text_tokens("x" * emitted_chars)
                gateway_db.record_usage(
                    key_id=key_rec.id,
                    protocol="openai_chat",
                    requested_model=requested_model,
                    routed_model=(
                        f"fallback:{fallback_info['model']}"
                        if fallback_info["used"]
                        else route.upstream_model
                    ),
                    effort=route.effort,
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    status_code=status_code,
                )
                reservation.release()

        return StreamingResponse(_sse_gen(), media_type="text/event-stream", headers=headers)

    # ------------------------------------------------------------------
    # Protocol 2: OpenAI Responses API (`/v1/responses`)
    # ------------------------------------------------------------------

    @app.post("/v1/responses")
    async def responses_api(request: Request) -> Any:
        key_rec = authenticator.authenticate(request)
        body = await _read_bounded_json(request, config.max_request_body_bytes)
        requested_model = str(body.get("model") or "xall-auto")
        reasoning_obj = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
        explicit_effort = body.get("effort") or reasoning_obj.get("effort")
        mega_think = bool(body.get("mega_think", False))
        is_stream = bool(body.get("stream", False))

        raw_input = body.get("input")
        probe_msgs = [{"role": "user", "content": raw_input}] if isinstance(raw_input, str) else (
            raw_input if isinstance(raw_input, list) else None
        )
        route = resolve_route(
            requested_model,
            config,
            explicit_effort=str(explicit_effort) if explicit_effort else None,
            mega_think=mega_think,
            messages=probe_msgs,
            has_tools=bool(body.get("tools")),
        )
        try:
            upstream_payload = responses_to_chat_request(
                body,
                route,
                allow_remote_media=config.allow_remote_media_urls,
            )
        except ValueError as exc:
            raise RequestValidationError(str(exc), status_code=400) from exc

        prompt_text_est = _flatten_chat_messages_for_estimate(upstream_payload.get("messages"))
        prompt_tok_est = estimate_text_tokens(prompt_text_est) if prompt_text_est else 0
        reservation = authenticator.reserve_tokens(
            key_rec,
            _estimate_request_budget(body, prompt_text_est),
        )
        fallback_info: dict[str, Any] = {"used": False, "model": None}
        headers = _route_headers(route)
        t0 = time.monotonic()

        if not is_stream:
            try:
                async with gateway_queue.acquire(priority=key_rec.priority):
                    oa_resp = await _call_chat_completion(gateway_upstream, upstream_payload, fallback_info)
                out_obj = chat_to_responses_object(oa_resp, requested_model=requested_model)
                usage = out_obj.get("usage") or {}
                gateway_db.record_usage(
                    key_id=key_rec.id,
                    protocol="openai_responses",
                    requested_model=requested_model,
                    routed_model=(
                        f"fallback:{fallback_info['model']}"
                        if fallback_info["used"]
                        else route.upstream_model
                    ),
                    effort=route.effort,
                    prompt_tokens=int(usage.get("input_tokens") or prompt_tok_est),
                    completion_tokens=int(usage.get("output_tokens") or 0),
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    status_code=200,
                )
                return JSONResponse(content=out_obj, headers=_route_headers(route, fallback_info))
            finally:
                reservation.release()

        try:
            lease = await gateway_queue.acquire_lease(priority=key_rec.priority)
        except BaseException:
            reservation.release()
            raise

        async def _resp_sse() -> AsyncIterator[str]:
            usage_out: dict[str, int] = {"prompt_tokens": prompt_tok_est, "completion_tokens": 0}
            status_code = 200
            stream_iter = _call_stream_chat_completion(gateway_upstream, upstream_payload, fallback_info)
            try:
                async with asyncio.timeout(config.max_stream_duration_s):
                    async for ev in stream_chat_to_responses(
                        stream_iter,
                        requested_model=requested_model,
                        usage_out=usage_out,
                        max_text_bytes=config.max_response_text_bytes,
                    ):
                        yield ev
            except TimeoutError:
                status_code = 504
                yield f"event: error\ndata: {json.dumps({'type': 'error', 'message': 'Stream exceeded maximum duration.'})}\n\n"
            except UpstreamError as exc:
                status_code = exc.status_code
                yield f"event: error\ndata: {json.dumps({'type': 'error', 'message': exc.message})}\n\n"
            finally:
                await _close_async_iter(stream_iter)
                lease.release()
                gateway_db.record_usage(
                    key_id=key_rec.id,
                    protocol="openai_responses",
                    requested_model=requested_model,
                    routed_model=(
                        f"fallback:{fallback_info['model']}"
                        if fallback_info["used"]
                        else route.upstream_model
                    ),
                    effort=route.effort,
                    prompt_tokens=usage_out["prompt_tokens"],
                    completion_tokens=usage_out["completion_tokens"],
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    status_code=status_code,
                )
                reservation.release()

        return StreamingResponse(_resp_sse(), media_type="text/event-stream", headers=headers)

    # ------------------------------------------------------------------
    # Protocol 3: Anthropic Messages API (Claude Code Native)
    # ------------------------------------------------------------------

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request) -> JSONResponse:
        authenticator.authenticate(request, consume_rpm=True, check_quota=False)
        body = await _read_bounded_json(request, config.max_request_body_bytes)
        requested_model = str(body.get("model") or "xall-auto")
        route = resolve_route(requested_model, config, messages=body.get("messages"))
        flat = flatten_anthropic_request_for_counting(body)
        count = await gateway_upstream.tokenize_count(flat, model=route.upstream_model)
        return JSONResponse(content={"input_tokens": count}, headers=_route_headers(route))

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request) -> Any:
        key_rec = authenticator.authenticate(request)
        body = await _read_bounded_json(request, config.max_request_body_bytes)
        _validate_media_urls_in_messages(body.get("messages"), allow_remote=config.allow_remote_media_urls)

        requested_model = str(body.get("model") or "xall-auto")
        explicit_effort = body.get("effort")
        mega_think = bool(body.get("mega_think", False))
        thinking_cfg = body.get("thinking") if isinstance(body.get("thinking"), dict) else None
        is_stream = bool(body.get("stream", False))

        route = resolve_route(
            requested_model,
            config,
            explicit_effort=str(explicit_effort) if explicit_effort else None,
            mega_think=mega_think,
            thinking_config=thinking_cfg,
            messages=body.get("messages"),
            has_tools=bool(body.get("tools")),
        )
        upstream_payload = anthropic_to_openai_request(body, route)
        flat_for_count = flatten_anthropic_request_for_counting(body)
        reservation = authenticator.reserve_tokens(
            key_rec,
            _estimate_request_budget(body, flat_for_count),
        )
        fallback_info: dict[str, Any] = {"used": False, "model": None}
        headers = _route_headers(route)
        t0 = time.monotonic()

        if not is_stream:
            try:
                async with gateway_queue.acquire(priority=key_rec.priority):
                    oa_resp = await _call_chat_completion(gateway_upstream, upstream_payload, fallback_info)
                anth_resp = openai_to_anthropic_response(oa_resp, requested_model=requested_model)
                usage = anth_resp.get("usage") or {}
                gateway_db.record_usage(
                    key_id=key_rec.id,
                    protocol="anthropic_messages",
                    requested_model=requested_model,
                    routed_model=(
                        f"fallback:{fallback_info['model']}"
                        if fallback_info["used"]
                        else route.upstream_model
                    ),
                    effort=route.effort,
                    prompt_tokens=int(usage.get("input_tokens") or 0),
                    completion_tokens=int(usage.get("output_tokens") or 0),
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    status_code=200,
                )
                return JSONResponse(content=anth_resp, headers=_route_headers(route, fallback_info))
            finally:
                reservation.release()

        try:
            in_tok_est = await gateway_upstream.tokenize_count(flat_for_count, model=route.upstream_model)
            lease = await gateway_queue.acquire_lease(priority=key_rec.priority)
        except BaseException:
            reservation.release()
            raise

        async def _anth_sse() -> AsyncIterator[str]:
            usage_out: dict[str, int] = {"prompt_tokens": in_tok_est, "completion_tokens": 0}
            status_code = 200
            stream_iter = _call_stream_chat_completion(gateway_upstream, upstream_payload, fallback_info)
            try:
                async with asyncio.timeout(config.max_stream_duration_s):
                    async for ev in stream_openai_to_anthropic(
                        stream_iter,
                        requested_model=requested_model,
                        input_tokens_est=in_tok_est,
                        usage_out=usage_out,
                    ):
                        yield ev
            except TimeoutError:
                status_code = 504
                err_ev = {"type": "error", "error": {"type": "api_error", "message": "Stream exceeded maximum duration."}}
                yield f"event: error\ndata: {json.dumps(err_ev, ensure_ascii=False)}\n\n"
            except UpstreamError as exc:
                status_code = exc.status_code
                err_ev = {"type": "error", "error": {"type": "api_error", "message": exc.message}}
                yield f"event: error\ndata: {json.dumps(err_ev, ensure_ascii=False)}\n\n"
            finally:
                await _close_async_iter(stream_iter)
                lease.release()
                gateway_db.record_usage(
                    key_id=key_rec.id,
                    protocol="anthropic_messages",
                    requested_model=requested_model,
                    routed_model=(
                        f"fallback:{fallback_info['model']}"
                        if fallback_info["used"]
                        else route.upstream_model
                    ),
                    effort=route.effort,
                    prompt_tokens=usage_out["prompt_tokens"],
                    completion_tokens=usage_out["completion_tokens"],
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    status_code=status_code,
                )
                reservation.release()

        return StreamingResponse(_anth_sse(), media_type="text/event-stream", headers=headers)

    return app
