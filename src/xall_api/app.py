"""Headless FastAPI gateway exposing OpenAI Chat, OpenAI Responses, and Anthropic Messages (Claude Code)."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from xall_api import __version__
from xall_api.auth import AuthError, KeyAuthenticator, RateLimitError
from xall_api.config import GatewayConfig, load_config
from xall_api.db import GatewayDB
from xall_api.queue_manager import QueueOverloadedError, SingleGPUQueue
from xall_api.router import RouteDecision, build_model_catalog, resolve_route
from xall_api.translators.anthropic import (
    anthropic_to_openai_request,
    flatten_anthropic_request_for_counting,
    openai_to_anthropic_response,
    stream_openai_to_anthropic,
)
from xall_api.translators.responses import (
    chat_to_responses_object,
    responses_to_chat_request,
    stream_chat_to_responses,
)
from xall_api.upstream import UpstreamClient, UpstreamError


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


def _route_headers(route: RouteDecision) -> dict[str, str]:
    return {
        "X-XaLL-Routed-Model": route.upstream_model,
        "X-XaLL-Effort": route.effort,
        "X-XaLL-Route-Reason": route.reason,
    }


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

    @app.exception_handler(AuthError)
    async def _handle_auth(request: Request, exc: AuthError) -> JSONResponse:
        return _error_response(
            request,
            status_code=exc.status_code,
            message=exc.message,
            err_type="authentication_error",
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
        authenticator.authenticate(request, consume_rpm=False)
        up = await gateway_upstream.health()
        return {
            "version": __version__,
            "queue": gateway_queue.snapshot(),
            "upstream": up,
        }

    @app.get("/v1/models")
    async def list_models(request: Request) -> dict[str, Any]:
        authenticator.authenticate(request, consume_rpm=False)
        upstream_ids = await gateway_upstream.list_upstream_models()
        return {"object": "list", "data": build_model_catalog(config, upstream_ids)}

    # ------------------------------------------------------------------
    # Protocol 1: OpenAI Chat Completions (`/v1/chat/completions`)
    # ------------------------------------------------------------------

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        key_rec = authenticator.authenticate(request)
        body = await request.json()
        requested_model = str(body.get("model") or "xall-auto")
        explicit_effort = body.pop("effort", None)
        mega_think = bool(body.pop("mega_think", False))
        priority_override = body.pop("xall_priority", None)
        priority = int(priority_override) if priority_override is not None else key_rec.priority
        is_stream = bool(body.get("stream", False))

        route = resolve_route(
            requested_model,
            config,
            explicit_effort=str(explicit_effort) if explicit_effort else None,
            mega_think=mega_think,
            messages=body.get("messages"),
        )
        upstream_payload = {
            **body,
            "model": route.upstream_model,
            "reasoning_effort": body.get("reasoning_effort") or route.reasoning_effort,
        }
        if route.reasoning_effort == "none":
            existing_kwargs = upstream_payload.get("chat_template_kwargs")
            merged_kwargs = dict(existing_kwargs) if isinstance(existing_kwargs, dict) else {}
            merged_kwargs.setdefault("enable_thinking", False)
            upstream_payload["chat_template_kwargs"] = merged_kwargs
        elif (
            route.thinking_budget
            and route.thinking_budget > 0
            and "thinking_budget_tokens" not in upstream_payload
        ):
            upstream_payload["thinking_budget_tokens"] = route.thinking_budget
            upstream_payload.setdefault(
                "reasoning_budget_message",
                "\n\nConsidering the limited time by the user, "
                "I have to give the solution based on the thinking directly now.\n",
            )

        headers = _route_headers(route)
        t0 = time.monotonic()

        if not is_stream:
            async with gateway_queue.acquire(priority=priority):
                resp = await gateway_upstream.chat_completion(upstream_payload)
            usage = resp.get("usage") or {}
            gateway_db.record_usage(
                key_id=key_rec.id,
                protocol="openai_chat",
                requested_model=requested_model,
                routed_model=route.upstream_model,
                effort=route.effort,
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                latency_ms=int((time.monotonic() - t0) * 1000),
                status_code=200,
            )
            return JSONResponse(content=resp, headers=headers)

        lease = await gateway_queue.acquire_lease(priority=priority)

        async def _sse_gen() -> AsyncIterator[str]:
            prompt_toks = 0
            comp_toks = 0
            status_code = 200
            try:
                async for chunk in gateway_upstream.stream_chat_completion(upstream_payload):
                    if isinstance(chunk.get("usage"), dict):
                        u = chunk["usage"]
                        if u.get("prompt_tokens") is not None:
                            prompt_toks = int(u["prompt_tokens"])
                        if u.get("completion_tokens") is not None:
                            comp_toks = int(u["completion_tokens"])
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            except UpstreamError as exc:
                status_code = exc.status_code
                yield f"data: {json.dumps({'error': {'message': exc.message, 'type': 'api_error'}})}\n\n"
            finally:
                lease.release()
                gateway_db.record_usage(
                    key_id=key_rec.id,
                    protocol="openai_chat",
                    requested_model=requested_model,
                    routed_model=route.upstream_model,
                    effort=route.effort,
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    status_code=status_code,
                )

        return StreamingResponse(_sse_gen(), media_type="text/event-stream", headers=headers)

    # ------------------------------------------------------------------
    # Protocol 2: OpenAI Responses API (`/v1/responses`)
    # ------------------------------------------------------------------

    @app.post("/v1/responses")
    async def responses_api(request: Request) -> Any:
        key_rec = authenticator.authenticate(request)
        body = await request.json()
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
        )
        upstream_payload = responses_to_chat_request(body, route)
        headers = _route_headers(route)
        t0 = time.monotonic()

        if not is_stream:
            async with gateway_queue.acquire(priority=key_rec.priority):
                oa_resp = await gateway_upstream.chat_completion(upstream_payload)
            out_obj = chat_to_responses_object(oa_resp, requested_model=requested_model)
            usage = out_obj.get("usage") or {}
            gateway_db.record_usage(
                key_id=key_rec.id,
                protocol="openai_responses",
                requested_model=requested_model,
                routed_model=route.upstream_model,
                effort=route.effort,
                prompt_tokens=int(usage.get("input_tokens") or 0),
                completion_tokens=int(usage.get("output_tokens") or 0),
                latency_ms=int((time.monotonic() - t0) * 1000),
                status_code=200,
            )
            return JSONResponse(content=out_obj, headers=headers)

        lease = await gateway_queue.acquire_lease(priority=key_rec.priority)

        async def _resp_sse() -> AsyncIterator[str]:
            usage_out: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}
            status_code = 200
            try:
                async for ev in stream_chat_to_responses(
                    gateway_upstream.stream_chat_completion(upstream_payload),
                    requested_model=requested_model,
                    usage_out=usage_out,
                ):
                    yield ev
            except UpstreamError as exc:
                status_code = exc.status_code
                yield f"event: error\ndata: {json.dumps({'type': 'error', 'message': exc.message})}\n\n"
            finally:
                lease.release()
                gateway_db.record_usage(
                    key_id=key_rec.id,
                    protocol="openai_responses",
                    requested_model=requested_model,
                    routed_model=route.upstream_model,
                    effort=route.effort,
                    prompt_tokens=usage_out["prompt_tokens"],
                    completion_tokens=usage_out["completion_tokens"],
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    status_code=status_code,
                )

        return StreamingResponse(_resp_sse(), media_type="text/event-stream", headers=headers)

    # ------------------------------------------------------------------
    # Protocol 3: Anthropic Messages API (Claude Code Native)
    # ------------------------------------------------------------------

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request) -> JSONResponse:
        authenticator.authenticate(request, consume_rpm=False)
        body = await request.json()
        requested_model = str(body.get("model") or "xall-auto")
        route = resolve_route(requested_model, config, messages=body.get("messages"))
        flat = flatten_anthropic_request_for_counting(body)
        count = await gateway_upstream.tokenize_count(flat, model=route.upstream_model)
        return JSONResponse(content={"input_tokens": count}, headers=_route_headers(route))

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request) -> Any:
        key_rec = authenticator.authenticate(request)
        body = await request.json()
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
        )
        upstream_payload = anthropic_to_openai_request(body, route)
        headers = _route_headers(route)
        t0 = time.monotonic()

        if not is_stream:
            async with gateway_queue.acquire(priority=key_rec.priority):
                oa_resp = await gateway_upstream.chat_completion(upstream_payload)
            anth_resp = openai_to_anthropic_response(oa_resp, requested_model=requested_model)
            usage = anth_resp.get("usage") or {}
            gateway_db.record_usage(
                key_id=key_rec.id,
                protocol="anthropic_messages",
                requested_model=requested_model,
                routed_model=route.upstream_model,
                effort=route.effort,
                prompt_tokens=int(usage.get("input_tokens") or 0),
                completion_tokens=int(usage.get("output_tokens") or 0),
                latency_ms=int((time.monotonic() - t0) * 1000),
                status_code=200,
            )
            return JSONResponse(content=anth_resp, headers=headers)

        flat_for_count = flatten_anthropic_request_for_counting(body)
        in_tok_est = await gateway_upstream.tokenize_count(flat_for_count, model=route.upstream_model)
        lease = await gateway_queue.acquire_lease(priority=key_rec.priority)

        async def _anth_sse() -> AsyncIterator[str]:
            usage_out: dict[str, int] = {"prompt_tokens": in_tok_est, "completion_tokens": 0}
            status_code = 200
            try:
                async for ev in stream_openai_to_anthropic(
                    gateway_upstream.stream_chat_completion(upstream_payload),
                    requested_model=requested_model,
                    input_tokens_est=in_tok_est,
                    usage_out=usage_out,
                ):
                    yield ev
            except UpstreamError as exc:
                status_code = exc.status_code
                err_ev = {"type": "error", "error": {"type": "api_error", "message": exc.message}}
                yield f"event: error\ndata: {json.dumps(err_ev, ensure_ascii=False)}\n\n"
            finally:
                lease.release()
                gateway_db.record_usage(
                    key_id=key_rec.id,
                    protocol="anthropic_messages",
                    requested_model=requested_model,
                    routed_model=route.upstream_model,
                    effort=route.effort,
                    prompt_tokens=usage_out["prompt_tokens"],
                    completion_tokens=usage_out["completion_tokens"],
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    status_code=status_code,
                )

        return StreamingResponse(_anth_sse(), media_type="text/event-stream", headers=headers)

    return app
