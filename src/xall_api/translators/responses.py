"""OpenAI Responses API (`/v1/responses`) <-> Chat Completions translator."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from xall_api.router import RouteDecision, clamp_thinking_budget
from xall_api.upstream import estimate_text_tokens


def is_safe_media_url(url: str, *, allow_remote: bool = False) -> bool:
    """Allow inline data:image/* URIs by default; only permit http(s) URLs when explicitly opted in."""
    cleaned = url.strip().lower()
    if cleaned.startswith("data:image/"):
        return True
    return bool(allow_remote and cleaned.startswith(("https://", "http://")))


def responses_to_chat_request(
    body: dict[str, Any],
    route: RouteDecision,
    *,
    allow_remote_media: bool = False,
) -> dict[str, Any]:
    """Translate OpenAI Responses API payload to Chat Completions payload."""
    messages: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions.strip()})

    raw_input = body.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            itype = str(item.get("type") or "")
            if itype == "function_call_output":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(item.get("call_id") or ""),
                        "content": str(item.get("output") or ""),
                    }
                )
                continue
            role = str(item.get("role") or "user")
            content = item.get("content")
            if isinstance(content, list):
                oa_parts: list[dict[str, Any]] = []
                for c in content:
                    if not isinstance(c, dict):
                        continue
                    ctype = c.get("type")
                    if ctype in {"input_text", "output_text", "text"}:
                        oa_parts.append({"type": "text", "text": str(c.get("text") or "")})
                    elif ctype in {"input_image", "image_url"}:
                        img_val = c.get("image_url")
                        url = img_val.get("url") if isinstance(img_val, dict) else str(img_val or "")
                        if url:
                            if not is_safe_media_url(url, allow_remote=allow_remote_media):
                                raise ValueError(
                                    "Remote media URLs are disabled by default. "
                                    "Use inline data:image/* URIs or enable allow_remote_media_urls."
                                )
                            oa_parts.append({"type": "image_url", "image_url": {"url": url}})
                if oa_parts and all(p.get("type") == "text" for p in oa_parts):
                    messages.append({"role": role, "content": "\n".join(p["text"] for p in oa_parts)})
                else:
                    messages.append({"role": role, "content": oa_parts or ""})
            else:
                messages.append({"role": role, "content": str(content or "")})

    payload: dict[str, Any] = {
        "model": route.upstream_model,
        "messages": messages,
        "stream": bool(body.get("stream", False)),
        "reasoning_effort": route.reasoning_effort,
    }
    max_tok: int | None = None
    if body.get("max_output_tokens") is not None:
        max_tok = int(body["max_output_tokens"])
        payload["max_tokens"] = max_tok
    elif body.get("max_tokens") is not None:
        max_tok = int(body["max_tokens"])
        payload["max_tokens"] = max_tok

    if route.reasoning_effort == "none":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        clamped_budget = clamp_thinking_budget(route.thinking_budget, max_tokens=max_tok)
        if clamped_budget and clamped_budget > 0:
            payload["thinking_budget_tokens"] = clamped_budget
            payload["reasoning_budget_message"] = (
                "\n\nConsidering the limited time by the user, "
                "I have to give the solution based on the thinking directly now.\n"
            )
    if body.get("temperature") is not None:
        payload["temperature"] = float(body["temperature"])
    if body.get("top_p") is not None:
        payload["top_p"] = float(body["top_p"])
    if isinstance(body.get("tools"), list) and body["tools"]:
        oa_tools = []
        for t in body["tools"]:
            if not isinstance(t, dict):
                continue
            if t.get("type") == "function":
                fn = t.get("function") or {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                }
                oa_tools.append({"type": "function", "function": fn})
        if oa_tools:
            payload["tools"] = oa_tools
    return payload


def chat_to_responses_object(oa_resp: dict[str, Any], *, requested_model: str) -> dict[str, Any]:
    """Translate Chat Completions JSON response into OpenAI Responses API response object."""
    resp_id = f"resp_{uuid.uuid4().hex[:20]}"
    msg_id = f"msg_{uuid.uuid4().hex[:20]}"
    choice = (oa_resp.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = str(message.get("content") or "")
    tool_calls = message.get("tool_calls") or []
    usage = oa_resp.get("usage") or {}
    in_tok = int(usage.get("prompt_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or 0)

    output_items: list[dict[str, Any]] = []
    if text or not tool_calls:
        output_items.append(
            {
                "id": msg_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )
    for tc in tool_calls:
        fn = tc.get("function") or {}
        output_items.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:16]}",
                "type": "function_call",
                "status": "completed",
                "call_id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                "name": str(fn.get("name") or ""),
                "arguments": str(fn.get("arguments") or "{}"),
            }
        )

    return {
        "id": resp_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": requested_model,
        "output": output_items,
        "output_text": text,
        "usage": {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        },
    }


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def stream_chat_to_responses(
    oa_stream: AsyncIterator[dict[str, Any]],
    *,
    requested_model: str,
    usage_out: dict[str, int],
    max_text_bytes: int = 2 * 1024 * 1024,
) -> AsyncIterator[str]:
    """Convert OpenAI chat SSE stream into OpenAI Responses API SSE events with bounded buffering."""
    resp_id = f"resp_{uuid.uuid4().hex[:20]}"
    msg_id = f"msg_{uuid.uuid4().hex[:20]}"
    created_at = int(time.time())
    full_text_parts: list[str] = []
    buffered_bytes = 0
    emitted_chars = 0
    in_tok = usage_out.get("prompt_tokens", 0)
    out_tok = 0
    saw_upstream_comp_tok = False

    yield _sse(
        "response.created",
        {
            "type": "response.created",
            "response": {
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": "in_progress",
                "model": requested_model,
                "output": [],
            },
        },
    )
    yield _sse(
        "response.output_item.added",
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "id": msg_id,
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        },
    )

    try:
        async for chunk in oa_stream:
            if isinstance(chunk.get("usage"), dict):
                u = chunk["usage"]
                if u.get("prompt_tokens") is not None:
                    in_tok = int(u["prompt_tokens"])
                    usage_out["prompt_tokens"] = in_tok
                if u.get("completion_tokens") is not None:
                    out_tok = int(u["completion_tokens"])
                    saw_upstream_comp_tok = True
                    usage_out["completion_tokens"] = out_tok
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            txt = delta.get("content")
            if isinstance(txt, str) and txt:
                emitted_chars += len(txt)
                if not saw_upstream_comp_tok:
                    usage_out["completion_tokens"] = max(
                        usage_out.get("completion_tokens", 0),
                        estimate_text_tokens("x" * emitted_chars),
                    )
                txt_bytes = len(txt.encode("utf-8"))
                if buffered_bytes + txt_bytes <= max_text_bytes:
                    full_text_parts.append(txt)
                    buffered_bytes += txt_bytes
                yield _sse(
                    "response.output_text.delta",
                    {
                        "type": "response.output_text.delta",
                        "item_id": msg_id,
                        "output_index": 0,
                        "content_index": 0,
                        "delta": txt,
                    },
                )
    finally:
        usage_out["prompt_tokens"] = max(usage_out.get("prompt_tokens", 0), in_tok)
        if saw_upstream_comp_tok:
            usage_out["completion_tokens"] = out_tok
        elif emitted_chars > 0:
            usage_out["completion_tokens"] = max(
                usage_out.get("completion_tokens", 0),
                estimate_text_tokens("x" * emitted_chars),
            )

    full_text = "".join(full_text_parts)
    in_tok = usage_out["prompt_tokens"]
    out_tok = usage_out["completion_tokens"]

    yield _sse(
        "response.output_text.done",
        {
            "type": "response.output_text.done",
            "item_id": msg_id,
            "output_index": 0,
            "content_index": 0,
            "text": full_text,
        },
    )
    yield _sse(
        "response.completed",
        {
            "type": "response.completed",
            "response": {
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": "completed",
                "model": requested_model,
                "output": [
                    {
                        "id": msg_id,
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": full_text, "annotations": []}],
                    }
                ],
                "output_text": full_text,
                "usage": {
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "total_tokens": in_tok + out_tok,
                },
            },
        },
    )
