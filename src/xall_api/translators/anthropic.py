"""Anthropic Messages API <-> OpenAI/xall-turbo translator with full Claude Code support.

Handles:
- Stripping dynamic `x-anthropic-billing-header` lines so llama-server KV cache stays hot
- System blocks, text, thinking, image (base64), tool_use, and tool_result conversion
- Tool schemas & tool_choice mapping
- Full Anthropic SSE streaming (`message_start`, `content_block_start`, `content_block_delta`,
  `content_block_stop`, `message_delta`, `message_stop`) for thinking, text, and tool_use blocks
- Both `delta.reasoning_content` and inline `<think>...</think>` extraction
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import AsyncIterator
from typing import Any

from xall_api.router import RouteDecision
from xall_api.upstream import estimate_text_tokens

_BILLING_HEADER_RE = re.compile(r"^\s*x-anthropic-billing-header\s*:.*$", re.IGNORECASE | re.MULTILINE)
_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def strip_claude_code_billing_headers(text: str) -> str:
    """Remove per-turn Claude Code billing headers that bust llama-server KV prefix cache."""
    if not text or "x-anthropic-billing-header" not in text.lower():
        return text
    cleaned = _BILLING_HEADER_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _flatten_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
                elif "content" in item:
                    parts.append(_flatten_content_text(item["content"]))
        return "\n".join(p for p in parts if p)
    return str(content or "")


def _convert_system_blocks(system: Any) -> str:
    if isinstance(system, str):
        return strip_claude_code_billing_headers(system)
    if isinstance(system, list):
        parts: list[str] = []
        for block in system:
            if isinstance(block, str):
                txt = strip_claude_code_billing_headers(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                txt = strip_claude_code_billing_headers(str(block.get("text") or ""))
            else:
                txt = ""
            if txt:
                parts.append(txt)
        return "\n\n".join(parts)
    return ""


def _convert_anthropic_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            out.append({"role": role, "content": str(content or "")})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(str(block.get("text") or ""))
                elif btype == "tool_use":
                    tc_id = str(block.get("id") or f"toolu_{uuid.uuid4().hex[:12]}")
                    tc_name = str(block.get("name") or "")
                    tc_input = block.get("input")
                    args_str = json.dumps(tc_input if tc_input is not None else {}, ensure_ascii=False)
                    tool_calls.append(
                        {
                            "id": tc_id,
                            "type": "function",
                            "function": {"name": tc_name, "arguments": args_str},
                        }
                    )
                # `thinking` blocks in assistant history are omitted on replay per Qwen3.5 template
            oa_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) if text_parts else ("" if not tool_calls else None),
            }
            if tool_calls:
                oa_msg["tool_calls"] = tool_calls
            out.append(oa_msg)
            continue

        # User message may mix `tool_result` blocks with `text` / `image` blocks
        tool_msgs: list[dict[str, Any]] = []
        user_parts: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "tool_result":
                tc_id = str(block.get("tool_use_id") or "")
                res_txt = _flatten_content_text(block.get("content"))
                if block.get("is_error"):
                    res_txt = f"[ERROR] {res_txt}" if res_txt else "[ERROR]"
                tool_msgs.append({"role": "tool", "tool_call_id": tc_id, "content": res_txt})
            elif btype == "text":
                user_parts.append({"type": "text", "text": str(block.get("text") or "")})
            elif btype == "image":
                src = block.get("source") or {}
                if src.get("type") == "base64" and src.get("data"):
                    media = str(src.get("media_type") or "image/png")
                    user_parts.append(
                        {"type": "image_url", "image_url": {"url": f"data:{media};base64,{src['data']}"}}
                    )
        out.extend(tool_msgs)
        if user_parts:
            if all(p.get("type") == "text" for p in user_parts):
                out.append({"role": "user", "content": "\n".join(p["text"] for p in user_parts)})
            else:
                out.append({"role": "user", "content": user_parts})
        elif not tool_msgs:
            out.append({"role": "user", "content": ""})
    return out


def anthropic_to_openai_request(body: dict[str, Any], route: RouteDecision) -> dict[str, Any]:
    """Translate Anthropic `/v1/messages` request payload to OpenAI/xall-turbo `/v1/chat/completions`."""
    oa_messages: list[dict[str, Any]] = []
    sys_text = _convert_system_blocks(body.get("system"))
    if route.effort == "ultra_low" and "ion" in route.upstream_model.lower():
        ultra_low_hint = "Режим ultra_low: не рассуждай длинно, переходи сразу к краткому и точному финальному ответу."
        sys_text = f"{sys_text}\n\n{ultra_low_hint}" if sys_text else ultra_low_hint
    if sys_text:
        oa_messages.append({"role": "system", "content": sys_text})
    oa_messages.extend(_convert_anthropic_messages(body.get("messages") or []))

    payload: dict[str, Any] = {
        "model": route.upstream_model,
        "messages": oa_messages,
        "max_tokens": int(body.get("max_tokens") or 4096),
        "stream": bool(body.get("stream", False)),
        "reasoning_effort": route.reasoning_effort,
    }
    if route.thinking_budget and route.thinking_budget > 0:
        payload["thinking_budget_tokens"] = route.thinking_budget
        payload["reasoning_budget_message"] = (
            "\n\nConsidering the limited time by the user, "
            "I have to give the solution based on the thinking directly now.\n"
        )

    if body.get("temperature") is not None:
        payload["temperature"] = float(body["temperature"])
    if body.get("top_p") is not None:
        payload["top_p"] = float(body["top_p"])
    if body.get("stop_sequences"):
        payload["stop"] = list(body["stop_sequences"])

    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        oa_tools: list[dict[str, Any]] = []
        for t in tools:
            if not isinstance(t, dict) or not t.get("name"):
                continue
            oa_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": str(t["name"]),
                        "description": str(t.get("description") or ""),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )
        if oa_tools:
            payload["tools"] = oa_tools

    tc = body.get("tool_choice")
    if isinstance(tc, dict):
        ttype = str(tc.get("type") or "").lower()
        if ttype == "auto":
            payload["tool_choice"] = "auto"
        elif ttype == "any":
            payload["tool_choice"] = "required"
        elif ttype == "none":
            payload["tool_choice"] = "none"
        elif ttype == "tool" and tc.get("name"):
            payload["tool_choice"] = {"type": "function", "function": {"name": str(tc["name"])}}

    return payload


def map_finish_reason_to_anthropic(finish_reason: str | None, has_tool_use: bool = False) -> str:
    if has_tool_use or finish_reason == "tool_calls":
        return "tool_use"
    if finish_reason == "length":
        return "max_tokens"
    if finish_reason == "stop_sequence":
        return "stop_sequence"
    return "end_turn"


def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        raw_args = raw_args.strip()
        if not raw_args:
            return {}
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"raw": raw_args}
    return {}


def openai_to_anthropic_response(
    oa_resp: dict[str, Any],
    *,
    requested_model: str,
    msg_id: str | None = None,
) -> dict[str, Any]:
    """Translate non-streaming OpenAI chat completion JSON into Anthropic Message JSON."""
    choice = (oa_resp.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content_blocks: list[dict[str, Any]] = []

    reasoning = str(message.get("reasoning_content") or "").strip()
    text = str(message.get("content") or "")

    # Extract inline <think>...</think> if upstream didn't populate reasoning_content
    if not reasoning and "<think>" in text:
        think_matches = _THINK_TAG_RE.findall(text)
        if think_matches:
            reasoning = "\n".join(m.strip() for m in think_matches if m.strip())
            text = _THINK_TAG_RE.sub("", text).strip()

    if reasoning:
        content_blocks.append({"type": "thinking", "thinking": reasoning})
    if text:
        content_blocks.append({"type": "text", "text": text})

    tool_calls = message.get("tool_calls") or []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                "name": str(fn.get("name") or ""),
                "input": _parse_tool_args(fn.get("arguments")),
            }
        )

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    usage = oa_resp.get("usage") or {}
    stop_reason = map_finish_reason_to_anthropic(
        choice.get("finish_reason"),
        has_tool_use=bool(tool_calls),
    )
    return {
        "id": msg_id or f"msg_{uuid.uuid4().hex[:20]}",
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_openai_to_anthropic(
    oa_stream: AsyncIterator[dict[str, Any]],
    *,
    requested_model: str,
    input_tokens_est: int,
    usage_out: dict[str, int],
) -> AsyncIterator[str]:
    """Convert OpenAI SSE JSON chunks into exact Anthropic Messages SSE events."""
    msg_id = f"msg_{uuid.uuid4().hex[:20]}"
    input_tokens = max(0, int(input_tokens_est))
    output_tokens = 0
    saw_upstream_output_usage = False
    est_output_chars = 0
    finish_reason: str | None = None

    yield _sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": requested_model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            },
        },
    )

    next_block_idx = 0
    open_block_idx: int | None = None
    open_block_type: str | None = None  # "thinking" | "text" | "tool_use"
    active_tool_blocks: dict[int, int] = {}  # oa tool_call index -> anthropic block index
    in_inline_think = False
    inline_buf = ""

    def close_current_block() -> str | None:
        nonlocal open_block_idx, open_block_type
        if open_block_idx is None:
            return None
        ev = _sse("content_block_stop", {"type": "content_block_stop", "index": open_block_idx})
        open_block_idx = None
        open_block_type = None
        return ev

    def open_simple_block(btype: str) -> list[str]:
        nonlocal next_block_idx, open_block_idx, open_block_type
        events: list[str] = []
        if open_block_type == btype and open_block_idx is not None:
            return events
        if closed := close_current_block():
            events.append(closed)
        idx = next_block_idx
        next_block_idx += 1
        open_block_idx = idx
        open_block_type = btype
        block = {"type": "thinking", "thinking": ""} if btype == "thinking" else {"type": "text", "text": ""}
        events.append(_sse("content_block_start", {"type": "content_block_start", "index": idx, "content_block": block}))
        return events

    def emit_thinking(chunk_txt: str) -> list[str]:
        if not chunk_txt:
            return []
        evs = open_simple_block("thinking")
        evs.append(
            _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": open_block_idx,
                    "delta": {"type": "thinking_delta", "thinking": chunk_txt},
                },
            )
        )
        return evs

    def emit_text(chunk_txt: str) -> list[str]:
        if not chunk_txt:
            return []
        evs = open_simple_block("text")
        evs.append(
            _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": open_block_idx,
                    "delta": {"type": "text_delta", "text": chunk_txt},
                },
            )
        )
        return evs

    async for chunk in oa_stream:
        if isinstance(chunk.get("usage"), dict):
            u = chunk["usage"]
            if u.get("prompt_tokens") is not None:
                input_tokens = int(u["prompt_tokens"])
            if u.get("completion_tokens") is not None:
                output_tokens = int(u["completion_tokens"])
                saw_upstream_output_usage = True

        choices = chunk.get("choices") or []
        if not choices:
            continue
        c0 = choices[0]
        if c0.get("finish_reason"):
            finish_reason = str(c0["finish_reason"])
        delta = c0.get("delta") or {}

        # 1. Explicit reasoning_content delta (xall-turbo deepseek reasoning-format)
        rc = delta.get("reasoning_content")
        if isinstance(rc, str) and rc:
            est_output_chars += len(rc)
            for ev in emit_thinking(rc):
                yield ev

        # 2. Text content delta (with inline <think>...</think> splitter fallback)
        content = delta.get("content")
        if isinstance(content, str) and content:
            est_output_chars += len(content)
            inline_buf += content
            while inline_buf:
                if not in_inline_think:
                    pos = inline_buf.find("<think>")
                    if pos == -1:
                        # Hold back possible partial "<think>" suffix
                        keep = 0
                        for k in range(1, min(len("<think>"), len(inline_buf) + 1)):
                            if "<think>".startswith(inline_buf[-k:]):
                                keep = k
                        flush = inline_buf[:-keep] if keep else inline_buf
                        inline_buf = inline_buf[-keep:] if keep else ""
                        for ev in emit_text(flush):
                            yield ev
                        break
                    if pos > 0:
                        for ev in emit_text(inline_buf[:pos]):
                            yield ev
                    inline_buf = inline_buf[pos + len("<think>") :]
                    in_inline_think = True
                else:
                    pos = inline_buf.find("</think>")
                    if pos == -1:
                        keep = 0
                        for k in range(1, min(len("</think>"), len(inline_buf) + 1)):
                            if "</think>".startswith(inline_buf[-k:]):
                                keep = k
                        flush = inline_buf[:-keep] if keep else inline_buf
                        inline_buf = inline_buf[-keep:] if keep else ""
                        for ev in emit_thinking(flush):
                            yield ev
                        break
                    if pos > 0:
                        for ev in emit_thinking(inline_buf[:pos]):
                            yield ev
                    inline_buf = inline_buf[pos + len("</think>") :]
                    in_inline_think = False

        # 3. Tool calls streaming (`input_json_delta`)
        tc_deltas = delta.get("tool_calls") or []
        for tc in tc_deltas:
            tc_idx = int(tc.get("index", 0))
            fn = tc.get("function") or {}
            if tc_idx not in active_tool_blocks:
                if closed := close_current_block():
                    yield closed
                blk_idx = next_block_idx
                next_block_idx += 1
                active_tool_blocks[tc_idx] = blk_idx
                open_block_idx = blk_idx
                open_block_type = "tool_use"
                yield _sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": blk_idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                            "name": str(fn.get("name") or ""),
                            "input": {},
                        },
                    },
                )
            arg_part = fn.get("arguments")
            if isinstance(arg_part, str) and arg_part:
                yield _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": active_tool_blocks[tc_idx],
                        "delta": {"type": "input_json_delta", "partial_json": arg_part},
                    },
                )

    # Flush any residual buffer & close open block
    if inline_buf:
        for ev in (emit_thinking(inline_buf) if in_inline_think else emit_text(inline_buf)):
            yield ev
    if closed := close_current_block():
        yield closed

    stop_reason = map_finish_reason_to_anthropic(finish_reason, has_tool_use=bool(active_tool_blocks))
    if not saw_upstream_output_usage and est_output_chars > 0:
        output_tokens = max(1, est_output_chars // 4)
    usage_out["prompt_tokens"] = input_tokens
    usage_out["completion_tokens"] = output_tokens

    yield _sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        },
    )
    yield _sse("message_stop", {"type": "message_stop"})


def flatten_anthropic_request_for_counting(body: dict[str, Any]) -> str:
    """Serialize all token-bearing fields of an Anthropic Messages / count_tokens payload."""
    parts: list[str] = []
    sys_txt = _convert_system_blocks(body.get("system"))
    if sys_txt:
        parts.append(sys_txt)
    for msg in body.get("messages") or []:
        parts.append(str(msg.get("role") or ""))
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    btype = block.get("type")
                    if btype == "text":
                        parts.append(str(block.get("text") or ""))
                    elif btype == "thinking":
                        parts.append(str(block.get("thinking") or ""))
                    elif btype == "tool_use":
                        parts.append(str(block.get("name") or ""))
                        parts.append(json.dumps(block.get("input") or {}, ensure_ascii=False))
                    elif btype == "tool_result":
                        parts.append(_flatten_content_text(block.get("content")))
    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        parts.append(json.dumps(tools, ensure_ascii=False))
    return "\n".join(p for p in parts if p)


def estimate_anthropic_input_tokens(body: dict[str, Any]) -> int:
    return estimate_text_tokens(flatten_anthropic_request_for_counting(body))
