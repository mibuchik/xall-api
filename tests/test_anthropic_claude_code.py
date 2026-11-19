"""Tests for Anthropic Messages API & Claude Code native compatibility."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from xall_api.app import create_app
from xall_api.config import GatewayConfig
from xall_api.db import GatewayDB
from xall_api.translators.anthropic import strip_claude_code_billing_headers


class _MockClaudeUpstream:
    def __init__(self) -> None:
        self.last_payload: dict[str, Any] | None = None
        self.stream_chunks: list[dict[str, Any]] = []
        self.non_stream_resp: dict[str, Any] = {}

    async def aclose(self) -> None:
        return None

    async def health(self) -> dict[str, Any]:
        return {"reachable": True, "status_code": 200, "models": ["xallmi-lem:latest", "xallbi-ion:latest"]}

    async def list_upstream_models(self) -> list[str]:
        return ["xallmi-lem:latest", "xallbi-ion:latest"]

    async def tokenize_count(self, text: str, model: str | None = None) -> int:
        return max(1, len(text) // 4)

    async def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.last_payload = payload
        return self.non_stream_resp

    async def stream_chat_completion(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        self.last_payload = payload
        for ch in self.stream_chunks:
            yield ch


def test_strip_billing_header_preserves_rest_of_system_prompt() -> None:
    raw = (
        "x-anthropic-billing-header: cc_version=2.1.0; cch=abc123\n"
        "You are Claude Code.\n"
        "Follow repo rules."
    )
    cleaned = strip_claude_code_billing_headers(raw)
    assert "x-anthropic-billing-header" not in cleaned
    assert "You are Claude Code." in cleaned
    assert "Follow repo rules." in cleaned


@pytest.mark.asyncio
async def test_claude_code_non_stream_tools_thinking_and_count_tokens(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "cc.db")
    cfg = GatewayConfig(db_path=tmp_path / "cc.db")
    mock = _MockClaudeUpstream()
    mock.non_stream_resp = {
        "id": "chatcmpl-1",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "reasoning_content": "Need to read app.py first.",
                    "content": "Checking app.py.",
                    "tool_calls": [
                        {
                            "id": "call_read_1",
                            "type": "function",
                            "function": {"name": "Read", "arguments": '{"file_path": "app.py"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 320, "completion_tokens": 42},
    }

    app = create_app(cfg, db=db, upstream=mock)  # type: ignore[arg-type]
    key, _ = db.create_key("claude-code")

    body = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 2048,
        "thinking": {"type": "enabled", "budget_tokens": 2048},
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: dynamic-nonce-999\nYou are an engineer."},
        ],
        "tools": [
            {
                "name": "Read",
                "description": "Read a file",
                "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
            }
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Fix app.py"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "old thought"},
                    {"type": "tool_use", "id": "call_0", "name": "Read", "input": {"file_path": "README.md"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "call_0", "content": "Project info", "is_error": False},
                    {"type": "text", "text": "Now read app.py"},
                ],
            },
        ],
    }

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. count_tokens must return {"input_tokens": int}
        r_ct = await client.post("/v1/messages/count_tokens", json=body, headers={"x-api-key": key})
        assert r_ct.status_code == 200
        assert r_ct.json()["input_tokens"] > 10

        # 2. /v1/messages must strip billing header, translate tool_result -> role:tool, return thinking+text+tool_use
        r = await client.post("/v1/messages", json=body, headers={"x-api-key": key})
        assert r.status_code == 200
        assert r.headers["X-XaLL-Routed-Model"] == "xallmi-lem:latest"
        data = r.json()
        assert data["type"] == "message"
        assert data["stop_reason"] == "tool_use"
        types = [b["type"] for b in data["content"]]
        assert types == ["thinking", "text", "tool_use"]
        assert data["content"][2]["name"] == "Read"
        assert data["content"][2]["input"] == {"file_path": "app.py"}

        # Verify upstream payload stripped dynamic billing header & preserved tool_result
        assert mock.last_payload is not None
        sys_msg = mock.last_payload["messages"][0]
        assert sys_msg["role"] == "system"
        assert "x-anthropic-billing-header" not in sys_msg["content"]
        assert any(m["role"] == "tool" and m["tool_call_id"] == "call_0" for m in mock.last_payload["messages"])
    db.close()


@pytest.mark.asyncio
async def test_claude_code_sse_streaming_thinking_text_and_tool_use(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "cc_stream.db")
    cfg = GatewayConfig(db_path=tmp_path / "cc_stream.db")
    mock = _MockClaudeUpstream()
    mock.stream_chunks = [
        {"choices": [{"index": 0, "delta": {"reasoning_content": "Step 1. "}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": "Running bash."}, "finish_reason": None}]},
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "toolu_1", "function": {"name": "Bash", "arguments": '{"cmd":'}}
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"pytest"}'}}]},
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 111, "completion_tokens": 22},
        },
    ]

    app = create_app(cfg, db=db, upstream=mock)  # type: ignore[arg-type]
    key, _ = db.create_key("claude-stream")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post(
            "/v1/messages",
            json={
                "model": "claude-opus-4-6",
                "max_tokens": 1024,
                "stream": True,
                "messages": [{"role": "user", "content": "Run tests"}],
            },
            headers={"x-api-key": key},
        )
        assert r.status_code == 200
        assert r.headers["X-XaLL-Routed-Model"] == "xallbi-ion:latest"
        events: list[tuple[str, dict[str, Any]]] = []
        cur_ev = ""
        for line in r.text.splitlines():
            if line.startswith("event:"):
                cur_ev = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                events.append((cur_ev, json.loads(line.split(":", 1)[1].strip())))

    ev_names = [e for e, _ in events]
    assert ev_names[0] == "message_start"
    assert ev_names[-2:] == ["message_delta", "message_stop"]

    # Check thinking, text, and tool_use deltas all streamed in proper Anthropic sequence
    deltas = [p["delta"] for e, p in events if e == "content_block_delta"]
    assert any(d.get("type") == "thinking_delta" and "Step 1." in d.get("thinking", "") for d in deltas)
    assert any(d.get("type") == "text_delta" and "Running bash." in d.get("text", "") for d in deltas)
    json_parts = "".join(d.get("partial_json", "") for d in deltas if d.get("type") == "input_json_delta")
    assert json.loads(json_parts) == {"cmd": "pytest"}

    msg_delta = next(p for e, p in events if e == "message_delta")
    assert msg_delta["delta"]["stop_reason"] == "tool_use"
    assert msg_delta["usage"]["output_tokens"] == 22

    # Verify usage was persisted to SQLite after stream finished
    logs = db.get_recent_logs(limit=5)
    assert len(logs) == 1
    assert logs[0]["protocol"] == "anthropic_messages"
    assert logs[0]["completion_tokens"] == 22
    db.close()


@pytest.mark.asyncio
async def test_claude_code_inline_think_tag_stream_split(tmp_path: Path) -> None:
    """Ensure raw `<think>...</think>` split across chunks is properly converted to thinking_delta + text_delta."""
    db = GatewayDB(tmp_path / "cc_think.db")
    cfg = GatewayConfig(db_path=tmp_path / "cc_think.db")
    mock = _MockClaudeUpstream()
    mock.stream_chunks = [
        {"choices": [{"index": 0, "delta": {"content": "<thi"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": "nk>plan</thi"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {"content": "nk>Final answer"}, "finish_reason": "stop"}]},
    ]
    app = create_app(cfg, db=db, upstream=mock)  # type: ignore[arg-type]
    key, _ = db.create_key("think-split")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post(
            "/v1/messages",
            json={"model": "claude-haiku-4-5", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r.status_code == 200
        assert r.headers["X-XaLL-Routed-Model"] == "xallmi-lem:latest"
        assert r.headers["X-XaLL-Effort"] == "ultra_low"
        thinking_txt = ""
        answer_txt = ""
        for line in r.text.splitlines():
            if line.startswith("data:"):
                obj = json.loads(line[5:].strip())
                if obj.get("type") == "content_block_delta":
                    d = obj["delta"]
                    if d.get("type") == "thinking_delta":
                        thinking_txt += d["thinking"]
                    elif d.get("type") == "text_delta":
                        answer_txt += d["text"]
        assert thinking_txt == "plan"
        assert answer_txt == "Final answer"
    db.close()


@pytest.mark.asyncio
async def test_ion_ultra_low_enforces_64_token_thinking_budget(tmp_path: Path) -> None:
    """IoN (thinking-only Qwen3-30B-A3B) on ultra_low must forward a 64-token budget + Qwen3 stop message."""
    db = GatewayDB(tmp_path / "ion_ultralow.db")
    cfg = GatewayConfig(db_path=tmp_path / "ion_ultralow.db")
    mock = _MockClaudeUpstream()
    mock.non_stream_resp = {
        "id": "chatcmpl-ion-1",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "reasoning_content": "Quick.", "content": "Привет!"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 8},
    }
    app = create_app(cfg, db=db, upstream=mock)  # type: ignore[arg-type]
    key, _ = db.create_key("ion-ul")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post(
            "/v1/messages",
            json={
                "model": "xallbi-ion",
                "effort": "ultra_low",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "Привет"}],
            },
            headers={"x-api-key": key},
        )
        assert r.status_code == 200
        assert r.headers["X-XaLL-Routed-Model"] == "xallbi-ion:latest"
        assert r.headers["X-XaLL-Effort"] == "ultra_low"

    assert mock.last_payload is not None
    assert mock.last_payload["thinking_budget_tokens"] == 64
    assert "Considering the limited time by the user" in mock.last_payload["reasoning_budget_message"]
    sys_msg = mock.last_payload["messages"][0]
    assert sys_msg["role"] == "system"
    assert "ultra_low" in sys_msg["content"]
    db.close()
