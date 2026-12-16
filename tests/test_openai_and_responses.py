"""Tests for OpenAI Chat Completions, OpenAI Responses API, and xall-auto routing."""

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


class _MockOpenAIUpstream:
    def __init__(self) -> None:
        self.last_payload: dict[str, Any] | None = None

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
        return {
            "id": "chatcmpl-oa1",
            "object": "chat.completion",
            "model": payload["model"],
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "Hello from XaLL"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37},
        }

    async def stream_chat_completion(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        self.last_payload = payload
        yield {"id": "chatcmpl-s1", "choices": [{"index": 0, "delta": {"content": "Hel"}, "finish_reason": None}]}
        yield {
            "id": "chatcmpl-s1",
            "choices": [{"index": 0, "delta": {"content": "lo!"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 6},
        }


@pytest.mark.asyncio
async def test_models_chat_completions_and_auto_router(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "oa.db")
    cfg = GatewayConfig(db_path=tmp_path / "oa.db")
    mock = _MockOpenAIUpstream()
    app = create_app(cfg, db=db, upstream=mock)  # type: ignore[arg-type]
    key, _ = db.create_key("vscode")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r_models = await client.get("/v1/models", headers={"Authorization": f"Bearer {key}"})
        assert r_models.status_code == 200
        ids = {m["id"] for m in r_models.json()["data"]}
        assert {"xallmi-lem", "xallbi-ion", "xall-auto", "claude-sonnet-4-6"}.issubset(ids)

        # Short prompt on xall-auto routes to fast LeM
        r_fast = await client.post(
            "/v1/chat/completions",
            json={"model": "xall-auto", "messages": [{"role": "user", "content": "Write a 3-line Python sum"}]},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_fast.status_code == 200
        assert r_fast.headers["X-XaLL-Routed-Model"] == "xallmi-lem:latest"
        assert r_fast.headers["X-XaLL-Effort"] == "ultra_low"

        # Heavy architectural prompt on xall-auto routes to IoN
        r_heavy = await client.post(
            "/v1/chat/completions",
            json={
                "model": "xall-auto",
                "messages": [{"role": "user", "content": "Design a distributed architecture refactor for deadlock recovery"}],
            },
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_heavy.status_code == 200
        assert r_heavy.headers["X-XaLL-Routed-Model"] == "xallbi-ion:latest"

        # Streaming OpenAI SSE
        r_s = await client.post(
            "/v1/chat/completions",
            json={"model": "xallmi-lem#high", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_s.status_code == 200
        assert r_s.headers["X-XaLL-Effort"] == "high"
        assert "data: [DONE]" in r_s.text
        assert mock.last_payload is not None
        assert mock.last_payload["reasoning_effort"] == "high"
    db.close()


@pytest.mark.asyncio
async def test_openai_responses_api_non_stream_and_stream(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "resp.db")
    cfg = GatewayConfig(db_path=tmp_path / "resp.db")
    mock = _MockOpenAIUpstream()
    app = create_app(cfg, db=db, upstream=mock)  # type: ignore[arg-type]
    key, _ = db.create_key("responses-sdk")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post(
            "/v1/responses",
            json={
                "model": "xallmi-lem",
                "instructions": "Be concise",
                "input": "Say hello",
                "reasoning": {"effort": "high"},
            },
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["object"] == "response"
        assert body["output_text"] == "Hello from XaLL"
        assert body["usage"]["total_tokens"] == 37

        r_s = await client.post(
            "/v1/responses",
            json={"model": "xallmi-lem", "input": "Stream hello", "stream": True},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_s.status_code == 200
        events = []
        for line in r_s.text.splitlines():
            if line.startswith("event:"):
                events.append(line.split(":", 1)[1].strip())
            elif line.startswith("data:"):
                json.loads(line[5:].strip())
        assert "response.created" in events
        assert "response.output_text.delta" in events
        assert events[-1] == "response.completed"

    stats = db.get_stats(hours=24)
    assert stats["requests"] == 2
    assert stats["by_protocol"][0]["protocol"] == "openai_responses"
    db.close()


@pytest.mark.asyncio
async def test_qwen4_reasoning_effort_normalization_and_vision_responses(tmp_path: Path) -> None:
    """Ensure Qwen4-incompatible efforts ('medium', 'minimal', 'max', 'off') normalize safely and Responses Vision works."""
    db = GatewayDB(tmp_path / "qwen4.db")
    cfg = GatewayConfig(db_path=tmp_path / "qwen4.db")
    mock = _MockOpenAIUpstream()
    app = create_app(cfg, db=db, upstream=mock)  # type: ignore[arg-type]
    key, _ = db.create_key("qwen4-sdk")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r_adv = await client.post(
            "/v1/chat/completions",
            json={"model": "xallbi-ion#advanced", "messages": [{"role": "user", "content": "check"}]},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_adv.status_code == 200
        assert mock.last_payload is not None
        assert mock.last_payload["reasoning_effort"] == "low"
        assert mock.last_payload["thinking_budget_tokens"] == 1536

        r_med = await client.post(
            "/v1/chat/completions",
            json={
                "model": "xallbi-ion",
                "reasoning_effort": "medium",
                "messages": [{"role": "user", "content": "check medium"}],
            },
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_med.status_code == 200
        assert mock.last_payload["reasoning_effort"] == "high"

        r_off = await client.post(
            "/v1/chat/completions",
            json={
                "model": "xallbi-ion",
                "reasoning_effort": "off",
                "messages": [{"role": "user", "content": "quick ping"}],
            },
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_off.status_code == 200
        assert mock.last_payload["reasoning_effort"] == "none"
        assert mock.last_payload["chat_template_kwargs"] == {"enable_thinking": False}

        r_vis = await client.post(
            "/v1/responses",
            json={
                "model": "xallbi-ion",
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Describe screenshot"},
                            {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                        ],
                    }
                ],
            },
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_vis.status_code == 200
        assert mock.last_payload["messages"][0]["content"] == [
            {"type": "text", "text": "Describe screenshot"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]
    db.close()


class _MockReasoningOnlyUpstream(_MockOpenAIUpstream):
    """Simulates llama-server --reasoning-format deepseek when an unclosed <think> leaves the answer in reasoning_content."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.tool_mode = False

    async def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        self.last_payload = payload
        if self.tool_mode:
            return {
                "id": "chatcmpl-tc1",
                "object": "chat.completion",
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": "I should inspect package.json first.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "read", "arguments": "{\"path\":\"package.json\"}"},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 18, "total_tokens": 68},
            }
        return {
            "id": "chatcmpl-rc1",
            "object": "chat.completion",
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "Привет! Чем могу помочь?\n",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 30, "completion_tokens": 8, "total_tokens": 38},
        }

    async def stream_chat_completion(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        self.calls += 1
        self.last_payload = payload
        if self.tool_mode:
            yield {
                "id": "chatcmpl-rtc",
                "object": "chat.completion.chunk",
                "model": payload["model"],
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "reasoning_content": "Inspecting file..."}, "finish_reason": None}
                ],
            }
            yield {
                "id": "chatcmpl-rtc",
                "object": "chat.completion.chunk",
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "read", "arguments": "{}"},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
            return

        yield {
            "id": "chatcmpl-rstream",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": payload["model"],
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": None, "reasoning_content": "Привет! "}, "finish_reason": None}
            ],
        }
        yield {
            "id": "chatcmpl-rstream",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": payload["model"],
            "choices": [
                {"index": 0, "delta": {"reasoning_content": "Чем могу помочь?\n"}, "finish_reason": None}
            ],
        }
        yield {
            "id": "chatcmpl-rstream",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": payload["model"],
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 8, "total_tokens": 50},
        }


@pytest.mark.asyncio
async def test_reasoning_only_stop_promotes_visible_content_before_finish_and_fast_title_preserves_gpu(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "promo.db")
    cfg = GatewayConfig(db_path=tmp_path / "promo.db")
    mock = _MockReasoningOnlyUpstream()
    app = create_app(cfg, db=db, upstream=mock)  # type: ignore[arg-type]
    key, _ = db.create_key("xall-code")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Non-streaming OpenAI Chat promotes reasoning_content into message.content
        r_ns = await client.post(
            "/v1/chat/completions",
            json={"model": "xallmi-hom#advanced", "messages": [{"role": "user", "content": "привет"}]},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_ns.status_code == 200
        assert r_ns.json()["choices"][0]["message"]["content"] == "Привет! Чем могу помочь?"

        # 2. Streaming OpenAI Chat emits delta.content BEFORE finish_reason == 'stop'
        r_st = await client.post(
            "/v1/chat/completions",
            json={"model": "xallmi-hom#advanced", "stream": True, "messages": [{"role": "user", "content": "привет"}]},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_st.status_code == 200
        chunks = [
            json.loads(line[5:].strip())
            for line in r_st.text.splitlines()
            if line.startswith("data:") and line[5:].strip() != "[DONE]"
        ]
        content_idx = next(
            i for i, c in enumerate(chunks) if (c.get("choices") or [{}])[0].get("delta", {}).get("content")
        )
        stop_idx = next(
            i for i, c in enumerate(chunks) if (c.get("choices") or [{}])[0].get("finish_reason") == "stop"
        )
        assert content_idx < stop_idx
        assert chunks[content_idx]["choices"][0]["delta"]["content"] == "Привет! Чем могу помочь?"

        # 3. Responses API & Anthropic Messages also get non-empty visible text
        r_resp = await client.post(
            "/v1/responses",
            json={"model": "xallmi-hom", "input": "привет", "stream": False},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_resp.status_code == 200
        assert r_resp.json()["output_text"] == "Привет! Чем могу помочь?"

        r_anth = await client.post(
            "/v1/messages",
            json={"model": "xallmi-hom", "max_tokens": 128, "messages": [{"role": "user", "content": "привет"}]},
            headers={"x-api-key": key},
        )
        assert r_anth.status_code == 200
        text_blocks = [b["text"] for b in r_anth.json()["content"] if b["type"] == "text"]
        assert text_blocks == ["Привет! Чем могу помочь?"]

        # 4. Tool-call turns must NEVER promote reasoning_content into content
        mock.tool_mode = True
        r_tc = await client.post(
            "/v1/chat/completions",
            json={"model": "xallmi-hom#advanced", "stream": True, "messages": [{"role": "user", "content": "check pkg"}]},
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_tc.status_code == 200
        tc_chunks = [
            json.loads(line[5:].strip())
            for line in r_tc.text.splitlines()
            if line.startswith("data:") and line[5:].strip() != "[DONE]"
        ]
        assert not any((c.get("choices") or [{}])[0].get("delta", {}).get("content") for c in tc_chunks)

        # 5. SessionTitle probe returns cleanly in <1ms without hitting upstream GPU / evicting KV cache
        calls_before = mock.calls
        title_prompt = (
            "Here is the first message of the conversation:\n\n"
            "<message>\n[Workspace Instructions]\nAGENTS\n\n[Current User Task]\nисправь баг авторизации в main.ts\n</message>\n\n"
            "Reply with only the title."
        )
        r_title = await client.post(
            "/v1/chat/completions",
            json={
                "model": "xallmi-lem:latest",
                "stream": True,
                "messages": [
                    {"role": "system", "content": "Generate a concise title."},
                    {"role": "user", "content": title_prompt},
                ],
            },
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_title.status_code == 200
        assert r_title.headers.get("X-XaLL-Fast-Title") == "true"
        assert mock.calls == calls_before
        title_chunks = [
            json.loads(line[5:].strip())
            for line in r_title.text.splitlines()
            if line.startswith("data:") and line[5:].strip() != "[DONE]"
        ]
        title_text = "".join((c.get("choices") or [{}])[0].get("delta", {}).get("content") or "" for c in title_chunks)
        assert title_text == "Исправь баг авторизации в main.ts"
    db.close()


@pytest.mark.asyncio
async def test_truncated_reasoning_never_leaks_into_answer_and_budget_clamps_below_max_tokens(tmp_path: Path) -> None:
    """Regression test: 2-minute length-truncated <think> must never dump raw thoughts into content, and -1 budget is clamped."""
    from xall_api.app import _promote_chat_completion_visible_text, _promote_stream_visible_text

    async def _truncated_stream() -> AsyncIterator[dict[str, Any]]:
        yield {
            "id": "chatcmpl-trunc",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "xallbi-nam:latest",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "reasoning_content": "The user wants me to analyze the router. Let me think step by step... OK, I need",
                    },
                    "finish_reason": None,
                }
            ],
        }
        yield {
            "id": "chatcmpl-trunc",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "xallbi-nam:latest",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
        }

    emitted = [ch async for ch in _promote_stream_visible_text(_truncated_stream())]
    assert not any((c.get("choices") or [{}])[0].get("delta", {}).get("content") for c in emitted)

    non_stream = _promote_chat_completion_visible_text(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "Let me think about this problem carefully...",
                    },
                    "finish_reason": "length",
                }
            ]
        }
    )
    assert non_stream["choices"][0]["message"]["content"] == ""

    db = GatewayDB(tmp_path / "clamp.db")
    cfg = GatewayConfig(db_path=tmp_path / "clamp.db")
    mock = _MockOpenAIUpstream()
    app = create_app(cfg, db=db, upstream=mock)  # type: ignore[arg-type]
    key, _ = db.create_key("clamp-test")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Even if client passes thinking_budget_tokens=-1 with max_tokens=16384, gateway clamps to 8192 (reserving 8192 for answer)
        r_code = await client.post(
            "/v1/chat/completions",
            json={
                "model": "xallbi-nam#over_ultra",
                "max_tokens": 16384,
                "thinking_budget_tokens": -1,
                "messages": [{"role": "user", "content": "Deep check"}],
            },
            headers={"Authorization": f"Bearer {key}"},
        )
        assert r_code.status_code == 200
        assert mock.last_payload is not None
        assert mock.last_payload["thinking_budget_tokens"] == 8192

        # On /v1/messages with max_tokens=6144 and mega_think=True, budget clamps to 4096 (< 6144)
        r_msg = await client.post(
            "/v1/messages",
            json={
                "model": "xallbi-nam",
                "effort": "over_ultra",
                "mega_think": True,
                "max_tokens": 6144,
                "messages": [{"role": "user", "content": "Deep chat"}],
            },
            headers={"x-api-key": key},
        )
        assert r_msg.status_code == 200
        assert mock.last_payload["thinking_budget_tokens"] == 4096
    db.close()
