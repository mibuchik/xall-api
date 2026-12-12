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
