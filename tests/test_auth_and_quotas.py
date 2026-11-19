"""Tests for fail-closed auth, SHA-256 key storage, RPM limits, daily quotas, and headless mode."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from xall_api.app import create_app
from xall_api.config import GatewayConfig
from xall_api.db import GatewayDB


class _StubUpstream:
    async def aclose(self) -> None:
        return None

    async def health(self) -> dict[str, Any]:
        return {"reachable": True, "status_code": 200, "models": ["xallmi-lem:latest"]}

    async def list_upstream_models(self) -> list[str]:
        return ["xallmi-lem:latest", "xallbi-ion:latest"]

    async def tokenize_count(self, text: str, model: str | None = None) -> int:
        return max(1, len(text) // 4)

    async def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "model": payload["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        }

    async def stream_chat_completion(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        yield {
            "id": "chatcmpl-s",
            "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }


@pytest.mark.asyncio
async def test_fail_closed_auth_and_headless_mode(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "gw.db")
    cfg = GatewayConfig(db_path=tmp_path / "gw.db")
    app = create_app(cfg, db=db, upstream=_StubUpstream())  # type: ignore[arg-type]

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Healthz works unauthenticated without leaking internal details
        r_hz = await client.get("/healthz")
        assert r_hz.status_code == 200
        assert r_hz.json() == {"status": "ok"}

        # Strictly headless: no Swagger/ReDoc UI
        assert (await client.get("/docs")).status_code == 404
        assert (await client.get("/redoc")).status_code == 404

        # Fail-closed on all API routes without key
        r_m = await client.get("/v1/models")
        assert r_m.status_code == 401
        assert "error" in r_m.json()

        r_anth = await client.post("/v1/messages", json={"model": "xallmi-lem", "messages": []})
        assert r_anth.status_code == 401
        assert r_anth.json()["type"] == "error"
        assert r_anth.json()["error"]["type"] == "authentication_error"

        r_ct = await client.post("/v1/messages/count_tokens", json={"model": "xallmi-lem", "messages": []})
        assert r_ct.status_code == 401

        # Create key and verify raw secret is NOT stored in SQLite
        raw_key, rec = db.create_key("dev-key", rpm_limit=2, daily_token_limit=200)
        raw_db_bytes = (tmp_path / "gw.db").read_bytes()
        assert raw_key.encode("utf-8") not in raw_db_bytes

        # Valid key works via both Bearer and x-api-key
        assert (await client.get("/v1/models", headers={"Authorization": f"Bearer {raw_key}"})).status_code == 200
        assert (await client.get("/v1/models", headers={"x-api-key": raw_key})).status_code == 200

        # Revoked key is rejected immediately
        assert db.revoke_key(str(rec.id)) is True
        assert (await client.get("/v1/models", headers={"Authorization": f"Bearer {raw_key}"})).status_code == 401
    db.close()


@pytest.mark.asyncio
async def test_rpm_and_daily_token_quotas(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "quota.db")
    cfg = GatewayConfig(db_path=tmp_path / "quota.db")
    app = create_app(cfg, db=db, upstream=_StubUpstream())  # type: ignore[arg-type]

    rpm_key, _ = db.create_key("rpm-limited", rpm_limit=2, daily_token_limit=100_000)
    tok_key, _ = db.create_key("tok-limited", rpm_limit=50, daily_token_limit=120)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        body = {"model": "xallmi-lem", "messages": [{"role": "user", "content": "hi"}]}
        assert (await client.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {rpm_key}"})).status_code == 200
        assert (await client.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {rpm_key}"})).status_code == 200
        r3 = await client.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {rpm_key}"})
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers

        # Token budget: first call consumes 150 tokens (> 120 daily cap), so second call hits 429
        assert (await client.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {tok_key}"})).status_code == 200
        r_over = await client.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {tok_key}"})
        assert r_over.status_code == 429
        assert "Daily token quota" in r_over.json()["error"]["message"]
    db.close()
