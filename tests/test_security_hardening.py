"""Security hardening regression tests for XaLL API Gateway."""

from __future__ import annotations

import asyncio
import stat
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from xall_api.app import create_app
from xall_api.cli import main as cli_main
from xall_api.config import GatewayConfig
from xall_api.db import GatewayDB
from xall_api.queue_manager import QueueOverloadedError, SingleGPUQueue
from xall_api.upstream import UpstreamClient, UpstreamError


class _RecordingUpstream:
    def __init__(self) -> None:
        self.stream_closed = False
        self.last_payload: dict[str, Any] | None = None

    async def aclose(self) -> None:
        return None

    async def health(self) -> dict[str, Any]:
        return {"reachable": True, "status_code": 200, "models": ["xallmi-lem:latest"]}

    async def list_upstream_models(self) -> list[str]:
        return ["xallmi-lem:latest"]

    async def tokenize_count(self, text: str, model: str | None = None) -> int:
        return max(1, len(text) // 4)

    async def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.last_payload = payload
        return {
            "id": "chatcmpl-sec",
            "object": "chat.completion",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    async def stream_chat_completion(self, payload: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        self.last_payload = payload
        try:
            yield {"choices": [{"delta": {"content": "hello world partial output"}}]}
            await asyncio.sleep(5.0)
            yield {"choices": [{"delta": {"content": "never reached"}}]}
        finally:
            self.stream_closed = True


@pytest.mark.asyncio
async def test_queue_timeout_and_cancellation_never_release_active_slot() -> None:
    """Timeout/cancellation of a queued waiter must NOT decrement or release an active GPU lease."""
    q = SingleGPUQueue(max_concurrent=1, max_queue=4, queue_timeout_s=0.05)
    active_lease = await q.acquire_lease(priority=5)
    assert q.snapshot()["active"] == 1

    # Waiter 1 times out via asyncio.wait_for (fut becomes done()+cancelled(), granted=False)
    with pytest.raises(QueueOverloadedError):
        await q.acquire_lease(priority=10)
    assert q.snapshot()["active"] == 1
    assert q.snapshot()["queued"] == 0

    # Waiter 2 is explicitly cancelled while waiting
    task = asyncio.create_task(q.acquire_lease(priority=10))
    await asyncio.sleep(0.01)
    assert q.snapshot()["queued"] == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert q.snapshot()["active"] == 1
    assert q.snapshot()["queued"] == 0

    # A 3rd waiter must STILL wait until active_lease is explicitly released!
    started_third = False

    async def _third() -> None:
        nonlocal started_third
        async with q.acquire(priority=10):
            started_third = True

    t3 = asyncio.create_task(_third())
    await asyncio.sleep(0.02)
    assert not started_third, "Active GPU slot was leaked by timed-out/cancelled waiters!"

    active_lease.release()
    await asyncio.wait_for(t3, timeout=1.0)
    assert started_third
    assert q.snapshot()["active"] == 0


def test_conflicting_auth_headers_rejected(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "auth_conflict.db")
    cfg = GatewayConfig(db_path=tmp_path / "auth_conflict.db")
    app = create_app(cfg, db=db, upstream=_RecordingUpstream())  # type: ignore[arg-type]
    k1, _ = db.create_key("k1")
    k2, _ = db.create_key("k2")

    with TestClient(app) as client:
        r = client.get(
            "/v1/models",
            headers={"x-api-key": k1, "Authorization": f"Bearer {k2}"},
        )
        assert r.status_code == 401
        assert "Conflicting" in r.json()["error"]["message"]
    db.close()


def test_models_and_count_tokens_enforce_rpm(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "rpm_routes.db")
    cfg = GatewayConfig(db_path=tmp_path / "rpm_routes.db")
    app = create_app(cfg, db=db, upstream=_RecordingUpstream())  # type: ignore[arg-type]
    key, _ = db.create_key("strict-rpm", rpm_limit=2)
    headers = {"Authorization": f"Bearer {key}"}

    with TestClient(app) as client:
        assert client.get("/v1/models", headers=headers).status_code == 200
        assert (
            client.post(
                "/v1/messages/count_tokens",
                headers=headers,
                json={"model": "xallmi-lem", "messages": [{"role": "user", "content": "hi"}]},
            ).status_code
            == 200
        )
        r3 = client.get("/v1/models", headers=headers)
        assert r3.status_code == 429
    db.close()


def test_oversized_request_body_rejected_with_413(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "body_cap.db")
    cfg = GatewayConfig(db_path=tmp_path / "body_cap.db", max_request_body_bytes=1024)
    app = create_app(cfg, db=db, upstream=_RecordingUpstream())  # type: ignore[arg-type]
    key, _ = db.create_key("body-cap")

    with TestClient(app) as client:
        big_msg = "A" * 2048
        r = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "xallmi-lem", "messages": [{"role": "user", "content": big_msg}]},
        )
        assert r.status_code == 413
    db.close()


def test_remote_media_url_blocked_by_default_and_data_uri_allowed(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "ssrf.db")
    cfg = GatewayConfig(db_path=tmp_path / "ssrf.db", allow_remote_media_urls=False)
    app = create_app(cfg, db=db, upstream=_RecordingUpstream())  # type: ignore[arg-type]
    key, _ = db.create_key("ssrf-check")
    headers = {"Authorization": f"Bearer {key}"}

    with TestClient(app) as client:
        r_bad = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "xallmi-lem",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest/meta-data/"}}
                        ],
                    }
                ],
            },
        )
        assert r_bad.status_code == 400

        r_resp_bad = client.post(
            "/v1/responses",
            headers=headers,
            json={
                "model": "xallmi-lem",
                "input": [
                    {
                        "role": "user",
                        "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}],
                    }
                ],
            },
        )
        assert r_resp_bad.status_code == 400

        r_ok = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "xallmi-lem",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
                        ],
                    }
                ],
            },
        )
        assert r_ok.status_code == 200
    db.close()


def test_client_priority_override_is_ignored(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "prio.db")
    cfg = GatewayConfig(db_path=tmp_path / "prio.db")
    seen_priorities: list[int] = []

    class _SpyQueue(SingleGPUQueue):
        async def acquire_lease(self, priority: int = 10):  # type: ignore[override]
            seen_priorities.append(priority)
            return await super().acquire_lease(priority=priority)

    app = create_app(cfg, db=db, upstream=_RecordingUpstream(), queue=_SpyQueue())  # type: ignore[arg-type]
    key, _ = db.create_key("low-prio", priority=42)

    with TestClient(app) as client:
        r = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": "xallmi-lem",
                "xall_priority": 0,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
    assert seen_priorities == [42]
    db.close()


@pytest.mark.asyncio
async def test_interrupted_sse_stream_records_partial_usage_and_closes_upstream(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "sse_cancel.db")
    cfg = GatewayConfig(db_path=tmp_path / "sse_cancel.db", max_stream_duration_s=0.1)
    mock = _RecordingUpstream()
    q = SingleGPUQueue(max_concurrent=1)
    app = create_app(cfg, db=db, upstream=mock, queue=q)  # type: ignore[arg-type]
    key, rec = db.create_key("stream-timeout")

    with (
        TestClient(app) as client,
        client.stream(
            "POST",
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": "xallmi-lem",
                "stream": True,
                "messages": [{"role": "user", "content": "stream test"}],
            },
        ) as resp,
    ):
        assert resp.status_code == 200
        chunks = list(resp.iter_lines())
        assert any("maximum duration" in line for line in chunks)

    assert mock.stream_closed
    assert q.snapshot()["active"] == 0
    assert db.get_daily_tokens(rec.id) > 0
    db.close()


@pytest.mark.asyncio
async def test_upstream_errors_are_redacted_and_redirects_disabled(tmp_path: Path) -> None:
    cfg = GatewayConfig(db_path=tmp_path / "up.db", exclusive_vram_guard=False)

    def _err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="INTERNAL SECRET STACKTRACE /etc/shadow")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_err_handler)) as http:
        client = UpstreamClient(cfg, http)
        with pytest.raises(UpstreamError) as exc_info:
            await client.chat_completion({"model": "xallmi-lem:latest", "messages": []})
        msg = exc_info.value.message
        assert "INTERNAL SECRET" not in msg
        assert "ref=" in msg

    default_client = UpstreamClient(cfg)
    assert default_client._client.follow_redirects is False
    await default_client.aclose()


def test_rotate_key_revokes_previous_personal_key_and_enforces_0600(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_dir = tmp_path / "cfg"
    data_dir = tmp_path / "data"
    monkeypatch.setenv("XALL_API_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("XALL_API_DATA_DIR", str(data_dir))

    assert cli_main(["init"]) == 0
    key_file = cfg_dir / "personal.key"
    db_file = data_dir / "xall_api.db"
    first_key = key_file.read_text(encoding="utf-8").strip()
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(db_file.stat().st_mode) == 0o600

    assert cli_main(["init", "--rotate-key"]) == 0
    second_key = key_file.read_text(encoding="utf-8").strip()
    assert second_key != first_key
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600

    db = GatewayDB(db_file)
    try:
        assert db.verify_key(first_key) is None, "Previous personal-local key must be revoked on --rotate-key"
        assert db.verify_key(second_key) is not None
    finally:
        db.close()


def test_atomic_quota_reservation_blocks_concurrent_overrun(tmp_path: Path) -> None:
    from xall_api.auth import KeyAuthenticator, RateLimitError

    db = GatewayDB(tmp_path / "quota_res.db")
    auth = KeyAuthenticator(db)
    _, rec = db.create_key("tight-quota", daily_token_limit=500)

    r1 = auth.reserve_tokens(rec, 300)
    r2 = auth.reserve_tokens(rec, 250)  # clamps to remaining 200 -> total reserved 500
    with pytest.raises(RateLimitError):
        auth.reserve_tokens(rec, 10)

    r1.release()
    r3 = auth.reserve_tokens(rec, 100)
    r2.release()
    r3.release()
    db.close()


def test_env_export_supports_powershell_and_cmd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("XALL_API_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("XALL_API_DATA_DIR", str(tmp_path / "data"))
    assert cli_main(["env", "openai", "--key", "xall_sk_test", "--shell", "powershell"]) == 0
    ps_out = capsys.readouterr().out
    assert "$env:OPENAI_BASE_URL = 'http://127.0.0.1:8787/v1'" in ps_out
    assert "$env:OPENAI_API_KEY = 'xall_sk_test'" in ps_out

    assert cli_main(["env", "claude-code", "--key", "xall_sk_test", "--shell", "cmd"]) == 0
    cmd_out = capsys.readouterr().out
    assert 'set "ANTHROPIC_BASE_URL=http://127.0.0.1:8787"' in cmd_out
    assert 'set "ANTHROPIC_API_KEY=xall_sk_test"' in cmd_out
