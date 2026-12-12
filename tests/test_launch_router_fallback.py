"""Tests for xall-api v0.3.0: launch CLI, 3-tier smart auto-router, route explain, and fail-closed fallback."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from xall_api.app import create_app
from xall_api.cli import build_launch_spec, main
from xall_api.config import GatewayConfig
from xall_api.db import GatewayDB
from xall_api.router import resolve_route
from xall_api.upstream import UpstreamClient, is_valid_fallback_url


def test_smart_three_tier_auto_router_and_compact_mode() -> None:
    cfg = GatewayConfig()

    # Quick summary/translation prompt -> fast HoM
    quick = resolve_route(
        "xall-auto",
        cfg,
        messages=[{"role": "user", "content": "Summarize this paragraph briefly"}],
    )
    assert quick.upstream_model == cfg.hom_model
    assert quick.reason == "auto_quick_hom"

    # Short coding prompt -> LeM ultra_low (backward compatible)
    code_short = resolve_route(
        "xall-auto",
        cfg,
        messages=[{"role": "user", "content": "Write a 3-line Python sum"}],
    )
    assert code_short.upstream_model == cfg.lem_model
    assert code_short.effort == "ultra_low"

    # Tool-calling request -> LeM high
    tools_req = resolve_route(
        "xall-auto",
        cfg,
        messages=[{"role": "user", "content": "Read package.json and check deps"}],
        has_tools=True,
    )
    assert tools_req.upstream_model == cfg.lem_model
    assert tools_req.effort == "high"
    assert tools_req.reason == "auto_tools_lem"

    # Heavy RU architectural prompt -> IoN
    heavy_ru = resolve_route(
        "xall-auto",
        cfg,
        messages=[{"role": "user", "content": "Проведи аудит уязвимостей и системный дизайн очереди"}],
    )
    assert heavy_ru.upstream_model == cfg.ion_model
    assert heavy_ru.reason == "auto_heavy_ion"

    # Compact auto alias -> HoM (light) / CoM (heavy)
    compact_light = resolve_route(
        "xall-auto-compact",
        cfg,
        messages=[{"role": "user", "content": "Fix syntax error in main.py"}],
    )
    assert compact_light.upstream_model == cfg.hom_model
    compact_heavy = resolve_route(
        "xall-auto-compact",
        cfg,
        messages=[{"role": "user", "content": "Audit race condition and deadlock in distributed lock"}],
    )
    assert compact_heavy.upstream_model == cfg.com_model
    assert compact_heavy.reason == "auto_heavy_com"


def test_fallback_url_validation_is_fail_closed() -> None:
    assert is_valid_fallback_url("https://api.openai.com/v1") is True
    assert is_valid_fallback_url("http://127.0.0.1:9000/v1") is True
    assert is_valid_fallback_url("http://localhost:8080") is True
    assert is_valid_fallback_url("http://api.openai.com/v1") is False
    assert is_valid_fallback_url("https://169.254.169.254/latest") is False
    assert is_valid_fallback_url("https://10.0.0.5/v1") is False
    assert is_valid_fallback_url("file:///etc/passwd") is False
    assert is_valid_fallback_url("") is False


@pytest.mark.asyncio
async def test_outage_fallback_triggers_only_on_5xx_and_sanitizes_payload(tmp_path: Path) -> None:
    db = GatewayDB(tmp_path / "fb.db")
    cfg = GatewayConfig(
        db_path=tmp_path / "fb.db",
        upstream_url="http://127.0.0.1:19991",
        fallback_url="https://fallback.example.com/v1",
        fallback_api_key="sk-fallback-secret",
        fallback_model="gpt-fallback-mini",
        exclusive_vram_guard=False,
    )
    seen_fallback_requests: list[tuple[str, str, dict]] = []

    def transport_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "127.0.0.1":
            body = json.loads(request.content)
            if body.get("messages", [{}])[0].get("content") == "trigger-400":
                return httpx.Response(400, json={"error": "bad prompt"})
            return httpx.Response(503, json={"error": "backend overloaded"})
        if request.url.host == "fallback.example.com":
            body = json.loads(request.content)
            seen_fallback_requests.append(
                (str(request.url), request.headers.get("authorization", ""), body)
            )
            if body.get("stream"):
                return httpx.Response(
                    200,
                    text=(
                        'data: {"id":"fb-s","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"fallback stream"}}]}\n\n'
                        'data: {"id":"fb-s","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n'
                        "data: [DONE]\n\n"
                    ),
                )
            return httpx.Response(
                200,
                json={
                    "id": "fb-1",
                    "object": "chat.completion",
                    "model": "gpt-fallback-mini",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "from fallback"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport_handler)) as http:
        upstream = UpstreamClient(cfg, client=http)
        app = create_app(cfg, db=db, upstream=upstream)
        key, _ = db.create_key("fb-tester")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # 1. Explain route endpoint works with auth
            r_exp = await client.post(
                "/v1/routes/explain",
                json={"model": "xall-auto", "messages": [{"role": "user", "content": "Summarize briefly"}]},
                headers={"Authorization": f"Bearer {key}"},
            )
            assert r_exp.status_code == 200
            assert r_exp.json()["upstream_model"] == cfg.hom_model
            assert r_exp.json()["fallback_configured"] is True

            # 2. Primary 503 fails over cleanly to fallback and strips local llama.cpp keys
            r_ok = await client.post(
                "/v1/chat/completions",
                json={"model": "xallmi-lem", "messages": [{"role": "user", "content": "hello"}]},
                headers={"Authorization": f"Bearer {key}"},
            )
            assert r_ok.status_code == 200
            assert r_ok.headers.get("X-XaLL-Fallback") == "true"
            assert r_ok.headers.get("X-XaLL-Routed-Model") == "gpt-fallback-mini"
            assert r_ok.json()["choices"][0]["message"]["content"] == "from fallback"
            assert len(seen_fallback_requests) == 1
            fb_url, fb_auth, fb_body = seen_fallback_requests[0]
            assert fb_url == "https://fallback.example.com/v1/chat/completions"
            assert fb_auth == "Bearer sk-fallback-secret"
            assert "chat_template_kwargs" not in fb_body
            assert "thinking_budget_tokens" not in fb_body

            # 3. Streaming outage before first chunk also fails over seamlessly
            r_stream = await client.post(
                "/v1/chat/completions",
                json={"model": "xallmi-lem", "stream": True, "messages": [{"role": "user", "content": "stream me"}]},
                headers={"Authorization": f"Bearer {key}"},
            )
            assert r_stream.status_code == 200
            assert "fallback stream" in r_stream.text

            # 4. Primary 400 client error must NOT trigger fallback
            r_400 = await client.post(
                "/v1/chat/completions",
                json={"model": "xallmi-lem", "messages": [{"role": "user", "content": "trigger-400"}]},
                headers={"Authorization": f"Bearer {key}"},
            )
            assert r_400.status_code == 400
            assert len(seen_fallback_requests) == 2

            logs = db.get_recent_logs(limit=5)
            assert any(row["routed_model"] == "fallback:gpt-fallback-mini" for row in logs)
    db.close()


def test_build_launch_spec_and_cli_dry_run_and_route(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = GatewayConfig(config_dir=tmp_path / "cfg", data_dir=tmp_path / "data")
    argv_claude, env_claude = build_launch_spec(
        cfg,
        "claude",
        key="xall_sk_test123",
        model="xall-auto",
        extra_args=["--", "-p", "hi"],
        executable="/usr/bin/claude",
    )
    assert argv_claude == ["/usr/bin/claude", "-p", "hi"]
    assert env_claude["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"
    assert env_claude["ANTHROPIC_MODEL"] == "xall-auto"
    assert env_claude["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"

    argv_aider, env_aider = build_launch_spec(
        cfg,
        "aider",
        key="xall_sk_test123",
        model="xallmi-hom",
        executable="/usr/bin/aider",
    )
    assert argv_aider == ["/usr/bin/aider", "--model", "openai/xallmi-hom"]
    assert env_aider["OPENAI_API_BASE"] == "http://127.0.0.1:8787/v1"

    # Route CLI returns valid JSON
    rc_route = main(["route", "Design a distributed deadlock-free queue", "--model", "xall-auto"])
    assert rc_route == 0
    out_route = json.loads(capsys.readouterr().out)
    assert out_route["upstream_model"] == "xallbi-ion:latest"
    assert out_route["reason"] == "auto_heavy_ion"

    # Launch dry-run redacts API key
    cfg_file = tmp_path / "cfg" / "config.json"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(json.dumps({"host": "127.0.0.1", "port": 8787}), encoding="utf-8")
    rc_launch = main(
        [
            "--config",
            str(cfg_file),
            "launch",
            "opencode",
            "--key",
            "xall_sk_secret_value",
            "--dry-run",
        ]
    )
    # opencode/xall is installed on this host OR if absent prints clean error
    captured = capsys.readouterr()
    if rc_launch == 0:
        data = json.loads(captured.out)
        assert data["env"]["OPENAI_API_KEY"] == "<redacted>"
        assert "xall_sk_secret_value" not in captured.out
    else:
        assert "Could not find executable" in captured.err
