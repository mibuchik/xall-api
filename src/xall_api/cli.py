"""Headless CLI for XaLL API Gateway (`xall-api init|serve|launch|route|keys|stats|logs|env|doctor`)."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from xall_api import __version__
from xall_api.app import create_app
from xall_api.config import GatewayConfig, load_config
from xall_api.db import GatewayDB
from xall_api.router import resolve_route
from xall_api.upstream import is_valid_fallback_url


def _write_secure_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        os.chmod(path.parent, 0o700)
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked file: {path}")
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(tmp_path), flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        if os.name == "posix":
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _cmd_init(cfg: GatewayConfig, args: argparse.Namespace) -> int:
    cfg.config_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    cfg.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        os.chmod(cfg.config_dir, 0o700)
        os.chmod(cfg.data_dir, 0o700)
    cfg_file = cfg.config_file_path()
    if not cfg_file.exists() or args.force:
        payload = {
            "host": cfg.host,
            "port": cfg.port,
            "upstream_url": cfg.upstream_url,
            "ion_upstream_url": cfg.ion_upstream_url,
            "ollama_url": cfg.ollama_url,
            "lem_model": cfg.lem_model,
            "hom_model": cfg.hom_model,
            "ion_model": cfg.ion_model,
            "com_model": cfg.com_model,
            "auto_prefer_compact": cfg.auto_prefer_compact,
            "max_concurrent": cfg.max_concurrent,
            "max_queue": cfg.max_queue,
            "queue_timeout_s": cfg.queue_timeout_s,
            "request_timeout_s": cfg.request_timeout_s,
            "max_stream_duration_s": cfg.max_stream_duration_s,
            "max_request_body_bytes": cfg.max_request_body_bytes,
            "allow_remote_media_urls": cfg.allow_remote_media_urls,
            "default_rpm_limit": cfg.default_rpm_limit,
            "default_daily_token_limit": cfg.default_daily_token_limit,
            "exclusive_vram_guard": cfg.exclusive_vram_guard,
        }
        _write_secure_file(cfg_file, json.dumps(payload, indent=2) + "\n")
        print(f"Config written: {cfg_file}")

    db = GatewayDB(cfg.resolved_db_path())
    try:
        active = db.list_keys(include_revoked=False)
        key_path = cfg.personal_key_path()
        if not active or args.rotate_key:
            if args.rotate_key:
                for old_rec in active:
                    if old_rec.name == "personal-local":
                        db.revoke_key(str(old_rec.id))
                        print(f"Revoked previous personal-local key id={old_rec.id} ({old_rec.key_prefix})")
            raw_key, rec = db.create_key(
                "personal-local",
                rpm_limit=cfg.default_rpm_limit,
                daily_token_limit=cfg.default_daily_token_limit,
                priority=5,
            )
            _write_secure_file(key_path, raw_key + "\n")
            print(f"Created personal API key id={rec.id} ({rec.key_prefix})")
            print(f"Saved (0600): {key_path}")
        else:
            print(f"Active keys already present ({len(active)}). Personal key path: {key_path}")
    finally:
        db.close()
    return 0


def _cmd_serve(cfg: GatewayConfig, args: argparse.Namespace) -> int:
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    if args.upstream:
        cfg.upstream_url = args.upstream.rstrip("/")

    if cfg.host not in {"127.0.0.1", "localhost", "::1"}:
        print(
            f"[xall-api] SECURITY WARNING: Binding to non-loopback host '{cfg.host}'. "
            "Ensure TLS termination, firewall rules, and XALL_API_ALLOWED_HOSTS are configured.",
            file=sys.stderr,
        )

    # Fail-closed guard: remind if no active keys exist yet
    db = GatewayDB(cfg.resolved_db_path())
    try:
        active = db.list_keys(include_revoked=False)
    finally:
        db.close()
    if not active:
        print(
            "[xall-api] WARNING: No active API keys exist yet. All requests will be rejected (401) "
            "until you run `xall-api init` or `xall-api keys create <name>`.",
            file=sys.stderr,
        )

    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level=args.log_level)
    return 0


def _cmd_keys(cfg: GatewayConfig, args: argparse.Namespace) -> int:
    db = GatewayDB(cfg.resolved_db_path())
    try:
        if args.keys_action == "create":
            raw_key, rec = db.create_key(
                args.name,
                rpm_limit=args.rpm or cfg.default_rpm_limit,
                daily_token_limit=args.daily_tokens if args.daily_tokens is not None else cfg.default_daily_token_limit,
                priority=args.priority,
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "id": rec.id,
                            "name": rec.name,
                            "api_key": raw_key,
                            "rpm_limit": rec.rpm_limit,
                            "daily_token_limit": rec.daily_token_limit,
                            "priority": rec.priority,
                        },
                        indent=2,
                    )
                )
            else:
                print(f"Created key #{rec.id} '{rec.name}' (rpm={rec.rpm_limit}, daily_tokens={rec.daily_token_limit}, priority={rec.priority})")
                print(f"API Key (shown ONCE): {raw_key}")
            return 0

        if args.keys_action == "list":
            keys = db.list_keys(include_revoked=args.all)
            if args.json:
                print(
                    json.dumps(
                        [
                            {
                                "id": k.id,
                                "name": k.name,
                                "prefix": k.key_prefix,
                                "rpm_limit": k.rpm_limit,
                                "daily_token_limit": k.daily_token_limit,
                                "priority": k.priority,
                                "status": "revoked" if k.revoked_at else "active",
                            }
                            for k in keys
                        ],
                        indent=2,
                    )
                )
            else:
                if not keys:
                    print("No API keys found. Run `xall-api init` or `xall-api keys create <name>`.")
                    return 0
                print(f"{'ID':<4} {'STATUS':<8} {'NAME':<20} {'PREFIX':<20} {'RPM':<6} {'DAILY_TOK':<12} {'PRIO'}")
                for k in keys:
                    st = "revoked" if k.revoked_at else "active"
                    print(
                        f"{k.id:<4} {st:<8} {k.name[:19]:<20} {k.key_prefix:<20} "
                        f"{k.rpm_limit:<6} {k.daily_token_limit:<12} {k.priority}"
                    )
            return 0

        if args.keys_action == "revoke":
            ok = db.revoke_key(args.target)
            if ok:
                print(f"Revoked key matching '{args.target}'.")
                return 0
            print(f"No active key found matching '{args.target}'.", file=sys.stderr)
            return 1
    finally:
        db.close()
    return 1


def _cmd_stats(cfg: GatewayConfig, args: argparse.Namespace) -> int:
    db = GatewayDB(cfg.resolved_db_path())
    try:
        st = db.get_stats(hours=args.hours)
    finally:
        db.close()
    print(json.dumps(st, indent=2, ensure_ascii=False))
    return 0


def _cmd_logs(cfg: GatewayConfig, args: argparse.Namespace) -> int:
    db = GatewayDB(cfg.resolved_db_path())
    try:
        rows = db.get_recent_logs(limit=args.limit)
    finally:
        db.close()
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return 0
    if not rows:
        print("No requests logged yet.")
        return 0
    for r in rows:
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["created_at"]))
        print(
            f"[{ts}] {r['status_code']} {r['protocol']:<18} key={r['key_name']:<14} "
            f"{r['requested_model']} -> {r['routed_model']} ({r['effort']}) "
            f"in={r['prompt_tokens']} out={r['completion_tokens']} {r['latency_ms']}ms"
        )
    return 0


def _read_personal_key(cfg: GatewayConfig, override: str | None) -> str:
    if override:
        return override.strip()
    p = cfg.personal_key_path()
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    return "<YOUR_XALL_API_KEY>"


def _format_env_line(name: str, value: str, shell: str) -> str:
    if shell == "powershell":
        escaped = value.replace("'", "''")
        return f"$env:{name} = '{escaped}'"
    if shell == "cmd":
        escaped = value.replace("^", "^^").replace("&", "^&").replace("|", "^|").replace("<", "^<").replace(">", "^>")
        return f'set "{name}={escaped}"'
    return f"export {name}={shlex.quote(value)}"


def _build_env_pairs(
    cfg: GatewayConfig,
    target: str,
    *,
    key: str,
    model: str | None = None,
) -> list[tuple[str, str]]:
    base = f"http://{cfg.host}:{cfg.port}"
    if target in {"claude", "claude-code"}:
        chosen = model or "claude-sonnet-4-6"
        return [
            ("ANTHROPIC_BASE_URL", base),
            ("ANTHROPIC_API_KEY", key),
            ("ANTHROPIC_MODEL", chosen),
            ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
            ("CLAUDE_CODE_ATTRIBUTION_HEADER", "0"),
            ("CLAUDE_CODE_DISABLE_1M_CONTEXT", "1"),
            ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "16384"),
        ]
    if target in {"opencode", "xall-code"}:
        return [
            ("OPENAI_BASE_URL", f"{base}/v1"),
            ("OPENAI_API_KEY", key),
            ("ANTHROPIC_BASE_URL", base),
            ("ANTHROPIC_API_KEY", key),
            ("XALL_API_URL", base),
            ("XALL_API_KEY", key),
        ]
    if target == "aider":
        return [
            ("OPENAI_API_BASE", f"{base}/v1"),
            ("OPENAI_API_KEY", key),
        ]
    if target in {"openai", "codex"}:
        return [
            ("OPENAI_BASE_URL", f"{base}/v1"),
            ("OPENAI_API_KEY", key),
        ]
    raise ValueError(f"Unsupported target: {target}")


def _cmd_env(cfg: GatewayConfig, args: argparse.Namespace) -> int:
    key = _read_personal_key(cfg, args.key)
    shell = args.shell
    if shell == "auto":
        shell = "powershell" if os.name == "nt" else "posix"
    try:
        pairs = _build_env_pairs(cfg, args.target, key=key, model=args.model)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for k, v in pairs:
        print(_format_env_line(k, v, shell))
    return 0


_LAUNCH_CANDIDATES: dict[str, tuple[str, ...]] = {
    "claude": ("claude",),
    "opencode": ("opencode", "xall"),
    "xall-code": ("xall", "xall-code"),
    "aider": ("aider",),
    "codex": ("codex",),
}


def build_launch_spec(
    cfg: GatewayConfig,
    target: str,
    *,
    key: str,
    model: str | None = None,
    extra_args: list[str] | None = None,
    executable: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build executable argv + environment overrides for `xall-api launch <target>`."""
    candidates = _LAUNCH_CANDIDATES.get(target)
    if not candidates:
        raise ValueError(f"Unsupported launch target: {target}")

    resolved_bin = executable
    if not resolved_bin:
        for cand in candidates:
            found = shutil.which(cand)
            if found:
                resolved_bin = found
                break
    if not resolved_bin:
        raise FileNotFoundError(
            f"Could not find executable for '{target}' in PATH (tried: {', '.join(candidates)})."
        )

    cleaned_extra = list(extra_args or [])
    if cleaned_extra and cleaned_extra[0] == "--":
        cleaned_extra = cleaned_extra[1:]

    argv = [resolved_bin]
    if target == "aider" and not any(a in {"--model", "-m"} or a.startswith("--model=") for a in cleaned_extra):
        argv.extend(["--model", f"openai/{model or 'xall-auto'}"])
    elif target == "codex" and model and not any(a in {"--model", "-m"} or a.startswith("--model=") for a in cleaned_extra):
        argv.extend(["--model", model])
    argv.extend(cleaned_extra)

    env_overrides = dict(_build_env_pairs(cfg, target, key=key, model=model))
    return argv, env_overrides


def _is_gateway_healthy(cfg: GatewayConfig, timeout: float = 1.5) -> bool:
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            r = client.get(f"http://{cfg.host}:{cfg.port}/healthz")
            return r.status_code == 200
    except httpx.HTTPError:
        return False


def _cmd_launch(cfg: GatewayConfig, args: argparse.Namespace) -> int:
    # Auto-initialize personal key when running locally without an explicit --key
    if not args.key and not cfg.personal_key_path().exists():
        init_ns = argparse.Namespace(force=False, rotate_key=False)
        _cmd_init(cfg, init_ns)

    key = _read_personal_key(cfg, args.key)
    try:
        argv, env_overrides = build_launch_spec(
            cfg,
            args.target,
            key=key,
            model=args.model,
            extra_args=args.extra_args,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[xall-api] {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        redacted_env = {
            k: ("<redacted>" if "KEY" in k else v)
            for k, v in env_overrides.items()
        }
        print(
            json.dumps(
                {
                    "target": args.target,
                    "argv": argv,
                    "env": redacted_env,
                    "gateway_url": f"http://{cfg.host}:{cfg.port}",
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    managed_server: subprocess.Popen[bytes] | None = None
    if not _is_gateway_healthy(cfg):
        if args.no_auto_serve or cfg.host not in {"127.0.0.1", "localhost", "::1"}:
            print(
                f"[xall-api] Gateway not reachable at http://{cfg.host}:{cfg.port}. "
                "Start it with `xall-api serve` or omit --no-auto-serve.",
                file=sys.stderr,
            )
            return 1
        serve_cmd = [sys.executable, "-m", "xall_api.cli"]
        if args.config:
            serve_cmd.extend(["--config", str(args.config)])
        serve_cmd.extend(["serve", "--host", cfg.host, "--port", str(cfg.port), "--log-level", "warning"])
        print(f"[xall-api] Starting local gateway on http://{cfg.host}:{cfg.port}...", file=sys.stderr)
        managed_server = subprocess.Popen(serve_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        ready = False
        for _ in range(50):
            if managed_server.poll() is not None:
                break
            if _is_gateway_healthy(cfg, timeout=0.5):
                ready = True
                break
            time.sleep(0.1)
        if not ready:
            managed_server.terminate()
            print("[xall-api] Failed to start local gateway in time.", file=sys.stderr)
            return 1

    child_env = {**os.environ, **env_overrides}
    try:
        proc = subprocess.run(argv, env=child_env, check=False)
        return int(proc.returncode)
    except KeyboardInterrupt:
        return 130
    finally:
        if managed_server is not None and managed_server.poll() is None:
            managed_server.terminate()
            try:
                managed_server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                managed_server.kill()


def _cmd_route(cfg: GatewayConfig, args: argparse.Namespace) -> int:
    messages = [{"role": "user", "content": args.prompt}] if args.prompt else None
    decision = resolve_route(
        args.model,
        cfg,
        explicit_effort=args.effort,
        mega_think=args.mega_think,
        messages=messages,
        has_tools=args.tools,
    )
    print(
        json.dumps(
            {
                "requested_model": decision.requested_model,
                "upstream_model": decision.upstream_model,
                "effort": decision.effort,
                "reasoning_effort": decision.reasoning_effort,
                "thinking_budget": decision.thinking_budget,
                "mega_think": decision.mega_think,
                "reason": decision.reason,
                "auto_prefer_compact": cfg.auto_prefer_compact,
                "fallback_configured": bool(
                    cfg.fallback_url and cfg.fallback_model and is_valid_fallback_url(cfg.fallback_url)
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_doctor(cfg: GatewayConfig, _args: argparse.Namespace) -> int:
    base = f"http://{cfg.host}:{cfg.port}"
    report: dict[str, Any] = {
        "version": __version__,
        "gateway_url": base,
        "upstream_url": cfg.upstream_url,
        "db_path": str(cfg.resolved_db_path()),
        "personal_key_exists": cfg.personal_key_path().exists(),
    }
    db = GatewayDB(cfg.resolved_db_path())
    try:
        report["active_keys"] = len(db.list_keys(include_revoked=False))
    finally:
        db.close()

    with httpx.Client(timeout=3.0) as client:
        try:
            r = client.get(f"{base}/healthz")
            report["gateway_healthz"] = r.status_code == 200
        except httpx.HTTPError as exc:
            report["gateway_healthz"] = False
            report["gateway_error"] = str(exc)

        try:
            r_unauth = client.get(f"{base}/v1/models")
            report["fail_closed_401_verified"] = r_unauth.status_code == 401
        except httpx.HTTPError:
            report["fail_closed_401_verified"] = False

        if cfg.personal_key_path().exists() and report.get("gateway_healthz"):
            key = cfg.personal_key_path().read_text(encoding="utf-8").strip()
            try:
                r_st = client.get(f"{base}/v1/status", headers={"Authorization": f"Bearer {key}"})
                if r_st.status_code == 200:
                    report["gateway_status"] = r_st.json()
            except (httpx.HTTPError, ValueError) as exc:
                report["status_error"] = str(exc)

        try:
            r_up = client.get(f"{cfg.upstream_url}/health")
            report["upstream_xall_turbo_reachable"] = r_up.status_code < 500
        except httpx.HTTPError as exc:
            report["upstream_xall_turbo_reachable"] = False
            report["upstream_error"] = str(exc)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("gateway_healthz") and report.get("fail_closed_401_verified") else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="xall-api", description="Headless XaLL API Gateway CLI")
    p.add_argument("--config", type=Path, default=None, help="Optional config.json path")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize config, SQLite DB, and personal local API key")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing config.json")
    p_init.add_argument("--rotate-key", action="store_true", help="Create a fresh personal-local key")

    p_serve = sub.add_parser("serve", help="Run the headless XaLL API server")
    p_serve.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default: 8787)")
    p_serve.add_argument("--upstream", default=None, help="Upstream xall-turbo URL")
    p_serve.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])

    p_keys = sub.add_parser("keys", help="Manage virtual API keys (xall_sk_...)")
    ksub = p_keys.add_subparsers(dest="keys_action", required=True)

    p_kc = ksub.add_parser("create", help="Create a new API key")
    p_kc.add_argument("name", help="Human-readable label (e.g. claude-code, vscode, friend)")
    p_kc.add_argument("--rpm", type=int, default=None, help="Requests per minute limit")
    p_kc.add_argument("--daily-tokens", type=int, default=None, help="24h token budget (0 = unlimited)")
    p_kc.add_argument("--priority", type=int, default=10, help="Queue priority (lower = higher priority)")
    p_kc.add_argument("--json", action="store_true")

    p_kl = ksub.add_parser("list", help="List API keys")
    p_kl.add_argument("--all", action="store_true", help="Include revoked keys")
    p_kl.add_argument("--json", action="store_true")

    p_kr = ksub.add_parser("revoke", help="Revoke an API key by ID, name, or prefix")
    p_kr.add_argument("target", help="Key ID, exact name, or prefix")

    p_stats = sub.add_parser("stats", help="Show aggregated token & request usage")
    p_stats.add_argument("--hours", type=int, default=24)

    p_logs = sub.add_parser("logs", help="Show recent API request logs")
    p_logs.add_argument("--limit", type=int, default=25)
    p_logs.add_argument("--json", action="store_true")

    p_env = sub.add_parser("env", help="Print ready-to-eval environment exports (POSIX, PowerShell, CMD)")
    p_env.add_argument("target", choices=["claude-code", "openai", "opencode", "xall-code", "aider", "codex"])
    p_env.add_argument("--key", default=None, help="Override API key value")
    p_env.add_argument("--model", default=None, help="Override default model (e.g. xallmi-lem, xallbi-ion, xall-auto)")
    p_env.add_argument("--shell", default="auto", choices=["auto", "posix", "powershell", "cmd"], help="Shell syntax")

    p_launch = sub.add_parser(
        "launch",
        help="Zero-config launch of Claude Code, OpenCode, XaLL Code, Aider, or Codex wired to local XaLL API",
    )
    p_launch.add_argument("target", choices=["claude", "opencode", "xall-code", "aider", "codex"])
    p_launch.add_argument("--model", default=None, help="Default model alias (e.g. xall-auto, xallmi-hom, xallbi-ion)")
    p_launch.add_argument("--key", default=None, help="Override API key value")
    p_launch.add_argument("--no-auto-serve", action="store_true", help="Fail instead of auto-starting local gateway")
    p_launch.add_argument("--dry-run", action="store_true", help="Print resolved command & redacted env without launching")

    p_route = sub.add_parser("route", help="Explain which local model and effort xall-auto selects for a prompt")
    p_route.add_argument("prompt", nargs="?", default="", help="Prompt text to classify")
    p_route.add_argument("--model", default="xall-auto", help="Model alias to evaluate (default: xall-auto)")
    p_route.add_argument("--effort", default=None, help="Explicit effort override")
    p_route.add_argument("--mega-think", action="store_true", help="Simulate mega_think=true")
    p_route.add_argument("--tools", action="store_true", help="Simulate tool-calling request")

    sub.add_parser("doctor", help="Verify gateway health, fail-closed auth, keys, and xall-turbo upstream")
    return p


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    passthrough: list[str] = []
    if "--" in raw_argv:
        sep = raw_argv.index("--")
        passthrough = raw_argv[sep + 1 :]
        raw_argv = raw_argv[:sep]

    parser = build_parser()
    args, unknown = parser.parse_known_args(raw_argv)
    if args.cmd != "launch" and (unknown or passthrough):
        parser.error(f"unrecognized arguments: {' '.join([*unknown, *passthrough])}")
    if args.cmd == "launch":
        args.extra_args = [*unknown, *passthrough]

    cfg = load_config(args.config)
    if args.cmd == "init":
        return _cmd_init(cfg, args)
    if args.cmd == "serve":
        return _cmd_serve(cfg, args)
    if args.cmd == "launch":
        return _cmd_launch(cfg, args)
    if args.cmd == "route":
        return _cmd_route(cfg, args)
    if args.cmd == "keys":
        return _cmd_keys(cfg, args)
    if args.cmd == "stats":
        return _cmd_stats(cfg, args)
    if args.cmd == "logs":
        return _cmd_logs(cfg, args)
    if args.cmd == "env":
        return _cmd_env(cfg, args)
    if args.cmd == "doctor":
        return _cmd_doctor(cfg, args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
