<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/xall-logo-lockup-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/xall-logo-lockup-light.svg" />
    <img alt="XaLL AI" src="assets/brand/xall-logo-lockup-dark.svg" width="520" />
  </picture>
</p>

# XaLL API Gateway (`xall-api`)

Headless local-first API gateway for **XaLL AI** (`XaLLmi LeM` 9B & `XaLLbi IoN` 35B) running over `xall-turbo` (`127.0.0.1:11435`).

## Features
- **3 Protocols from one port (`127.0.0.1:8787`):**
  - OpenAI Chat Completions (`POST /v1/chat/completions`, `GET /v1/models`)
  - OpenAI Responses API (`POST /v1/responses`)
  - **Anthropic Messages API — Claude Code Native** (`POST /v1/messages`, `POST /v1/messages/count_tokens`), including full SSE streaming (`thinking`, `text`, `tool_use`, `tool_result`) and automatic stripping of dynamic `x-anthropic-billing-header` lines so `llama-server` KV prefix caching stays hot.
- **Fail-Closed Security:** binds `127.0.0.1:8787` by default, requires virtual `xall_sk_...` keys (`Authorization: Bearer` or `x-api-key`), stores only SHA-256 hashes in SQLite (`0600`), enforces per-key RPM & 24h token quotas.
- **Single-GPU Fair Queue:** bounds active inference slots (`max_concurrent=1` by default for 8 GB VRAM), queues bursts by priority, and returns protocol-compliant `429 Retry-After` under overload.
- **Smart Routing:** `xallmi-lem`, `xallbi-ion`, `xall-auto`, `#ultra_low..#over_ultra` variants, and automatic Claude alias routing (`haiku → LeM fast`, `sonnet → LeM high`, `opus → IoN high`).

## Quick Start

```bash
# 1. Initialize config, SQLite DB, and personal local API key
xall-api init

# 2. Start gateway (or run via systemd user service)
xall-api serve

# 3. Verify health & fail-closed auth
xall-api doctor
```

## Use with Claude Code

```bash
eval "$(xall-api env claude-code)"
claude
```

## Use with OpenAI SDK / VS Code / Cline / Cursor

```bash
eval "$(xall-api env openai)"
```

## Key Management & Telemetry

```bash
xall-api keys create vscode --rpm 60 --daily-tokens 2000000
xall-api keys list
xall-api keys revoke vscode
xall-api stats --hours 24
xall-api logs --limit 20
```

## Remote Access (Tailscale / Cloudflare Tunnel)

Keep `xall-api` bound to `127.0.0.1:8787` and tunnel HTTPS over Tailscale Serve or `cloudflared` — every request still requires a valid `xall_sk_...` key with per-key rate limits and token quotas.
