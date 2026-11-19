<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/xall-logo-lockup-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/xall-logo-lockup-light.svg" />
    <img alt="XaLL AI" src="assets/brand/xall-logo-lockup-dark.svg" width="520" />
  </picture>
</p>

# XaLL API Gateway (`xall-api`)

Headless local API gateway for `XaLLmi LeM` (9B) and `XaLLbi IoN` (35B-A3B), sitting in front of `xall-turbo` (`127.0.0.1:11435`).

## Protocols

One port (`127.0.0.1:8787`) serves three API formats:

- OpenAI Chat Completions (`POST /v1/chat/completions`, `GET /v1/models`)
- OpenAI Responses API (`POST /v1/responses`)
- Anthropic Messages API (`POST /v1/messages`, `POST /v1/messages/count_tokens`)

The Anthropic translator handles SSE streaming (`thinking`, `text`, `tool_use`, `tool_result`) for Claude Code and strips dynamic `x-anthropic-billing-header` lines from system prompts so `llama-server` keeps its KV prefix cache intact across turns.

Requests can target `xallmi-lem`, `xallbi-ion`, `xall-auto`, effort suffixes (`#ultra_low` through `#over_ultra`), or Claude model aliases. By default, Haiku aliases route to fast `LeM`, Sonnet aliases route to high-effort `LeM`, and Opus aliases route to high-effort `IoN`.

## Security and queueing

The server binds to `127.0.0.1:8787` by default and rejects every API route without a valid `xall_sk_...` key passed in `Authorization: Bearer` or `x-api-key`. Keys are stored in SQLite (`0600`) as SHA-256 hashes only, with per-key RPM limits and 24-hour token quotas.

Because a single consumer GPU cannot safely run many parallel generations at once, the gateway caps active inference slots (`max_concurrent=1` by default), queues extra requests by priority, holds the slot for the full duration of SSE streams, and returns protocol-matching `429` responses with `Retry-After` when the queue fills up.

## Quick start

```bash
# Initialize config, SQLite DB, and a personal local API key
xall-api init

# Start the gateway (or run it through the systemd user service)
xall-api serve

# Check health, fail-closed auth, and upstream xall-turbo reachability
xall-api doctor
```

## Claude Code

```bash
eval "$(xall-api env claude-code)"
claude
```

## OpenAI SDK and editors

```bash
eval "$(xall-api env openai)"
```

## Keys and logs

```bash
xall-api keys create vscode --rpm 60 --daily-tokens 2000000
xall-api keys list
xall-api keys revoke vscode
xall-api stats --hours 24
xall-api logs --limit 20
```

## Remote access

Keep `xall-api` bound to `127.0.0.1:8787` and expose it over Tailscale Serve or `cloudflared` if you need access from other devices. Key verification, rate limits, and token quotas still apply to every tunneled request.
