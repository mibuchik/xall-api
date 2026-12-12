<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/xall-logo-lockup-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/xall-logo-lockup-light.svg" />
    <img alt="XaLL AI" src="assets/brand/xall-logo-lockup-dark.svg" width="520" />
  </picture>
</p>

# XaLL API Gateway (`xall-api`)

Headless local-first API gateway for the four-model **XaLL AI** lineup — [`XaLLmi LeM`](https://huggingface.co/Xall-AI/XaLLmi-LeM-9B-GGUF) (9B Full), [`XaLLmi HoM`](https://huggingface.co/Xall-AI/XaLLmi-HoM-9B-GGUF) (9B Compact), [`XaLLbi IoN`](https://huggingface.co/Xall-AI/XaLLbi-IoN-GGUF) (35B-A3B Full MoE), and [`XaLLbi CoM`](https://huggingface.co/Xall-AI/XaLLbi-CoM-GGUF) (35B-A3B Compact MoE) — sitting in front of local `llama-server` routers (`127.0.0.1:11435` and optional secondary MoE router `XALL_API_ION_UPSTREAM_URL`).

## Protocols

One port (`127.0.0.1:8787`) serves three API formats:

- **OpenAI Chat Completions** (`POST /v1/chat/completions`, `GET /v1/models`)
- **OpenAI Responses API** (`POST /v1/responses`)
- **Anthropic Messages API** (`POST /v1/messages`, `POST /v1/messages/count_tokens`)

The Anthropic translator handles SSE streaming (`thinking`, `text`, `tool_use`, `tool_result`) for Claude Code and strips dynamic `x-anthropic-billing-header` lines from system prompts so `llama-server` keeps its KV prefix cache intact across turns.

Requests can target `xallmi-lem`, `xallmi-hom`, `xallbi-ion`, `xallbi-com`, `xall-auto`, effort suffixes (`#ultra_low` through `#over_ultra`), or Claude model aliases. By default, Haiku aliases route to fast `LeM`, Sonnet aliases route to high-effort `LeM`, and Opus aliases route to high-effort `IoN`.

## Security, queueing, and quotas

- **Fail-closed auth:** Binds to `127.0.0.1:8787` by default and rejects every `/v1/*` route without a valid `xall_sk_...` key (`Authorization: Bearer` or `x-api-key`). Duplicate or conflicting credential headers are rejected. Keys are stored in SQLite (`0600`, created atomically) as SHA-256 hashes only (`hmac.compare_digest`).
- **Single-GPU fair queue:** Caps active inference slots (`max_concurrent=1`), queues bursts by key policy priority (ignoring client-supplied priority hints), guarantees slot ownership across timeouts/cancellations, closes upstream streams on client disconnect, and returns protocol-matching `429` responses with `Retry-After` when overloaded.
- **Hardened admission & bounds:** Enforces per-key RPM across all upstream-calling routes (including `/v1/models`, `/v1/status`, and `/v1/messages/count_tokens`), atomic in-flight daily token quota reservations with partial stream accounting, bounded request body size (`8 MiB` default), total SSE stream duration deadlines, redacted upstream error messages with correlation IDs, disabled upstream redirects/proxy env inheritance, and default rejection of remote media URLs (`data:image/*` allowed).
- **Single-worker design:** RPM windows and in-flight quota reservations live in process memory; always run a single worker process per GPU.

## Install (Linux, Windows, macOS)

Requires Python 3.12+ and a local `llama-server` / `xall-turbo` backend.

### Quick install (`pip` or `uv`)

```bash
pip install xall-api
# or
uv tool install xall-api
```

### Zero-config CLI launcher (Claude Code, OpenCode, XaLL Code, Aider, Codex)

```bash
# Auto-initializes key, starts local gateway if needed, and launches the target CLI:
xall-api launch claude
xall-api launch opencode
xall-api launch xall-code
xall-api launch aider --model xall-auto-compact
xall-api launch codex

# Inspect how xall-auto routes a prompt (zero GPU cost):
xall-api route "Audit race condition in distributed lock"
```

### From source

```bash
git clone https://github.com/mibuchik/xall-api.git
cd xall-api
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -q
```

## Quick start

```bash
# Initialize config, 0600 SQLite DB, and a personal local API key
xall-api init

# Start the gateway (or install systemd/xall-api.service as a user unit)
xall-api serve

# Verify health, fail-closed 401 auth, and upstream reachability
xall-api doctor
```

Copy [`.env.example`](.env.example) if you prefer overriding `~/.config/xall-api/config.json` through environment variables.

## Claude Code

```bash
# Linux / macOS
eval "$(xall-api env claude-code)"
claude
```

```powershell
# Windows PowerShell
xall-api env claude-code --shell powershell | Invoke-Expression
claude
```

## OpenAI SDK and editors

```bash
# Linux / macOS
eval "$(xall-api env openai)"
```

```powershell
# Windows PowerShell
xall-api env openai --shell powershell | Invoke-Expression
```

## Keys and logs

```bash
xall-api keys create vscode --rpm 60 --daily-tokens 2000000
xall-api keys list
xall-api keys revoke vscode
xall-api init --rotate-key        # revokes previous personal-local key and writes a fresh 0600 key
xall-api stats --hours 24
xall-api logs --limit 20
```

## Network exposure & AGPL §13 notice

Keep `xall-api` bound to `127.0.0.1:8787` for single-machine use. If you expose it across private devices (for example behind a TLS reverse proxy or Tailscale Serve), configure `XALL_API_ALLOWED_HOSTS`, enforce per-key quotas, and restrict egress from your inference backend.

## License

`xall-api` is licensed under the **GNU Affero General Public License v3.0 or later** ([`LICENSE`](LICENSE)).

- **Network deployments (§13):** If you modify `xall-api` and make it accessible to users over a network, you must offer those users access to the Corresponding Source of your modified version under GNU AGPL-3.0.
- **Model weights & runtime:** Open-weight XaLL AI GGUF models published on [Hugging Face (`Xall-AI`)](https://huggingface.co/Xall-AI) are distributed separately under **Apache License 2.0**; `llama.cpp` / `llama-server` is an independent external runtime under its own license.
