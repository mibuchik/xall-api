# Security Policy

## Supported Versions

Security fixes are applied to the latest commit on the `main` branch.

## Reporting a Vulnerability

Please do **not** open public GitHub issues for suspected security vulnerabilities.

Instead, report vulnerabilities privately through **GitHub Private Vulnerability Reporting** (`Security -> Advisories -> Report a vulnerability` on this repository). Include:

- Affected component and line references (if known)
- Clear reproduction steps or conditions
- Impact assessment (auth bypass, quota/queue bypass, SSRF, info disclosure, etc.)

We aim to acknowledge reports within 72 hours and publish a fix before public disclosure.

## Deployment Security Baseline

`xall-api` is designed as a **local-first** gateway with fail-closed defaults:

- Binds to `127.0.0.1:8787` by default; do not bind to `0.0.0.0` without TLS termination, firewalling, and `XALL_API_ALLOWED_HOSTS`.
- Requires a valid `xall_sk_...` API key on every `/v1/*` route (SHA-256 hashed in `0600` SQLite).
- Rejects remote media URLs (`http://`, `https://`) by default (`XALL_API_ALLOW_REMOTE_MEDIA=false`) to prevent backend SSRF.
- Disables HTTP redirects and ambient proxy env vars on upstream `httpx` calls.
- Enforces single-GPU concurrency, bounded request bodies, stream duration deadlines, per-key RPM on all upstream-calling routes, and atomic in-flight token quota reservations.
- Single-process note: RPM and in-flight quota reservation counters are held in process memory; run a single uvicorn worker (`--workers 1`) per GPU.
