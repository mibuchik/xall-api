"""Fail-closed API key authentication, sliding-window RPM, and daily token quota checks."""

from __future__ import annotations

import threading
import time
from collections import deque

from fastapi import Request

from xall_api.db import GatewayDB, KeyRecord


class AuthError(Exception):
    def __init__(self, message: str, status_code: int = 401) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class RateLimitError(Exception):
    def __init__(self, message: str, retry_after: int = 10) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after = max(1, int(retry_after))


def extract_api_key(request: Request) -> str | None:
    """Extract API key from `x-api-key` (Anthropic/Claude Code) or `Authorization: Bearer ...` (OpenAI)."""
    x_api_key = request.headers.get("x-api-key")
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    auth = request.headers.get("authorization")
    if auth:
        parts = auth.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    return None


class KeyAuthenticator:
    """Strict fail-closed authenticator + per-key RPM & daily token quota enforcer."""

    def __init__(self, db: GatewayDB) -> None:
        self.db = db
        self._lock = threading.Lock()
        self._rpm_windows: dict[int, deque[float]] = {}

    def authenticate(self, request: Request, *, consume_rpm: bool = True) -> KeyRecord:
        raw_key = extract_api_key(request)
        if not raw_key:
            raise AuthError("Missing API key. Provide 'Authorization: Bearer xall_sk_...' or 'x-api-key: xall_sk_...'.")
        record = self.db.verify_key(raw_key)
        if record is None:
            raise AuthError("Invalid or revoked API key.")

        if consume_rpm:
            self._enforce_rpm(record)
            self._enforce_daily_quota(record)
        return record

    def _enforce_rpm(self, record: KeyRecord) -> None:
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            win = self._rpm_windows.setdefault(record.id, deque())
            while win and win[0] <= cutoff:
                win.popleft()
            if len(win) >= record.rpm_limit:
                retry_after = max(1, int(60.0 - (now - win[0])) + 1)
                raise RateLimitError(
                    f"Rate limit exceeded ({record.rpm_limit} req/min) for key '{record.name}'.",
                    retry_after=retry_after,
                )
            win.append(now)

    def _enforce_daily_quota(self, record: KeyRecord) -> None:
        if record.daily_token_limit <= 0:
            return
        used = self.db.get_daily_tokens(record.id)
        if used >= record.daily_token_limit:
            raise RateLimitError(
                f"Daily token quota exceeded ({used}/{record.daily_token_limit} tokens) for key '{record.name}'.",
                retry_after=3600,
            )
