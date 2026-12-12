"""Fail-closed API key authentication, sliding-window RPM, and atomic daily token quota reservations."""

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
    """Extract API key from `x-api-key` or `Authorization: Bearer ...`, rejecting duplicates/conflicts."""
    x_keys = [v.strip() for v in request.headers.getlist("x-api-key") if v and v.strip()]
    if len(x_keys) > 1:
        raise AuthError("Duplicate 'x-api-key' headers are not allowed.")

    auth_headers = [v.strip() for v in request.headers.getlist("authorization") if v and v.strip()]
    if len(auth_headers) > 1:
        raise AuthError("Duplicate 'Authorization' headers are not allowed.")

    bearer_key: str | None = None
    if auth_headers:
        parts = auth_headers[0].split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            bearer_key = parts[1].strip()
        else:
            raise AuthError("Malformed 'Authorization' header. Expected 'Bearer <key>'.")

    x_key = x_keys[0] if x_keys else None
    if x_key and bearer_key and x_key != bearer_key:
        raise AuthError("Conflicting API credentials provided in 'x-api-key' and 'Authorization'.")

    return x_key or bearer_key


class QuotaReservation:
    """Holds an atomic in-flight token reservation until actual/partial usage is persisted."""

    def __init__(self, authenticator: KeyAuthenticator, key_id: int, reserved_tokens: int) -> None:
        self._auth: KeyAuthenticator | None = authenticator
        self._key_id = key_id
        self.reserved_tokens = max(0, int(reserved_tokens))

    def release(self) -> None:
        if self._auth is not None:
            auth = self._auth
            self._auth = None
            auth._release_reservation(self._key_id, self.reserved_tokens)


class KeyAuthenticator:
    """Strict fail-closed authenticator + per-key RPM & atomic daily token quota enforcer."""

    def __init__(self, db: GatewayDB) -> None:
        self.db = db
        self._lock = threading.Lock()
        self._rpm_windows: dict[int, deque[float]] = {}
        self._reserved_tokens: dict[int, int] = {}

    def authenticate(
        self,
        request: Request,
        *,
        consume_rpm: bool = True,
        check_quota: bool = True,
    ) -> KeyRecord:
        raw_key = extract_api_key(request)
        if not raw_key:
            raise AuthError(
                "Missing API key. Provide 'Authorization: Bearer xall_sk_...' or 'x-api-key: xall_sk_...'."
            )
        record = self.db.verify_key(raw_key)
        if record is None:
            raise AuthError("Invalid or revoked API key.")

        if consume_rpm:
            self._enforce_rpm(record)
        if check_quota:
            self._enforce_daily_quota(record)
        return record

    def reserve_tokens(self, record: KeyRecord, estimated_tokens: int) -> QuotaReservation:
        """Atomically reserve estimated tokens against the key's 24h budget before running inference."""
        if record.daily_token_limit <= 0:
            return QuotaReservation(self, record.id, 0)
        est = max(1, int(estimated_tokens))
        with self._lock:
            used = self.db.get_daily_tokens(record.id)
            in_flight = self._reserved_tokens.get(record.id, 0)
            if used + in_flight >= record.daily_token_limit:
                raise RateLimitError(
                    f"Daily token quota exceeded ({used + in_flight}/{record.daily_token_limit} tokens) "
                    f"for key '{record.name}'.",
                    retry_after=3600,
                )
            # Clamp reservation to remaining budget so a single large max_tokens hint doesn't exceed
            # limit when usage is still under quota, while concurrent bursts cannot overrun the cap.
            remaining = record.daily_token_limit - (used + in_flight)
            reserved = min(est, remaining)
            self._reserved_tokens[record.id] = in_flight + reserved
            return QuotaReservation(self, record.id, reserved)

    def _release_reservation(self, key_id: int, reserved_tokens: int) -> None:
        if reserved_tokens <= 0:
            return
        with self._lock:
            cur = self._reserved_tokens.get(key_id, 0)
            nxt = max(0, cur - reserved_tokens)
            if nxt == 0:
                self._reserved_tokens.pop(key_id, None)
            else:
                self._reserved_tokens[key_id] = nxt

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
        with self._lock:
            used = self.db.get_daily_tokens(record.id)
            in_flight = self._reserved_tokens.get(record.id, 0)
        if used + in_flight >= record.daily_token_limit:
            raise RateLimitError(
                f"Daily token quota exceeded ({used + in_flight}/{record.daily_token_limit} tokens) "
                f"for key '{record.name}'.",
                retry_after=3600,
            )
