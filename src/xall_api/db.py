"""SQLite WAL storage for virtual API keys (SHA-256 hashed) and usage telemetry."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

KEY_PREFIX = "xall_sk_"


@dataclass(slots=True)
class KeyRecord:
    id: int
    name: str
    key_prefix: str
    key_hash: str
    rpm_limit: int
    daily_token_limit: int
    priority: int
    created_at: int
    revoked_at: int | None
    last_used_at: int | None


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> str:
    return f"{KEY_PREFIX}{secrets.token_urlsafe(32)}"


class GatewayDB:
    """Thread-safe SQLite store with strict 0600 file permissions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if os.name == "posix":
            os.chmod(self.db_path.parent, 0o700)
        if self.db_path.is_symlink():
            raise ValueError(f"Refusing to open symlinked database path: {self.db_path}")
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(str(self.db_path), flags, 0o600)
        os.close(fd)
        if os.name == "posix":
            os.chmod(self.db_path, 0o600)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._tighten_sidecar_permissions()

    def _tighten_sidecar_permissions(self) -> None:
        if os.name != "posix":
            return
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{self.db_path}{suffix}")
            if sidecar.exists() and not sidecar.is_symlink():
                os.chmod(sidecar, 0o600)

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS api_keys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    key_prefix TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    rpm_limit INTEGER NOT NULL DEFAULT 60,
                    daily_token_limit INTEGER NOT NULL DEFAULT 2000000,
                    priority INTEGER NOT NULL DEFAULT 10,
                    created_at INTEGER NOT NULL,
                    revoked_at INTEGER,
                    last_used_at INTEGER
                );

                CREATE TABLE IF NOT EXISTS usage_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key_id INTEGER NOT NULL,
                    protocol TEXT NOT NULL,
                    requested_model TEXT NOT NULL,
                    routed_model TEXT NOT NULL,
                    effort TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    latency_ms INTEGER NOT NULL DEFAULT 0,
                    status_code INTEGER NOT NULL DEFAULT 200,
                    created_at INTEGER NOT NULL,
                    FOREIGN KEY (key_id) REFERENCES api_keys(id)
                );

                CREATE INDEX IF NOT EXISTS idx_usage_key_time
                    ON usage_logs(key_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_usage_time
                    ON usage_logs(created_at);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_key(row: sqlite3.Row) -> KeyRecord:
        return KeyRecord(
            id=int(row["id"]),
            name=str(row["name"]),
            key_prefix=str(row["key_prefix"]),
            key_hash=str(row["key_hash"]),
            rpm_limit=int(row["rpm_limit"]),
            daily_token_limit=int(row["daily_token_limit"]),
            priority=int(row["priority"]),
            created_at=int(row["created_at"]),
            revoked_at=int(row["revoked_at"]) if row["revoked_at"] is not None else None,
            last_used_at=int(row["last_used_at"]) if row["last_used_at"] is not None else None,
        )

    def create_key(
        self,
        name: str,
        *,
        rpm_limit: int = 60,
        daily_token_limit: int = 2_000_000,
        priority: int = 10,
    ) -> tuple[str, KeyRecord]:
        raw_key = generate_api_key()
        digest = hash_api_key(raw_key)
        prefix = raw_key[:16] + "..."
        now = int(time.time())
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO api_keys (name, key_prefix, key_hash, rpm_limit, daily_token_limit, priority, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (name.strip() or "default", prefix, digest, max(1, rpm_limit), max(0, daily_token_limit), priority, now),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM api_keys WHERE id = ?", (cur.lastrowid,)).fetchone()
        assert row is not None
        return raw_key, self._row_to_key(row)

    def verify_key(self, raw_key: str) -> KeyRecord | None:
        if not raw_key or not raw_key.startswith(KEY_PREFIX):
            return None
        candidate_hash = hash_api_key(raw_key)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL",
                (candidate_hash,),
            ).fetchone()
            if row is None:
                return None
            rec = self._row_to_key(row)
            if not hmac.compare_digest(rec.key_hash, candidate_hash):
                return None
            now = int(time.time())
            self._conn.execute("UPDATE api_keys SET last_used_at = ? WHERE id = ?", (now, rec.id))
            self._conn.commit()
            rec.last_used_at = now
            return rec

    def list_keys(self, include_revoked: bool = True) -> list[KeyRecord]:
        sql = "SELECT * FROM api_keys"
        if not include_revoked:
            sql += " WHERE revoked_at IS NULL"
        sql += " ORDER BY id ASC"
        with self._lock:
            rows = self._conn.execute(sql).fetchall()
        return [self._row_to_key(r) for r in rows]

    def revoke_key(self, identifier: str) -> bool:
        """Revoke by numeric ID, exact name, or key_prefix."""
        now = int(time.time())
        with self._lock:
            if identifier.isdigit():
                cur = self._conn.execute(
                    "UPDATE api_keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
                    (now, int(identifier)),
                )
            else:
                cur = self._conn.execute(
                    "UPDATE api_keys SET revoked_at = ? WHERE (name = ? OR key_prefix LIKE ?) AND revoked_at IS NULL",
                    (now, identifier, f"{identifier}%"),
                )
            self._conn.commit()
            return cur.rowcount > 0

    def get_daily_tokens(self, key_id: int) -> int:
        cutoff = int(time.time()) - 86_400
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS total
                FROM usage_logs
                WHERE key_id = ? AND created_at >= ?
                """,
                (key_id, cutoff),
            ).fetchone()
        return int(row["total"]) if row else 0

    def record_usage(
        self,
        *,
        key_id: int,
        protocol: str,
        requested_model: str,
        routed_model: str,
        effort: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: int,
        status_code: int,
    ) -> None:
        now = int(time.time())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO usage_logs (
                    key_id, protocol, requested_model, routed_model, effort,
                    prompt_tokens, completion_tokens, latency_ms, status_code, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key_id,
                    protocol,
                    requested_model,
                    routed_model,
                    effort,
                    max(0, int(prompt_tokens)),
                    max(0, int(completion_tokens)),
                    max(0, int(latency_ms)),
                    int(status_code),
                    now,
                ),
            )
            self._conn.commit()

    def get_stats(self, hours: int = 24) -> dict[str, Any]:
        cutoff = int(time.time()) - max(1, hours) * 3600
        with self._lock:
            totals = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS requests,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(AVG(latency_ms), 0) AS avg_latency_ms,
                    COALESCE(SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END), 0) AS errors
                FROM usage_logs
                WHERE created_at >= ?
                """,
                (cutoff,),
            ).fetchone()
            by_model = self._conn.execute(
                """
                SELECT routed_model, COUNT(*) AS requests,
                       COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS total_tokens
                FROM usage_logs
                WHERE created_at >= ?
                GROUP BY routed_model
                ORDER BY requests DESC
                """,
                (cutoff,),
            ).fetchall()
            by_protocol = self._conn.execute(
                """
                SELECT protocol, COUNT(*) AS requests
                FROM usage_logs
                WHERE created_at >= ?
                GROUP BY protocol
                ORDER BY requests DESC
                """,
                (cutoff,),
            ).fetchall()
        return {
            "window_hours": hours,
            "requests": int(totals["requests"]) if totals else 0,
            "prompt_tokens": int(totals["prompt_tokens"]) if totals else 0,
            "completion_tokens": int(totals["completion_tokens"]) if totals else 0,
            "avg_latency_ms": round(float(totals["avg_latency_ms"]), 1) if totals else 0.0,
            "errors": int(totals["errors"]) if totals else 0,
            "by_model": [dict(r) for r in by_model],
            "by_protocol": [dict(r) for r in by_protocol],
        }

    def get_recent_logs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT u.id, k.name AS key_name, u.protocol, u.requested_model,
                       u.routed_model, u.effort, u.prompt_tokens, u.completion_tokens,
                       u.latency_ms, u.status_code, u.created_at
                FROM usage_logs u
                JOIN api_keys k ON k.id = u.key_id
                ORDER BY u.id DESC
                LIMIT ?
                """,
                (max(1, limit),),
            ).fetchall()
        return [dict(r) for r in rows]
