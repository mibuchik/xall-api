"""Configuration loader for XaLL API Gateway (fail-closed defaults)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def default_config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "xall-api"


def default_data_dir() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / "xall-api"


@dataclass(slots=True)
class GatewayConfig:
    host: str = "127.0.0.1"
    port: int = 8787
    upstream_url: str = "http://127.0.0.1:11435"
    ion_upstream_url: str = ""
    ollama_url: str = "http://127.0.0.1:11434"
    lem_model: str = "xallmi-lem:latest"
    hom_model: str = "xallmi-hom:latest"
    ion_model: str = "xallbi-ion:latest"
    com_model: str = "xallbi-com:latest"
    nam_model: str = "xallbi-nam:latest"
    auto_prefer_compact: bool = False
    fallback_url: str = ""
    fallback_api_key: str = ""
    fallback_model: str = ""
    max_concurrent: int = 1
    max_queue: int = 16
    queue_timeout_s: float = 180.0
    request_timeout_s: float = 600.0
    max_stream_duration_s: float = 1800.0
    max_request_body_bytes: int = 8 * 1024 * 1024
    max_response_text_bytes: int = 2 * 1024 * 1024
    allow_remote_media_urls: bool = False
    allowed_hosts: tuple[str, ...] = ()
    default_rpm_limit: int = 60
    default_daily_token_limit: int = 2_000_000
    exclusive_vram_guard: bool = True
    fast_session_title: bool = True
    config_dir: Path = field(default_factory=default_config_dir)
    data_dir: Path = field(default_factory=default_data_dir)
    db_path: Path | None = None

    def resolved_db_path(self) -> Path:
        return self.db_path if self.db_path is not None else self.data_dir / "xall_api.db"

    def personal_key_path(self) -> Path:
        return self.config_dir / "personal.key"

    def config_file_path(self) -> Path:
        return self.config_dir / "config.json"


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in {"1", "true", "yes", "on"}


def load_config(config_path: Path | None = None) -> GatewayConfig:
    """Load config from JSON file (if present) overlaid with XALL_API_* env vars."""
    cfg = GatewayConfig()
    if env_cfg_dir := os.environ.get("XALL_API_CONFIG_DIR"):
        cfg.config_dir = Path(env_cfg_dir)
    if env_data_dir := os.environ.get("XALL_API_DATA_DIR"):
        cfg.data_dir = Path(env_data_dir)

    file_path = config_path or cfg.config_file_path()
    if file_path.exists():
        raw: dict[str, Any] = json.loads(file_path.read_text(encoding="utf-8"))
        for key in (
            "host",
            "upstream_url",
            "ion_upstream_url",
            "ollama_url",
            "lem_model",
            "hom_model",
            "ion_model",
            "com_model",
            "nam_model",
            "fallback_url",
            "fallback_api_key",
            "fallback_model",
        ):
            if key in raw and isinstance(raw[key], str):
                setattr(cfg, key, raw[key].rstrip("/") if key.endswith("_url") else raw[key])
        for key in (
            "port",
            "max_concurrent",
            "max_queue",
            "max_request_body_bytes",
            "max_response_text_bytes",
            "default_rpm_limit",
            "default_daily_token_limit",
        ):
            if key in raw:
                setattr(cfg, key, int(raw[key]))
        for key in ("queue_timeout_s", "request_timeout_s", "max_stream_duration_s"):
            if key in raw:
                setattr(cfg, key, float(raw[key]))
        if "exclusive_vram_guard" in raw:
            cfg.exclusive_vram_guard = bool(raw["exclusive_vram_guard"])
        if "fast_session_title" in raw:
            cfg.fast_session_title = bool(raw["fast_session_title"])
        if "auto_prefer_compact" in raw:
            cfg.auto_prefer_compact = bool(raw["auto_prefer_compact"])
        if "allow_remote_media_urls" in raw:
            cfg.allow_remote_media_urls = bool(raw["allow_remote_media_urls"])
        if isinstance(raw.get("allowed_hosts"), list):
            cfg.allowed_hosts = tuple(str(h).strip().lower() for h in raw["allowed_hosts"] if str(h).strip())
        if raw.get("db_path"):
            cfg.db_path = Path(str(raw["db_path"]))

    # Env overrides
    if v := os.environ.get("XALL_API_HOST"):
        cfg.host = v
    if v := os.environ.get("XALL_API_PORT"):
        cfg.port = int(v)
    if v := os.environ.get("XALL_API_UPSTREAM_URL"):
        cfg.upstream_url = v.rstrip("/")
    if v := os.environ.get("XALL_API_ION_UPSTREAM_URL"):
        cfg.ion_upstream_url = v.rstrip("/")
    if v := os.environ.get("XALL_API_OLLAMA_URL"):
        cfg.ollama_url = v.rstrip("/")
    if v := os.environ.get("XALL_API_LEM_MODEL"):
        cfg.lem_model = v
    if v := os.environ.get("XALL_API_HOM_MODEL"):
        cfg.hom_model = v
    if v := os.environ.get("XALL_API_ION_MODEL"):
        cfg.ion_model = v
    if v := os.environ.get("XALL_API_COM_MODEL"):
        cfg.com_model = v
    if v := os.environ.get("XALL_API_NAM_MODEL"):
        cfg.nam_model = v
    if v := os.environ.get("XALL_API_AUTO_PREFER_COMPACT"):
        cfg.auto_prefer_compact = _parse_bool(v)
    if v := os.environ.get("XALL_API_FALLBACK_URL"):
        cfg.fallback_url = v.rstrip("/")
    if v := os.environ.get("XALL_API_FALLBACK_API_KEY"):
        cfg.fallback_api_key = v.strip()
    if v := os.environ.get("XALL_API_FALLBACK_MODEL"):
        cfg.fallback_model = v.strip()
    if v := os.environ.get("XALL_API_MAX_CONCURRENT"):
        cfg.max_concurrent = max(1, int(v))
    if v := os.environ.get("XALL_API_MAX_QUEUE"):
        cfg.max_queue = max(1, int(v))
    if v := os.environ.get("XALL_API_QUEUE_TIMEOUT"):
        cfg.queue_timeout_s = max(1.0, float(v))
    if v := os.environ.get("XALL_API_REQUEST_TIMEOUT"):
        cfg.request_timeout_s = max(5.0, float(v))
    if v := os.environ.get("XALL_API_MAX_STREAM_DURATION"):
        cfg.max_stream_duration_s = max(10.0, float(v))
    if v := os.environ.get("XALL_API_MAX_BODY_BYTES"):
        cfg.max_request_body_bytes = max(1024, int(v))
    if v := os.environ.get("XALL_API_MAX_RESPONSE_TEXT_BYTES"):
        cfg.max_response_text_bytes = max(4096, int(v))
    if v := os.environ.get("XALL_API_ALLOW_REMOTE_MEDIA"):
        cfg.allow_remote_media_urls = _parse_bool(v)
    if v := os.environ.get("XALL_API_ALLOWED_HOSTS"):
        cfg.allowed_hosts = tuple(h.strip().lower() for h in v.split(",") if h.strip())
    if v := os.environ.get("XALL_API_EXCLUSIVE_VRAM"):
        cfg.exclusive_vram_guard = _parse_bool(v)
    if v := os.environ.get("XALL_API_FAST_SESSION_TITLE"):
        cfg.fast_session_title = _parse_bool(v)
    if v := os.environ.get("XALL_API_DB_PATH"):
        cfg.db_path = Path(v)

    return cfg
