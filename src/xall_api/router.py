"""Model routing, Claude/OpenAI alias mapping, and XaLL Effort profile resolution."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from xall_api.config import GatewayConfig

VALID_EFFORTS = ("ultra_low", "low", "advanced", "high", "mega", "ultra", "over_ultra")

EFFORT_TO_REASONING: dict[str, tuple[str, int | None]] = {
    "ultra_low": ("none", 0),
    "low": ("low", 512),
    "advanced": ("low", 1536),
    "high": ("high", 3072),
    "mega": ("high", 4096),
    "ultra": ("xhigh", 6144),
    "over_ultra": ("xhigh", 8192),
}


def clamp_thinking_budget(
    route_budget: int | None,
    *,
    max_tokens: int | None = None,
    requested_budget: Any = None,
) -> int | None:
    """Guarantee thinking_budget_tokens stays strictly below max_tokens so </think> always closes cleanly."""
    if route_budget == 0:
        return None

    req_int: int | None = None
    if isinstance(requested_budget, int) and not isinstance(requested_budget, bool):
        req_int = requested_budget
    elif isinstance(requested_budget, str) and requested_budget.lstrip("-").isdigit():
        req_int = int(requested_budget)

    if req_int == 0:
        return 0
    if req_int is not None and req_int > 0:
        desired = req_int
    else:
        # Replace unlimited (-1) or omitted budget with bounded route budget (max 8192)
        desired = route_budget if (route_budget is not None and route_budget > 0) else 8192

    if max_tokens is not None and max_tokens > 0:
        if max_tokens >= 16384:
            cap = max_tokens - 8192
        elif max_tokens >= 2048:
            cap = min(8192, max_tokens - max(1024, max_tokens // 3))
        elif max_tokens > 64:
            cap = max(32, (max_tokens * 2) // 3)
        else:
            cap = max(8, max_tokens // 2)
        desired = min(desired, cap)

    return max(8, desired)

_REASONING_EFFORT_CANON: dict[str, str] = {
    "off": "none",
    "none": "none",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}


def normalize_upstream_reasoning_effort(raw_effort: str | None, fallback: str = "high") -> str:
    """Normalize client/OpenAI reasoning_effort values to Qwen4/Qwen3.5 safe levels ('none', 'low', 'high', 'xhigh')."""
    if not raw_effort:
        return _REASONING_EFFORT_CANON.get(fallback, "high")
    norm = raw_effort.strip().lower().replace("-", "_")
    return _REASONING_EFFORT_CANON.get(norm, _REASONING_EFFORT_CANON.get(fallback, "high"))

_HEAVY_HINTS_RE = re.compile(
    r"\b(architect|architecture|refactor|migration|distributed|deadlock|race condition|"
    r"security audit|cve|root cause|multi-file|concurrency|lock-free|formal proof|"
    r"memory leak|performance bottleneck|system design|"
    r"архитектур|рефакторинг|миграц|дедлок|аудит|уязвимост|многопоточ|утечк\w*\s+памят|"
    r"проектирован|системн\w+\s+дизайн)\b",
    re.IGNORECASE,
)

_QUICK_CHAT_HINTS_RE = re.compile(
    r"\b(summarize|summary|translate|tldr|tl;dr|rephrase|grammar|explain briefly|"
    r"переведи|кратко|перефразируй|резюме|объясни коротко)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class RouteDecision:
    requested_model: str
    upstream_model: str
    effort: str
    reasoning_effort: str
    thinking_budget: int | None
    mega_think: bool
    reason: str


def _parse_model_variant(model_name: str) -> tuple[str, str | None]:
    raw = (model_name or "xall-auto").strip()
    if "#" in raw:
        base, variant = raw.split("#", 1)
        norm = variant.strip().lower().replace("-", "_")
        if norm in VALID_EFFORTS:
            return base.strip(), norm
        return base.strip(), None
    return raw, None


def _extract_prompt_stats(messages: list[dict[str, Any]] | None) -> tuple[int, str]:
    if not messages:
        return 0, ""
    total_chars = 0
    tail_text_parts: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total_chars += len(content)
            if msg.get("role") == "user":
                tail_text_parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    txt = str(block.get("text") or block.get("content") or "")
                    total_chars += len(txt)
                    if msg.get("role") == "user" and txt:
                        tail_text_parts.append(txt)
    tail = "\n".join(tail_text_parts[-2:])[-2000:]
    return total_chars, tail


def resolve_route(
    requested_model: str,
    cfg: GatewayConfig,
    *,
    explicit_effort: str | None = None,
    mega_think: bool = False,
    thinking_config: dict[str, Any] | None = None,
    messages: list[dict[str, Any]] | None = None,
    has_tools: bool = False,
) -> RouteDecision:
    """Resolve requested model + effort/thinking knobs into an upstream xall-turbo model."""
    base_raw, hash_variant = _parse_model_variant(requested_model)
    low = base_raw.lower()

    effort = (explicit_effort or hash_variant or "").strip().lower().replace("-", "_")
    if effort not in VALID_EFFORTS:
        effort = ""

    # Determine upstream model and default effort by alias or auto-router
    if low in {"xallmi-lem", "xallmi-lem:latest", "lem", "xall-lem"}:
        upstream = cfg.lem_model
        default_effort = "high" if mega_think else "ultra_low"
        reason = "explicit_lem"
    elif low in {"xallmi-hom", "xallmi-hom:latest", "hom", "xall-hom"}:
        upstream = cfg.hom_model
        default_effort = "high" if mega_think else "low"
        reason = "explicit_hom"
    elif low in {"xallbi-ion", "xallbi-ion:latest", "ion", "xall-ion"}:
        upstream = cfg.ion_model
        default_effort = "over_ultra" if mega_think else "high"
        reason = "explicit_ion"
    elif low in {"xallbi-com", "xallbi-com:latest", "com", "xall-com"}:
        upstream = cfg.com_model
        default_effort = "over_ultra" if mega_think else "high"
        reason = "explicit_com"
    elif low in {"xallbi-nam", "xallbi-nam:latest", "nam", "xall-nam", "xallbi-nam-73b"}:
        upstream = cfg.nam_model
        default_effort = "over_ultra" if mega_think else "low"
        reason = "explicit_nam"
    elif "haiku" in low or "mini" in low or "flash" in low:
        upstream = cfg.lem_model
        default_effort = "ultra_low"
        reason = "alias_fast_lem"
    elif "opus" in low or low.startswith(("o1", "o3")) or "pro" in low:
        upstream = cfg.ion_model
        default_effort = "over_ultra" if mega_think else "high"
        reason = "alias_heavy_ion"
    elif "sonnet" in low or "gpt-4" in low or "gpt-5" in low:
        upstream = cfg.lem_model
        default_effort = "high"
        reason = "alias_balanced_lem"
    elif low in {"xall-auto", "auto", "", "xall-auto-compact", "auto-compact", "xall-fast"}:
        prefer_compact = cfg.auto_prefer_compact or low in {"xall-auto-compact", "auto-compact", "xall-fast"}
        total_chars, tail = _extract_prompt_stats(messages)
        budget_req = int((thinking_config or {}).get("budget_tokens") or 0)
        is_heavy = (
            mega_think
            or effort in {"mega", "ultra", "over_ultra"}
            or budget_req >= 6000
            or total_chars >= 24_000
            or bool(_HEAVY_HINTS_RE.search(tail))
        )
        is_quick_chat = (
            not is_heavy
            and not has_tools
            and budget_req == 0
            and total_chars < 1_500
            and (low == "xall-fast" or bool(_QUICK_CHAT_HINTS_RE.search(tail)))
        )
        if is_heavy:
            upstream = cfg.com_model if prefer_compact else cfg.ion_model
            default_effort = "high"
            reason = "auto_heavy_com" if prefer_compact else "auto_heavy_ion"
        elif is_quick_chat or prefer_compact:
            upstream = cfg.hom_model
            default_effort = "ultra_low" if total_chars < 2000 and budget_req == 0 and not has_tools else "low"
            reason = "auto_quick_hom" if is_quick_chat else "auto_compact_hom"
        else:
            upstream = cfg.lem_model
            default_effort = "high" if (has_tools or total_chars >= 2000 or budget_req > 0) else "ultra_low"
            reason = "auto_tools_lem" if has_tools else "auto_fast_lem"
    else:
        # Pass-through for any custom GGUF model registered directly in xall-turbo
        upstream = base_raw
        default_effort = "high" if mega_think else "ultra_low"
        reason = "passthrough"

    chosen_effort = effort or default_effort
    if mega_think and chosen_effort in {"ultra_low", "low", "advanced"}:
        chosen_effort = "over_ultra"

    reasoning_effort, budget = EFFORT_TO_REASONING[chosen_effort]

    # Honor explicit Anthropic `thinking` parameter when provided
    if isinstance(thinking_config, dict):
        t_type = str(thinking_config.get("type") or "").lower()
        if t_type == "disabled":
            chosen_effort = "ultra_low"
            reasoning_effort = "none"
            budget = 0
        elif t_type in {"enabled", "adaptive"}:
            req_budget = int(thinking_config.get("budget_tokens") or 0)
            if reasoning_effort == "none":
                reasoning_effort = "high"
                chosen_effort = "high"
            if req_budget > 0:
                budget = req_budget

    return RouteDecision(
        requested_model=requested_model,
        upstream_model=upstream,
        effort=chosen_effort,
        reasoning_effort=reasoning_effort,
        thinking_budget=budget,
        mega_think=mega_think,
        reason=reason,
    )


def build_model_catalog(cfg: GatewayConfig, upstream_ids: list[str] | None = None) -> list[dict[str, Any]]:
    """Build OpenAI `/v1/models` list exposing XaLL models and standard Claude/auto aliases."""
    entries: list[tuple[str, str]] = [
        ("xallmi-lem", "xall-ai"),
        ("xallmi-hom", "xall-ai"),
        ("xallbi-ion", "xall-ai"),
        ("xallbi-com", "xall-ai"),
        ("xallbi-nam", "xall-ai"),
        ("xall-auto", "xall-ai"),
        ("xall-auto-compact", "xall-ai"),
        ("claude-sonnet-4-6", "xall-ai-compat"),
        ("claude-haiku-4-5", "xall-ai-compat"),
        ("claude-opus-4-6", "xall-ai-compat"),
    ]
    seen = {mid for mid, _ in entries}
    for uid in upstream_ids or []:
        if uid not in seen:
            entries.append((uid, "xall-turbo"))
            seen.add(uid)
    return [
        {
            "id": mid,
            "object": "model",
            "created": 1763500000,
            "owned_by": owner,
        }
        for mid, owner in entries
    ]
