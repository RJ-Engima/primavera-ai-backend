from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from app.config import AiTarget, get_settings

DifficultyLevel = Literal["trivial", "standard", "complex", "recovery"]


@dataclass(slots=True, frozen=True)
class RoutingDecision:
    difficulty: DifficultyLevel
    reason: str
    target: AiTarget


_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good morning|good afternoon|good evening|thanks|thank you|ok|okay)\b.*$|"
    r"^.*(?:what can you do|how can you help).*$",
    flags=re.IGNORECASE,
)

_COMPLEX_INDICATORS = (
    "estimation",
    "estimate",
    "budget",
    "forecast",
    "variance",
    "compare",
    "breakdown",
    "hierarchy",
    "across",
    "between",
    "and then",
    ", then",
    " then ",
    "first ",
    "after that",
    "why did",
    "health",
    "overview",
    "delay",
    "delays",
    "assigned",
    "who is",
    "biggest",
    "largest",
    "smallest",
    "most expensive",
    "highest",
    "longest",
    "rank",
)


def classify_request_difficulty(
    query: str,
    *,
    step_idx: int = 1,
    has_failures: bool = False,
    has_expansions: bool = False,
) -> tuple[DifficultyLevel, str]:
    """Deterministically classify request complexity without an extra LLM round-trip."""
    if has_failures:
        return "recovery", "Retrying after prior validation or API error."

    text = query.strip()
    lowered = text.lower()
    if step_idx == 1 and len(text.split()) <= 14 and _GREETING_RE.match(lowered):
        return "trivial", "Short greeting or capability check."

    multi_clause = bool(
        ":and:" in lowered
        or ":or:" in lowered
        or (" or " in lowered and " and " in lowered)
        or len(text.split()) >= 18
    )
    if step_idx > 1 or multi_clause or any(k in lowered for k in _COMPLEX_INDICATORS):
        return "complex", "Multi-step, multi-condition, or broad business-intent request."

    return "standard", "Direct single-intent API lookup."


def route_ai_target(
    *,
    profile: Literal["auto", "cloud", "local"],
    difficulty: DifficultyLevel,
    reason: str,
) -> RoutingDecision:
    """Resolve the effective AI target for the classified difficulty (local-first aware)."""
    settings = get_settings()
    base_target = settings.resolve_ai_target(profile)

    if base_target.profile == "local" and settings.ai_difficulty_routing:
        chosen_model = base_target.model
        if difficulty in ("trivial", "standard") and settings.ollama_fast_model.strip():
            chosen_model = settings.ollama_fast_model.strip()
        elif difficulty in ("complex", "recovery") and settings.ollama_complex_model.strip():
            chosen_model = settings.ollama_complex_model.strip()

        if chosen_model != base_target.model:
            base_target = AiTarget(
                profile=base_target.profile,
                provider=base_target.provider,
                model=chosen_model,
                base_url=base_target.base_url,
                api_key=base_target.api_key,
            )

    return RoutingDecision(
        difficulty=difficulty,
        reason=reason,
        target=base_target,
    )
