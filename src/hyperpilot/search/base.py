"""The advisor contract.

An advisor is asked for one configuration at a time and is shown the full
history so far. That interface is intentionally narrow so a classical sampler
and an LLM are interchangeable -- and therefore comparable on the same budget.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..spaces import Space, coerce_params, sample_params


@dataclass
class Suggestion:
    """One proposed configuration plus why it was proposed."""

    params: dict[str, Any]
    source: str
    rationale: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


class Advisor(ABC):
    """Base class: holds the space, the RNG and the observed history."""

    name = "base"

    def __init__(self, *, model_name: str, space: Space, seed: int = 472, **_: Any) -> None:
        self.model_name = model_name
        self.space = space
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.history: list[dict[str, Any]] = []

    @abstractmethod
    def suggest(self) -> Suggestion:
        """Propose the next configuration."""

    def observe(self, trial: dict[str, Any]) -> None:
        """Record a completed trial. Advisors may override to update state."""
        self.history.append(trial)

    # -- helpers for subclasses ---------------------------------------
    def random_suggestion(self, *, source: str | None = None, rationale: str = "") -> Suggestion:
        return Suggestion(
            params=sample_params(self.space, self.rng),
            source=source or f"{self.name}:random",
            rationale=rationale,
        )

    def safe(self, params: dict[str, Any]) -> dict[str, Any]:
        return coerce_params(self.space, params)

    def ranked_history(self, top: int | None = None) -> list[dict[str, Any]]:
        scored = [t for t in self.history if t.get("score") is not None]
        scored.sort(key=lambda t: t["score"], reverse=True)
        return scored if top is None else scored[:top]

    def best_score(self) -> float | None:
        ranked = self.ranked_history(1)
        return ranked[0]["score"] if ranked else None
