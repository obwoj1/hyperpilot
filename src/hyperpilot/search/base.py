"""The advisor contract.

An advisor is asked for one configuration at a time and is shown the full
history so far. That interface is intentionally narrow so a classical sampler
and an LLM are interchangeable -- and therefore comparable on the same budget.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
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
        if not isinstance(params, dict):  # LLM output is untrusted: params may be a list, string, number...
            return {}
        return coerce_params(self.space, params)

    def ranked_history(self, top: int | None = None) -> list[dict[str, Any]]:
        scored = [t for t in self.history if t.get("score") is not None]
        scored.sort(key=lambda t: t["score"], reverse=True)
        return scored if top is None else scored[:top]

    def best_score(self) -> float | None:
        ranked = self.ranked_history(1)
        return ranked[0]["score"] if ranked else None


#: Substrings that mark a provider error as worth waiting out rather than
#: giving up on. A rate limit is "come back shortly", not "this failed" --
#: treating the two the same is how a quota blip silently becomes a random
#: draw in the middle of an experiment.
RETRYABLE = (
    "429",
    "resource_exhausted",
    "rate limit",
    "rate_limit",
    "quota",
    "503",
    "overloaded",
    "unavailable",
    "timeout",
    "529",
)


def is_retryable(exc: BaseException) -> bool:
    """True when waiting and trying again is the right response."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in RETRYABLE)


def call_with_backoff(
    fn: Callable[[], Any],
    *,
    attempts: int = 4,
    base_delay: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
) -> Any:
    """Call ``fn``, retrying retryable failures with exponential backoff.

    Raises the last exception once the attempts are spent, so the caller still
    gets to record the failure and fall back. Anything not retryable is raised
    immediately -- a bad request will not fix itself.
    """
    last: BaseException | None = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - re-raised below
            last = exc
            if attempt >= attempts or not is_retryable(exc):
                raise
            delay = base_delay * (2 ** (attempt - 1))
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            sleep(delay)
    raise last  # pragma: no cover - loop always returns or raises
