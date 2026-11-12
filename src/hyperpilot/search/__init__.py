"""Search strategies. Every advisor answers the same question: "what next?"."""

from __future__ import annotations

from ..spaces import Space
from .base import Advisor, Suggestion
from .gemini import GeminiAdvisor
from .hybrid import HybridAdvisor
from .optuna_tpe import OptunaAdvisor
from .random_search import RandomAdvisor

STRATEGIES = {
    "random": RandomAdvisor,
    "optuna": OptunaAdvisor,
    "gemini": GeminiAdvisor,
    "hybrid": HybridAdvisor,
}

STRATEGY_LABELS = {
    "random": "Random search (baseline)",
    "optuna": "Optuna TPE (classical baseline)",
    "gemini": "Gemini advisor (LLM-proposed configs)",
    "hybrid": "Hybrid: Gemini warm-start, then TPE",
}

__all__ = [
    "Advisor",
    "Suggestion",
    "RandomAdvisor",
    "OptunaAdvisor",
    "GeminiAdvisor",
    "HybridAdvisor",
    "STRATEGIES",
    "STRATEGY_LABELS",
    "build_advisor",
]


def build_advisor(strategy: str, model_name: str, space: Space, *, seed: int = 472, **kwargs) -> Advisor:
    if strategy not in STRATEGIES:
        raise KeyError(f"unknown strategy {strategy!r}; choose from {sorted(STRATEGIES)}")
    return STRATEGIES[strategy](model_name=model_name, space=space, seed=seed, **kwargs)
