"""Hybrid strategy: let the LLM pick the warm-start, then hand over to TPE.

This is the configuration we actually recommend. The LLM is good at landing in
a sensible region from prior knowledge of the model family; TPE is better at
grinding out the last few thousandths once there is data to fit a surrogate on.
The handover point is the only knob.
"""

from __future__ import annotations

from typing import Any

from ..config import get_settings
from .base import Advisor, Suggestion
from .claude_advisor import ClaudeAdvisor
from .gemini import GeminiAdvisor
from .optuna_tpe import OptunaAdvisor


class HybridAdvisor(Advisor):
    name = "hybrid"

    def __init__(self, *, warm_start: int = 6, provider: str | None = None, **kwargs: Any) -> None:
        super().__init__(**{k: v for k, v in kwargs.items() if k in {"model_name", "space", "seed"}})
        self.warm_start = warm_start
        self.provider = provider or get_settings().llm_provider
        advisor_cls = ClaudeAdvisor if self.provider == "claude" else GeminiAdvisor
        self._llm = advisor_cls(**kwargs)
        self._optuna = OptunaAdvisor(
            model_name=self.model_name,
            space=self.space,
            seed=self.seed,
            n_startup_trials=0,
        )

    @property
    def phase(self) -> str:
        return f"{self.provider}-warm-start" if len(self.history) < self.warm_start else "optuna-tpe"

    def suggest(self) -> Suggestion:
        if self.phase.endswith("-warm-start"):
            suggestion = self._llm.suggest()
            suggestion.source = f"hybrid:{suggestion.source}"
            return suggestion
        suggestion = self._optuna.suggest()
        suggestion.source = "hybrid:optuna"
        suggestion.rationale = (
            f"TPE refinement seeded with {len(self.history)} observed trials. " + suggestion.rationale
        )
        return suggestion

    def observe(self, trial: dict[str, Any]) -> None:
        super().observe(trial)
        # Both sub-advisors see every result: the LLM for its prompt history,
        # Optuna so its surrogate is fitted on the warm-start trials too.
        self._llm.observe(trial)
        meta = trial.get("advisor_meta") or {}
        if "optuna_trial_number" in meta:
            self._optuna.observe(trial)
        elif trial.get("score") is not None:
            self._optuna.add_observation(trial.get("params", {}), trial["score"])

    @property
    def stats(self) -> dict[str, Any]:
        return {"phase": self.phase, "warm_start": self.warm_start, **self._llm.stats}

    def status_note(self) -> str:
        return self._llm.status_note()
