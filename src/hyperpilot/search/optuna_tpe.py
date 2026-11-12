"""Optuna TPE in ask-and-tell mode -- the classical optimizer baseline.

Driving Optuna through ``ask``/``tell`` (rather than ``study.optimize``) keeps
the training loop in :mod:`hyperpilot.optimize`, so TPE, random search and the
Gemini advisor all run through exactly the same code path and the same budget.
"""

from __future__ import annotations

import logging
from typing import Any

from ..spaces import Space
from .base import Advisor, Suggestion

log = logging.getLogger(__name__)


def _to_distributions(space: Space) -> dict[str, Any]:
    from optuna.distributions import (
        CategoricalDistribution,
        FloatDistribution,
        IntDistribution,
    )

    dists: dict[str, Any] = {}
    for name, spec in space.items():
        if spec["type"] == "float":
            dists[name] = FloatDistribution(
                low=float(spec["low"]), high=float(spec["high"]), log=bool(spec.get("log", False))
            )
        elif spec["type"] == "int":
            dists[name] = IntDistribution(low=int(spec["low"]), high=int(spec["high"]), step=int(spec.get("step", 1)))
        else:
            dists[name] = CategoricalDistribution(choices=tuple(spec["choices"]))
    return dists


class OptunaAdvisor(Advisor):
    name = "optuna"

    def __init__(self, *, n_startup_trials: int = 5, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        import optuna
        from optuna.samplers import TPESampler

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self._optuna = optuna
        self._distributions = _to_distributions(self.space)
        self._study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=self.seed, n_startup_trials=n_startup_trials),
        )
        self._pending: dict[int, Any] = {}
        self._order: list[int] = []
        self._n_startup = n_startup_trials

    def suggest(self) -> Suggestion:
        trial = self._study.ask(self._distributions)
        self._pending[trial.number] = trial
        self._order.append(trial.number)
        phase = "startup (quasi-random)" if trial.number < self._n_startup else "TPE model"
        return Suggestion(
            params=dict(trial.params),
            source="optuna",
            rationale=f"Optuna {phase} proposal #{trial.number}.",
            meta={"optuna_trial_number": trial.number},
        )

    def add_observation(self, params: dict[str, Any], score: float) -> None:
        """Inject an externally produced trial so TPE can fit on it.

        Used by :class:`~hyperpilot.search.hybrid.HybridAdvisor` to hand the
        Gemini warm-start trials to the surrogate model.
        """
        from optuna.trial import TrialState, create_trial

        dists = {k: self._distributions[k] for k in params if k in self._distributions}
        if not dists:
            return
        try:
            self._study.add_trial(
                create_trial(
                    params={k: params[k] for k in dists},
                    distributions=dists,
                    value=float(score),
                    state=TrialState.COMPLETE,
                )
            )
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("could not inject external trial into Optuna: %s", exc)

    def observe(self, trial: dict[str, Any]) -> None:
        super().observe(trial)
        number = (trial.get("advisor_meta") or {}).get("optuna_trial_number")
        if number is None and self._order:
            number = self._order[0]
        if number is None or number not in self._pending:
            return
        pending = self._pending.pop(number)
        if number in self._order:
            self._order.remove(number)
        score = trial.get("score")
        try:
            if score is None:
                self._study.tell(pending, state=self._optuna.trial.TrialState.FAIL)
            else:
                self._study.tell(pending, float(score))
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("could not report trial %s to Optuna: %s", number, exc)
