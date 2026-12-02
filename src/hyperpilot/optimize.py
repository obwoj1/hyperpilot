"""The study runner: one loop, four strategies, every trial persisted.

The loop is deliberately the only place that trains a model, so a study is a
fair comparison by construction -- swapping the advisor changes *which*
configurations get tried and nothing else about the measurement.
"""

from __future__ import annotations

import logging
import platform
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from . import __version__
from .config import Settings, get_settings
from .data import DEFAULT_MAX_ROWS, Dataset, load_dataset
from .models import PRIMARY_METRIC, build_pipeline, cross_validate_params, evaluate_on
from .search import STRATEGY_LABELS, build_advisor
from .spaces import get_space
from .store import ExperimentStore, get_store

log = logging.getLogger(__name__)

ProgressFn = Callable[[dict[str, Any]], None]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class StudyResult:
    """Everything a finished study produced."""

    study_id: str
    dataset: str
    model: str
    strategy: str
    n_trials: int
    trials: list[dict[str, Any]] = field(default_factory=list)
    best_trial: dict[str, Any] | None = None
    best_params: dict[str, Any] = field(default_factory=dict)
    val_metrics: dict[str, float] = field(default_factory=dict)
    test_metrics: dict[str, float] = field(default_factory=dict)
    advisor_stats: dict[str, Any] = field(default_factory=dict)
    advisor_note: str = ""
    dataset_summary: dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0
    backend: str = "local"
    created_at: str = field(default_factory=_now)

    @property
    def best_score(self) -> float | None:
        return self.best_trial["score"] if self.best_trial else None

    def score_curve(self) -> list[float]:
        """Best-score-so-far after each trial -- the convergence plot."""
        curve: list[float] = []
        best = float("-inf")
        for trial in self.trials:
            score = trial.get("score")
            if score is not None:
                best = max(best, score)
            curve.append(best if best > float("-inf") else float("nan"))
        return curve

    def trials_to_target(self, target: float) -> int | None:
        """How many trials it took to first reach ``target`` (None if never)."""
        for i, score in enumerate(self.score_curve(), start=1):
            if score >= target:
                return i
        return None

    def to_study_doc(self) -> dict[str, Any]:
        doc = asdict(self)
        doc.pop("trials", None)
        doc["best_score"] = self.best_score
        doc["best_trial_number"] = self.best_trial["trial_number"] if self.best_trial else None
        doc["primary_metric"] = PRIMARY_METRIC
        doc["hyperpilot_version"] = __version__
        doc["python"] = platform.python_version()
        return doc


def run_study(
    *,
    dataset: str | Dataset = "breast_cancer",
    model: str = "hist_gradient_boosting",
    strategy: str = "hybrid",
    n_trials: int = 15,
    folds: int | None = None,
    seed: int | None = None,
    store: ExperimentStore | None = None,
    settings: Settings | None = None,
    tags: list[str] | None = None,
    notes: str = "",
    max_rows: int | None = DEFAULT_MAX_ROWS,
    progress: ProgressFn | None = None,
    advisor_kwargs: dict[str, Any] | None = None,
) -> StudyResult:
    """Run one optimization study end to end.

    Parameters mirror the UI controls. ``progress`` is called with each trial
    record as it completes, which is what drives the live Streamlit table.
    """
    settings = settings or get_settings()
    seed = settings.random_seed if seed is None else seed
    folds = settings.cv_folds if folds is None else folds
    store = store or get_store(settings)
    tags = tags or []

    ds = dataset if isinstance(dataset, Dataset) else load_dataset(dataset, seed=seed, max_rows=max_rows, store=store)
    space = get_space(model)
    summary = ds.summary()

    study_id = f"{ds.name}-{model}-{strategy}-{uuid.uuid4().hex[:8]}"
    advisor = build_advisor(
        strategy,
        model_name=model,
        space=space,
        seed=seed,
        dataset_summary=summary,
        metric=PRIMARY_METRIC,
        budget=n_trials,
        **(advisor_kwargs or {}),
    )

    result = StudyResult(
        study_id=study_id,
        dataset=ds.name,
        model=model,
        strategy=strategy,
        n_trials=n_trials,
        dataset_summary=summary,
        backend=store.backend,
    )
    log.info("study %s: %s", study_id, STRATEGY_LABELS.get(strategy, strategy))
    started = time.perf_counter()

    for trial_number in range(n_trials):
        suggestion = advisor.suggest()
        record: dict[str, Any] = {
            "study_id": study_id,
            "trial_number": trial_number,
            "dataset": ds.name,
            "model": model,
            "strategy": strategy,
            "params": suggestion.params,
            "source": suggestion.source,
            "rationale": suggestion.rationale,
            "advisor_meta": suggestion.meta,
            "tags": tags,
            "notes": notes,
            "created_at": _now(),
        }

        try:
            outcome = cross_validate_params(ds, model, suggestion.params, folds=folds, seed=seed)
            record.update(outcome)
            record["status"] = "complete"
        except Exception as exc:
            record.update(
                {
                    "score": None,
                    "score_std": None,
                    "fold_scores": [],
                    "duration_s": 0.0,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            log.warning("trial %s failed: %s", trial_number, exc)

        advisor.observe(record)
        result.trials.append(record)
        try:
            store.save_trial(record)
        except Exception as exc:  # pragma: no cover - persistence must not kill a run
            log.warning("could not persist trial %s: %s", trial_number, exc)

        if progress is not None:
            progress(record)

    # ---- pick the winner and score it on the untouched splits --------
    scored = [t for t in result.trials if t.get("score") is not None]
    if scored:
        best = max(scored, key=lambda t: t["score"])
        result.best_trial = best
        result.best_params = best["params"]
        pipeline = build_pipeline(ds, model, best["params"], seed=seed)
        pipeline.fit(ds.X_train, ds.y_train)
        result.val_metrics = evaluate_on(pipeline, ds.X_val, ds.y_val)
        result.test_metrics = evaluate_on(pipeline, ds.X_test, ds.y_test)

    result.advisor_stats = dict(getattr(advisor, "stats", {}) or {})
    note = getattr(advisor, "status_note", None)
    result.advisor_note = note() if callable(note) else ""
    result.duration_s = round(time.perf_counter() - started, 2)

    try:
        store.save_study(result.to_study_doc())
    except Exception as exc:  # pragma: no cover
        log.warning("could not persist study %s: %s", study_id, exc)

    return result


def compare_strategies(
    *,
    strategies: list[str],
    dataset: str = "breast_cancer",
    model: str = "hist_gradient_boosting",
    n_trials: int = 15,
    seed: int | None = None,
    store: ExperimentStore | None = None,
    max_rows: int | None = DEFAULT_MAX_ROWS,
    progress: ProgressFn | None = None,
) -> dict[str, StudyResult]:
    """Run the same budget under several strategies on one shared data split.

    Sharing the loaded ``Dataset`` matters: identical splits are what make the
    "trials to reach the random-search best" comparison meaningful.
    """
    settings = get_settings()
    seed = settings.random_seed if seed is None else seed
    ds = load_dataset(dataset, seed=seed, max_rows=max_rows)
    store = store or get_store(settings)

    results: dict[str, StudyResult] = {}
    for strategy in strategies:
        results[strategy] = run_study(
            dataset=ds,
            model=model,
            strategy=strategy,
            n_trials=n_trials,
            seed=seed,
            store=store,
            settings=settings,
            tags=["comparison"],
            progress=progress,
        )
    return results
