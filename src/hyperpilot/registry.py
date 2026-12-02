"""Model registry with a gated promotion step and one-command rollback.

The rule is boring on purpose: a candidate only becomes champion if it beats
the current champion on the *validation* split by at least
``HYPERPILOT_PROMOTION_MARGIN``. Everything -- promotions, rejections and
rollbacks -- is appended to the ``deployments`` collection, so "why is this
model in production?" always has an answer with a timestamp on it.

The validation split drives the decision and the test split is only ever read
for reporting, which keeps the final test number an honest estimate.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from .config import Settings, get_settings
from .data import Dataset, load_dataset
from .models import PRIMARY_METRIC, build_pipeline, evaluate_on
from .store import ExperimentStore, get_store

log = logging.getLogger(__name__)

CHAMPION_FILE = "champion.json"
HISTORY_FILE = "history.jsonl"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Decision:
    """The outcome of a promotion attempt."""

    action: str  # "promoted" | "rejected" | "rolled_back"
    reason: str
    key: str
    version: str | None = None
    candidate_score: float | None = None
    champion_score: float | None = None
    margin_required: float = 0.0
    metric: str = PRIMARY_METRIC
    candidate_metrics: dict[str, float] | None = None
    champion_metrics: dict[str, float] | None = None
    study_id: str | None = None
    decided_at: str = ""

    def __post_init__(self) -> None:
        if not self.decided_at:
            self.decided_at = _now()

    @property
    def promoted(self) -> bool:
        return self.action == "promoted"

    def as_record(self) -> dict[str, Any]:
        return asdict(self)


class Registry:
    """Filesystem-backed registry of fitted pipelines."""

    def __init__(self, root: str | Path | None = None, *, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.root = Path(root or self.settings.registry_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    # -- layout -------------------------------------------------------
    @staticmethod
    def key_for(dataset: str, model: str) -> str:
        return f"{dataset}__{model}"

    def _dir(self, key: str) -> Path:
        path = self.root / key
        (path / "versions").mkdir(parents=True, exist_ok=True)
        return path

    def _champion_path(self, key: str) -> Path:
        return self._dir(key) / CHAMPION_FILE

    def _history_path(self, key: str) -> Path:
        return self._dir(key) / HISTORY_FILE

    # -- reads --------------------------------------------------------
    def champion(self, key: str) -> dict[str, Any] | None:
        path = self._champion_path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def history(self, key: str) -> list[dict[str, Any]]:
        path = self._history_path(key)
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    def keys(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def load_pipeline(self, key: str, version: str | None = None):
        """Load the champion pipeline (or a specific version) from disk."""
        if version is None:
            champ = self.champion(key)
            if champ is None:
                raise FileNotFoundError(f"no champion registered for {key!r}")
            version = champ["version"]
        path = self._dir(key) / "versions" / f"{version}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"no artifact for {key}/{version}")
        return joblib.load(path)

    # -- writes -------------------------------------------------------
    def _write_version(self, key: str, version: str, pipeline, meta: dict[str, Any]) -> None:
        versions = self._dir(key) / "versions"
        joblib.dump(pipeline, versions / f"{version}.joblib")
        (versions / f"{version}.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        with self._history_path(key).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(meta, default=str) + "\n")

    def _set_champion(self, key: str, meta: dict[str, Any]) -> None:
        self._champion_path(key).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    # -- the gate -----------------------------------------------------
    def submit(
        self,
        *,
        dataset: Dataset | str,
        model: str,
        params: dict[str, Any],
        study_id: str | None = None,
        seed: int | None = None,
        store: ExperimentStore | None = None,
        force: bool = False,
    ) -> Decision:
        """Fit a candidate, compare it to the champion and decide.

        ``force=True`` promotes regardless of the gate (used for the very first
        model, and available in the UI as an explicit manual override).
        """
        seed = self.settings.random_seed if seed is None else seed
        # Store first: an uploaded dataset is resolved *out of* the store, so
        # it has to exist before the dataset is loaded.
        store = store or get_store(self.settings)
        ds = dataset if isinstance(dataset, Dataset) else load_dataset(dataset, seed=seed, store=store)
        key = self.key_for(ds.name, model)

        pipeline = build_pipeline(ds, model, params, seed=seed)
        pipeline.fit(ds.X_train, ds.y_train)
        val_metrics = evaluate_on(pipeline, ds.X_val, ds.y_val)
        test_metrics = evaluate_on(pipeline, ds.X_test, ds.y_test)
        candidate_score = val_metrics[PRIMARY_METRIC]

        champ = self.champion(key)
        champion_score = None if champ is None else champ.get("val_metrics", {}).get(PRIMARY_METRIC)
        margin = self.settings.promotion_margin

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        version, n = f"v{stamp}", 1
        # Two submissions inside one second must not share a version: the second
        # would overwrite the first one's artifact, including a live champion's.
        while (self._dir(key) / "versions" / f"{version}.joblib").exists():
            n += 1
            version = f"v{stamp}-{n}"
        meta = {
            "key": key,
            "version": version,
            "dataset": ds.name,
            "model": model,
            "params": params,
            "study_id": study_id,
            "seed": seed,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "metric": PRIMARY_METRIC,
            "registered_at": _now(),
        }

        if champ is None:
            decision = Decision(
                action="promoted",
                reason="No champion registered yet; candidate becomes the baseline.",
                key=key,
                version=version,
                candidate_score=candidate_score,
                champion_score=None,
                margin_required=margin,
                candidate_metrics=val_metrics,
                study_id=study_id,
            )
        elif force:
            decision = Decision(
                action="promoted",
                reason="Manual override: promoted without passing the performance gate.",
                key=key,
                version=version,
                candidate_score=candidate_score,
                champion_score=champion_score,
                margin_required=margin,
                candidate_metrics=val_metrics,
                champion_metrics=champ.get("val_metrics"),
                study_id=study_id,
            )
        elif candidate_score >= (champion_score or 0.0) + margin:
            decision = Decision(
                action="promoted",
                reason=(
                    f"Candidate {PRIMARY_METRIC} {candidate_score:.4f} beats champion "
                    f"{champion_score:.4f} by at least the {margin:.4f} margin."
                ),
                key=key,
                version=version,
                candidate_score=candidate_score,
                champion_score=champion_score,
                margin_required=margin,
                candidate_metrics=val_metrics,
                champion_metrics=champ.get("val_metrics"),
                study_id=study_id,
            )
        else:
            decision = Decision(
                action="rejected",
                reason=(
                    f"Regression gate: candidate {PRIMARY_METRIC} {candidate_score:.4f} does not beat "
                    f"champion {champion_score:.4f} by the required {margin:.4f} margin. "
                    f"Champion {champ['version']} stays live."
                ),
                key=key,
                version=version,
                candidate_score=candidate_score,
                champion_score=champion_score,
                margin_required=margin,
                candidate_metrics=val_metrics,
                champion_metrics=champ.get("val_metrics"),
                study_id=study_id,
            )

        # Candidates are archived either way, so a rejected model can still be
        # inspected (and rolled forward to later by hand).
        meta["decision"] = decision.action
        self._write_version(key, version, pipeline, meta)
        if decision.promoted:
            self._set_champion(key, meta)

        try:
            store.save_deployment(decision.as_record())
        except Exception as exc:  # pragma: no cover
            log.warning("could not persist deployment decision: %s", exc)
        return decision

    def rollback(
        self,
        key: str,
        *,
        to_version: str | None = None,
        store: ExperimentStore | None = None,
        reason: str = "Manual rollback.",
    ) -> Decision:
        """Point the champion at an earlier promoted version."""
        store = store or get_store(self.settings)
        promoted = [h for h in self.history(key) if h.get("decision") == "promoted"]
        if len(promoted) < 2 and to_version is None:
            raise ValueError(f"{key}: nothing to roll back to (need a previous promoted version)")

        if to_version is None:
            target = promoted[-2]
        else:
            matches = [h for h in self.history(key) if h.get("version") == to_version]
            if not matches:
                raise ValueError(f"{key}: unknown version {to_version!r}")
            target = matches[-1]

        current = self.champion(key)
        self._set_champion(key, target)
        decision = Decision(
            action="rolled_back",
            reason=reason,
            key=key,
            version=target["version"],
            candidate_score=target.get("val_metrics", {}).get(PRIMARY_METRIC),
            champion_score=(current or {}).get("val_metrics", {}).get(PRIMARY_METRIC),
            candidate_metrics=target.get("val_metrics"),
            champion_metrics=(current or {}).get("val_metrics"),
            study_id=target.get("study_id"),
        )
        try:
            store.save_deployment(decision.as_record())
        except Exception as exc:  # pragma: no cover
            log.warning("could not persist rollback decision: %s", exc)
        return decision
