"""The storage contract shared by the MongoDB and local backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

TRIALS = "trials"
STUDIES = "studies"
DEPLOYMENTS = "deployments"
DATASETS = "datasets"

#: Largest uploaded table we are willing to keep, as CSV text. Mongo caps a
#: document at 16MB and this is a teaching app on free hosting, so the limit is
#: deliberately far below that: enough for a demo-scale table, not enough for
#: somebody to use the experiment store as file hosting.
MAX_STORED_CSV_BYTES = 4 * 1024 * 1024

#: How many uploaded tables the store keeps. Anyone who finds the public URL
#: can push a spreadsheet into this database, so the oldest are evicted rather
#: than left to grow without limit. A table a registry champion still depends
#: on is never evicted: deleting it would strand a model nobody could evaluate.
MAX_STORED_UPLOADS = 25


class ExperimentStore(ABC):
    """Append-only record of everything a study produced."""

    #: ``"mongodb"`` or ``"local"``; surfaced in the UI so graders can see which ran.
    backend: str = "unknown"

    @abstractmethod
    def save_study(self, study: dict[str, Any]) -> None:
        """Insert or replace a study document (keyed on ``study_id``)."""

    @abstractmethod
    def save_trial(self, trial: dict[str, Any]) -> None:
        """Append one trial record."""

    @abstractmethod
    def list_studies(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """Most recent studies first."""

    @abstractmethod
    def list_trials(self, study_id: str | None = None, *, limit: int = 1000) -> list[dict[str, Any]]:
        """Trials in insertion order, optionally filtered to one study."""

    @abstractmethod
    def save_deployment(self, record: dict[str, Any]) -> None:
        """Append one promote / reject / rollback decision."""

    @abstractmethod
    def list_deployments(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Most recent deployment decisions first."""

    @abstractmethod
    def search_trials(self, text: str, *, limit: int = 100) -> list[dict[str, Any]]:
        """Free-text search over study ids, models, datasets, tags and notes."""

    # -- uploaded datasets --------------------------------------------
    # An uploaded table has to outlive the browser session that produced it,
    # or the promotion gate stops meaning anything: a challenger submitted
    # next week could not be scored on the same held-out rows as the champion
    # it claims to beat. Persisting the table is what keeps "beats the
    # champion on unseen data" a true statement for uploads too.

    @abstractmethod
    def save_dataset(self, record: dict[str, Any]) -> None:
        """Insert or replace an uploaded dataset (keyed on ``dataset_id``)."""

    @abstractmethod
    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        """One uploaded dataset, or None if it was never stored."""

    @abstractmethod
    def list_datasets(self, *, limit: int = 50) -> list[dict[str, Any]]:
        """Most recently uploaded datasets first, without their CSV payload."""

    @abstractmethod
    def delete_dataset(self, dataset_id: str) -> bool:
        """Remove one stored upload. True if it was there."""

    # -- shared convenience -------------------------------------------
    def best_trial(self, study_id: str) -> dict[str, Any] | None:
        trials = [t for t in self.list_trials(study_id) if t.get("score") is not None]
        if not trials:
            return None
        return max(trials, key=lambda t: t["score"])

    def close(self) -> None:
        """Release any connection. No-op for backends that hold none."""
        return None
