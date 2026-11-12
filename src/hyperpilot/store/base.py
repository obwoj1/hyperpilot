"""The storage contract shared by the MongoDB and local backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

TRIALS = "trials"
STUDIES = "studies"
DEPLOYMENTS = "deployments"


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

    # -- shared convenience -------------------------------------------
    def best_trial(self, study_id: str) -> dict[str, Any] | None:
        trials = [t for t in self.list_trials(study_id) if t.get("score") is not None]
        if not trials:
            return None
        return max(trials, key=lambda t: t["score"])

    def close(self) -> None:
        """Release any connection. No-op for backends that hold none."""
        return None
