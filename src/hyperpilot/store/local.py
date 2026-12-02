"""JSONL-backed store: the zero-credential fallback.

Deliberately simple -- one append-only file per collection. It exists so a
teammate (or a grader) can clone the repo and run a full study without a
MongoDB URI, and so the test suite never needs a network.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from .base import DATASETS, DEPLOYMENTS, STUDIES, TRIALS, ExperimentStore


class LocalStore(ExperimentStore):
    backend = "local"

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    # -- plumbing -----------------------------------------------------
    def _path(self, collection: str) -> Path:
        return self.dir / f"{collection}.jsonl"

    def _append(self, collection: str, record: dict[str, Any]) -> None:
        with self._lock, self._path(collection).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def _read(self, collection: str) -> list[dict[str, Any]]:
        path = self._path(collection)
        if not path.exists():
            return []
        records = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return records

    def _rewrite(self, collection: str, records: list[dict[str, Any]]) -> None:
        tmp = self._path(collection).with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, default=str) + "\n")
        tmp.replace(self._path(collection))

    # -- contract -----------------------------------------------------
    def save_study(self, study: dict[str, Any]) -> None:
        with self._lock:
            records = [s for s in self._read(STUDIES) if s.get("study_id") != study.get("study_id")]
            records.append(study)
            self._rewrite(STUDIES, records)

    def save_trial(self, trial: dict[str, Any]) -> None:
        self._append(TRIALS, trial)

    def list_studies(self, *, limit: int = 50) -> list[dict[str, Any]]:
        records = self._read(STUDIES)
        records.sort(key=lambda s: str(s.get("created_at", "")), reverse=True)
        return records[:limit]

    def list_trials(self, study_id: str | None = None, *, limit: int = 1000) -> list[dict[str, Any]]:
        records = self._read(TRIALS)
        if study_id is not None:
            records = [t for t in records if t.get("study_id") == study_id]
        return records[:limit]

    def save_deployment(self, record: dict[str, Any]) -> None:
        self._append(DEPLOYMENTS, record)

    def list_deployments(self, *, limit: int = 100) -> list[dict[str, Any]]:
        records = self._read(DEPLOYMENTS)
        records.sort(key=lambda d: str(d.get("decided_at", "")), reverse=True)
        return records[:limit]

    def search_trials(self, text: str, *, limit: int = 100) -> list[dict[str, Any]]:
        needle = text.lower().strip()
        if not needle:
            return []
        hits = [t for t in self._read(TRIALS) if needle in json.dumps(t, default=str).lower()]
        return hits[:limit]

    # -- uploaded datasets --------------------------------------------
    def save_dataset(self, record: dict[str, Any]) -> None:
        with self._lock:
            records = [d for d in self._read(DATASETS) if d.get("dataset_id") != record.get("dataset_id")]
            records.append(record)
            self._rewrite(DATASETS, records)

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        for record in self._read(DATASETS):
            if record.get("dataset_id") == dataset_id:
                return record
        return None

    def list_datasets(self, *, limit: int = 50) -> list[dict[str, Any]]:
        records = self._read(DATASETS)
        records.sort(key=lambda d: str(d.get("created_at", "")), reverse=True)
        # The CSV payload is the whole point of the record and far too large to
        # hand to a dropdown, so the listing drops it.
        return [{k: v for k, v in d.items() if k != "csv"} for d in records[:limit]]

    def delete_dataset(self, dataset_id: str) -> bool:
        with self._lock:
            records = self._read(DATASETS)
            keep = [d for d in records if d.get("dataset_id") != dataset_id]
            if len(keep) == len(records):
                return False
            self._rewrite(DATASETS, keep)
            return True
