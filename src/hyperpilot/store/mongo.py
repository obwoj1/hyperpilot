"""MongoDB Atlas backend.

Indexes created on first connect:

* ``trials``: compound ``(study_id, trial_number)`` for the leaderboard,
  descending ``score`` for "best so far", and a text index over
  ``study_id / model / dataset / strategy / tags / notes`` so the UI's search
  box is a real server-side query instead of a client-side scan.
* ``studies`` / ``deployments``: descending timestamps for the history views.
"""

from __future__ import annotations

from typing import Any

from .base import DATASETS, DEPLOYMENTS, STUDIES, TRIALS, ExperimentStore

_PROJECTION = {"_id": False}


def _tls_options(uri: str) -> dict[str, Any]:
    """Point pymongo at certifi's root certificates for Atlas connections.

    Atlas is TLS-only, and pymongo validates its certificate against the
    operating system's trust store. Python.org macOS builds ship without one,
    so a correct URI fails with ``CERTIFICATE_VERIFY_FAILED`` and the whole
    Mongo backend silently degrades to the local store. certifi is already an
    install of ``requests``; if it is somehow absent we return no options and
    let pymongo use the system store, which is right everywhere else.
    """
    if not uri.startswith(("mongodb+srv://", "mongodb://")):
        return {}
    if uri.startswith("mongodb://") and "tls=true" not in uri.lower() and "ssl=true" not in uri.lower():
        return {}
    try:
        import certifi
    except ImportError:
        return {}
    return {"tlsCAFile": certifi.where()}


class MongoStore(ExperimentStore):
    backend = "mongodb"

    def __init__(self, uri: str, database: str = "hyperpilot") -> None:
        from pymongo import MongoClient

        self.client: Any = MongoClient(uri, serverSelectionTimeoutMS=5000, appname="hyperpilot", **_tls_options(uri))
        self.db = self.client[database]
        self._ensure_indexes()

    def ping(self) -> None:
        self.client.admin.command("ping")

    def _ensure_indexes(self) -> None:
        from pymongo import ASCENDING, DESCENDING, TEXT

        trials = self.db[TRIALS]
        trials.create_index([("study_id", ASCENDING), ("trial_number", ASCENDING)], unique=True)
        trials.create_index([("score", DESCENDING)])
        trials.create_index(
            [
                ("study_id", TEXT),
                ("model", TEXT),
                ("dataset", TEXT),
                ("strategy", TEXT),
                ("tags", TEXT),
                ("notes", TEXT),
            ],
            name="trial_text_search",
        )
        self.db[STUDIES].create_index([("study_id", ASCENDING)], unique=True)
        self.db[STUDIES].create_index([("created_at", DESCENDING)])
        self.db[DEPLOYMENTS].create_index([("decided_at", DESCENDING)])
        self.db[DATASETS].create_index([("dataset_id", ASCENDING)], unique=True)
        self.db[DATASETS].create_index([("created_at", DESCENDING)])

    # -- contract -----------------------------------------------------
    def save_study(self, study: dict[str, Any]) -> None:
        self.db[STUDIES].replace_one({"study_id": study["study_id"]}, study, upsert=True)

    def save_trial(self, trial: dict[str, Any]) -> None:
        self.db[TRIALS].replace_one(
            {"study_id": trial["study_id"], "trial_number": trial["trial_number"]},
            trial,
            upsert=True,
        )

    def list_studies(self, *, limit: int = 50) -> list[dict[str, Any]]:
        cursor = self.db[STUDIES].find({}, _PROJECTION).sort("created_at", -1).limit(limit)
        return list(cursor)

    def list_trials(self, study_id: str | None = None, *, limit: int = 1000) -> list[dict[str, Any]]:
        query = {} if study_id is None else {"study_id": study_id}
        cursor = self.db[TRIALS].find(query, _PROJECTION).sort("trial_number", 1).limit(limit)
        return list(cursor)

    def save_deployment(self, record: dict[str, Any]) -> None:
        self.db[DEPLOYMENTS].insert_one(dict(record))

    def list_deployments(self, *, limit: int = 100) -> list[dict[str, Any]]:
        cursor = self.db[DEPLOYMENTS].find({}, _PROJECTION).sort("decided_at", -1).limit(limit)
        return list(cursor)

    def search_trials(self, text: str, *, limit: int = 100) -> list[dict[str, Any]]:
        if not text.strip():
            return []
        cursor = self.db[TRIALS].find({"$text": {"$search": text}}, _PROJECTION).limit(limit)
        return list(cursor)

    # -- uploaded datasets --------------------------------------------
    def save_dataset(self, record: dict[str, Any]) -> None:
        self.db[DATASETS].replace_one({"dataset_id": record["dataset_id"]}, record, upsert=True)

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        return self.db[DATASETS].find_one({"dataset_id": dataset_id}, _PROJECTION)

    def list_datasets(self, *, limit: int = 50) -> list[dict[str, Any]]:
        # ``csv`` is excluded server-side: a listing of twenty uploads would
        # otherwise drag megabytes of table text across the wire to fill a
        # dropdown with labels.
        projection = {**_PROJECTION, "csv": False}
        cursor = self.db[DATASETS].find({}, projection).sort("created_at", -1).limit(limit)
        return list(cursor)

    def delete_dataset(self, dataset_id: str) -> bool:
        return self.db[DATASETS].delete_one({"dataset_id": dataset_id}).deleted_count > 0

    def close(self) -> None:
        self.client.close()
