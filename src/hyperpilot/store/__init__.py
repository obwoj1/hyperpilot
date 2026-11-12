"""Experiment persistence: MongoDB when configured, local JSONL otherwise.

Both backends implement :class:`~hyperpilot.store.base.ExperimentStore`, so the
optimizer, the UI and the registry never know which one they are talking to.
That keeps the project runnable on a laptop with zero credentials while still
using a real Atlas cluster in the graded deployment.
"""

from __future__ import annotations

import logging

from ..config import Settings, get_settings
from .base import ExperimentStore
from .local import LocalStore

log = logging.getLogger(__name__)

__all__ = ["ExperimentStore", "LocalStore", "get_store"]


def get_store(settings: Settings | None = None, *, force_local: bool = False) -> ExperimentStore:
    """Return the best available store, degrading to local on any failure."""
    settings = settings or get_settings()

    if force_local or not settings.use_mongo:
        return LocalStore(settings.local_store_dir)

    try:
        from .mongo import MongoStore

        store = MongoStore(settings.mongodb_uri, settings.mongodb_db)
        store.ping()
        return store
    except Exception as exc:  # pragma: no cover - needs a live cluster
        log.warning("MongoDB unavailable (%s); falling back to local JSONL store", exc)
        return LocalStore(settings.local_store_dir)
