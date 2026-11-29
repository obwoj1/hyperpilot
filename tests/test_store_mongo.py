"""MongoStore behaviour, run against mongomock so no cluster or credentials are needed.

mongomock does not implement the ``$text`` operator, so server-side text search is the one
thing that still needs a real Atlas cluster to verify.
"""

from __future__ import annotations

import pytest

from hyperpilot.config import Settings
from hyperpilot.store import get_store
from hyperpilot.store.local import LocalStore


def _trial(n: int, study: str = "s1", score: float | None = 0.5, **extra):
    return {"study_id": study, "trial_number": n, "score": score, "model": "random_forest", **extra}


@pytest.fixture
def mongo_store(monkeypatch, tmp_path):
    mongomock = pytest.importorskip("mongomock")
    import pymongo

    monkeypatch.setattr(pymongo, "MongoClient", mongomock.MongoClient)
    from hyperpilot.store.mongo import MongoStore

    return MongoStore("mongodb://localhost:27017", database=f"test_{tmp_path.name}")


def test_trials_come_back_ordered_by_trial_number(mongo_store):
    mongo_store.save_trial(_trial(1, score=0.9))
    mongo_store.save_trial(_trial(0))
    assert [t["trial_number"] for t in mongo_store.list_trials("s1")] == [0, 1]


def test_saving_the_same_trial_twice_replaces_it(mongo_store):
    mongo_store.save_trial(_trial(0, score=0.5))
    mongo_store.save_trial(_trial(0, score=0.8))
    trials = mongo_store.list_trials("s1")
    assert len(trials) == 1
    assert trials[0]["score"] == 0.8


def test_study_filter_is_applied(mongo_store):
    mongo_store.save_trial(_trial(0, study="a"))
    mongo_store.save_trial(_trial(0, study="b"))
    assert len(mongo_store.list_trials("a")) == 1
    assert len(mongo_store.list_trials()) == 2


def test_best_trial_ignores_failures(mongo_store):
    mongo_store.save_trial(_trial(0, score=0.7))
    mongo_store.save_trial(_trial(1, score=None))
    mongo_store.save_trial(_trial(2, score=0.9))
    assert mongo_store.best_trial("s1")["trial_number"] == 2


def test_saving_a_study_twice_replaces_it(mongo_store):
    mongo_store.save_study({"study_id": "s1", "created_at": "2026-01-01", "best_score": 0.1})
    mongo_store.save_study({"study_id": "s1", "created_at": "2026-01-02", "best_score": 0.9})
    studies = mongo_store.list_studies()
    assert len(studies) == 1
    assert studies[0]["best_score"] == 0.9


def test_studies_and_deployments_are_newest_first(mongo_store):
    mongo_store.save_study({"study_id": "old", "created_at": "2026-01-01"})
    mongo_store.save_study({"study_id": "new", "created_at": "2026-06-01"})
    mongo_store.save_deployment({"action": "promoted", "decided_at": "2026-01-01"})
    mongo_store.save_deployment({"action": "rejected", "decided_at": "2026-02-01"})
    assert [s["study_id"] for s in mongo_store.list_studies()] == ["new", "old"]
    assert mongo_store.list_deployments()[0]["action"] == "rejected"


def test_records_never_leak_mongo_ids(mongo_store):
    """The UI serialises these records, and a raw ObjectId would break that."""
    mongo_store.save_trial(_trial(0))
    mongo_store.save_study({"study_id": "s1", "created_at": "2026-01-01"})
    mongo_store.save_deployment({"action": "promoted", "decided_at": "2026-01-01"})
    for record in (*mongo_store.list_trials(), *mongo_store.list_studies(), *mongo_store.list_deployments()):
        assert "_id" not in record


def test_saving_does_not_mutate_the_callers_record(mongo_store):
    record = {"action": "promoted", "decided_at": "2026-01-01"}
    mongo_store.save_deployment(record)
    assert record == {"action": "promoted", "decided_at": "2026-01-01"}


def test_blank_search_returns_nothing_without_querying(mongo_store):
    mongo_store.save_trial(_trial(0, notes="first sweep"))
    assert mongo_store.search_trials("   ") == []


def test_get_store_uses_mongo_when_a_uri_is_set(monkeypatch):
    mongomock = pytest.importorskip("mongomock")
    import pymongo

    monkeypatch.setattr(pymongo, "MongoClient", mongomock.MongoClient)
    store = get_store(Settings(mongodb_uri="mongodb://localhost:27017"))
    assert store.backend == "mongodb"


def test_get_store_falls_back_to_local_when_mongo_is_unreachable(monkeypatch):
    import pymongo

    def unreachable(*args, **kwargs):
        raise ConnectionError("cluster unreachable")

    monkeypatch.setattr(pymongo, "MongoClient", unreachable)
    store = get_store(Settings(mongodb_uri="mongodb://localhost:27017"))
    assert isinstance(store, LocalStore)
