"""The storage contract, exercised against the local backend."""

from __future__ import annotations

from hyperpilot.store import get_store
from hyperpilot.store.local import LocalStore


def _trial(n: int, study: str = "s1", score: float | None = 0.5, **extra):
    return {"study_id": study, "trial_number": n, "score": score, "model": "random_forest", **extra}


def test_trials_round_trip(store):
    store.save_trial(_trial(0))
    store.save_trial(_trial(1, score=0.9))
    trials = store.list_trials("s1")
    assert [t["trial_number"] for t in trials] == [0, 1]


def test_study_filter_is_applied(store):
    store.save_trial(_trial(0, study="a"))
    store.save_trial(_trial(0, study="b"))
    assert len(store.list_trials("a")) == 1
    assert len(store.list_trials()) == 2


def test_best_trial_ignores_failures(store):
    store.save_trial(_trial(0, score=0.7))
    store.save_trial(_trial(1, score=None))
    store.save_trial(_trial(2, score=0.9))
    assert store.best_trial("s1")["trial_number"] == 2


def test_best_trial_is_none_when_everything_failed(store):
    store.save_trial(_trial(0, score=None))
    assert store.best_trial("s1") is None


def test_saving_a_study_twice_replaces_it(store):
    store.save_study({"study_id": "s1", "created_at": "2026-01-01", "best_score": 0.1})
    store.save_study({"study_id": "s1", "created_at": "2026-01-02", "best_score": 0.9})
    studies = store.list_studies()
    assert len(studies) == 1
    assert studies[0]["best_score"] == 0.9


def test_studies_are_newest_first(store):
    store.save_study({"study_id": "old", "created_at": "2026-01-01"})
    store.save_study({"study_id": "new", "created_at": "2026-06-01"})
    assert [s["study_id"] for s in store.list_studies()] == ["new", "old"]


def test_text_search_matches_tags_and_notes(store):
    store.save_trial(_trial(0, tags=["midterm"], notes="first sweep"))
    store.save_trial(_trial(1, tags=["final"], notes="second sweep"))
    assert len(store.search_trials("midterm")) == 1
    assert len(store.search_trials("sweep")) == 2
    assert store.search_trials("") == []


def test_deployments_are_newest_first(store):
    store.save_deployment({"action": "promoted", "decided_at": "2026-01-01"})
    store.save_deployment({"action": "rejected", "decided_at": "2026-02-01"})
    assert store.list_deployments()[0]["action"] == "rejected"


def test_get_store_falls_back_to_local_without_a_uri():
    store = get_store()
    assert isinstance(store, LocalStore)
    assert store.backend == "local"


def test_corrupt_lines_do_not_break_reads(tmp_path):
    store = LocalStore(tmp_path)
    store.save_trial(_trial(0))
    (tmp_path / "trials.jsonl").open("a").write("{not json\n")
    assert len(store.list_trials()) == 1


def test_a_refused_cluster_is_recorded_not_just_swallowed(monkeypatch, tmp_path):
    """ "local" has two causes with opposite fixes. The UI has to tell them apart."""
    from dataclasses import replace

    from hyperpilot import store as store_mod
    from hyperpilot.config import Settings

    settings = replace(
        Settings(),
        mongodb_uri="mongodb+srv://nobody:nothing@nowhere.example/",
        local_store_dir=tmp_path,
    )

    class _Boom:
        def __init__(self, *a, **k):
            raise ConnectionError("connection refused")

    monkeypatch.setitem(
        __import__("sys").modules,
        "hyperpilot.store.mongo",
        type("m", (), {"MongoStore": _Boom}),
    )

    got = store_mod.get_store(settings)
    assert got.backend == "local"
    assert "connection refused" in (store_mod.last_mongo_error() or "")


def test_a_successful_connection_clears_the_recorded_error(monkeypatch, tmp_path):
    from dataclasses import replace

    from hyperpilot import store as store_mod
    from hyperpilot.config import Settings

    store_mod._LAST_MONGO_ERROR = "stale failure from earlier"

    settings = replace(Settings(), mongodb_uri="mongodb://fake/", local_store_dir=tmp_path)

    class _Fine:
        backend = "mongodb"

        def __init__(self, *a, **k):
            pass

        def ping(self):
            return None

    monkeypatch.setitem(
        __import__("sys").modules,
        "hyperpilot.store.mongo",
        type("m", (), {"MongoStore": _Fine}),
    )

    assert store_mod.get_store(settings).backend == "mongodb"
    assert store_mod.last_mongo_error() is None


def test_no_uri_records_no_error_at_all(monkeypatch, tmp_path):
    """Not configured is not a failure, and must not be reported as one."""
    from dataclasses import replace

    from hyperpilot import store as store_mod
    from hyperpilot.config import Settings

    store_mod._LAST_MONGO_ERROR = None
    settings = replace(Settings(), mongodb_uri=None, local_store_dir=tmp_path)

    assert store_mod.get_store(settings).backend == "local"
    assert store_mod.last_mongo_error() is None
