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
