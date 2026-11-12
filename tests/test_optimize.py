"""End-to-end studies on the small offline dataset."""

from __future__ import annotations

import pytest

from hyperpilot.optimize import compare_strategies, run_study


@pytest.fixture(scope="module")
def result(request):
    from hyperpilot.data import load_dataset
    from hyperpilot.store.local import LocalStore

    tmp = request.config._tmp_path_factory.mktemp("study")
    return run_study(
        dataset=load_dataset("breast_cancer", seed=472),
        model="logistic_regression",
        strategy="random",
        n_trials=5,
        folds=2,
        seed=472,
        store=LocalStore(tmp),
    )


def test_study_runs_the_requested_budget(result):
    assert len(result.trials) == 5
    assert all(t["study_id"] == result.study_id for t in result.trials)


def test_study_reports_a_winner_with_holdout_metrics(result):
    assert result.best_trial is not None
    assert result.best_score > 0.8
    assert result.val_metrics["roc_auc"] > 0.8
    assert result.test_metrics["roc_auc"] > 0.8


def test_best_trial_is_actually_the_best(result):
    scores = [t["score"] for t in result.trials if t["score"] is not None]
    assert result.best_score == max(scores)


def test_score_curve_is_monotonic(result):
    curve = result.score_curve()
    assert len(curve) == 5
    assert all(b >= a for a, b in zip(curve, curve[1:], strict=False))


def test_trials_to_target_finds_the_crossing_point(result):
    assert result.trials_to_target(result.best_score) is not None
    assert result.trials_to_target(1.1) is None


def test_study_document_is_persistable(result):
    doc = result.to_study_doc()
    assert "trials" not in doc  # trials live in their own collection
    assert doc["best_score"] == result.best_score
    assert doc["primary_metric"] == "roc_auc"


def test_trials_are_persisted_to_the_store(tmp_path, dataset):
    from hyperpilot.store.local import LocalStore

    store = LocalStore(tmp_path)
    result = run_study(
        dataset=dataset,
        model="logistic_regression",
        strategy="random",
        n_trials=3,
        folds=2,
        store=store,
    )
    assert len(store.list_trials(result.study_id)) == 3
    assert len(store.list_studies()) == 1


def test_progress_callback_fires_once_per_trial(tmp_path, dataset):
    from hyperpilot.store.local import LocalStore

    seen = []
    run_study(
        dataset=dataset,
        model="logistic_regression",
        strategy="random",
        n_trials=3,
        folds=2,
        store=LocalStore(tmp_path),
        progress=seen.append,
    )
    assert [t["trial_number"] for t in seen] == [0, 1, 2]


def test_comparison_shares_one_split_across_strategies(tmp_path):
    from hyperpilot.store.local import LocalStore

    results = compare_strategies(
        strategies=["random", "optuna"],
        dataset="breast_cancer",
        model="logistic_regression",
        n_trials=3,
        store=LocalStore(tmp_path),
    )
    assert set(results) == {"random", "optuna"}
    summaries = [r.dataset_summary for r in results.values()]
    assert summaries[0] == summaries[1]
