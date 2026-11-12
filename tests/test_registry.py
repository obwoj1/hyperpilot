"""The promotion gate: the part that must not silently ship a worse model."""

from __future__ import annotations

import pytest

from hyperpilot.registry import Registry


@pytest.fixture
def registry(tmp_path):
    return Registry(tmp_path / "registry")


def _submit(registry, dataset, store, params, **kwargs):
    return registry.submit(dataset=dataset, model="logistic_regression", params=params, store=store, **kwargs)


def test_first_submission_becomes_the_baseline(registry, dataset, store):
    decision = _submit(registry, dataset, store, {"C": 1.0})
    assert decision.action == "promoted"
    assert "No champion" in decision.reason
    assert registry.champion("breast_cancer__logistic_regression") is not None


def test_a_worse_candidate_is_rejected_and_champion_survives(registry, dataset, store):
    good = _submit(registry, dataset, store, {"C": 1.0})
    champ_before = registry.champion("breast_cancer__logistic_regression")["version"]
    # A heavily over-regularized model: strictly worse on the validation split.
    bad = _submit(registry, dataset, store, {"C": 1e-4})
    assert bad.action == "rejected"
    assert "Regression gate" in bad.reason
    assert bad.candidate_score < good.candidate_score
    assert registry.champion("breast_cancer__logistic_regression")["version"] == champ_before


def test_rejected_candidates_are_still_archived(registry, dataset, store):
    _submit(registry, dataset, store, {"C": 1.0})
    rejected = _submit(registry, dataset, store, {"C": 1e-4})
    assert registry.load_pipeline("breast_cancer__logistic_regression", rejected.version) is not None


def test_force_overrides_the_gate(registry, dataset, store):
    _submit(registry, dataset, store, {"C": 1.0})
    forced = _submit(registry, dataset, store, {"C": 1e-4}, force=True)
    assert forced.action == "promoted"
    assert "Manual override" in forced.reason
    key = "breast_cancer__logistic_regression"
    assert registry.champion(key)["version"] == forced.version


def test_every_decision_is_written_to_the_store(registry, dataset, store):
    _submit(registry, dataset, store, {"C": 1.0})
    _submit(registry, dataset, store, {"C": 1e-4})
    actions = [d["action"] for d in store.list_deployments()]
    assert sorted(actions) == ["promoted", "rejected"]


def test_rollback_restores_the_previous_champion(registry, dataset, store):
    first = _submit(registry, dataset, store, {"C": 1.0})
    second = _submit(registry, dataset, store, {"C": 1e-4}, force=True)
    key = "breast_cancer__logistic_regression"
    assert registry.champion(key)["version"] == second.version

    decision = registry.rollback(key, store=store)
    assert decision.action == "rolled_back"
    assert registry.champion(key)["version"] == first.version


def test_rollback_needs_somewhere_to_roll_back_to(registry, dataset, store):
    _submit(registry, dataset, store, {"C": 1.0})
    with pytest.raises(ValueError, match="nothing to roll back"):
        registry.rollback("breast_cancer__logistic_regression", store=store)


def test_rollback_rejects_an_unknown_version(registry, dataset, store):
    _submit(registry, dataset, store, {"C": 1.0})
    with pytest.raises(ValueError, match="unknown version"):
        registry.rollback("breast_cancer__logistic_regression", to_version="v-nope", store=store)


def test_champion_pipeline_can_be_loaded_and_predicts(registry, dataset, store):
    _submit(registry, dataset, store, {"C": 1.0})
    pipeline = registry.load_pipeline("breast_cancer__logistic_regression")
    proba = pipeline.predict_proba(dataset.X_test.head(5))[:, 1]
    assert len(proba) == 5
    assert all(0.0 <= p <= 1.0 for p in proba)


def test_loading_without_a_champion_raises(registry):
    with pytest.raises(FileNotFoundError):
        registry.load_pipeline("nothing__here")
