"""The serving API end to end: it must only ever serve what the gate approved.

These run against a real :class:`Registry`, a real dataset and a real fitted
pipeline, so they prove the whole stack is wired together. They are the slow
half of the serving tests.

``tests/test_api.py`` is the fast half: the same endpoints against a stub
registry, covering per-case HTTP behaviour and the pipeline cache without
training anything. The overlap is deliberate. Neither file replaces the
other, and deleting one because it "looks like a duplicate" loses either the
wiring proof or the edge cases.
"""

from __future__ import annotations

import pytest

from hyperpilot.registry import Registry

KEY = "breast_cancer__logistic_regression"


@pytest.fixture
def served(tmp_path, dataset, store, monkeypatch):
    """A TestClient over an API whose registry holds one promoted champion."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from hyperpilot.serve import api

    registry = Registry(tmp_path / "registry")
    registry.submit(dataset=dataset, model="logistic_regression", params={"C": 1.0}, store=store)
    monkeypatch.setattr(api, "_registry", registry)
    monkeypatch.setattr(api, "_cache", {})
    return TestClient(api.app), registry


def _rows(dataset, n=3):
    return dataset.X_test.head(n).to_dict(orient="records")


def test_health_lists_registered_keys(served):
    client, _ = served
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert KEY in body["registered_keys"]


def test_champions_reports_the_promoted_model(served):
    client, registry = served
    champions = client.get("/champions").json()
    assert [c["key"] for c in champions] == [KEY]
    assert champions[0]["version"] == registry.champion(KEY)["version"]
    assert 0.0 <= champions[0]["test_score"] <= 1.0


def test_predict_returns_one_probability_per_row(served, dataset):
    client, registry = served
    response = client.post("/predict", json={"key": KEY, "rows": _rows(dataset)})
    assert response.status_code == 200
    body = response.json()
    assert len(body["probabilities"]) == len(body["predictions"]) == 3
    assert all(0.0 <= p <= 1.0 for p in body["probabilities"])
    assert body["predictions"] == [int(p >= 0.5) for p in body["probabilities"]]
    assert body["version"] == registry.champion(KEY)["version"]


def test_threshold_controls_the_predicted_class(served, dataset):
    client, _ = served
    response = client.post("/predict", json={"key": KEY, "rows": _rows(dataset), "threshold": 0.0})
    assert response.json()["predictions"] == [1, 1, 1]


def test_unknown_key_is_a_404(served, dataset):
    client, _ = served
    response = client.post("/predict", json={"key": "nope__nothing", "rows": _rows(dataset)})
    assert response.status_code == 404


def test_empty_rows_is_a_400(served):
    client, _ = served
    assert client.post("/predict", json={"key": KEY, "rows": []}).status_code == 400


def test_out_of_range_threshold_is_rejected(served, dataset):
    client, _ = served
    response = client.post("/predict", json={"key": KEY, "rows": _rows(dataset), "threshold": 1.5})
    assert response.status_code == 422


def test_rows_missing_features_are_a_422_not_a_crash(served):
    client, _ = served
    response = client.post("/predict", json={"key": KEY, "rows": [{"not_a_feature": 1.0}]})
    assert response.status_code == 422
    assert "could not score rows" in response.json()["detail"]


def test_api_serves_the_new_champion_after_a_promotion(served, dataset, store):
    client, registry = served
    first = client.post("/predict", json={"key": KEY, "rows": _rows(dataset)}).json()["version"]
    forced = registry.submit(dataset=dataset, model="logistic_regression", params={"C": 1e-4}, store=store, force=True)
    assert forced.promoted
    second = client.post("/predict", json={"key": KEY, "rows": _rows(dataset)}).json()["version"]
    assert second == forced.version != first
