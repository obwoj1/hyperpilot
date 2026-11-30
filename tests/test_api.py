"""The serving API in isolation (``src/hyperpilot/serve/api.py``).

A stub registry and a stub pipeline stand in for the real ones, so these
pin down what each endpoint does with a given input -- status codes, the
threshold rule, a champion that is ``None``, a pipeline that raises, and
that the pipeline is cached until the version changes -- without fitting a
model. They are the fast half of the serving tests.

``tests/test_serve.py`` is the slow half: the same endpoints against a real
registry and a real dataset, proving the stack is actually wired together.
The overlap is deliberate; see that file's note.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from hyperpilot.models import PRIMARY_METRIC  # noqa: E402
from hyperpilot.serve import api  # noqa: E402


class FakePipeline:
    """Minimal stub returning deterministic probabilities."""

    def __init__(self, probs: list[float], *, fail: bool = False) -> None:
        self._probs = probs
        self._fail = fail

    def predict_proba(self, frame: Any) -> np.ndarray:
        if self._fail:
            raise ValueError("missing required feature column")
        p1 = np.array(self._probs[: len(frame)], dtype=float)
        return np.column_stack([1.0 - p1, p1])


class FakeRegistry:
    """In-memory stub for Registry so API tests stay isolated."""

    def __init__(
        self,
        champions: dict[str, dict[str, Any] | None],
        pipelines: dict[str, FakePipeline],
    ) -> None:
        self._champions = champions
        self._pipelines = pipelines
        self.load_calls = 0

    def keys(self) -> list[str]:
        return list(self._champions.keys())

    def champion(self, key: str) -> dict[str, Any] | None:
        return self._champions.get(key)

    def load_pipeline(self, key: str) -> FakePipeline:
        self.load_calls += 1
        return self._pipelines[key]


@pytest.fixture()
def fake_registry() -> FakeRegistry:
    champ = {
        "version": "v1",
        "model": "hist_gradient_boosting",
        "dataset": "kc1",
        "val_metrics": {PRIMARY_METRIC: 0.81},
        "test_metrics": {PRIMARY_METRIC: 0.80},
        "registered_at": "2026-11-28T00:00:00Z",
    }
    return FakeRegistry(
        champions={
            "kc1__hist_gradient_boosting": champ,
            "empty__key": None,
        },
        pipelines={
            "kc1__hist_gradient_boosting": FakePipeline([0.2, 0.75, 0.9]),
        },
    )


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch, fake_registry: FakeRegistry) -> TestClient:
    api._cache.clear()
    monkeypatch.setattr(api, "_registry", fake_registry)
    return TestClient(api.app)


def test_health_returns_ok_and_keys(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "kc1__hist_gradient_boosting" in body["registered_keys"]


def test_champions_skips_none_and_returns_metadata(client: TestClient) -> None:
    resp = client.get("/champions")
    assert resp.status_code == 200
    items = resp.json()
    assert len(items) == 1
    assert items[0]["key"] == "kc1__hist_gradient_boosting"
    assert items[0]["version"] == "v1"
    assert items[0]["metric"] == PRIMARY_METRIC
    assert items[0]["val_score"] == 0.81
    assert items[0]["test_score"] == 0.80


def test_predict_success_default_threshold(client: TestClient) -> None:
    payload = {
        "key": "kc1__hist_gradient_boosting",
        "rows": [{"f1": 1}, {"f1": 2}, {"f1": 3}],
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["key"] == "kc1__hist_gradient_boosting"
    assert body["version"] == "v1"
    assert body["threshold"] == 0.5
    assert body["probabilities"] == pytest.approx([0.2, 0.75, 0.9])
    assert body["predictions"] == [0, 1, 1]


def test_predict_custom_threshold(client: TestClient) -> None:
    payload = {
        "key": "kc1__hist_gradient_boosting",
        "rows": [{"f1": 1}, {"f1": 2}, {"f1": 3}],
        "threshold": 0.8,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    assert resp.json()["predictions"] == [0, 0, 1]


def test_predict_empty_rows_returns_400(client: TestClient) -> None:
    payload = {"key": "kc1__hist_gradient_boosting", "rows": []}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"].lower()


def test_predict_unknown_key_returns_404(client: TestClient) -> None:
    payload = {"key": "does_not_exist", "rows": [{"f1": 1}]}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 404


def test_predict_scoring_error_returns_422(client: TestClient, fake_registry: FakeRegistry) -> None:
    fake_registry._pipelines["kc1__hist_gradient_boosting"] = FakePipeline([], fail=True)
    payload = {"key": "kc1__hist_gradient_boosting", "rows": [{"bad_col": 1}]}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
    assert "could not score rows" in resp.json()["detail"]


def test_predict_invalid_threshold_returns_422(client: TestClient) -> None:
    payload = {
        "key": "kc1__hist_gradient_boosting",
        "rows": [{"f1": 1}],
        "threshold": 1.5,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_caches_pipeline_until_version_changes(client: TestClient, fake_registry: FakeRegistry) -> None:
    payload = {"key": "kc1__hist_gradient_boosting", "rows": [{"f1": 1}]}

    assert client.post("/predict", json=payload).status_code == 200
    assert client.post("/predict", json=payload).status_code == 200
    assert fake_registry.load_calls == 1

    # Simulate a new champion version getting promoted
    fake_registry._champions["kc1__hist_gradient_boosting"]["version"] = "v2"
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    assert resp.json()["version"] == "v2"
    assert fake_registry.load_calls == 2
