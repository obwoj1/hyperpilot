"""Prediction API over the registered champion.

Run it with::

    uvicorn hyperpilot.serve.api:app --reload

Kept intentionally thin: the pipeline loaded from the registry already contains
preprocessing, so this module does no feature engineering of its own. Any skew
between training and serving would have to be a bug in the pipeline itself.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..config import get_settings
from ..models import PRIMARY_METRIC
from ..registry import Registry

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise ImportError("the serving API needs `pip install fastapi uvicorn`") from exc


class PredictRequest(BaseModel):
    key: str = Field(..., description="registry key, e.g. adult__hist_gradient_boosting")
    rows: list[dict[str, Any]] = Field(..., description="one dict of raw features per row")
    threshold: float = Field(0.5, ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    key: str
    version: str
    threshold: float
    probabilities: list[float]
    predictions: list[int]


app = FastAPI(
    title="HyperPilot serving API",
    version="0.1.0",
    description="Serves whichever model version the promotion gate last approved.",
)
_registry = Registry(settings=get_settings())
_cache: dict[str, Any] = {}


def _load(key: str):
    champ = _registry.champion(key)
    if champ is None:
        raise HTTPException(status_code=404, detail=f"no champion registered for {key!r}")
    version = champ["version"]
    if _cache.get("key") != key or _cache.get("version") != version:
        _cache.update({"key": key, "version": version, "pipeline": _registry.load_pipeline(key)})
    return _cache["pipeline"], champ


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "registered_keys": _registry.keys()}


@app.get("/champions")
def champions() -> list[dict[str, Any]]:
    out = []
    for key in _registry.keys():
        champ = _registry.champion(key)
        if champ is None:
            continue
        out.append(
            {
                "key": key,
                "version": champ["version"],
                "model": champ["model"],
                "dataset": champ["dataset"],
                "metric": PRIMARY_METRIC,
                "val_score": champ.get("val_metrics", {}).get(PRIMARY_METRIC),
                "test_score": champ.get("test_metrics", {}).get(PRIMARY_METRIC),
                "registered_at": champ.get("registered_at"),
            }
        )
    return out


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    if not request.rows:
        raise HTTPException(status_code=400, detail="rows must not be empty")
    pipeline, champ = _load(request.key)
    frame = pd.DataFrame(request.rows)
    try:
        proba = pipeline.predict_proba(frame)[:, 1]
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"could not score rows: {exc}") from exc
    return PredictResponse(
        key=request.key,
        version=champ["version"],
        threshold=request.threshold,
        probabilities=[float(p) for p in proba],
        predictions=[int(p >= request.threshold) for p in proba],
    )
