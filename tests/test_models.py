"""Pipelines train, score sanely, and are reproducible."""

from __future__ import annotations

import pytest

from hyperpilot.models import (
    METRICS,
    build_pipeline,
    cross_validate_params,
    evaluate_on,
)
from hyperpilot.spaces import MODEL_NAMES


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_every_model_family_trains_and_scores(dataset, model_name):
    pipeline = build_pipeline(dataset, model_name, {}, seed=1)
    pipeline.fit(dataset.X_train, dataset.y_train)
    metrics = evaluate_on(pipeline, dataset.X_val, dataset.y_val)
    assert set(metrics) == set(METRICS)
    # A real signal dataset: anything at or below chance means we broke something.
    assert metrics["roc_auc"] > 0.8
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_pipeline_includes_preprocessing(dataset):
    pipeline = build_pipeline(dataset, "logistic_regression", {"C": 1.0})
    assert list(dict(pipeline.named_steps)) == ["pre", "model"]


def test_out_of_range_params_are_clipped_not_fatal(dataset):
    pipeline = build_pipeline(dataset, "random_forest", {"n_estimators": 10_000_000})
    assert pipeline.named_steps["model"].n_estimators == 700  # space upper bound


def test_cross_validation_reports_folds_and_timing(dataset):
    out = cross_validate_params(dataset, "logistic_regression", {"C": 1.0}, folds=3, seed=3)
    assert len(out["fold_scores"]) == 3
    assert 0.5 < out["score"] <= 1.0
    assert out["score_std"] >= 0.0
    assert out["duration_s"] >= 0.0


def test_cross_validation_is_reproducible(dataset):
    kwargs = dict(folds=3, seed=11)
    first = cross_validate_params(dataset, "logistic_regression", {"C": 0.5}, **kwargs)
    second = cross_validate_params(dataset, "logistic_regression", {"C": 0.5}, **kwargs)
    assert first["score"] == pytest.approx(second["score"])


# --------------------------------------------------------------------------
# Regression tests: mixed numeric/categorical input.
#
# These exist because every other test in this file runs on breast cancer,
# which has no categorical columns. That gap hid a bug where one-hot encoding
# produced a sparse matrix and HistGradientBoostingClassifier -- the default
# model family -- raised on it for every real dataset in the catalogue.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_every_model_family_handles_categorical_columns(mixed_dataset, model_name):
    out = cross_validate_params(mixed_dataset, model_name, {}, folds=2, seed=0)
    assert out["score"] > 0.6  # the synthetic signal is learnable


def test_preprocessor_output_is_dense(mixed_dataset):
    """HistGradientBoosting cannot accept sparse input, so nothing may emit it."""
    import scipy.sparse as sp

    from hyperpilot.models import build_preprocessor

    out = build_preprocessor(mixed_dataset).fit_transform(mixed_dataset.X_train)
    assert not sp.issparse(out)


def test_categorical_dtype_columns_survive_the_pipeline(mixed_dataset):
    """OpenML hands back pandas `category` dtype; it must not need converting."""
    assert str(mixed_dataset.X_train["colour"].dtype) == "category"
    pipeline = build_pipeline(mixed_dataset, "hist_gradient_boosting", {}, seed=0)
    pipeline.fit(mixed_dataset.X_train, mixed_dataset.y_train)
    metrics = evaluate_on(pipeline, mixed_dataset.X_test, mixed_dataset.y_test)
    assert metrics["roc_auc"] > 0.6


def test_unseen_category_at_predict_time_is_handled(mixed_dataset):
    """A category absent from training must not crash serving."""
    import pandas as pd

    pipeline = build_pipeline(mixed_dataset, "random_forest", {"n_estimators": 100}, seed=0)
    pipeline.fit(mixed_dataset.X_train, mixed_dataset.y_train)
    row = mixed_dataset.X_test.head(1).copy()
    row["colour"] = pd.Series(["chartreuse"], dtype="object")
    assert 0.0 <= float(pipeline.predict_proba(row)[0, 1]) <= 1.0
