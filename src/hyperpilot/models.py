"""Estimator construction and evaluation.

Every candidate is a full ``Pipeline`` (preprocessing + estimator), so the
numbers a trial reports are the numbers the deployed artifact reproduces --
no train/serve skew from preprocessing done in a notebook.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from .data import Dataset
from .spaces import MODEL_NAMES, coerce_params, get_space

METRICS = ("roc_auc", "accuracy", "f1", "log_loss")
PRIMARY_METRIC = "roc_auc"


def build_preprocessor(dataset: Dataset):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            # sparse_output=False is required: HistGradientBoostingClassifier
            # rejects sparse input, and one-hot encoding is the only step that
            # would produce it. Without this, every model family works on
            # all-numeric data and the boosting one dies the moment a dataset
            # has a categorical column.
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, dataset.numeric_cols),
            ("cat", categorical, dataset.categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_estimator(model_name: str, params: dict[str, Any], *, seed: int = 472):
    """Instantiate a bare estimator from a (already coerced) param dict."""
    if model_name not in MODEL_NAMES:
        raise KeyError(f"unknown model {model_name!r}; choose from {MODEL_NAMES}")

    params = dict(params)

    if model_name == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        solver = params.pop("solver", "lbfgs")
        return LogisticRegression(max_iter=2000, solver=solver, random_state=seed, **params)

    if model_name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(random_state=seed, n_jobs=-1, **params)

    if model_name == "extra_trees":
        from sklearn.ensemble import ExtraTreesClassifier

        return ExtraTreesClassifier(random_state=seed, n_jobs=-1, **params)

    if model_name == "mlp":
        from sklearn.neural_network import MLPClassifier

        # The space tunes one width, not a tuple: a structure of arbitrary
        # depth is not something a search space of plain scalars can express,
        # and not something an advisor could reason about from the prompt.
        width = int(params.pop("hidden_layer_size", 64))
        return MLPClassifier(
            hidden_layer_sizes=(width,),
            max_iter=400,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=seed,
            **params,
        )

    if model_name == "svm":
        from sklearn.svm import SVC

        # probability=True is required: the objective is ROC-AUC, which needs
        # scores rather than labels. It fits an internal calibration, so this
        # is the slowest family in the catalogue by some margin.
        return SVC(probability=True, cache_size=500, random_state=seed, **params)

    if model_name == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(random_state=seed, **params)

    # Reachable only if SEARCH_SPACES gains a family and this function does
    # not. It used to fall through to boosting, so a new family would have
    # been silently trained as the wrong model and reported as the right one.
    raise NotImplementedError(f"{model_name!r} is in SEARCH_SPACES but has no branch in build_estimator")


def build_pipeline(dataset: Dataset, model_name: str, params: dict[str, Any], *, seed: int = 472):
    from sklearn.pipeline import Pipeline

    safe = coerce_params(get_space(model_name), params)
    return Pipeline(
        [
            ("pre", build_preprocessor(dataset)),
            ("model", build_estimator(model_name, safe, seed=seed)),
        ]
    )


def score_predictions(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """All four metrics from one probability vector."""
    from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score

    preds = (proba >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "log_loss": float(log_loss(y_true, proba, labels=[0, 1])),
    }


def evaluate_on(pipeline, X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    proba = pipeline.predict_proba(X)[:, 1]
    return score_predictions(y, proba)


def cross_validate_params(
    dataset: Dataset,
    model_name: str,
    params: dict[str, Any],
    *,
    folds: int = 3,
    seed: int = 472,
) -> dict[str, Any]:
    """Cross-validated objective used by every search strategy.

    Returns the mean primary metric, its fold-to-fold std (a cheap stability
    signal the Gemini advisor is told about) and the wall-clock cost.
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    started = time.perf_counter()
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    pipeline = build_pipeline(dataset, model_name, params, seed=seed)
    scores = cross_val_score(
        pipeline,
        dataset.X_train,
        dataset.y_train,
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
        error_score="raise",
    )
    return {
        "score": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "fold_scores": [float(s) for s in scores],
        "duration_s": round(time.perf_counter() - started, 3),
    }
