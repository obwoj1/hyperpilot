"""Dataset loading and splitting.

Every dataset is returned as a train / validation / test triple:

* ``train``      - used for cross-validated hyperparameter search
* ``validation`` - used as the promotion gate (candidate vs. champion)
* ``test``       - touched only for the final numbers reported in the README

Keeping the promotion gate separate from the test set is what lets us claim an
honest generalization number after a deployment decision has been made.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import REPO_ROOT

DATA_HOME = REPO_ROOT / "artifacts" / "data"

#: Datasets the UI and CLI expose. ``offline`` ones ship with scikit-learn.
DATASETS: dict[str, dict] = {
    "breast_cancer": {
        "label": "Breast Cancer Wisconsin (offline, 569 rows)",
        "offline": True,
        "positive_class": "malignant",
    },
    "adult": {
        "label": "Adult / Census Income (OpenML 1590, ~48k rows)",
        "offline": False,
        "openml_id": 1590,
        "positive_class": ">50K",
    },
    "electricity": {
        "label": "Electricity market (OpenML 151, 45k rows)",
        "offline": False,
        "openml_id": 151,
        "positive_class": "UP",
    },
    "kc1": {
        "label": "KC1 software defects (OpenML 1067, 2.1k rows)",
        "offline": False,
        "openml_id": 1067,
        "positive_class": "True",
    },
    "jasmine": {
        "label": "Jasmine (OpenML 41143, 3k rows, mostly categorical)",
        "offline": False,
        "openml_id": 41143,
        "positive_class": "1",
    },
    "madelon": {
        "label": "Madelon (OpenML 1485, 500 noisy features)",
        "offline": False,
        "openml_id": 1485,
        "positive_class": "2",
    },
    "credit_g": {
        "label": "German Credit (OpenML 31, 1k rows)",
        "offline": False,
        "openml_id": 31,
        "positive_class": "bad",
    },
}


@dataclass
class Dataset:
    """A fully split, ready-to-model dataset."""

    name: str
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    numeric_cols: list[str]
    categorical_cols: list[str]
    positive_label: str

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]

    def summary(self) -> dict:
        return {
            "name": self.name,
            "n_train": int(len(self.X_train)),
            "n_val": int(len(self.X_val)),
            "n_test": int(len(self.X_test)),
            "n_features": self.n_features,
            "n_numeric": len(self.numeric_cols),
            "n_categorical": len(self.categorical_cols),
            "positive_rate_train": float(np.mean(self.y_train)),
            "positive_label": self.positive_label,
        }


def _split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def _fetch_raw(name: str) -> tuple[pd.DataFrame, pd.Series, str]:
    spec = DATASETS[name]

    if name == "breast_cancer":
        from sklearn.datasets import load_breast_cancer

        bunch = load_breast_cancer(as_frame=True)
        X = bunch.frame.drop(columns=["target"])
        # sklearn encodes 0 = malignant, so flip for a readable positive class
        y = (bunch.frame["target"] == 0).astype(int).rename("target")
        return X, y, spec["positive_class"]

    from sklearn.datasets import fetch_openml

    DATA_HOME.mkdir(parents=True, exist_ok=True)
    kwargs = dict(data_id=spec["openml_id"], as_frame=True, data_home=str(DATA_HOME))
    try:
        bunch = fetch_openml(parser="auto", **kwargs)
    except TypeError:
        # scikit-learn's pandas ARFF parser raises inside strip_single_quotes
        # when a nominal attribute's categories are ints or bools (kc1's target
        # is boolean). The older liac-arff parser handles those, so fall back
        # rather than lose the dataset.
        bunch = fetch_openml(parser="liac-arff", **kwargs)

    X = bunch.data
    # str() per element, not .astype(str): OpenML targets come back as pandas
    # `category` dtype whose categories may be ints or bools, and astype(str)
    # leaves them categorical, so the .str accessor blows up on a non-string.
    raw_y = pd.Series([str(v).strip() for v in np.asarray(bunch.target)], name="target")
    labels = sorted(raw_y.unique())
    if len(labels) != 2:
        raise ValueError(f"{name}: expected a binary target, found {len(labels)} classes")

    # Match the declared positive class case-insensitively, because the same
    # label arrives as "true"/"True" depending on which parser ran.
    declared = str(spec["positive_class"]).strip()
    lookup = {label.lower(): label for label in labels}
    positive = lookup.get(declared.lower(), labels[-1])
    y = (raw_y == positive).astype(int).rename("target")
    return X, y, positive


def load_dataset(
    name: str = "breast_cancer",
    *,
    seed: int = 472,
    val_size: float = 0.2,
    test_size: float = 0.2,
    max_rows: int | None = None,
) -> Dataset:
    """Load, subsample and split one of the datasets in :data:`DATASETS`."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")

    from sklearn.model_selection import train_test_split

    X, y, positive = _fetch_raw(name)

    if max_rows is not None and len(X) > max_rows:
        X, _, y, _ = train_test_split(X, y, train_size=max_rows, random_state=seed, stratify=y)

    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    val_fraction = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_fraction, random_state=seed, stratify=y_rest
    )

    numeric, categorical = _split_columns(X_train)
    return Dataset(
        name=name,
        X_train=X_train.reset_index(drop=True),
        y_train=y_train.to_numpy(),
        X_val=X_val.reset_index(drop=True),
        y_val=y_val.to_numpy(),
        X_test=X_test.reset_index(drop=True),
        y_test=y_test.to_numpy(),
        numeric_cols=numeric,
        categorical_cols=categorical,
        positive_label=positive,
    )


def dataset_choices() -> list[tuple[str, str]]:
    """``(key, human label)`` pairs for UI dropdowns."""
    return [(key, spec["label"]) for key, spec in DATASETS.items()]
