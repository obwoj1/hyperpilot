"""Dataset loading and splitting.

Every dataset is returned as a train / validation / test triple:

* ``train``      - used for cross-validated hyperparameter search
* ``validation`` - used as the promotion gate (candidate vs. champion)
* ``test``       - touched only for the final numbers reported in the README

Keeping the promotion gate separate from the test set is what lets us claim an
honest generalization number after a deployment decision has been made.
"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import REPO_ROOT

DATA_HOME = REPO_ROOT / "artifacts" / "data"

#: Datasets the UI and CLI expose. ``offline`` ones ship with scikit-learn.
#: The binary-classification catalogue. ``rows`` is the full size of the
#: source table; a study subsamples to :data:`DEFAULT_MAX_ROWS`, so it is
#: an upper bound on what any one run actually trains on.
DATASETS: dict[str, dict] = {
    "breast_cancer": {
        "rows": 569,
        "label": "Breast Cancer Wisconsin (offline, 569 rows)",
        "offline": True,
        "positive_class": "malignant",
    },
    "adult": {
        "rows": 48842,
        "label": "Adult / Census Income (OpenML 1590, ~48k rows)",
        "offline": False,
        "openml_id": 1590,
        "positive_class": ">50K",
    },
    "electricity": {
        "rows": 45312,
        "label": "Electricity market (OpenML 151, 45k rows)",
        "offline": False,
        "openml_id": 151,
        "positive_class": "UP",
    },
    "kc1": {
        "rows": 2109,
        "label": "KC1 software defects (OpenML 1067, 2.1k rows)",
        "offline": False,
        "openml_id": 1067,
        "positive_class": "True",
    },
    "jasmine": {
        "rows": 2984,
        "label": "Jasmine (OpenML 41143, 3k rows, mostly categorical)",
        "offline": False,
        "openml_id": 41143,
        "positive_class": "1",
    },
    "madelon": {
        "rows": 2600,
        "label": "Madelon (OpenML 1485, 500 noisy features)",
        "offline": False,
        "openml_id": 1485,
        "positive_class": "2",
    },
    "credit_g": {
        "rows": 1000,
        "label": "German Credit (OpenML 31, 1k rows)",
        "offline": False,
        "openml_id": 31,
        "positive_class": "bad",
    },
}


#: Rows a single study is allowed to train on. Big enough that a result
#: means something, small enough that a free-tier container survives it.
DEFAULT_MAX_ROWS = 12000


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


def _wide_text_columns(X: pd.DataFrame, limit: int = 200) -> list[str]:
    """Non-numeric columns with too many distinct values to one-hot encode.

    Checked via :func:`_split_columns` rather than ``dtype == object``: pandas
    3 gives string columns a ``str`` dtype, so the object comparison silently
    matched nothing and every identifier column sailed through.
    """
    _, categorical = _split_columns(X)
    return [c for c in categorical if X[c].nunique(dropna=True) > limit]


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


#: An uploaded table smaller than this cannot be split three ways and
#: cross-validated without folds that are mostly empty.
MIN_UPLOAD_ROWS = 60

#: Guardrail for a hostile or careless upload. 200 distinct values in a text
#: column is an identifier, not a category, and one-hot encoding it would blow
#: the feature count up for no signal.
MAX_CATEGORY_CARDINALITY = 200


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    name: str,
    positive: str,
    seed: int = 472,
    val_size: float = 0.2,
    test_size: float = 0.2,
    max_rows: int | None = None,
) -> Dataset:
    """Three-way split shared by the built-in catalogue and uploaded files.

    Built-ins and uploads must go through the same splitter, or a result
    produced from an upload would not be comparable with a published one.
    """
    from sklearn.model_selection import train_test_split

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


def load_dataset(
    name: str = "breast_cancer",
    *,
    seed: int = 472,
    val_size: float = 0.2,
    test_size: float = 0.2,
    max_rows: int | None = None,
    store=None,
) -> Dataset:
    """Load, subsample and split a catalogue dataset or a stored upload.

    Uploads resolve through the same splitter as the built-ins, so a model
    trained on one is comparable with a published result and the promotion
    gate can re-create the identical held-out rows months later.
    """
    if is_upload(name):
        # The caller's store, not the global one: a run told to write to a
        # particular store must read its data from that same store, or a test
        # (or a second backend) silently resolves against the wrong one.
        return load_upload(name, seed=seed, max_rows=max_rows, store=store)
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")

    X, y, positive = _fetch_raw(name)
    return split_dataset(
        X,
        y,
        name=name,
        positive=positive,
        seed=seed,
        val_size=val_size,
        test_size=test_size,
        max_rows=max_rows,
    )


def target_candidates(df: pd.DataFrame) -> list[str]:
    """Columns of ``df`` that could serve as a binary target.

    Exactly two distinct non-null values. Anything else is not a binary
    classification target and the page should not offer it.
    """
    out = []
    for col in df.columns:
        values = df[col].dropna().unique()
        if len(values) == 2:
            out.append(str(col))
    return out


def describe_upload(df: pd.DataFrame, target: str) -> dict:
    """What is wrong with this table, if anything, in the user's terms.

    Returns ``{"errors": [...], "warnings": [...], "labels": [...]}``. Errors
    block the run; warnings are shown and the run proceeds.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if target not in df.columns:
        return {"errors": [f"There is no column called {target!r}."], "warnings": [], "labels": []}

    y_raw = df[target]
    labels = sorted(str(v) for v in y_raw.dropna().unique())

    if len(labels) != 2:
        errors.append(
            f"The column {target!r} has {len(labels)} different values. "
            "This tool does two-way classification, so the answer column needs "
            "exactly two, like yes/no or 0/1."
        )

    features = df.drop(columns=[target])
    if features.shape[1] == 0:
        errors.append("There are no other columns left to learn from.")

    usable = len(df.dropna(subset=[target]))
    if usable < MIN_UPLOAD_ROWS:
        errors.append(
            f"Only {usable} rows have an answer in {target!r}. "
            f"At least {MIN_UPLOAD_ROWS} are needed to split the data three ways "
            "and still cross-validate."
        )

    if len(labels) == 2:
        counts = y_raw.dropna().astype(str).value_counts()
        rarest = int(counts.min())
        if rarest < 10:
            errors.append(
                f"The rarer answer appears only {rarest} times. That is too few "
                "to put some in training, some in validation and some in test."
            )
        elif rarest / counts.sum() < 0.05:
            warnings.append(
                f"The classes are very unbalanced ({rarest} of {int(counts.sum())} rows). "
                "ROC-AUC handles this better than accuracy would, which is why it "
                "is the score being optimized, but expect a low F1."
            )

    missing = df[target].isna().sum()
    if missing:
        warnings.append(f"{int(missing)} rows have no answer in {target!r} and will be dropped.")

    wide = _wide_text_columns(features, MAX_CATEGORY_CARDINALITY)
    if wide:
        warnings.append(
            f"Dropping {', '.join(map(str, wide[:3]))}"
            + (f" and {len(wide) - 3} more" if len(wide) > 3 else "")
            + f": over {MAX_CATEGORY_CARDINALITY} distinct text values, which is an ID, not a category."
        )

    return {"errors": errors, "warnings": warnings, "labels": labels}


def dataset_from_frame(
    df: pd.DataFrame,
    *,
    target: str,
    positive_label: str,
    name: str = "uploaded",
    seed: int = 472,
    max_rows: int | None = DEFAULT_MAX_ROWS,
) -> Dataset:
    """Build a :class:`Dataset` from an uploaded table.

    Validate with :func:`describe_upload` first; this raises on the same
    conditions but with developer-facing messages.
    """
    if target not in df.columns:
        raise KeyError(f"no column named {target!r}")

    frame = df.dropna(subset=[target]).copy()
    y_raw = frame[target].astype(str).str.strip()
    labels = sorted(y_raw.unique())
    if len(labels) != 2:
        raise ValueError(f"{target!r} has {len(labels)} distinct values, need exactly 2")

    positive = str(positive_label).strip()
    if positive not in labels:
        raise ValueError(f"positive label {positive!r} is not one of {labels}")

    X = frame.drop(columns=[target])
    wide = _wide_text_columns(X, MAX_CATEGORY_CARDINALITY)
    if wide:
        X = X.drop(columns=wide)
    if X.shape[1] == 0:
        raise ValueError("no usable feature columns remain")

    y = (y_raw == positive).astype(int).rename("target")
    return split_dataset(X, y, name=name, positive=positive, seed=seed, max_rows=max_rows)


#: Prefix marking a dataset id as an uploaded table rather than a catalogue
#: entry. No colon: the id becomes part of a registry key and therefore a
#: directory name, and a colon is a path separator on some systems.
UPLOAD_PREFIX = "upload-"


def is_upload(name: str) -> bool:
    return name.startswith(UPLOAD_PREFIX)


def _slug(text: str, limit: int = 24) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return (cleaned or "table")[:limit]


def upload_id(csv_text: str, *, target: str, positive_label: str, source_name: str) -> str:
    """A stable id for one uploaded table and the question asked of it.

    Hashed over the content *and* the target, so re-uploading the same file
    resolves to the same dataset instead of piling up duplicates, while asking
    a different question of the same file gets its own entry. The filename is
    carried in the id purely so a human reading the leaderboard can tell what
    they are looking at.
    """
    digest = hashlib.sha256(f"{csv_text}\x00{target}\x00{positive_label}".encode()).hexdigest()[:8]
    return f"{UPLOAD_PREFIX}{_slug(Path(source_name).stem)}-{digest}"


def save_upload(
    csv_text: str,
    *,
    target: str,
    positive_label: str,
    source_name: str,
    store: Any | None = None,
) -> str:
    """Persist an uploaded table and return its dataset id.

    Uploads have to outlive the browser session that produced them. Without
    this, a model promoted from an upload could never be challenged: the next
    candidate would be scored on a split nobody can reconstruct, and the
    registry's one promise, that a challenger beat the champion on the same
    unseen rows, would quietly stop being true.
    """
    from .store import get_store
    from .store.base import MAX_STORED_CSV_BYTES

    size = len(csv_text.encode("utf-8"))
    if size > MAX_STORED_CSV_BYTES:
        raise ValueError(
            f"uploaded table is {size / 1e6:.1f}MB; the store keeps at most "
            f"{MAX_STORED_CSV_BYTES / 1e6:.0f}MB so results stay reproducible without "
            "becoming file hosting"
        )

    store = store or get_store()
    dataset_id = upload_id(csv_text, target=target, positive_label=positive_label, source_name=source_name)
    _evict_old_uploads(store, keeping=dataset_id)
    frame = pd.read_csv(io.StringIO(csv_text))
    store.save_dataset(
        {
            "dataset_id": dataset_id,
            "label": f"{Path(source_name).name} ({len(frame):,} rows, uploaded)",
            "source_name": Path(source_name).name,
            "target": target,
            "positive_label": positive_label,
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
            "bytes": size,
            "csv": csv_text,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    return dataset_id


def _champion_dataset_ids() -> set[str]:
    """Uploads a registry champion still depends on.

    A registry key is ``<dataset>__<model>``. Evicting the table under a
    champion would strand a model that can never be evaluated or challenged
    again, which is worse than keeping one extra CSV.
    """
    try:
        from .registry import Registry

        return {key.split("__", 1)[0] for key in Registry().keys()}
    except Exception:
        # No registry, or an unreadable one. Protect nothing rather than
        # refuse to evict: the cap is the point.
        return set()


def _evict_old_uploads(store, *, keeping: str | None = None) -> list[str]:
    """Drop the oldest uploads beyond the cap. Returns what was removed.

    Called before a save so the cap holds including the table about to land.
    Never raises: a full store should refuse the new upload loudly, not fail
    halfway through tidying up.
    """
    from .store.base import MAX_STORED_UPLOADS

    try:
        records = store.list_datasets(limit=1000)
    except Exception:
        return []

    # list_datasets is newest-first. The incoming table is replacing or
    # joining them, so it claims one of the slots.
    budget = max(MAX_STORED_UPLOADS - (0 if any(r.get("dataset_id") == keeping for r in records) else 1), 0)
    candidates = records[budget:]
    if not candidates:
        # Under the cap, which is the overwhelmingly common case. Return before
        # touching the registry: asking it which datasets are protected opens a
        # database connection, and doing that on every single save made an
        # upload depend on the registry being reachable for no benefit at all.
        return []

    protected = _champion_dataset_ids()

    removed: list[str] = []
    for record in candidates:
        dataset_id = record.get("dataset_id")
        if not dataset_id or dataset_id == keeping or dataset_id in protected:
            continue
        try:
            if store.delete_dataset(dataset_id):
                removed.append(dataset_id)
        except Exception:
            continue
    return removed


def load_upload(dataset_id: str, *, seed: int = 472, max_rows: int | None = DEFAULT_MAX_ROWS, store=None) -> Dataset:
    """Rebuild the split for a previously uploaded table."""
    from .store import get_store

    store = store or get_store()
    record = store.get_dataset(dataset_id)
    if record is None:
        raise KeyError(f"no uploaded dataset {dataset_id!r} in the store")

    frame = pd.read_csv(io.StringIO(record["csv"]))
    return dataset_from_frame(
        frame,
        target=record["target"],
        positive_label=record["positive_label"],
        name=dataset_id,
        seed=seed,
        max_rows=max_rows,
    )


def dataset_rows(name: str) -> int | None:
    """Full row count of a catalogue dataset, or None if it is not one."""
    spec = DATASETS.get(name)
    return spec.get("rows") if spec else None


def dataset_choices(*, include_uploads: bool = False, store=None) -> list[tuple[str, str]]:
    """``(key, human label)`` pairs for UI dropdowns.

    Uploads are off by default so the catalogue stays the same everywhere a
    published result is produced; the pages that can honestly work on an
    arbitrary table opt in.
    """
    choices = [(key, spec["label"]) for key, spec in DATASETS.items()]
    if not include_uploads:
        return choices
    for record in uploaded_choices(store=store):
        choices.append(record)
    return choices


def uploaded_choices(*, store=None) -> list[tuple[str, str]]:
    """``(dataset_id, label)`` for every stored upload. Never raises."""
    from .store import get_store

    try:
        store = store or get_store()
        return [
            (r["dataset_id"], r.get("label") or r["dataset_id"]) for r in store.list_datasets() if r.get("dataset_id")
        ]
    except Exception:
        # A dropdown must not take the page down because the store is unwell.
        return []


#: Columns of the demo table, in the order a reader should meet them.
SAMPLE_COLUMNS = (
    "customer_id",
    "tenure_months",
    "monthly_charge",
    "support_tickets",
    "contract",
    "churned",
)


def sample_frame(n_rows: int = 700, seed: int = 472) -> pd.DataFrame:
    """A small synthetic churn table for trying the upload page.

    Built rather than shipped as a file: the repository does not carry
    datasets, and a generated table can be regenerated at any size.

    The columns are chosen to exercise the upload checks rather than to be
    realistic. ``customer_id`` is a high-cardinality identifier that must be
    dropped, ``contract`` is a genuine category that must be kept, and the
    three numeric columns carry a real but noisy signal, so tuning has
    something to find without the problem being trivial.
    """
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n_rows)
    monthly = rng.normal(70.0, 25.0, n_rows).clip(20.0, 160.0)
    tickets = rng.poisson(1.6, n_rows)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n_rows, p=[0.55, 0.28, 0.17])

    # A logistic model with a deliberate interaction, so a linear baseline
    # leaves something on the table for a boosted model to pick up.
    contract_effect = np.select(
        [contract == "month-to-month", contract == "one-year"],
        [1.1, -0.2],
        default=-0.9,
    )
    logit = -0.035 * tenure + 0.020 * monthly + 0.45 * tickets + contract_effect - 1.6
    logit += 0.012 * tickets * monthly / 10.0
    churned = rng.random(n_rows) < 1.0 / (1.0 + np.exp(-logit))

    return pd.DataFrame(
        {
            "customer_id": [f"CU-{i:05d}" for i in range(n_rows)],
            "tenure_months": tenure,
            "monthly_charge": monthly.round(2),
            "support_tickets": tickets,
            "contract": contract,
            "churned": np.where(churned, "yes", "no"),
        }
    )
