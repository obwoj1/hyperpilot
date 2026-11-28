"""Does tuning actually move the score on this dataset?

For a hyperparameter-optimization project this is the question that decides
whether a dataset is usable at all. If the library defaults are already near
optimal, every search strategy ties and the comparison has nothing to measure
-- which is exactly what happened to us on breast cancer (strategies separated
by 0.0007, i.e. noise).

For each candidate this scores the default model, then N random configurations
drawn from HyperPilot's own search space, and reports:

    headroom = best random config - default      (what tuning buys you)
    spread   = best random config - worst        (the range strategies compete in)

A dataset with headroom near zero cannot answer our research question, however
interesting it is otherwise. Pick on headroom, not on reputation.

    python scripts/dataset_headroom.py
    python scripts/dataset_headroom.py --trials 25 --model random_forest
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hyperpilot.data import Dataset  # noqa: E402
from hyperpilot.models import PRIMARY_METRIC, cross_validate_params  # noqa: E402
from hyperpilot.spaces import MODEL_NAMES, get_space, sample_params  # noqa: E402

#: name -> (OpenML data id, label treated as the positive class)
CANDIDATES: dict[str, tuple[int, str]] = {
    "adult": (1590, ">50K"),
    "credit-g": (31, "bad"),
    "madelon": (1485, "2"),
    "phoneme": (1489, "2"),
    "kc1": (1067, "true"),
    "churn": (40701, "1"),
    "jasmine": (41143, "1"),
    "sylvine": (41146, "1"),
    "bank-marketing": (1461, "2"),
    "nomao": (1486, "2"),
    # Larger candidates: more rows and/or far more columns, for a second
    # dataset that answers "does this hold on something more substantial?"
    "electricity": (151, "UP"),
    "APSFailure": (41138, "neg"),
    "MiniBooNE": (41150, "True"),
    "christine": (41142, "1"),
}


def load_candidate(name: str, *, seed: int, max_rows: int) -> Dataset:
    """Fetch an OpenML dataset as a HyperPilot Dataset.

    Targets arrive in every shape OpenML allows -- pandas ``category`` of ints,
    plain strings, booleans -- so the label is normalised through numpy before
    anything touches ``.str``.
    """
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split

    data_id, positive = CANDIDATES[name]
    try:
        bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    except TypeError:
        # scikit-learn 1.9's pandas ARFF parser raises inside strip_single_quotes
        # when a nominal attribute's categories are integers. The older liac-arff
        # parser handles those fine, so fall back rather than skip the dataset.
        bunch = fetch_openml(data_id=data_id, as_frame=True, parser="liac-arff")

    X = bunch.data.copy()
    # str() per element, not .astype(str): OpenML targets come back as pandas
    # `category` dtype whose categories are ints, and astype(str) leaves those
    # categorical, so the later .str accessor blows up on an int.
    raw = pd.Series([str(v).strip() for v in np.asarray(bunch.target)])
    labels = sorted(raw.unique())
    if len(labels) != 2:
        raise ValueError(f"{name}: not binary, found {len(labels)} classes")
    pos = positive if positive in labels else labels[-1]
    y = (raw == pos).astype(int).to_numpy()

    if len(X) > max_rows:
        X, _, y, _ = train_test_split(X, y, train_size=max_rows, random_state=seed, stratify=y)
    X = X.reset_index(drop=True)

    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    # Only the training split is used below; val/test are placeholders so the
    # Dataset contract is satisfied.
    return Dataset(
        name=name,
        X_train=X,
        y_train=y,
        X_val=X.head(2),
        y_val=y[:2],
        X_test=X.head(2),
        y_test=y[:2],
        numeric_cols=numeric,
        categorical_cols=categorical,
        positive_label=pos,
    )


def measure(name: str, *, model: str, trials: int, folds: int, seed: int, max_rows: int) -> dict:
    started = time.perf_counter()
    ds = load_candidate(name, seed=seed, max_rows=max_rows)
    space = get_space(model)

    default = cross_validate_params(ds, model, {}, folds=folds, seed=seed)["score"]
    rng = np.random.default_rng(seed)
    scores = [
        cross_validate_params(ds, model, sample_params(space, rng), folds=folds, seed=seed)["score"]
        for _ in range(trials)
    ]

    return {
        "dataset": name,
        "rows": int(len(ds.X_train)),
        "features": int(ds.n_features),
        "categorical": len(ds.categorical_cols),
        "pos_rate": round(float(ds.y_train.mean()), 3),
        "default": round(default, 4),
        "best": round(max(scores), 4),
        "worst": round(min(scores), 4),
        "headroom": round(max(scores) - default, 4),
        "spread": round(max(scores) - min(scores), 4),
        "secs": round(time.perf_counter() - started, 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=",".join(CANDIDATES), help="comma-separated subset")
    ap.add_argument("--model", default="hist_gradient_boosting", choices=MODEL_NAMES)
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=472)
    ap.add_argument("--max-rows", type=int, default=8000)
    ap.add_argument("--out", default="assets/results/headroom.csv")
    args = ap.parse_args(argv)

    rows = []
    for name in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        if name not in CANDIDATES:
            print(f"skipping unknown dataset {name!r}", file=sys.stderr)
            continue
        try:
            row = measure(
                name, model=args.model, trials=args.trials, folds=args.folds, seed=args.seed, max_rows=args.max_rows
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
        except Exception as exc:
            print(json.dumps({"dataset": name, "error": f"{type(exc).__name__}: {exc}"[:200]}), flush=True)

    if not rows:
        print("\nno dataset completed", file=sys.stderr)
        return 1

    frame = pd.DataFrame(rows).sort_values("headroom", ascending=False)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)

    print(f"\n=== tuning headroom on {PRIMARY_METRIC}, model={args.model}, {args.trials} random trials ===")
    print(frame.to_string(index=False))
    print(f"\nwritten to {out}")
    print("Pick the dataset with the largest headroom: near zero means tuning cannot")
    print("be demonstrated there, no matter which search strategy you use.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
