"""Split integrity: no leakage, stratification preserved, columns typed."""

from __future__ import annotations

import pandas as pd
import pytest

from hyperpilot.data import dataset_choices, load_dataset


def test_splits_are_disjoint_and_complete(dataset):
    total = len(dataset.X_train) + len(dataset.X_val) + len(dataset.X_test)
    assert total == 569  # breast cancer dataset size

    frames = [dataset.X_train, dataset.X_val, dataset.X_test]
    combined = pd.concat(frames, ignore_index=True)
    # No row appears in more than one split.
    assert len(combined.drop_duplicates()) == len(combined)


def test_stratification_holds_across_splits(dataset):
    rates = [dataset.y_train.mean(), dataset.y_val.mean(), dataset.y_test.mean()]
    assert max(rates) - min(rates) < 0.05


def test_column_typing_covers_every_feature(dataset):
    assert set(dataset.numeric_cols) | set(dataset.categorical_cols) == set(dataset.X_train.columns)
    assert not set(dataset.numeric_cols) & set(dataset.categorical_cols)


def test_loading_is_deterministic_for_a_seed():
    a = load_dataset("breast_cancer", seed=7)
    b = load_dataset("breast_cancer", seed=7)
    pd.testing.assert_frame_equal(a.X_train, b.X_train)


def test_summary_and_choices_are_ui_ready(dataset):
    summary = dataset.summary()
    assert summary["n_train"] > 0 and summary["n_features"] > 0
    assert 0.0 < summary["positive_rate_train"] < 1.0
    assert all(len(pair) == 2 for pair in dataset_choices())


# -- uploaded tables -------------------------------------------------------
#
# An upload is the one input path a stranger controls, so these tests are
# mostly about what happens when the file is wrong.


def _upload_frame(n: int = 200, *, positives: int | None = None) -> pd.DataFrame:
    import numpy as np

    rng = np.random.default_rng(472)
    positives = n // 2 if positives is None else positives
    answer = ["yes"] * positives + ["no"] * (n - positives)
    return pd.DataFrame(
        {
            "size": rng.normal(10, 3, n),
            "region": rng.choice(["north", "south", "east"], n),
            "answer": answer,
        }
    )


def test_uploaded_frame_splits_like_a_builtin_dataset():
    from hyperpilot.data import dataset_from_frame

    ds = dataset_from_frame(_upload_frame(), target="answer", positive_label="yes", name="demo")

    total = len(ds.X_train) + len(ds.X_val) + len(ds.X_test)
    assert total == 200
    assert "answer" not in ds.X_train.columns
    assert ds.positive_label == "yes"
    assert ds.numeric_cols == ["size"]
    assert ds.categorical_cols == ["region"]


def test_positive_label_decides_which_class_is_one():
    from hyperpilot.data import dataset_from_frame

    yes = dataset_from_frame(_upload_frame(), target="answer", positive_label="yes")
    no = dataset_from_frame(_upload_frame(), target="answer", positive_label="no")

    assert yes.y_train.mean() == pytest.approx(1 - no.y_train.mean())


def test_target_candidates_only_offers_two_valued_columns():
    from hyperpilot.data import target_candidates

    df = _upload_frame()
    assert target_candidates(df) == ["answer"]  # region has three, size is continuous


def test_describe_upload_rejects_a_table_that_is_too_small():
    from hyperpilot.data import describe_upload

    report = describe_upload(_upload_frame(n=20), "answer")
    assert report["errors"]
    assert "60" in " ".join(report["errors"])


def test_describe_upload_rejects_a_class_with_too_few_examples():
    from hyperpilot.data import describe_upload

    report = describe_upload(_upload_frame(n=200, positives=4), "answer")
    assert any("too few" in e for e in report["errors"])


def test_describe_upload_warns_but_allows_an_imbalanced_target():
    from hyperpilot.data import describe_upload

    report = describe_upload(_upload_frame(n=400, positives=12), "answer")
    assert not report["errors"]
    assert any("unbalanced" in w for w in report["warnings"])


def test_high_cardinality_text_columns_are_dropped_not_one_hot_encoded():
    from hyperpilot.data import dataset_from_frame

    df = _upload_frame(n=400)
    df["record_id"] = [f"id-{i}" for i in range(len(df))]

    ds = dataset_from_frame(df, target="answer", positive_label="yes")
    assert "record_id" not in ds.X_train.columns
    assert "region" in ds.X_train.columns


def test_a_target_with_three_values_is_refused():
    from hyperpilot.data import dataset_from_frame

    df = _upload_frame()
    df.loc[0, "answer"] = "maybe"
    with pytest.raises(ValueError, match="distinct values"):
        dataset_from_frame(df, target="answer", positive_label="yes")


def test_an_unknown_positive_label_is_refused():
    from hyperpilot.data import dataset_from_frame

    with pytest.raises(ValueError, match="positive label"):
        dataset_from_frame(_upload_frame(), target="answer", positive_label="definitely")
