"""Split integrity: no leakage, stratification preserved, columns typed."""

from __future__ import annotations

import pandas as pd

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
