"""Shared fixtures. Everything here runs offline with no credentials."""

from __future__ import annotations

import pytest

from hyperpilot.data import load_dataset
from hyperpilot.store.local import LocalStore


@pytest.fixture(scope="session")
def dataset():
    """Small offline dataset, loaded once for the whole session."""
    return load_dataset("breast_cancer", seed=472)


@pytest.fixture
def store(tmp_path):
    return LocalStore(tmp_path / "store")


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path, monkeypatch):
    """Keep tests off the developer's real store, registry and API keys."""
    monkeypatch.setenv("HYPERPILOT_STORE_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("HYPERPILOT_REGISTRY_DIR", str(tmp_path / "registry"))
    monkeypatch.delenv("MONGODB_URI", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    # Both provider keys, not just Gemini's. The shared tests are parametrized
    # over every registered strategy, so with a working ANTHROPIC_API_KEY in
    # the environment the claude and hybrid arms call the real API, retry with
    # backoff and turn a 50-second suite into a ten-minute one that also costs
    # money. This was invisible while the key in .env happened to be invalid:
    # every call failed instantly, so the suite looked offline when it was
    # only broken. "All offline, no credentials needed" has to be enforced
    # here or it is not true.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    """Make a real MongoDB connection impossible, loudly.

    Clearing the environment is not enough on its own: any code path that
    builds a client from a hard-coded or constructed URI slips straight past
    it, and the symptom is not a failure but a slow test nobody investigates.
    This suite claims to run offline with no credentials, so reaching for a
    cluster should break the test that did it rather than quietly cost five
    seconds and somebody else's money.

    A test that wants a client patches ``pymongo.MongoClient`` itself, which
    overrides this.
    """
    import pymongo

    def refuse(*args, **kwargs):
        raise AssertionError(
            "a test tried to open a real MongoDB connection. Patch "
            "pymongo.MongoClient (mongomock) or pass an explicit store/backend."
        )

    monkeypatch.setattr(pymongo, "MongoClient", refuse)


@pytest.fixture(scope="session")
def mixed_dataset():
    """A small synthetic dataset that has BOTH numeric and categorical columns.

    The bundled breast-cancer data is entirely numeric, so it exercises the
    one-hot branch of the preprocessor not at all. Every real dataset in the
    catalogue (Adult, German Credit) is mixed, so model families must be tested
    against mixed input or a whole class of failure goes unnoticed.
    """
    import numpy as np
    import pandas as pd

    from hyperpilot.data import Dataset

    rng = np.random.default_rng(0)
    n = 300

    def make(n):
        colour = rng.choice(["red", "green", "blue"], size=n)
        size = rng.choice(["s", "m", "l"], size=n)
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        # a learnable signal built from both the numeric and categorical parts
        logit = 1.4 * x1 - 0.8 * x2 + np.where(colour == "red", 1.3, -0.6)
        y = (logit + rng.normal(scale=0.5, size=n) > 0).astype(int)
        frame = pd.DataFrame({"x1": x1, "x2": x2, "colour": colour, "size": size})
        frame["colour"] = frame["colour"].astype("category")  # as OpenML delivers it
        return frame, y

    X_train, y_train = make(n)
    X_val, y_val = make(n // 2)
    X_test, y_test = make(n // 2)
    return Dataset(
        name="synthetic_mixed",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        numeric_cols=["x1", "x2"],
        categorical_cols=["colour", "size"],
        positive_label="1",
    )
