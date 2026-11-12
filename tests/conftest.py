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
