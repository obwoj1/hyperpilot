"""The Streamlit secrets bridge.

The one behaviour worth pinning down is the regression that cost an evening:
a secret added *after* the app had already started must still be picked up.
Streamlit Community Cloud reruns the page scripts on a secrets change but
keeps imported modules in ``sys.modules``, so any "already did this" flag kept
at module level survives the rerun and the new secret is never read. The app
then reports the key as unset while the dashboard shows it saved.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import _secrets  # noqa: E402


class FakeSecrets(dict):
    """Stands in for ``st.secrets``, which is a mapping with ``in`` support."""


@pytest.fixture
def fake_streamlit(monkeypatch):
    """Give ``bridge()`` a ``streamlit`` module whose secrets we control."""
    import types

    module = types.ModuleType("streamlit")
    module.secrets = FakeSecrets()
    monkeypatch.setitem(sys.modules, "streamlit", module)
    return module


def test_a_secret_is_copied_into_the_environment(fake_streamlit, monkeypatch):
    monkeypatch.delenv("MONGODB_URI", raising=False)
    fake_streamlit.secrets["MONGODB_URI"] = "mongodb+srv://example"

    _secrets.bridge()

    import os

    assert os.environ["MONGODB_URI"] == "mongodb+srv://example"


def test_a_secret_added_after_the_first_call_is_still_picked_up(fake_streamlit, monkeypatch):
    """The regression: bridging must not be a once-per-process operation."""
    import os

    monkeypatch.delenv("MONGODB_URI", raising=False)

    _secrets.bridge()  # first run, before the secret exists
    assert "MONGODB_URI" not in os.environ

    fake_streamlit.secrets["MONGODB_URI"] = "mongodb+srv://added-later"
    _secrets.bridge()  # the rerun that follows saving the secret

    assert os.environ["MONGODB_URI"] == "mongodb+srv://added-later"


def test_an_existing_environment_variable_wins(fake_streamlit, monkeypatch):
    """A local .env must not be overwritten by a secrets file."""
    monkeypatch.setenv("MONGODB_URI", "mongodb+srv://from-dotenv")
    fake_streamlit.secrets["MONGODB_URI"] = "mongodb+srv://from-secrets"

    _secrets.bridge()

    import os

    assert os.environ["MONGODB_URI"] == "mongodb+srv://from-dotenv"


def test_no_secrets_file_is_not_an_error(monkeypatch):
    """Running locally with no secrets.toml is the normal case, not a failure."""
    import types

    module = types.ModuleType("streamlit")

    class Exploding:
        def __contains__(self, key):
            raise FileNotFoundError("no secrets.toml")

    module.secrets = Exploding()
    monkeypatch.setitem(sys.modules, "streamlit", module)

    _secrets.bridge()  # must not raise


def test_only_known_keys_are_bridged(fake_streamlit, monkeypatch):
    """Copying everything would leak unrelated secrets into every subprocess."""
    import os

    monkeypatch.delenv("SOME_OTHER_SECRET", raising=False)
    fake_streamlit.secrets["SOME_OTHER_SECRET"] = "nope"

    _secrets.bridge()

    assert "SOME_OTHER_SECRET" not in os.environ
    assert "MONGODB_URI" in _secrets.BRIDGED_KEYS
