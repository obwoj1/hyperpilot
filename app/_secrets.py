"""Copy Streamlit secrets into the environment, from whichever script runs first.

``hyperpilot.config`` reads plain environment variables so the package stays
usable from the CLI and from tests. Streamlit Community Cloud keeps its
credentials in ``st.secrets``, so something has to bridge the two.

This used to live in ``main.py``. That works right up until a page is reached
by its own URL: Streamlit serves a file under ``pages/`` directly, ``main.py``
never runs, and the page renders with no key and no database while looking
completely normal. A shared link to one page is the most likely way anybody
outside the team sees this app, so the bridge belongs somewhere every page
goes through.

Idempotent and never raises: with no secrets file, which is the normal local
case, it does nothing.
"""

from __future__ import annotations

import os

#: Only keys the app actually reads. Copying everything would put unrelated
#: secrets into the environment of every subprocess this app starts.
BRIDGED_KEYS = (
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL",
    "HYPERPILOT_EXPLAIN_MODEL",
    "MONGODB_URI",
    "MONGODB_DB",
    "HYPERPILOT_LLM_PROVIDER",
)

_done = False


def bridge() -> None:
    """Promote known secrets to environment variables, once per process."""
    global _done
    if _done:
        return

    import streamlit as st

    try:
        for key in BRIDGED_KEYS:
            if key in st.secrets and not os.environ.get(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        # No secrets file at all. Normal when running locally from .env.
        pass
    _done = True
