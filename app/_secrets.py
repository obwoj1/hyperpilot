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


def bridge() -> None:
    """Promote known secrets to environment variables.

    Idempotent per key, not per process. The obvious version of this caches a
    module-level ``_done`` flag and returns early on every later call, which is
    wrong on Streamlit Community Cloud: adding a secret reruns the page scripts
    but leaves already-imported modules in ``sys.modules``, flag and all. A
    secret added after the first run was therefore never picked up, and the app
    kept reporting the key as unset while the dashboard showed it saved. The
    per-key guard below costs a dict lookup per key per rerun and cannot get
    stuck in that state.

    An environment variable that is already set always wins, so a local ``.env``
    is never overwritten by a secrets file.
    """
    import streamlit as st

    try:
        for key in BRIDGED_KEYS:
            if os.environ.get(key):
                continue
            if key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        # No secrets file at all. Normal when running locally from .env.
        pass
