"""HyperPilot - application shell.

    streamlit run app/main.py

Everything visual starts here: one ``set_page_config``, one stylesheet, one
top navigation bar. The individual pages are plain scripts that this file
mounts, so they never worry about chrome.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_APP = Path(__file__).resolve().parent
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))

st.set_page_config(
    page_title="HyperPilot",
    page_icon="🛩️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

import _theme  # noqa: E402

_theme.inject()

PAGES = [
    st.Page("Home.py", title="Run a study", icon=":material/play_circle:", default=True),
    st.Page("pages/1_Compare_strategies.py", title="Compare", icon=":material/bar_chart:"),
    st.Page("pages/2_Leaderboard.py", title="Leaderboard", icon=":material/leaderboard:"),
    st.Page("pages/3_Registry.py", title="Registry", icon=":material/inventory_2:"),
    st.Page("pages/4_Predict.py", title="Predict", icon=":material/bolt:"),
]

st.navigation(PAGES, position="top").run()
