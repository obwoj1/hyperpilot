"""Everything the store has ever recorded: studies, trials, full-text search."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from _theme import hero

from _shared import (
    page_setup,
    sidebar_explainer,
    sidebar_status,
    trial_scatter,
    trials_table,
    what_happens,
)

from hyperpilot.explain import build_context
from hyperpilot.models import PRIMARY_METRIC

page_setup("Leaderboard", "🗂️")
store = sidebar_status()

hero("Every run, <em>kept</em>.", "Each attempt, its settings, and who proposed it.")
what_happens(
    "Nothing on the other pages is thrown away. Every run ever started is "
    "written down here, so a result can be looked at again tomorrow instead of "
    "vanishing when the page is refreshed.",
    "Each row is one run. Open one and you get every single attempt inside it: "
    "the settings that were tried, what it scored, who proposed it, and how "
    "long it took.",
    "The reason it is this detailed is that a result nobody can check is not "
    "worth much. Anyone can come here and see exactly what was run.",
)
st.caption(f"Served from the `{store.backend}` experiment store.")

studies = store.list_studies(limit=200)

if not studies:
    st.info("Nothing recorded yet. Run a study from **Run a study** first.")
    st.stop()

frame = pd.DataFrame(
    [
        {
            "study_id": s.get("study_id"),
            "created": s.get("created_at"),
            "dataset": s.get("dataset"),
            "model": s.get("model"),
            "strategy": s.get("strategy"),
            "trials": s.get("n_trials"),
            f"best CV {PRIMARY_METRIC}": s.get("best_score"),
            f"test {PRIMARY_METRIC}": (s.get("test_metrics") or {}).get(PRIMARY_METRIC),
            "seconds": s.get("duration_s"),
        }
        for s in studies
    ]
)

f1, f2, f3 = st.columns(3)
datasets = f1.multiselect("Dataset", sorted(frame["dataset"].dropna().unique()))
models = f2.multiselect("Model", sorted(frame["model"].dropna().unique()))
strategies = f3.multiselect("Strategy", sorted(frame["strategy"].dropna().unique()))

view = frame.copy()
if datasets:
    view = view[view["dataset"].isin(datasets)]
if models:
    view = view[view["model"].isin(models)]
if strategies:
    view = view[view["strategy"].isin(strategies)]

st.dataframe(view, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Inspect a study")
study_id = st.selectbox("Study", view["study_id"].tolist())
if study_id:
    trials = store.list_trials(study_id)
    if trials:
        st.plotly_chart(trial_scatter(pd.DataFrame(trials)), use_container_width=True)
        st.dataframe(trials_table(trials), use_container_width=True, hide_index=True)

st.divider()
st.subheader("Search trials")
st.caption(
    "Full-text query over study ids, models, datasets, strategies, tags and notes. "
    "On MongoDB this is a server-side text index; on the local store it is a file scan."
)
query = st.text_input("Query", placeholder="e.g. hybrid, midterm, adult")
if query:
    hits = store.search_trials(query, limit=200)
    st.write(f"{len(hits)} matching trial(s)")
    if hits:
        st.dataframe(trials_table(hits), use_container_width=True, hide_index=True)


sidebar_explainer(
    build_context(page="Leaderboard", store=store.backend, studies_recorded=len(studies)),
    key="leaderboard",
)
