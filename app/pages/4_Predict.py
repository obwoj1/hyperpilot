"""Serve the champion: edit a row, get a prediction. Proof the artifact works."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from _theme import hero

from _shared import page_setup, sidebar_explainer, sidebar_status, what_happens

from hyperpilot.data import load_dataset
from hyperpilot.explain import build_context
from hyperpilot.models import PRIMARY_METRIC
from hyperpilot.registry import Registry

page_setup("Predict", "🔮")
sidebar_status()
registry = Registry()

hero("Try the <em>winning</em> model.", "Change the values; the champion scores them live.")
what_happens(
    "Everything else here is about measuring. This page is the one where you "
    "actually use the thing: hand the current champion a row and get its "
    "answer back.",
    "The rows are filled in for you from data the model has never been shown, "
    "which is the only fair test. Change any value and press Predict to see "
    "what moves the answer and what does not.",
    "What comes back is not a yes or a no. It is how confident the model is, "
    "which is more honest and more useful than a flat verdict.",
)

keys = registry.keys()
if not keys:
    st.info("No champion yet. Run a study and submit it first.")
    st.stop()

key = st.selectbox("Champion", keys)
champ = registry.champion(key)
if champ is None:
    st.warning("No champion pointer for this key.")
    st.stop()

st.caption(
    f"`{champ['version']}` · {champ['model']} on {champ['dataset']} · "
    f"validation {PRIMARY_METRIC} {champ['val_metrics'][PRIMARY_METRIC]:.4f}"
)


@st.cache_resource(show_spinner=False)
def _load(key: str, version: str):
    return registry.load_pipeline(key, version)


@st.cache_data(show_spinner=False)
def _sample_rows(dataset_name: str) -> pd.DataFrame:
    return load_dataset(dataset_name).X_test.head(20).reset_index(drop=True)


pipeline = _load(key, champ["version"])
samples = _sample_rows(champ["dataset"])

st.markdown("**Edit a row and score it**")
st.caption("Pre-filled from the held-out test split. Change any cell, then press Predict.")
edited = st.data_editor(samples.head(5), use_container_width=True, num_rows="dynamic")

if st.button("Predict", type="primary"):
    try:
        proba = pipeline.predict_proba(edited)[:, 1]
    except Exception as exc:
        st.error(f"Could not score those rows: {exc}")
    else:
        out = pd.DataFrame(
            {
                "row": range(len(proba)),
                "probability": proba,
                "prediction": (proba >= 0.5).astype(int),
            }
        )
        st.dataframe(out, use_container_width=True, hide_index=True)
        st.caption(
            "`probability` is P(positive class). The same model is served over HTTP by "
            "`uvicorn hyperpilot.serve.api:app`."
        )


sidebar_explainer(build_context(page="Predict", registry_key=key), key="predict")
