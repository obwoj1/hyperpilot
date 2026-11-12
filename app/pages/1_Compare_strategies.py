"""Head-to-head: the same budget and the same data split, four advisors.

This page is the project's actual evidence. Everything else is plumbing.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from _shared import convergence_chart, page_setup, sidebar_status

from hyperpilot.data import dataset_choices
from hyperpilot.models import PRIMARY_METRIC
from hyperpilot.optimize import compare_strategies
from hyperpilot.search import STRATEGY_LABELS
from hyperpilot.spaces import MODEL_NAMES

page_setup("Compare strategies", "📊")
store = sidebar_status()

st.title("Compare strategies")
st.caption(
    "Every strategy sees the same split, the same search space and the same trial budget. "
    "The only difference is which configurations get proposed."
)

choices = dataset_choices()
c1, c2, c3, c4 = st.columns(4)
dataset = c1.selectbox("Dataset", [c[0] for c in choices], format_func=lambda k: dict(choices)[k])
model = c2.selectbox("Model family", MODEL_NAMES, index=MODEL_NAMES.index("hist_gradient_boosting"))
n_trials = c3.slider("Trials per strategy", 4, 30, 12)
strategies = c4.multiselect("Strategies", list(STRATEGY_LABELS), default=["random", "optuna", "hybrid"])

if st.button("Run comparison", type="primary", disabled=not strategies):
    total = len(strategies) * n_trials
    bar = st.progress(0.0, text="starting...")
    done = {"n": 0}

    def on_trial(record: dict) -> None:
        done["n"] += 1
        bar.progress(done["n"] / total, text=f"trial {done['n']}/{total} ({record['strategy']})")

    with st.spinner("Running..."):
        st.session_state["comparison"] = compare_strategies(
            strategies=strategies,
            dataset=dataset,
            model=model,
            n_trials=n_trials,
            store=store,
            progress=on_trial,
        )
    bar.empty()

results = st.session_state.get("comparison")

if results:
    baseline = results.get("random")
    target = baseline.best_score if baseline and baseline.best_score else None

    st.plotly_chart(
        convergence_chart({name: res.score_curve() for name, res in results.items()}),
        use_container_width=True,
    )

    rows = []
    for name, res in results.items():
        rows.append(
            {
                "strategy": name,
                f"best CV {PRIMARY_METRIC}": res.best_score,
                f"validation {PRIMARY_METRIC}": res.val_metrics.get(PRIMARY_METRIC),
                f"test {PRIMARY_METRIC}": res.test_metrics.get(PRIMARY_METRIC),
                "trials to match random": res.trials_to_target(target) if target else None,
                "seconds": res.duration_s,
                "study_id": res.study_id,
            }
        )
    frame = pd.DataFrame(rows)
    st.markdown("**Results**")
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.caption(
        "*trials to match random* = how many trials each strategy needed to reach random "
        "search's final best score. Lower is better; blank means it never got there."
    )
    st.download_button(
        "Download comparison as CSV",
        frame.to_csv(index=False).encode(),
        file_name=f"comparison-{dataset}-{model}.csv",
        mime="text/csv",
    )

    notes = {name: res.advisor_note for name, res in results.items() if res.advisor_note}
    for name, note in notes.items():
        if "falling back" in note or "failing" in note:
            st.warning(f"`{name}`: {note}")
else:
    st.info("Pick strategies above and press **Run comparison**.")
