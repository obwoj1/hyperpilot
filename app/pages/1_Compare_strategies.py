"""Head-to-head: the same budget and the same data split, every advisor.

This page is the project's actual evidence. Everything else is plumbing, so
it is written to be read from the back of a room: the verdict first, the
chart second, the table for anyone who wants to check the working.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from _theme import hero, verdict

from _shared import (
    convergence_chart,
    cost_note,
    page_setup,
    sidebar_explainer,
    sidebar_status,
    what_happens,
)

from hyperpilot.config import get_settings
from hyperpilot.data import dataset_choices
from hyperpilot.explain import build_context
from hyperpilot.models import PRIMARY_METRIC
from hyperpilot.optimize import compare_strategies
from hyperpilot.search import STRATEGY_LABELS
from hyperpilot.spaces import MODEL_NAMES

FRIENDLY = {
    "random": "Random guessing",
    "optuna": "Statistical search",
    "gemini": "AI advisor - Gemini",
    "claude": "AI advisor - Claude",
    "hybrid": "AI, then statistics",
}

page_setup("Compare strategies", "📊")
store = sidebar_status()

hero("Which gets there <em>first</em>?", "Same data, same budget. Only the chooser changes.")
what_happens(
    "This is the race the whole project exists for. The same search is run "
    "several times over, once for each way of choosing settings.",
    "Everything else is held identical on purpose: the same rows of data, cut "
    "the same way, the same kind of model, the same number of attempts each. "
    "The only thing that differs is **who picks**. If anything else changed, "
    "the comparison would prove nothing.",
    "Read the chart left to right. Each line is one chooser, and it steps up "
    "whenever that chooser finds something better than it had. A line that "
    "climbs early is finding good settings sooner, which is the whole point.",
    "In the table underneath, the column to look at is **how many attempts "
    "each one needed to catch plain random guessing**. Lower is better. If it "
    "is blank, that chooser never caught random at all, and that gets reported "
    "too.",
)


panel = st.container(border=True)
choices = dataset_choices(include_uploads=True, store=store)
c1, c2, c3 = panel.columns([2, 1, 1])
dataset = c1.selectbox("Dataset", [c[0] for c in choices], format_func=lambda k: dict(choices)[k])
n_trials = c2.slider("Attempts each", 4, 30, 6)
with c3:
    with st.expander("Advanced"):
        model = st.selectbox("Model family", MODEL_NAMES, index=MODEL_NAMES.index("hist_gradient_boosting"))

strategies = st.multiselect(
    "Strategies",
    list(STRATEGY_LABELS),
    default=["random", "optuna", "hybrid"],
    format_func=lambda k: FRIENDLY.get(k, k),
)

cost_note(
    n_trials=n_trials,
    folds=get_settings().cv_folds,
    model=model,
    dataset=dataset,
    n_strategies=len(strategies),
)

if st.button("Run", type="primary", disabled=not strategies):
    total = len(strategies) * n_trials
    bar = st.progress(0.0, text="starting...")
    done = {"n": 0}

    def on_trial(record: dict) -> None:
        done["n"] += 1
        who = FRIENDLY.get(record["strategy"], record["strategy"])
        bar.progress(done["n"] / total, text=f"{done['n']}/{total} · {who}")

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

    # Who reached the baseline's final score soonest?
    reached = {
        name: res.trials_to_target(target)
        for name, res in results.items()
        if target and name != "random" and res.trials_to_target(target)
    }
    random_cost = baseline.trials_to_target(target) if baseline and target else None

    if reached and random_cost:
        winner = min(reached, key=lambda k: reached[k])
        cost = reached[winner]
        saved = round(100 * (random_cost - cost) / random_cost)
        if saved > 0:
            verdict(
                f"{cost} attempts, not {random_cost}.",
                f"<b>{FRIENDLY.get(winner, winner)}</b> matched random guessing's best score after "
                f"{cost} attempts. Random guessing needed {random_cost}. That is <b>{saved}% less "
                f"compute</b> for the same quality of model.",
            )
        else:
            verdict(
                "No advantage this run.",
                f"Nothing beat random guessing, which reached its best score in {random_cost} attempts. "
                "On a clean experimental design that is a real result, not a failure - report it.",
                flat=True,
            )
    else:
        verdict(
            "Nothing matched the baseline.",
            "No strategy reached random guessing's final score within the budget. Try more attempts, "
            "or a dataset where tuning actually moves the score.",
            flat=True,
        )

    st.plotly_chart(
        convergence_chart({name: res.score_curve() for name, res in results.items()}),
        use_container_width=True,
    )
    st.caption("Best score so far. Higher and further left is better.")

    st.markdown("###### All strategies")
    rows = []
    for name, res in results.items():
        rows.append(
            {
                "Strategy": FRIENDLY.get(name, name),
                "Best score": res.best_score,
                "Held-out check": res.val_metrics.get(PRIMARY_METRIC),
                "Final honest score": res.test_metrics.get(PRIMARY_METRIC),
                "Attempts to match random": res.trials_to_target(target) if target else None,
                "Seconds": round(res.duration_s, 1),
                "study_id": res.study_id,
            }
        )
    frame = pd.DataFrame(rows)
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.caption("*Attempts to match random* is the headline number. Lower is better.")
    st.download_button(
        "Download as CSV",
        frame.to_csv(index=False).encode(),
        file_name=f"comparison-{dataset}-{model}.csv",
        mime="text/csv",
    )

    for name, note in ((n, r.advisor_note) for n, r in results.items() if r.advisor_note):
        if "falling back" in note or "failing" in note:
            st.warning(f"**{FRIENDLY.get(name, name)}**: {note}")
else:
    st.caption("No comparison yet.")


sidebar_explainer(
    build_context(
        page="Compare strategies",
        dataset=dataset,
        model=model,
        strategies=", ".join(strategies) if strategies else None,
        attempts_each=n_trials,
        results=(
            ", ".join(
                f"{n}: best {r.best_score:.4f}, test {r.test_metrics.get(PRIMARY_METRIC, float('nan')):.4f}"
                for n, r in results.items()
            )
            if results
            else None
        ),
    ),
    key="compare",
)
