"""HyperPilot - home page and single-study runner.

    streamlit run app/Home.py

This page is written for someone who has never seen the project. The plain
language is deliberate and so is what is *missing*: search-space JSON, fold
counts and advisor telemetry are real, but they are not what the page is for.
They live under "Under the hood", one click away, for the questions that
actually get asked.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from _theme import eyebrow, hero, section, split_bar, stats, steps

from _shared import convergence_chart, page_setup, sidebar_status, trial_scatter, trials_table

from hyperpilot.data import DATASETS, dataset_choices
from hyperpilot.models import PRIMARY_METRIC
from hyperpilot.optimize import run_study
from hyperpilot.registry import Registry
from hyperpilot.search import STRATEGY_LABELS
from hyperpilot.spaces import MODEL_NAMES, describe_space, get_space

page_setup("Run a study")
store = sidebar_status()

#: Plain-English names. The keys are the real strategy ids; only the wording
#: changes, so nothing about the measurement depends on this mapping.
FRIENDLY = {
    "random": ("Random guessing", "Tries settings at random. The baseline everything is measured against."),
    "optuna": ("Statistical search", "Learns from each result and narrows in. The serious classical method."),
    "gemini": ("AI advisor - Gemini", "Google's model proposes the settings to try next."),
    "claude": ("AI advisor - Claude", "Anthropic's model proposes the settings to try next."),
    "hybrid": ("AI, then statistics", "The AI picks the opening moves, then the statistical search takes over."),
}

hero(
    "Stop guessing your <em>model settings</em>.",
    "Every machine-learning model has settings you must choose before training it. Choose badly and the "
    "model is worse, and there is no formula for choosing well - so people try combinations, and every "
    "try costs time and money. HyperPilot puts an AI in that loop and measures whether it gets to a good "
    "model in fewer tries.",
)

stats(
    [
        ("5", "search strategies raced"),
        ("1", "shared loop, space and split"),
        ("3", "way data split, so the number is honest"),
        ("0.047", "AUC between the best and worst settings"),
    ]
)

# -- controls --------------------------------------------------------------
left, right = st.columns([2, 3], gap="large")

with left:
    section("01", "Set up a run")
    with st.container(border=True):
        choices = dataset_choices()
        dataset = st.selectbox("Dataset", [c[0] for c in choices], format_func=lambda k: dict(choices)[k])
        n_trials = st.slider("How many attempts?", 4, 40, 12, help="Each attempt trains and scores one model.")

    st.write("")
    strategy = st.radio(
        "Who chooses the settings?",
        list(STRATEGY_LABELS),
        index=list(STRATEGY_LABELS).index("hybrid"),
        format_func=lambda k: FRIENDLY.get(k, (STRATEGY_LABELS[k], ""))[0],
        captions=[FRIENDLY.get(k, ("", ""))[1] for k in STRATEGY_LABELS],
    )

    with st.expander("Advanced"):
        model = st.selectbox("Model family", MODEL_NAMES, index=MODEL_NAMES.index("hist_gradient_boosting"))
        folds = st.slider("Cross-validation folds", 2, 5, 3)
        tags = st.text_input("Tags (comma separated)", "")
        notes = st.text_input("Notes", "")

    run = st.button("Run it", type="primary", use_container_width=True)

with right:
    spec = DATASETS[dataset]
    section("02", "What happens when you press it")

    steps(
        [
            f"<b>{n_trials} attempts.</b> Each one trains a model on "
            f"<b>{spec['label'].split('(')[0].strip()}</b> with a different set of settings.",
            "<b>Every attempt is scored the same way</b> - cross-validated "
            f"{PRIMARY_METRIC.upper().replace('_', '-')}, where 0.5 is a coin flip and 1.0 is perfect.",
            "<b>The best is checked against data it has never seen</b>, and only replaces the "
            "current champion if it genuinely wins.",
        ]
    )

    st.markdown("###### How the data is divided")
    split_bar()

    with st.expander("Under the hood"):
        st.caption(f"The settings `{model}` is allowed to use - one definition, shared by every strategy.")
        st.code(describe_space(get_space(model)), language="json")
        st.markdown(
            """
| Split | Read by | Decides |
| :--- | :--- | :--- |
| `train` | the search loop, stratified K-fold CV | which configuration wins the study |
| `validation` | the registry's promotion gate | whether the winner replaces the champion |
| `test` | reporting only, once | the number published in the README |

Every AI proposal is clipped into the declared space, de-duplicated against
history, and labelled with where it came from. If the API key is missing or a
call fails the trial is a random draw, labelled as one, so the leaderboard
never credits the model for a result it did not produce.
            """
        )

# -- run -------------------------------------------------------------------
if run:
    progress_bar = st.progress(0.0, text="starting...")
    live = st.empty()
    seen: list[dict] = []

    def on_trial(record: dict) -> None:
        seen.append(record)
        done = len(seen)
        best = max((t["score"] for t in seen if t.get("score") is not None), default=None)
        label = f"attempt {done} of {n_trials}" + (f" · best so far {best:.4f}" if best else "")
        progress_bar.progress(done / n_trials, text=label)
        live.dataframe(trials_table(seen[::-1]).head(8), use_container_width=True, hide_index=True)

    with st.spinner("Training models..."):
        result = run_study(
            dataset=dataset,
            model=model,
            strategy=strategy,
            n_trials=n_trials,
            folds=folds,
            store=store,
            tags=[t.strip() for t in tags.split(",") if t.strip()],
            notes=notes,
            progress=on_trial,
        )
    progress_bar.empty()
    live.empty()
    st.session_state["last_result"] = result

result = st.session_state.get("last_result")

if result is not None:
    st.divider()
    eyebrow("Result")
    friendly_name = FRIENDLY.get(result.strategy, (result.strategy, ""))[0]
    st.subheader(f"{friendly_name} on {result.dataset}")

    if result.advisor_note:
        if "falling back" in result.advisor_note or "failing" in result.advisor_note:
            st.warning(result.advisor_note)
        else:
            st.info(result.advisor_note)

    if result.best_trial is None:
        st.error("No attempt finished successfully. Open the table below to see what went wrong.")
    else:
        cols = st.columns(4)
        cols[0].metric("Best score found", f"{result.best_score:.4f}")
        cols[1].metric("Checked against held-out data", f"{result.val_metrics[PRIMARY_METRIC]:.4f}")
        cols[2].metric("Final honest score", f"{result.test_metrics[PRIMARY_METRIC]:.4f}")
        cols[3].metric("Time taken", f"{result.duration_s:.1f}s")

        st.plotly_chart(convergence_chart({result.strategy: result.score_curve()}), use_container_width=True)

        with st.expander("Every attempt, and the winning settings"):
            st.plotly_chart(trial_scatter(pd.DataFrame(result.trials)), use_container_width=True)
            table = trials_table(result.trials)
            st.dataframe(table, use_container_width=True, hide_index=True)
            st.download_button(
                "Download as CSV",
                table.to_csv(index=False).encode(),
                file_name=f"{result.study_id}-trials.csv",
                mime="text/csv",
            )
            st.json(result.best_params)
            if result.advisor_stats:
                st.json(result.advisor_stats)

        st.markdown("#### Ship it?")
        st.caption(
            "The winner is retrained and compared to the current best model on data neither has seen. "
            "It only replaces the champion if it genuinely wins."
        )
        dcol1, dcol2 = st.columns([1, 3])
        force = dcol2.checkbox("Force it through anyway", value=False)
        if dcol1.button("Submit"):
            decision = Registry().submit(
                dataset=result.dataset,
                model=result.model,
                params=result.best_params,
                study_id=result.study_id,
                store=store,
                force=force,
            )
            (st.success if decision.promoted else st.warning)(f"**{decision.action}** - {decision.reason}")
else:
    st.info("Pick a dataset and a strategy on the left, then press **Run it**.")
