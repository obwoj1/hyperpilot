"""HyperPilot - home page and single-study runner.

    streamlit run app/main.py   # Home is a page of the app shell, not the entry point

This page is written for someone who has never seen the project. The plain
language is deliberate and so is what is *missing*: search-space JSON, fold
counts and advisor telemetry are real, but they are not what the page is for.
They live under "Under the hood", one click away, for the questions that
actually get asked.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from _theme import hero, stats

from _shared import (
    convergence_chart,
    cost_note,
    page_setup,
    sidebar_explainer,
    sidebar_status,
    trial_scatter,
    trials_table,
    what_happens,
)

from hyperpilot.config import get_settings
from hyperpilot.data import dataset_choices
from hyperpilot.explain import build_context
from hyperpilot.models import PRIMARY_METRIC
from hyperpilot.optimize import run_study
from hyperpilot.registry import Registry
from hyperpilot.search import STRATEGY_LABELS
from hyperpilot.spaces import MODEL_NAMES, describe_space, get_space

page_setup("Run a study")
store = sidebar_status()
settings = get_settings()

#: Plain names for the strategies. Keys are the real ids; only wording changes.
#:
#: The hybrid label follows the configured provider rather than naming one.
#: It read "Gemini, then TPE" after the default moved to Claude, so the page
#: was telling visitors which model had proposed a configuration and getting
#: it wrong. Naming the wrong model is the same failure as crediting the LLM
#: for a random draw.
FRIENDLY = {
    "random": "Random",
    "optuna": "Statistical (TPE)",
    "gemini": "Gemini",
    "claude": "Claude",
    "hybrid": f"{settings.llm_provider.capitalize()}, then TPE",
}

hero("Tune models in <em>fewer tries</em>.", "AI-proposed settings, measured against the classics.")
what_happens(
    "A model has settings that someone has to choose: how cautious it is, how "
    "complicated it is allowed to get. Nobody knows the right ones in advance, "
    "so the normal thing to do is guess, try it, and guess again.",
    "Press Run and that is what happens here, over and over. Each attempt "
    "trains a real model on the same data, with a different set of settings. "
    "Nothing else changes between attempts. Only the settings.",
    "Every attempt gets a score for how well it tells the two answers apart. "
    "The **Strategy** box picks who does the guessing: pure chance, a standard "
    "statistical tool, or an AI that is shown the results so far and asked what "
    "to try next.",
    "The question this project is asking is not who ends up with the best "
    "score. Given enough attempts they all get there. It is **who gets there "
    "in the fewest attempts**, because every attempt costs real time.",
)

stats(
    [
        ("5", "strategies"),
        ("60/20/20", "data split"),
        ("0.047", "AUC between best and worst settings"),
        ("1", "shared loop"),
    ]
)

# -- controls --------------------------------------------------------------
with st.container(border=True):
    c1, c2, c3 = st.columns([3, 3, 2])
    choices = dataset_choices(include_uploads=True, store=store)
    dataset = c1.selectbox("Dataset", [c[0] for c in choices], format_func=lambda k: dict(choices)[k])
    strategy = c2.selectbox(
        "Strategy",
        list(STRATEGY_LABELS),
        index=list(STRATEGY_LABELS).index(settings.llm_provider),
        format_func=lambda k: FRIENDLY.get(k, k),
    )
    n_trials = c3.number_input("Attempts", min_value=4, max_value=40, value=8, step=1)

    b1, b2 = st.columns([1, 3])
    run = b1.button("Run", type="primary", use_container_width=True)
    with b2.expander("Advanced"):
        a1, a2 = st.columns(2)
        model = a1.selectbox("Model family", MODEL_NAMES, index=MODEL_NAMES.index("hist_gradient_boosting"))
        folds = a2.slider("CV folds", 2, 5, 3)
        tags = a1.text_input("Tags", "")
        notes = a2.text_input("Notes", "")
        st.caption(f"Search space for `{model}`")
        st.code(describe_space(get_space(model)), language="json")
    cost_note(n_trials=n_trials, folds=folds, model=model, dataset=dataset)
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
    st.subheader(f"{FRIENDLY.get(result.strategy, result.strategy)} · {result.dataset}")

    if result.advisor_note:
        if "falling back" in result.advisor_note or "failing" in result.advisor_note:
            st.warning(result.advisor_note)
        else:
            st.info(result.advisor_note)

    if result.best_trial is None:
        st.error("No attempt finished. See the table below.")
    else:
        cols = st.columns(4)
        cols[0].metric("Best score", f"{result.best_score:.4f}")
        cols[1].metric("Validation", f"{result.val_metrics[PRIMARY_METRIC]:.4f}")
        cols[2].metric("Test", f"{result.test_metrics[PRIMARY_METRIC]:.4f}")
        cols[3].metric("Time", f"{result.duration_s:.1f}s")

        st.plotly_chart(convergence_chart({result.strategy: result.score_curve()}), use_container_width=True)

        with st.expander("All attempts"):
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

        dcol1, dcol2 = st.columns([1, 3])
        force = dcol2.checkbox("Force", value=False)
        if dcol1.button("Ship it"):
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
    st.caption("No results yet.")


# -- what was specified, against what exists ------------------------------
# On the page rather than in a document nobody opens. The original proposal
# named a stack that was not built, and the honest thing is to say so where
# the work is, with the reasoning, rather than hope it goes unnoticed.
what_happens(
    "The proposal this project started from named a particular stack. Some of "
    "it was built, some of it was built differently, and some of it was "
    "deliberately not built. Here is all three.",
    "**Built as asked.** The Gemini API is one of the five ways of choosing "
    "settings, on exactly the same footing as the others. MongoDB holds every "
    "run and every attempt. Testing is unit, integration and system level, and "
    "there is a lot of it.",
    "**Built, on different infrastructure.** The proposal asked for Google "
    "Cloud Build with automatic rollback when a model gets worse. The rollback "
    "is real and you can use it on the Registry page, with a written reason and "
    "a full history. It runs on GitHub Actions rather than Cloud Build. The "
    "proposal asked for a React interface with Google Charts; this is Streamlit "
    "and Plotly, which one person can keep correct while also running the "
    "experiments.",
    "**Not built, on purpose.** No Kubernetes, no microservices, no "
    "role-based access control. Those are answers to problems this project does "
    "not have: there is one service, one experiment and no private data. "
    "Building them would have taken the time that produced the actual "
    "measurement, and a semester project with impressive infrastructure and no "
    "result is a worse project.",
    "**And one thing the proposal did not ask for at all**, which turned out to "
    "matter more than any of it: screening the datasets for whether tuning "
    "changes anything before running the experiment. On the dataset originally "
    "chosen, the gap between the best and worst settings was small enough to be "
    "noise, which means no strategy could have been shown to beat another there. "
    "That check is the reason there is a result to report.",
    label="What was asked for, and what was built",
)


# -- the explainer, last, so it can see the run that is on screen ---------
sidebar_explainer(
    build_context(
        page="Run a study (one strategy on a built-in dataset)",
        dataset=result.dataset if result else dataset,
        model_family=result.model if result else None,
        who_picked_the_settings=result.strategy if result else strategy,
        attempts=len(result.trials) if result else n_trials,
        best_validation_score=f"{result.best_score:.4f}" if result and result.best_score else None,
        winning_settings=result.best_params if result else None,
        advisor_stats=result.advisor_stats if result else None,
    ),
    key="home",
)
