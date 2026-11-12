"""HyperPilot - home page and single-study runner.

streamlit run app/Home.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from _shared import convergence_chart, page_setup, sidebar_status, trial_scatter, trials_table

from hyperpilot import __version__
from hyperpilot.data import dataset_choices
from hyperpilot.models import PRIMARY_METRIC
from hyperpilot.optimize import run_study
from hyperpilot.registry import Registry
from hyperpilot.search import STRATEGY_LABELS
from hyperpilot.spaces import MODEL_NAMES, describe_space, get_space

page_setup("Run a study")
store = sidebar_status()

st.title("HyperPilot")
st.caption(
    f"LLM-guided hyperparameter optimization with a gated deployment step · v{__version__} · "
    f"objective: {PRIMARY_METRIC}"
)

with st.expander("What this tool does", expanded=False):
    st.markdown(
        """
**The problem.** Hyperparameter search is mostly budget spent on configurations a
practitioner would have known not to try. Random search wastes the whole budget
exploring; TPE needs a dozen observations before its surrogate is worth anything.

**The idea.** A language model has read the documentation and the papers. Ask it
to propose the *opening* configurations from the model family, the dataset shape
and the results so far, then hand over to TPE once there is enough data to fit a
surrogate on. That is the `hybrid` strategy.

**The guardrails.** Every LLM proposal is clipped into the declared search space,
de-duplicated against history, and labelled with where it came from. If the API
key is missing or a call fails, the trial is a random draw labelled
`gemini:fallback-random` -- the leaderboard never credits the model for a result
it did not produce.

**The deployment step.** A winning configuration is refitted and compared to the
current champion on a held-out validation split. It only ships if it wins by the
configured margin; the test split is read once, for reporting. Every promote,
reject and rollback is written to the experiment store with a reason.
        """
    )

# -- controls --------------------------------------------------------------
left, right = st.columns([2, 3], gap="large")

with left:
    st.subheader("Configure")
    choices = dataset_choices()
    dataset = st.selectbox("Dataset", [c[0] for c in choices], format_func=lambda k: dict(choices)[k])
    model = st.selectbox("Model family", MODEL_NAMES, index=MODEL_NAMES.index("hist_gradient_boosting"))
    strategy = st.radio(
        "Search strategy",
        list(STRATEGY_LABELS),
        index=list(STRATEGY_LABELS).index("hybrid"),
        format_func=lambda k: STRATEGY_LABELS[k],
    )
    n_trials = st.slider("Trial budget", 4, 40, 12)
    folds = st.slider("CV folds", 2, 5, 3)
    tags = st.text_input("Tags (comma separated)", "")
    notes = st.text_input("Notes", "")
    run = st.button("Run study", type="primary", use_container_width=True)

with right:
    st.subheader("Search space")
    st.caption(f"`{model}` - the single definition shared by all four strategies.")
    st.code(describe_space(get_space(model)), language="json")

    st.subheader("How a trial is scored")
    st.markdown(
        """
| Split | Read by | Decides |
| :--- | :--- | :--- |
| `train` | the search loop, stratified K-fold CV | which configuration wins the study |
| `validation` | the registry's promotion gate | whether the winner replaces the champion |
| `test` | reporting only, once | the number published in the README |

Keeping the deployment gate off the test split is what makes the published
score an honest estimate rather than a number the search already optimised for.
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
        label = f"trial {done}/{n_trials}" + (f" · best {PRIMARY_METRIC} {best:.4f}" if best else "")
        progress_bar.progress(done / n_trials, text=label)
        live.dataframe(trials_table(seen[::-1]).head(8), use_container_width=True, hide_index=True)

    with st.spinner("Running trials..."):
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
    st.subheader(f"Study `{result.study_id}`")

    if result.advisor_note:
        if "falling back" in result.advisor_note or "failing" in result.advisor_note:
            st.warning(result.advisor_note)
        else:
            st.info(result.advisor_note)

    if result.best_trial is None:
        st.error("No trial completed successfully. Check the trial table for errors.")
    else:
        cols = st.columns(4)
        cols[0].metric(f"best CV {PRIMARY_METRIC}", f"{result.best_score:.4f}")
        cols[1].metric(f"validation {PRIMARY_METRIC}", f"{result.val_metrics[PRIMARY_METRIC]:.4f}")
        cols[2].metric(f"test {PRIMARY_METRIC}", f"{result.test_metrics[PRIMARY_METRIC]:.4f}")
        cols[3].metric("wall clock", f"{result.duration_s:.1f}s")

        st.plotly_chart(
            convergence_chart({result.strategy: result.score_curve()}),
            use_container_width=True,
        )
        st.plotly_chart(
            trial_scatter(pd.DataFrame(result.trials)),
            use_container_width=True,
        )

        table = trials_table(result.trials)
        st.markdown("**Every trial** (the table view behind both charts)")
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.download_button(
            "Download trials as CSV",
            table.to_csv(index=False).encode(),
            file_name=f"{result.study_id}-trials.csv",
            mime="text/csv",
        )

        with st.expander("Winning configuration"):
            st.json(result.best_params)
            st.json(result.test_metrics)
        if result.advisor_stats:
            with st.expander("Advisor telemetry"):
                st.json(result.advisor_stats)

        st.markdown("**Deploy**")
        st.caption(
            "Submitting refits the winner on the training split and compares it to the current "
            "champion on validation. It only ships if it clears the margin."
        )
        dcol1, dcol2 = st.columns([1, 3])
        force = dcol2.checkbox("Force promotion (bypass the gate)", value=False)
        if dcol1.button("Submit to registry"):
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
    st.info("Configure a study on the left and press **Run study**.")
