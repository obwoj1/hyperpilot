"""Upload a table, watch it get tuned.

Every other page runs on datasets we chose. This one runs on whatever the
visitor brings, which is the only honest demonstration that the thing works on
something we did not pick in advance.

The tuning is deliberately shown trial by trial rather than behind a spinner.
Watching the best-so-far line step up, stall, and step up again *is* the
explanation of what hyperparameter search is, and it needs no vocabulary.
"""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st
from _theme import hero, verdict

from _shared import (
    SERIES_1,
    STRATEGY_COLORS,
    SURFACE,
    TEXT_MUTED,
    TEXT_SECONDARY,
    cost_note,
    page_setup,
    sidebar_explainer,
    sidebar_status,
    what_happens,
)

from hyperpilot.config import get_settings
from hyperpilot.data import (
    MIN_UPLOAD_ROWS,
    dataset_from_frame,
    describe_upload,
    sample_frame,
    save_upload,
    target_candidates,
)
from hyperpilot.explain import build_context
from hyperpilot.models import PRIMARY_METRIC
from hyperpilot.optimize import run_study
from hyperpilot.registry import Registry
from hyperpilot.spaces import MODEL_NAMES, explain_params
from hyperpilot.store.base import MAX_STORED_UPLOADS

#: The objective's name as a human writes it. PRIMARY_METRIC is "roc_auc",
#: which is a dict key, not something to print at 32px.
METRIC_LABEL = "ROC-AUC"

FRIENDLY = {
    "random": "Random guessing",
    "optuna": "Statistical search",
    "claude": "AI advisor (Claude)",
    "gemini": "AI advisor (Gemini)",
    "hybrid": "AI, then statistics",
}

page_setup("Your own data", "📤")
store = sidebar_status()

hero(
    "Bring your <em>own</em> table.",
    "Upload a spreadsheet, pick the column you want predicted, and watch the search happen.",
)
what_happens(
    "Everything the rest of the app does to its own data, this page does to "
    "yours. Drop in a spreadsheet and watch the whole thing happen to it.",
    "First it asks **which column is the answer**, because it has no way of "
    "knowing. A table of customers could be used to predict whether they left, "
    "or whether they upgraded. Same file, completely different question. Once "
    "you say which one, every other column automatically becomes a clue it is "
    "allowed to use.",
    "It only offers columns with exactly two possible values, because this "
    "whole app answers yes-or-no questions. Then it trains the same kind of "
    "model again and again with different settings, and shows you the best one "
    "it found and how quickly it found it.",
    "At the end it shows two scores. The first is from the data it was allowed "
    "to learn on. The second is from rows it had never seen, and that one is "
    "always lower and always the one to trust.",
)


# ---------------------------------------------------------------- 1. upload
uploaded = st.file_uploader(
    "Your data file",
    type=["csv"],
    help=f"A CSV with one row per example and at least {MIN_UPLOAD_ROWS} rows. "
    "One column holds the answer you want predicted; the rest are what it learns from.",
)

# Said plainly and before the upload, not buried in a policy nobody opens.
# This is a public app: a file dropped here is kept so the result can be
# checked later, and anyone can read the leaderboard it appears in.
st.caption(
    f"This is a public demo. A table you upload is **stored** so the run can be "
    f"reproduced and challenged later, and it is **visible to anyone** using the app. "
    f"The newest {MAX_STORED_UPLOADS} are kept. Please do not upload anything private."
)

# Nobody arrives holding a suitable CSV. Without a file to hand, the page is
# a dead end and the reader never sees what it does, so it carries its own.
SAMPLE_NAME = "sample_customers.csv"


@st.cache_data
def _sample_csv() -> bytes:
    return sample_frame().to_csv(index=False).encode()


if uploaded is None and not st.session_state.get("use_sample"):
    st.caption("No file yet. The answer column needs exactly two possible values, like yes/no, 0/1 or pass/fail.")
    a, b = st.columns(2)
    a.download_button(
        "Download a sample CSV",
        data=_sample_csv(),
        file_name=SAMPLE_NAME,
        mime="text/csv",
        width="stretch",
        help="700 made-up customers, one column saying whether each one left.",
    )
    if b.button("Or just load the sample", width="stretch"):
        st.session_state["use_sample"] = True
        st.rerun()
    # Somebody who has not uploaded anything yet still has questions, and
    # "what is this page for" is the most common one.
    sidebar_explainer(build_context(page="Your own data", state="no file chosen yet"), key="upload")
    st.stop()

if uploaded is not None:
    source_name = uploaded.name
    try:
        df = pd.read_csv(io.BytesIO(uploaded.getvalue()))
    except Exception as exc:
        st.error(f"That file could not be read as a CSV. {type(exc).__name__}: {exc}")
        st.stop()
else:
    source_name = SAMPLE_NAME
    df = sample_frame()

if df.empty:
    st.error("That file has no rows in it.")
    st.stop()

st.success(f"Read **{len(df):,} rows** and **{df.shape[1]} columns** from `{source_name}`.")
with st.expander("Look at the first few rows"):
    st.dataframe(df.head(10), width="stretch")


# ------------------------------------------------------- 2. pick the target
candidates = target_candidates(df)
if not candidates:
    st.error(
        "No column in this file has exactly two different values, so there is "
        "nothing here to predict two ways. This tool does yes/no questions."
    )
    st.stop()

panel = st.container(border=True)
left, right = panel.columns(2)
target = left.selectbox(
    "Which column is the answer?",
    candidates,
    help="The thing you want predicted. Everything else becomes a clue.",
)

report = describe_upload(df, target)
labels = report["labels"]

positive = right.selectbox(
    'Which value counts as "yes"?',
    labels,
    index=len(labels) - 1 if labels else 0,
    help="The outcome you care about catching. The score measures how well it is ranked above the other one.",
)

for message in report["errors"]:
    st.error(message)
for message in report["warnings"]:
    st.warning(message)

if report["errors"]:
    st.stop()


# ------------------------------------------------------------ 3. the search
controls = st.container(border=True)
c1, c2, c3 = controls.columns([1.4, 1, 1])
strategy = c1.selectbox(
    "Who picks the settings?",
    ["claude", "optuna", "random", "hybrid", "gemini"],
    format_func=lambda k: FRIENDLY.get(k, k),
)
n_trials = c2.slider("How many attempts", 4, 30, 8)
with c3, st.expander("Advanced"):
    model = st.selectbox("Model family", MODEL_NAMES, index=MODEL_NAMES.index("hist_gradient_boosting"))
    seed = st.number_input("Seed", value=472, step=1)

cost_note(n_trials=n_trials, folds=get_settings().cv_folds, model=model)
go_button = st.button("Tune it", type="primary", width="stretch")


def live_chart(scores: list[float], sources: list[str]):
    """Per-attempt score as points, best-so-far as a step line.

    Points are coloured by who proposed them, so a fallback to a random draw is
    visible on the chart rather than buried in a stats dict.
    """
    import plotly.graph_objects as go

    best, running = [], None
    for s in scores:
        if s is not None and (running is None or s > running):
            running = s
        best.append(running)

    x = list(range(1, len(scores) + 1))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=best,
            mode="lines",
            name="best so far",
            line=dict(color=SERIES_1, width=3, shape="hv"),
            hovertemplate=f"best after %{{x}}: {METRIC_LABEL} %{{y:.4f}}<extra></extra>",
        )
    )
    fallback = ["fallback" in (s or "") for s in sources]
    fig.add_trace(
        go.Scatter(
            x=x,
            y=scores,
            mode="markers",
            name="each attempt",
            marker=dict(
                color=[TEXT_MUTED if f else STRATEGY_COLORS.get(strategy, SERIES_1) for f in fallback],
                size=9,
                line=dict(color=SURFACE, width=2),
            ),
            hovertemplate=f"attempt %{{x}}: {METRIC_LABEL} %{{y:.4f}}<extra></extra>",
        )
    )
    fig.update_layout(
        height=380,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        margin=dict(l=56, r=24, t=32, b=48),
        font=dict(color=TEXT_SECONDARY, size=13),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(title="attempt", gridcolor="#e2e8f0", zeroline=False, dtick=1),
        yaxis=dict(title=METRIC_LABEL, gridcolor="#e2e8f0", zeroline=False),
    )
    return fig


if go_button:
    # Persist the table before training it. A run whose data vanished with the
    # browser session can never be challenged: the next candidate would be
    # scored on a split nobody can rebuild, so "beats the champion on unseen
    # data" would stop being a true statement for uploads. Persisting first
    # also means the dataset id, not a filename, is what the study records.
    try:
        dataset_id = save_upload(
            df.to_csv(index=False),
            target=target,
            positive_label=positive,
            source_name=source_name,
            store=store,
        )
    except Exception as exc:
        st.error(f"That table could not be stored, so it was not run. {exc}")
        st.stop()

    try:
        dataset = dataset_from_frame(df, target=target, positive_label=positive, name=dataset_id, seed=int(seed))
    except Exception as exc:
        st.error(f"That table could not be prepared for training. {exc}")
        st.stop()

    st.caption(
        f"Split three ways: **{len(dataset.X_train):,}** rows to search on, "
        f"**{len(dataset.X_val):,}** to check the winner, "
        f"**{len(dataset.X_test):,}** held back and read once."
    )

    headline = st.empty()
    chart_slot = st.empty()
    status = st.empty()
    bar = st.progress(0.0)

    scores: list[float] = []
    sources: list[str] = []

    def on_trial(record: dict) -> None:
        scores.append(record.get("score"))
        sources.append(record.get("source", ""))
        n = len(scores)
        done = [s for s in scores if s is not None]
        best = max(done) if done else None

        with headline.container():
            m1, m2, m3 = st.columns(3)
            m1.metric("Attempt", f"{n} of {n_trials}")
            m2.metric(f"Best {METRIC_LABEL}", f"{best:.4f}" if best else "-")
            m3.metric("Just scored", f"{record['score']:.4f}" if record.get("score") else "failed")

        chart_slot.plotly_chart(live_chart(scores, sources), width="stretch", key=f"live-{n}")

        who = record.get("source", "")
        tried = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record["params"].items())
        note = "random draw (the advisor could not be reached)" if "fallback" in who else f"proposed by {who}"
        status.caption(f"**Attempt {n}** · {note} · `{tried}`")
        bar.progress(n / n_trials)

    with st.spinner("Tuning..."):
        result = run_study(
            dataset=dataset,
            model=model,
            strategy=strategy,
            n_trials=n_trials,
            seed=int(seed),
            store=store,
            tags=["upload"],
            notes=f"uploaded file: {source_name}",
            progress=on_trial,
        )

    bar.empty()
    status.empty()
    st.session_state["upload_result"] = result
    # The explanation below names the target and the positive label. Keep the
    # ones this run used: the dropdowns can be changed afterwards without
    # re-running, and the text would then describe a run that never happened.
    st.session_state["upload_context"] = {"target": target, "positive": positive, "labels": list(labels)}
    st.session_state["upload_dataset_id"] = dataset_id


result = st.session_state.get("upload_result")
context = st.session_state.get("upload_context") or {}
ran_target = context.get("target", target)
ran_positive = context.get("positive", positive)
ran_labels = context.get("labels", labels)

if result and result.best_score:
    first = next((t["score"] for t in result.trials if t.get("score")), None)
    gain = result.best_score - first if first else 0.0
    stats = result.advisor_stats or {}
    fell_back = stats.get("fallback_random", 0)

    # Two numbers and one clause. The earlier version also spelled out the
    # arithmetic and repeated what had been held constant, which is three
    # facts competing for the same glance.
    verdict(
        f"{result.best_score:.4f} {METRIC_LABEL}.",
        f"The first attempt scored <b>{first:.4f}</b>. The best one scored "
        f"<b>{result.best_score:.4f}</b>. Nothing changed but the settings."
        if first
        else "The search completed.",
        flat=gain <= 0,
    )

    if fell_back:
        st.warning(
            f"{fell_back} of {len(result.trials)} attempts were random draws because the "
            "advisor could not be reached, and are labelled as such. They are not "
            "evidence about the AI."
        )

    # -- one sentence, then everything else folded away ---------------
    # The first version of this block put four metrics, two columns and five
    # settings on screen at once. All of it true, none of it readable: a
    # reader who does not already know which number matters has to decide,
    # and deciding is the thing they came here to avoid. So the page shows
    # one number in words, one honest caveat, and hides the rest behind two
    # closed expanders for whoever actually wants them.
    other = next((lab for lab in ran_labels if lab != ran_positive), "the other value")
    st.markdown(
        f"#### What {result.best_score:.4f} means\n\n"
        f"Pick one row at random where `{ran_target}` is **{ran_positive}**, and one where it is "
        f"**{other}**. The model scores the **{ran_positive}** one higher "
        f"**{result.best_score:.0%} of the time**.\n\n"
        f"A coin flip would be 50%. Perfect would be 100%."
    )

    held_back = result.test_metrics.get(PRIMARY_METRIC)
    if isinstance(held_back, (int, float)):
        drift = result.best_score - held_back
        st.markdown(
            f"#### On rows it had never seen: {held_back:.0%}\n\n"
            + (
                "Close to the number above, which is the good case. The search found "
                "something real rather than something that only suited the rows it was "
                "scored on."
                if drift < 0.05
                else "Lower than the number above. That gap is the search fitting the rows it "
                "was judged on. The lower number is the honest one."
            )
        )

    with st.expander("The five dials it turned"):
        st.caption("Nothing about your data or the model changed during the search. Only these did.")
        for name, value, why in explain_params(result.best_params):
            shown = f"{value:.4g}" if isinstance(value, float) else value
            st.markdown(f"**{name}** = `{shown}`  \n{why}")

    with st.expander("Every number, if you want them"):
        pretty = {
            "roc_auc": METRIC_LABEL,
            "f1": "F1",
            "log_loss": "Log loss",
            "accuracy": "Accuracy",
        }
        rows = [
            {
                "metric": pretty.get(k, k),
                "picked on": result.val_metrics.get(k),
                "never seen": result.test_metrics.get(k),
            }
            for k in sorted(set(result.val_metrics) | set(result.test_metrics))
            if isinstance(result.val_metrics.get(k), (int, float))
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(
            "Two columns because the data was cut three ways. The search only saw the "
            "training rows. **Picked on** is the slice used to choose the winner, so it "
            "flatters itself. **Never seen** was read once, at the end. That is the "
            "column to quote."
        )

    # -- the same gate the built-in datasets go through ---------------
    # Uploads were a dead end before this: you could tune a model on your own
    # table and then had nowhere to put it. Now the table is stored, so the
    # candidate can be judged against a champion on rows that were not used to
    # pick either of them, exactly as a catalogue dataset is.
    stored_id = st.session_state.get("upload_dataset_id")
    if stored_id:
        st.markdown("#### Ship it")
        st.caption(
            "Submit this model as the champion for your table. It only takes the "
            "crown if it beats the current one on the rows held back from both."
        )
        scol1, scol2 = st.columns([1, 3])
        upload_force = scol2.checkbox("Force", value=False, key="upload_force")
        if scol1.button("Ship it", key="upload_ship"):
            try:
                decision = Registry().submit(
                    dataset=stored_id,
                    model=result.model,
                    params=result.best_params,
                    study_id=result.study_id,
                    seed=int(seed),
                    store=store,
                    force=upload_force,
                )
            except Exception as exc:
                st.error(f"Could not submit this model. {exc}")
            else:
                (st.success if decision.promoted else st.warning)(f"**{decision.action}** - {decision.reason}")
                st.caption(f"Registry key: `{Registry.key_for(stored_id, result.model)}`. See the Registry page.")


# -- the explainer, last, so it can see everything the page knows ----------
_raw_test_auc = result.test_metrics.get("roc_auc") if result else None
_test_auc = f"{_raw_test_auc:.4f}" if isinstance(_raw_test_auc, (int, float)) else None
sidebar_explainer(
    build_context(
        page="Your own data (an uploaded table)",
        file=source_name,
        rows=len(df),
        columns=df.shape[1],
        answer_column=ran_target,
        counts_as_yes=ran_positive,
        dropped_columns="; ".join(report["warnings"]) or None,
        model_family=model if go_button or result else None,
        who_picked_the_settings=result.strategy if result else None,
        attempts=len(result.trials) if result else None,
        best_validation_roc_auc=f"{result.best_score:.4f}" if result and result.best_score else None,
        test_roc_auc=_test_auc,
        winning_settings=result.best_params if result else None,
        attempts_that_fell_back_to_random=(result.advisor_stats or {}).get("fallback_random") if result else None,
    ),
    key="upload",
)
