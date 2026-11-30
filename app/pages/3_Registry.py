"""The deployment side: who is champion, why, and how to undo it."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from _theme import hero

from _shared import page_setup, sidebar_explainer, sidebar_status, what_happens

from hyperpilot.explain import build_context
from hyperpilot.models import PRIMARY_METRIC
from hyperpilot.registry import Registry

page_setup("Registry", "🚦")
store = sidebar_status()
registry = Registry()

hero("Ships only if it <em>earns</em> it.", "Beats the champion on unseen data, or it does not go.")
what_happens(
    "Finding a good model is only half of it. Something has to decide which "
    "one is actually in use, and that is this page. One current champion, per "
    "dataset.",
    "A new model only takes the crown if it beats the current one on rows that "
    "were **not** used to pick it. That distinction is the important bit: a "
    "model judged on the same rows it was tuned on will always look better "
    "than it is, the way revising the exact exam paper flatters your mark.",
    "Every swap is written into a log with a reason, and any older version can "
    'be put back. So the question "why is this the one we are using" always '
    "has an answer.",
)

keys = registry.keys()
if not keys:
    st.info("Nothing here yet. Run a study and press **Submit**.")
    st.stop()

key = st.selectbox("Registry key", keys)
champ = registry.champion(key)

if champ is None:
    st.warning(f"`{key}` has archived versions but no champion pointer.")
else:
    cols = st.columns(4)
    cols[0].metric("champion version", champ["version"])
    cols[1].metric(f"validation {PRIMARY_METRIC}", f"{champ['val_metrics'][PRIMARY_METRIC]:.4f}")
    cols[2].metric(f"test {PRIMARY_METRIC}", f"{champ['test_metrics'][PRIMARY_METRIC]:.4f}")
    cols[3].metric("registered", champ.get("registered_at", "-"))
    with st.expander("Champion configuration"):
        st.json(champ.get("params", {}))
        st.caption(f"from study `{champ.get('study_id')}`")

st.divider()
st.subheader("Version history")
history = registry.history(key)
if history:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "version": h.get("version"),
                    "decision": h.get("decision"),
                    f"validation {PRIMARY_METRIC}": (h.get("val_metrics") or {}).get(PRIMARY_METRIC),
                    f"test {PRIMARY_METRIC}": (h.get("test_metrics") or {}).get(PRIMARY_METRIC),
                    "registered": h.get("registered_at"),
                    "study_id": h.get("study_id"),
                }
                for h in reversed(history)
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

st.subheader("Rollback")
promoted = [h["version"] for h in history if h.get("decision") == "promoted"]
if len(promoted) < 2:
    st.caption("Needs at least two promoted versions before there is anything to roll back to.")
else:
    target = st.selectbox("Roll back to", [v for v in reversed(promoted) if v != (champ or {}).get("version")])
    reason = st.text_input("Reason (recorded in the deployment log)", "Performance regression in production.")
    if st.button("Roll back", type="primary"):
        decision = registry.rollback(key, to_version=target, store=store, reason=reason)
        st.success(f"Champion is now `{decision.version}`.")
        st.rerun()

st.divider()
st.subheader("Deployment log")
deployments = store.list_deployments(limit=100)
if deployments:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "when": d.get("decided_at"),
                    "action": d.get("action"),
                    "key": d.get("key"),
                    "version": d.get("version"),
                    "candidate": d.get("candidate_score"),
                    "champion": d.get("champion_score"),
                    "reason": d.get("reason"),
                }
                for d in deployments
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.caption("No deployment decisions recorded yet.")


sidebar_explainer(build_context(page="Registry", registry_key=key), key="registry")
