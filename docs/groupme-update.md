# Message to send

Copy from the block below. Not part of the project, just somewhere to read it
from that you can click open.

---

Big update, app is live and public, no sign in needed:
https://hyperpilot.streamlit.app

New since last time:

**Bring your own data.** Upload any spreadsheet and watch it get tuned live,
attempt by attempt. There's a sample file built into the page so you don't
need to find a CSV, just hit "Or just load the sample" and then "Tune it".
https://hyperpilot.streamlit.app/Your_own_data

**An AI explainer in the sidebar.** Open the sidebar on any page and there's a
chat that answers questions about whatever is on screen. What is ROC-AUC, what
do these settings do, why three splits. It only talks about the real numbers
on the page, it can't make results up. Runs on Sonnet so it's cheap.

**Shane** — two things on Mongo. Your cluster works, I connected to it and
wrote to it from the live site earlier. But MONGODB_URI is not in the
Streamlit secrets right now, the app is saying "No MONGODB_URI set" so
everything is going to a local file instead. Can you check if it got dropped
when the secrets were edited. Second thing, that URI has the password in it
and it was posted in this chat and committed to the repo, so please rotate it
in Atlas and send the new one to me direct rather than here.

**Tariq** — your mongo store PR is merged, it was closed by mistake. 11 tests
that exercise the Mongo code without needing the cluster, which is exactly
what was missing. Good catch on the projection test.

**Elijah** — the app is public now so the "no access" thing is fixed, you can
record. Best thing to film is the upload page above. Load the sample, hit Tune
it, and just let the chart run. You can see it find something better on
attempt 2, stall, then creep up. That explains the whole project without a
single technical word.

**Kasaan** — you still haven't accepted the GitHub invite, check your email.

Recordings: 2-3 min each is plenty. Elijah take the demo, Shane take the
storage side since you built it.

Where commits stand: me 39, Tariq 14, Shane 6, Elijah 0. Elijah you need at
least one on there, even a docs fix counts, he's grading contribution.

195 tests passing, both experiments re-run clean, results written up in the
README including the one that came back null.
