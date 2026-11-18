# The final outline, measured against the code that exists

Review of `COSC 472 final outline.pdf` (Shane, Nov 16) against the HyperPilot
repo as of 2026-11-18. Written so the team can decide what we actually present.

**Short version:** the outline is a good *narrative* and a bad *build plan*. The
framing answers Dr. Dacon's four questions well and should survive into the
slides almost unchanged. But roughly two thirds of the machinery it names —
Vertex AI, GKE, Cloud Build, React, live production telemetry — is not built, is
not reachable before the deadline, and contributes no evidence for the claim the
project is actually making. The outline also has no evaluation section at all,
which is the one thing a course project is graded on.

---

## 1. What the outline commits us to

| Outline section | Specific commitments |
| :--- | :--- |
| **Problem** | Brute-force tuning is wasteful; deployed models degrade; rollback is manual |
| **Data** | (a) historical training metadata in MongoDB with search, (b) real-time telemetry from Google Cloud — inference latency, error rates, CPU/GPU utilization, traffic spikes, (c) code context — raw Python and YAML analyzed to understand the task |
| **Machine** | Dual engine: Gemini as "cognitive engine" reading code + history to predict ranges; Vertex AI + GKE as "infrastructure engine"; React frontend; microservices |
| **Method** | 5-step closed loop: contextual ingestion → predictive tuning → execution on Vertex AI → Cloud Build deploy to Kubernetes → active anomaly detection triggering automated rollback |

---

## 2. Status of each commitment

Green = working and tested today. Amber = partly there. Red = not built and not
reachable in the time left.

| Commitment | Status | Where it lives / what it would take |
| :--- | :--- | :--- |
| Gemini proposes hyperparameter configurations | **Green** | `search/gemini.py` — proposals clipped into the declared space, duplicates rejected, failures labelled |
| Historical metadata store, queryable | **Green** | `store/mongo.py`, including `search_trials()`; `store/local.py` is the no-credential fallback |
| History fed back into the next prompt | **Green** | `search/prompts.py` — ranked trial history is serialized into every call |
| Validation-gated promotion | **Green** | `registry.submit()` — refits, scores on validation, promotes only past a margin |
| Rollback | **Green** | `registry.rollback()` — reverses a promotion, archives rather than deletes |
| Reproducibility / lineage logging | **Green** | every trial records params, source, seed, timing, status |
| CI/CD pipeline | **Amber** | `.github/workflows/ci.yml` exists; **has never successfully run** — every run fails at startup |
| Serving endpoint | **Amber** | `serve/api.py` (FastAPI) exists, never deployed |
| "Code context" — Gemini reads the model's source | **Amber** | not built, but it is a prompt change, not an architecture change. Cheap. |
| React frontend | **Red** | we have Streamlit (5 pages, working). Rebuilding in React buys nothing and costs days |
| Vertex AI training execution | **Red** | needs a billing account, quota, service accounts. Training runs fine locally in seconds |
| GKE orchestration | **Red** | a Kubernetes cluster produces zero evidence for the claim and a large bill |
| Cloud Build | **Red** | GitHub Actions does the same job on the platform the repo already lives on |
| Real-time telemetry from deployed models | **Red** | there is no production traffic to measure. Latency, error rates and traffic spikes do not exist for a model nobody is calling |
| Active anomaly detection on live telemetry | **Red as written**, **amber as simulated** | see §4 — there is an honest version of this that is genuinely demoable |

Counting by section: of the eleven concrete systems the outline names, five are
built, two are partly built, and six cannot be built in the time remaining.

---

## 3. The gap nobody has flagged yet

**The outline contains no evaluation.** It describes what the platform *is* and
what it *solves*, but never says how we would show that any of it works. There
is no dataset, no metric, no baseline, no results table.

That is a problem, because the deliverable is graded on a reproducible result,
and because the project's actual claim is a measurable one:

> LLM-proposed configurations reach a given score in **fewer trials** than random
> search or TPE alone.

That claim is testable, the repo is built to test it, and the test has not been
run. Whatever we do with the cloud framing, the comparison on a real dataset
with three seeds is the thing that has to exist by the deadline.

The outline's own "Common Problems" section actually argues for us here. It
names **data leakage** — tuning on data that later gets scored — as a frequent
pitfall. Our three-way split (`train` tunes, `validation` gates deployment,
`test` is read once) is a direct, concrete answer to that, and it is a better
talking point than any amount of Kubernetes.

---

## 4. What is worth adding, and what is not

**Worth adding — simulated drift and automatic rollback.** This is the one red
item with an honest local version. Instead of telemetry from production traffic
we do not have:

1. take the promoted champion,
2. feed it a deliberately shifted slice of held-out data,
3. watch the rolling metric cross a threshold,
4. have the monitor call `registry.rollback()` on its own,
5. show the whole thing in the UI.

That is roughly a hundred lines on top of machinery that already exists, it
demos in thirty seconds, and it legitimately satisfies "Active Anomaly
Detection … triggers an automated rollback." We would present it as a simulation
driven by injected drift, and say so plainly.

**Worth adding — code context in the prompt.** The outline says Gemini analyzes
the model's code. Passing the estimator's signature and defaults into the prompt
is a small change to `prompts.py` and makes the claim true in a modest way.

**Not worth adding — everything else in red.** Vertex AI, GKE and Cloud Build
are infrastructure substitutions for things that already work. They consume the
days we need for the experiment, require a billing account none of us has
confirmed, and add no evidence. `Dockerfile` and `serve/api.py` keep that path
open and visible to a grader without us having to operate it.

---

## 5. Recommended position

Adopt the outline's framing. Present the architecture honestly in two columns:

| The platform as designed | What we built and measured |
| :--- | :--- |
| Gemini cognitive engine | ✅ implemented, with guardrails, measured against two baselines |
| MongoDB corporate memory | ✅ implemented, with a local fallback so it runs anywhere |
| Validation gate + rollback | ✅ implemented and tested |
| Drift → automatic rollback | ⚠️ demonstrated via injected drift, not production traffic |
| Vertex AI / GKE / Cloud Build | 📄 deployment path documented; out of scope for the course deliverable, and why |

Saying "we scoped this deliberately, here is the reasoning" is a stronger
position than half-finishing a Kubernetes deployment. `docs/DECISIONS.md`
already contains that reasoning in full.

---

## 6. Open questions for the team

These need answers before the slides are finalized. Marked with who can unblock
them.

1. **Are we building the GCP stack or presenting it as the documented path?**
   This is days of work and a billing account. It cannot be decided on the day.
2. **Does anyone have a Gemini API key?** Without one, every Gemini arm in the
   comparison is random search wearing a label, and the headline claim is
   untestable. This is the single hardest blocker.
3. **Does anyone have GCP billing enabled?** If the answer is no, question 1
   answers itself.
4. **What is our evaluation section?** Proposal: trials-to-baseline on one
   dataset, four strategies, three seeds, mean reported — including if the
   result is negative.
5. **Which dataset?** Unresolved and measurable in one command
   (`python scripts/dataset_headroom.py --trials 20`). Early numbers suggest
   tuning may barely move the score on any candidate, which would need a
   response — most likely a more hyperparameter-sensitive model family.
6. **Who accepts the GitHub invites?** The repo has been live since Nov 12 and
   nobody has joined. The course requires visible per-member commits.
7. **Does the outline replace the README framing, or sit alongside it?**

---

## 7. If the questions go unanswered

A default plan, so the project does not stall waiting on replies:

- Run the headroom script, pick the dataset with the most room, record why.
- Run the full comparison on whatever key is available; if there is no Gemini
  key, run `random` vs `optuna` and report the Gemini arms as not run, rather
  than reporting fallback randoms as an LLM result.
- Build the simulated drift monitor and the automatic rollback demo.
- Deploy the Streamlit app and record the walkthrough.
- Fill the README results table with real numbers.
- Present the two-column architecture above, with the cloud layer as documented
  scope rather than claimed work.

Every item on that list is doable solo and none of it is wasted if the others
re-engage.
