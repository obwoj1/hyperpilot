# HyperPilot, explained

For the team. No code, no jargon that isn't defined. Read it in ten minutes and
you will be able to answer questions about this project.

---

## 1. What we were assigned

Dr. Dacon gave each team a developer-tool concept with a tech stack attached.
Ours:

> **AI-Powered Hyperparameter Optimization & Model Deployment Platform** — a tool
> for machine-learning engineers that uses an LLM (Gemini), Google Cloud and
> MongoDB to tune models intelligently and deploy them automatically.

He also set the deliverables: a repo everyone commits to, a README from his
template (dataset, model, evaluation, results), an embedded demo GIF, and a
**live URL that works during the presentation**. 15 minutes plus 2 for questions.

## 2. The problem, in plain words

Every machine-learning model has **settings you choose before training it** —
how fast it learns, how complicated it's allowed to get. These are called
**hyperparameters**. They are not learned from the data; a human picks them.

Pick badly and the model is worse. There is no formula for picking well. So
people try combinations: train, score, adjust, repeat. Each attempt costs
compute, and at company scale that's a large bill for guessing.

**Our question:** if you ask an AI to pick the settings instead, does it reach a
good model in **fewer attempts**?

Not "a better model" — given unlimited attempts everything eventually converges.
**Fewer attempts** is the claim, because attempts cost money.

## 3. What we built

A tool that runs that race fairly. Four ways of choosing settings, all given the
same data, the same model type and the same number of attempts. The only thing
that differs is who picks:

| Strategy | Who picks the settings |
| :--- | :--- |
| **Random** | Blind guesses. The control group. |
| **Statistical (Optuna TPE)** | A classical method that learns from past results. The serious competitor. |
| **Gemini** | Google's AI reads the options and the results so far, then proposes. |
| **Gemini → TPE** ("hybrid") | The AI picks the first six, then the statistical method takes over. |

A fifth, **Claude**, is built and tested but needs a paid key, so it hasn't run.

Plus the deployment half: a new model only replaces the current best one if it
wins on data neither has seen, and any swap can be undone.

## 4. The dataset

We ended up on **one** dataset for the headline experiment: **KC1**.

We *tested* ten candidates first, which is a different thing. That test measured
"tuning headroom" — how much the score improves when you tune versus leaving the
library defaults alone. If a dataset has no headroom, every strategy ties and the
experiment proves nothing.

That test saved the project. **Adult**, the dataset the README originally
assumed, had headroom of 0.0029 — basically zero. **credit-g** was negative:
tuning made it *worse*. KC1 had the most room, at 0.0222.

### What KC1 is

NASA software-defect data. Each row is one piece of code from a real NASA
project, and the question is: **does this code contain a bug?**

* 2,109 rows, split 1,265 train / 422 validation / 422 test
* 21 numeric features, all measurements of the code itself
* 15.5% of rows are defective — imbalanced, which is why we score with ROC-AUC
  and not accuracy (a model that says "no bug" every time would be 84.5%
  accurate and useless)

The features are standard software metrics:

* **Size** — `loc` (lines of code), `lOCode`, `lOComment`, `lOBlank`
* **Complexity** — `v(g)` cyclomatic complexity, `ev(g)`, `iv(g)`, `branchCount`
* **Halstead measures** — `n`, `v`, `l`, `d`, `i`, `e`, `b`, `t`, `uniq_Op`,
  `uniq_Opnd`, `total_Op`, `total_Opnd` — counts of operators and operands used
  to estimate how hard the code is to understand

"KC1" is just NASA's project code name. It isn't an acronym worth decoding.

The app still *supports* six datasets, so we can show it working on others, and
a teammate is re-running the comparison on **jasmine** to check the result holds.

## 5. What hyperparameters we actually tune

Our main model is **histogram gradient boosting** — it builds many small decision
trees, each correcting the last. Its five settings, and what each one does:

| Setting | Range we allow | What it controls |
| :--- | :--- | :--- |
| `learning_rate` | 0.01 – 0.5 | How much each tree corrects the previous one. Low and slow generalizes better but needs more trees. |
| `max_iter` | 100 – 600 | How many trees to build. |
| `max_leaf_nodes` | 8 – 128 | How complicated each tree may get. The main overfitting dial. |
| `min_samples_leaf` | 5 – 60 | How much evidence is needed before the tree makes a split. |
| `l2_regularization` | 0.000001 – 10 | A penalty that discourages the model from memorizing noise. |

We support two other model types with their own settings: **random forest**
(`n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`,
`class_weight`) and **logistic regression** (`C`, `penalty`/`solver`,
`class_weight`).

**Why those ranges matter:** the AI is only allowed to propose values inside
them. If it suggests `max_iter: 99999`, the code clips it to 600. The model's
output is treated as untrusted input.

## 6. What the dashboard is for

The dashboard is how a person *uses* the thing, and how we show it works without
making anyone read code.

| Page | What it does |
| :--- | :--- |
| **Run a study** | Pick a dataset and who chooses the settings. Press Run. It trains N models and shows the best. |
| **Compare** | Races the strategies against each other. **This page is the evidence.** |
| **Leaderboard** | Every run ever recorded. Proves nothing was cherry-picked. |
| **Registry** | Which model is champion right now. Promote a new one, or roll back. |
| **Predict** | Type in values, the champion scores them. Proves the model actually runs. |

Demo order: **Run a study → Compare → Registry → Predict.**

## 7. What a "seed" is

A seed is the number that controls the randomness. Same seed, same results, every
time — that's what makes a run reproducible.

One run can get lucky, so we run the whole experiment **three times with three
different seeds** (472, 1, 2) and average. 472 is the course number.

This is not a formality. Look what happened:

| Attempts needed to match random search | seed 472 | seed 1 |
| :--- | ---: | ---: |
| Statistical (TPE) | **2** | **never** |
| Gemini | 6 | 14 |
| Gemini → TPE | 6 | 7 |
| Random (the bar being matched) | 21 | 12 |

TPE looked unbeatable on one seed and failed completely on the next. One seed
would have given us a confident wrong answer.

## 8. Where the result stands

Two of three seeds are in. The honest reading so far:

* **Everything beats random guessing.** The dataset choice was right.
* **The hybrid is the most consistent** — 6 and 7 attempts, no disasters.
* **TPE is fastest when it works and sometimes doesn't work.**
* **Gemini found the single best model** on seed 472 (highest test score).
* **The AI is slow in wall-clock time** — 671 seconds versus 34, almost all of it
  waiting on the API. Nobody had measured this before. It's a real finding.

If this holds, our headline is *"the AI warm-start is the most reliable way to
get there"* — not "AI wins." That's a better result than an inflated claim, and
it's defensible under questioning.

## 9. Where the project is

**Done:** the code, 88 automated tests, the dashboard, the dataset decision, the
Gemini integration, the deployment gate, CI running green on every push.

**Left:**

1. **A live public URL** — required, nothing deployed yet
2. **`demo.gif`** recorded and embedded in the README
3. **Results table** in the README — fills in when seed 3 finishes
4. **Dr. Dacon added to the repo** — we need his GitHub username
5. **Everyone's commits** — part of the grade

**Who is doing what:**

| Person | Task |
| :--- | :--- |
| Shane | Deploy to Streamlit Cloud, put the URL in the README, record the demo GIF |
| Tariq | Run the comparison on the `jasmine` dataset, commit the results |
| Kasaan | Review the search-space bounds in `spaces.py` — are they wide enough to matter? |
| Elijah | Check how categorical features are handled on `jasmine`, add a test |

Work on a branch, push, open a pull request. Don't push straight to `main`.

## 10. Questions we should expect

**"What is a hyperparameter?"** A setting chosen before training, not learned
from data. Learning rate, tree depth, number of trees. See §5 for ours.

**"Why ROC-AUC and not accuracy?"** The data is 15.5% positive. A model that
always says "no defect" scores 84.5% accuracy and catches zero bugs. ROC-AUC
measures how well the model separates the two classes.

**"How do you know the AI isn't just getting lucky?"** Three seeds, averaged, and
we report the variance. We also log where every proposal came from — if the API
fails, that attempt is a random draw and is labelled as one, so the AI never gets
credit for a result it didn't produce.

**"Why three data splits?"** Train to tune on, validation to decide whether a
model ships, test read exactly once at the end. If the deployment decision and
the published score came from the same data, the published score would be
inflated.

**"Where's the Google Cloud part?"** The brief named Vertex AI, Kubernetes and
Cloud Build. We implemented the parts that carry the idea — the AI advisor, the
MongoDB experiment store, the gated deployment — and documented the cloud
infrastructure as the deployment path rather than building it. A Kubernetes
cluster would have produced no evidence for the claim we're testing. The
reasoning is in `docs/DECISIONS.md`.

**"What if the AI loses?"** Then we report that. The experiment is designed so a
negative result is believable: one training loop, one search space, one scoring
function, one data split. Only the chooser changes.
