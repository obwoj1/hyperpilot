# HyperPilot — LLM-Guided Hyperparameter Optimization with a Gated Deployment Step

> Hyperparameter search spends most of its budget on configurations an experienced practitioner would never have tried. HyperPilot puts a language model (Claude or Gemini) in the proposal loop — it reads the search space, the dataset shape and the results so far, and suggests the next configuration — then hands over to classical Bayesian optimization (Optuna TPE) once there is enough data to fit a surrogate on. Every proposal is clipped into a declared space and every trial is logged to MongoDB, and the winning model only reaches the serving endpoint if it beats the current champion on a held-out split. The question the project answers with evidence: **does an LLM-guided search reach a good model in fewer trials than random search or TPE alone?**

**Course:** COSC 472 · **Status:** experiments complete, results written up

> **Presenting this, or catching up?** Everything is in one place:
> **[`docs/team-brief.md`](docs/team-brief.md)** — what the project is, how it is
> built, every decision and why, the results including the negative one, and the
> six presentation sections. Plain English throughout; no background assumed.

---

## 👥 Team Members & Contributions

All five team members collaborated and committed to this repository across the
project lifecycle. Each focus area below reflects that member's own commits.

| Member | GitHub | Role / Focus |
| :--- | :--- | :--- |
| **Obaloluwa Wojuade** | [`@obwoj1`](https://github.com/obwoj1) | System architecture, LLM advisors & the optimization loop |
| **Tariq Lukis** | [`@taluk1`](https://github.com/taluk1) | Experiment store & serving API test coverage, dev tooling, pull-request review |
| **Shane Marks** | [`@freewockyy`](https://github.com/freewockyy) | FastAPI serving endpoint tests, lint & formatting hygiene |
| **Elijah Sow** | [`@elsow1`](https://github.com/elsow1) | Demo walkthrough, presentation materials & Q&A preparation |
| **Kasaan Dornelus** | [`@KHD-wq`](https://github.com/KHD-wq) | Project documentation & README |


---

## 🚀 Live Demo

* **Application URL:** **<https://hyperpilot.streamlit.app/>**
* *Note: This live demo must be fully functional and accessible during the live project presentation.*

### 🎥 Project Walkthrough

![Project Demo Walkthrough](assets/demo.gif)

*Recorded against the live deployment: a tuning run on the bundled dataset, the
strategy comparison, the leaderboard reading from MongoDB, the promotion gate,
live prediction, an uploaded spreadsheet tuned end to end, and the explainer
panel answering a question about the numbers on screen.*

**Presenting the project?** See the [speaker script and Q&A prep](presentation/Team_6_SCRIPT.md#qa-prep).

---

## 🛠️ Installation & Setup

### Prerequisites

* Python 3.10+
* `pip` or `conda`
* Git

### Local Installation

```bash
# Clone the repository
git clone https://github.com/obwoj1/hyperpilot.git
cd hyperpilot

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install required dependencies
pip install -r requirements.txt
```

### Run it

```bash
streamlit run app/main.py
```

```bash
python -m hyperpilot.cli run --dataset adult --model hist_gradient_boosting --strategy hybrid --trials 20
```

```bash
python -m hyperpilot.cli compare --dataset adult --strategies random,optuna,gemini,hybrid --trials 20
```

**No credentials are required.** With no `.env` file, HyperPilot writes to a local
JSONL store and both LLM strategies fall back to random draws, clearly labelled
as such. To enable the real backends, copy `.env.example` to `.env` and fill in:

| Variable | Effect when set | Effect when missing |
| :--- | :--- | :--- |
| `ANTHROPIC_API_KEY` | the `claude` arm proposes configurations | trials labelled `claude:fallback-random` |
| `GEMINI_API_KEY` | the `gemini` arm proposes configurations | trials labelled `gemini:fallback-random` |
| `HYPERPILOT_LLM_PROVIDER` | which LLM `hybrid` warm-starts from (`claude` or `gemini`) | defaults to `claude` |
| `MONGODB_URI` | trials/studies/deployments persist to Atlas | local `artifacts/store/*.jsonl` |

---

## 📤 Bring your own data

The site has an **upload** page: drop in a CSV, pick which column holds the
answer, and watch the search run attempt by attempt. The best-so-far line steps
up, stalls and steps up again, which is what hyperparameter tuning looks like
when it is not hidden behind a progress bar.

Uploads go through the same three-way split, the same objective and the same
guardrails as the published experiments, so a result from an uploaded file is
comparable with one from the tables above. Identifier-like columns are dropped,
targets that are not binary are refused with an explanation, and if the LLM
cannot be reached the attempts are drawn at random and **said to be** random on
the chart.

---

## 📊 Dataset

* **Headline:** [kc1 (OpenML 1067)](https://www.openml.org/d/1067) — 2,109 software modules, 21 numeric code-complexity features, target = did the module turn out to have a defect. 15.5% positive, so accuracy alone would be misleading and ROC-AUC is the optimization objective.
* **Second dataset:** [electricity (OpenML 151)](https://www.openml.org/d/151) — 8,000 rows (subsampled), 8 features, 42.4% positive. Confirms the result is not specific to one table.
* **Offline smoke dataset:** [Breast Cancer Wisconsin](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-dataset) — ships with scikit-learn, needs no network, which is what CI and the test suite use. Also available: `adult`, `credit_g`, `madelon`, `jasmine`.
* **Why kc1 and not Adult.** A dataset only demonstrates tuning if tuning actually moves the score on it. `scripts/dataset_headroom.py` measures **tuning headroom** — best-of-20-random minus the library default — across every candidate. kc1 scored 0.0222; Adult, the obvious choice, scored 0.0029, which is inside the noise. Running the comparison on Adult would have produced a null result and taught us nothing about the strategies. Full screen: `assets/results/headroom.csv`.
* **Data Pipeline:** Nothing is tracked in git. `hyperpilot.data.load_dataset()` fetches from OpenML on first use and caches under `artifacts/data/`.

Each dataset is split **three** ways, not two:

| Split | Read by | Decides |
| :--- | :--- | :--- |
| `train` (60%) | the search loop, stratified K-fold CV | which configuration wins the study |
| `validation` (20%) | the registry's promotion gate | whether the winner replaces the champion |
| `test` (20%) | reporting only, once | the number published below |

Keeping the deployment decision off the test split is what makes the reported
test score an honest estimate instead of a number the search already optimized for.

---

## 🧠 Model Architecture & Training

* **Algorithm:** Six tunable model families, each wrapped in the same preprocessing pipeline (median/most-frequent imputation, standard scaling, one-hot encoding of categoricals): Histogram Gradient Boosting (primary), Random Forest, Extra Trees, an MLP, an RBF/polynomial SVM, and L2 Logistic Regression. The published comparison runs on boosting; the other five exist so a result can be checked against a different inductive bias rather than assumed to generalise.
* **Frameworks Used:** scikit-learn (models, CV, metrics) · Optuna (TPE sampler) · Claude via the `anthropic` SDK and Google Gemini via `google-genai` (proposal generation) · MongoDB (experiment metadata) · Streamlit + Plotly (interface) · FastAPI (serving endpoint)
* **Training Process:** Each *trial* is one configuration scored by 3-fold stratified cross-validated ROC-AUC on the training split. A *study* is N trials under one strategy. The five strategies share one search-space definition, one objective function and one data split, so the only variable is which configurations get proposed:

| Strategy | How the next configuration is chosen |
| :--- | :--- |
| `random` | uniform draw from the declared space — the baseline every claim is measured against |
| `optuna` | Optuna TPE in ask-and-tell mode |
| `claude` | Claude is shown the space, the dataset summary and the ranked history, and returns a batch of JSON configurations |
| `gemini` | the same prompt and the same guardrails, sent to Gemini — a second LLM arm, so a result is not one vendor's quirk |
| `hybrid` | the LLM proposes the first 6 configurations, then TPE takes over with those trials already in its surrogate |

**LLM guardrails.** The model's reply is treated as hostile input: markdown
fences and surrounding prose are stripped, unknown keys are dropped, numbers are
clipped into their declared range, bad categoricals snap to a legal choice, and
duplicates are rejected. A hallucinated `n_estimators: 99999` becomes `700` —
not a crash and not an eight-hour fit. If the API key is missing or a call fails,
that trial is a random draw labelled `<provider>:fallback-random`, so the
leaderboard never credits the model for a result it did not produce. Rate limits
are retried with exponential backoff before they are allowed to become a
fallback, and both the retries and the fallbacks are counted in `advisor_stats`.
**This is not decoration: it caught a quota outage that had silently turned two
published runs into random search.** See `docs/EXPERIMENTS.md`.

**Deployment gate.** `registry.submit()` refits the winner, scores it on the
validation split, and promotes it over the current champion *only* if it wins by
at least `HYPERPILOT_PROMOTION_MARGIN` (default 0.002 ROC-AUC). Rejected
candidates are archived, not deleted. `registry.rollback()` reverses a
promotion. Every promote / reject / rollback is written to the store with a
timestamp and a reason.

Design rationale and the deliberate scope cuts from the original cloud-native
proposal: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/DECISIONS.md`](docs/DECISIONS.md).

---

## 📈 Evaluation & Results

**Headline experiment** — `kc1` (NASA software defects), `hist_gradient_boosting`,
25 trials per strategy, **3 seeds** (472, 1, 2). Every LLM trial in this table was
a real API call: `fallback_random = 0` on all six LLM studies. Per-seed output in
[`assets/results/`](assets/results/).

| Strategy | Test ROC-AUC | **Attempts to match random** | Per-seed | Reached it | Seconds |
| :--- | ---: | ---: | :--- | :---: | ---: |
| `random` | 0.7973 | 12.0 | 21, 12, 3 | 3/3 | 64 |
| `optuna` | 0.8016 | 6.0 | 2, —, 10 | 2/3 | **39** |
| `claude` | **0.8017** | **5.3** | 3, 3, 10 | **3/3** | 74 |
| `hybrid` | 0.7994 | 5.5 | 3, 8, — | 2/3 | 62 |

**Second dataset** — `electricity`, same protocol. This one is a **null result**,
and it is here because leaving it out would be dishonest:

| Strategy | Test ROC-AUC | Attempts to match random | Per-seed | Reached it | Seconds |
| :--- | ---: | ---: | :--- | :---: | ---: |
| `random` | 0.9532 | 13.0 | 4, 22, 13 | **3/3** | 168 |
| `optuna` | 0.9543 | 15.0 | 20, —, 10 | 2/3 | **160** |
| `claude` | 0.9544 | 2.0 | —, —, 2 | 1/3 | 301 |
| `hybrid` | 0.9540 | 11.0 | —, 20, 2 | 2/3 | 246 |

**What this says.**

1. **Final scores are a tie.** On kc1 all four land within 0.0044 ROC-AUC of each
   other on the test split; on electricity, within 0.0012. That is the premise
   holding — given enough budget every strategy converges. The interesting axis
   is not *how good*, it is *how fast*.
2. **On kc1, Claude reached the baseline in 5.3 attempts against random's 12.0,
   and was the only advisor to get there on all three seeds.** Optuna has a
   similar average (6.0) but missed entirely on one seed. That reliability gap
   is the result.
3. **On electricity, nothing worked.** Claude reached the baseline on one seed
   out of three. We report it because the honest version of this project is
   "the effect shows up on one dataset and not the other," not a cherry-picked
   win. The two datasets differ in **tuning headroom** — 0.0222 on kc1 against
   0.0104 on electricity — so the screening measurement predicted this in
   advance, which is the strongest thing we can say for the method.
4. **Trials saved are not seconds saved.** Claude took 74s on kc1 against TPE's
   39s, and 301s against 160s on electricity, almost all of it API latency.
   Any claim that an LLM advisor is "cheaper" has to say which resource.
5. **Three seeds is not proof.** The per-seed costs are scattered (random: 3 to
   21), the samples overlap, and n=3 cannot carry a significance claim. This is
   a suggestive result at the scale a semester allows, and we say so rather than
   dressing it up.

> **The `gemini` arm is missing from these tables on purpose.** Its free-tier
> quota was exhausted when these runs were made, so every Gemini trial would
> have been a labelled random draw. An earlier run that *did* include it is kept
> in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) with the contamination written
> up, because catching it is part of the story.

**Champion model** — highest validation ROC-AUC across all 12 clean studies
(`random`, seed 472). The best single configuration came from the baseline arm,
which is consistent with point 1: the advisors get to a good configuration
sooner, not to a better one.

`learning_rate=0.0122, max_iter=600, max_leaf_nodes=56, min_samples_leaf=57, l2_regularization=0.00011`

| Metric | Validation | Test |
| :--- | ---: | ---: |
| ROC-AUC | 0.8645 | 0.7687 |
| Accuracy | 0.8744 | 0.8578 |
| F1-Score | 0.4421 | 0.3750 |
| Log loss | 0.2972 | 0.3845 |

The low F1 is the class imbalance, not a broken model: 15.5% of rows are
defective, so the positive class is hard to catch and accuracy alone would be
misleading. That is why ROC-AUC is the objective.

**Why this dataset.** Fourteen candidates were screened for *tuning headroom* — how
much tuning improves on the library defaults — before any of this was run.
Adult, the original pick, scored 0.0029; `credit-g` was negative. `kc1` had the
most room at 0.0222. The screening table is in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

The primary claim is **not** "the LLM gets a better final score". It is **attempts
to reach a given score** — and on that measure the LLM advisor's edge is
reliability (3/3 seeds on kc1) rather than raw speed, it does not reproduce on a
low-headroom dataset, and three seeds cannot make it significant.

## 🧪 Testing

```bash
pip install -r requirements-dev.txt
pytest
```

281 tests, no network and no credentials required. They cover search-space
sampling and coercion, split integrity, pipeline training, every advisor
(including Gemini's failure modes via a stubbed client), both store backends,
end-to-end studies, the promotion gate and rollback, and the CLI.

---

## 🧑‍💻 Git Workflow & Guidelines

To maintain collaboration integrity, remember to:

1. **Branch Frequently:** Create feature branches (`git checkout -b feature/your-feature`).
2. **Commit Regularly:** Write descriptive commit messages (`git commit -m "Add data augmentation pipeline"`).
3. **Pull Before Push:** Always pull latest changes to avoid conflicts (`git pull origin main`).

Full conventions, branch naming and the review rule: [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md).

---

## 📁 Repository Layout

```
src/hyperpilot/
  config.py        environment-driven settings, safe defaults
  data.py          dataset catalogue + three-way splits
  spaces.py        search-space definitions, sampling, coercion
  models.py        pipelines, metrics, the CV objective
  optimize.py      the study loop and strategy comparison
  registry.py      promotion gate, versioning, rollback
  cli.py           python -m hyperpilot.cli
  search/          random · optuna · gemini · hybrid advisors + prompts
  store/           MongoDB and local JSONL backends behind one contract
  serve/api.py     FastAPI endpoint over the champion
app/               Streamlit UI (5 pages)
tests/             74 offline tests
docs/              architecture, decisions, experiments, deployment, team
```

## 📄 License

MIT — see [`LICENSE`](LICENSE).
