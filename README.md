# HyperPilot — LLM-Guided Hyperparameter Optimization with a Gated Deployment Step

> Hyperparameter search spends most of its budget on configurations an experienced practitioner would never have tried. HyperPilot puts a language model (Gemini) in the proposal loop — it reads the search space, the dataset shape and the results so far, and suggests the next configuration — then hands over to classical Bayesian optimization (Optuna TPE) once there is enough data to fit a surrogate on. Every proposal is clipped into a declared space and every trial is logged to MongoDB, and the winning model only reaches the serving endpoint if it beats the current champion on a held-out split. The question the project answers with evidence: **does an LLM-guided search reach a good model in fewer trials than random search or TPE alone?**

**Course:** COSC 472 · **Status:** scaffold complete, experiments in progress

---

## 👥 Team Members & Contributions

| Member | GitHub |
| :--- | :--- |
| **Obaloluwa Wojuade** | [`@obwoj1`](https://github.com/obwoj1) |
| **Elijah Sow** | [`@elsow1`](https://github.com/elsow1) |
| **Kasaan Dornelus** | [`@KHD-wq`](https://github.com/KHD-wq) |
| **Tariq Lukis** | [`@taluk1`](https://github.com/taluk1) |
| **Shane Marks** | [`@freewockyy`](https://github.com/freewockyy) |

Roles and task ownership have not been decided yet — the areas of the codebase
and the open work are listed unassigned in [`docs/TEAM.md`](docs/TEAM.md) for the
team to divide up together.

---

## 🚀 Live Demo

* **Application URL:** **<https://hyperpilot.streamlit.app/>**
* *Note: This live demo must be fully functional and accessible during the live project presentation.*

### 🎥 Project Walkthrough

![Project Demo Walkthrough](assets/demo.gif)

*(Record `assets/demo.gif` and commit it before the final deadline — recording script in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md#recording-the-demo-gif).)*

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

* **Algorithm:** Three tunable model families — Histogram Gradient Boosting (primary), Random Forest, and L2 Logistic Regression — each wrapped in a full preprocessing pipeline (median/most-frequent imputation, standard scaling, one-hot encoding of categoricals).
* **Frameworks Used:** scikit-learn (models, CV, metrics) · Optuna (TPE sampler) · Google Gemini via `google-genai` (proposal generation) · MongoDB (experiment metadata) · Streamlit + Plotly (interface) · FastAPI (serving endpoint)
* **Training Process:** Each *trial* is one configuration scored by 3-fold stratified cross-validated ROC-AUC on the training split. A *study* is N trials under one strategy. The four strategies share one search-space definition, one objective function and one data split, so the only variable is which configurations get proposed:

| Strategy | How the next configuration is chosen |
| :--- | :--- |
| `random` | uniform draw from the declared space — the baseline every claim is measured against |
| `optuna` | Optuna TPE in ask-and-tell mode |
| `gemini` | Gemini is shown the space, the dataset summary and the ranked history, and returns a batch of JSON configurations |
| `hybrid` | Gemini proposes the first 6 configurations, then TPE takes over with those trials already in its surrogate |

**LLM guardrails.** The model's reply is treated as hostile input: markdown
fences and surrounding prose are stripped, unknown keys are dropped, numbers are
clipped into their declared range, bad categoricals snap to a legal choice, and
duplicates are rejected. A hallucinated `n_estimators: 99999` becomes `700` —
not a crash and not an eight-hour fit. If the API key is missing or a call fails,
that trial is a random draw labelled `gemini:fallback-random`, so the
leaderboard never credits the model for a result it did not produce.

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
25 trials per strategy, **mean over 3 seeds** (472, 1, 2). Per-seed output in
[`assets/results/`](assets/results/), summary in
[`kc1-summary.csv`](assets/results/kc1-summary.csv).

| Strategy | Best CV ROC-AUC | Validation | Test | **Attempts to match random** | Reached it | Seconds |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| `random` | 0.7904 | 0.8224 | 0.7973 | 12.0 | 3/3 | 70 |
| `optuna` | 0.7941 | 0.8239 | 0.8016 | **6.0** | 2/3 | 45 |
| `gemini` | 0.7940 | 0.8195 | 0.7993 | 8.0 | **3/3** | 542 |
| `hybrid` | 0.7930 | **0.8262** | 0.8012 | 11.7 | 3/3 | 280 |

**What this says.**

1. **Final scores are a tie.** All four land within 0.004 ROC-AUC of each other
   on the test split. That is the premise holding: given enough budget, every
   strategy converges. The interesting axis is not *how good*, it is *how fast*.
2. **Gemini is the only advisor that beat the baseline on every seed.** It
   reached random search's best score in 8.0 attempts on average against random's
   12.0 — **a third fewer** — and it did so 3 times out of 3.
3. **TPE is faster when it works and sometimes does not work.** 6.0 attempts
   averaged over the two seeds where it got there, but on seed 1 it never matched
   the baseline inside 25 trials. A single-seed experiment would have reported
   "TPE wins by 10x" and been wrong.
4. **The LLM is expensive in wall clock.** 542 seconds against TPE's 45, almost
   all of it API latency. Trials saved are not seconds saved, and a fair
   accounting of "cheaper" has to say so.

**Champion model** — best single run (`gemini`, seed 472):
`learning_rate=0.014, max_iter=590, max_leaf_nodes=10, min_samples_leaf=52, l2_regularization=0.85`

| Metric | Validation | Test |
| :--- | ---: | ---: |
| ROC-AUC | 0.8596 | 0.7732 |
| Accuracy | 0.8744 | 0.8602 |
| F1-Score | 0.4421 | 0.3516 |
| Log loss | 0.3042 | 0.3793 |

The low F1 is the class imbalance, not a broken model: 15.5% of rows are
defective, so the positive class is hard to catch and accuracy alone would be
misleading. That is why ROC-AUC is the objective.

**Why this dataset.** Ten candidates were screened for *tuning headroom* — how
much tuning improves on the library defaults — before any of this was run.
Adult, the original pick, scored 0.0029; `credit-g` was negative. `kc1` had the
most room at 0.0222. The screening table is in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

The primary claim is **not** "the LLM gets a better final score". It is **attempts
to reach a given score**, and on that measure the LLM advisor wins on
reliability rather than on raw speed.

## 🧪 Testing

```bash
pip install -r requirements-dev.txt
pytest
```

97 tests, no network and no credentials required. They cover search-space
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
