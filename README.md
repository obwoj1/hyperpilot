# HyperPilot — LLM-Guided Hyperparameter Optimization with a Gated Deployment Step

> Hyperparameter search spends most of its budget on configurations an experienced practitioner would never have tried. HyperPilot puts a language model (Gemini) in the proposal loop — it reads the search space, the dataset shape and the results so far, and suggests the next configuration — then hands over to classical Bayesian optimization (Optuna TPE) once there is enough data to fit a surrogate on. Every proposal is clipped into a declared space and every trial is logged to MongoDB, and the winning model only reaches the serving endpoint if it beats the current champion on a held-out split. The question the project answers with evidence: **does an LLM-guided search reach a good model in fewer trials than random search or TPE alone?**

**Course:** COSC 472 · **Status:** scaffold complete, experiments in progress

---

## 👥 Team Members & Contributions

| Member | GitHub | Role / Focus |
| :--- | :--- | :--- |
| **Obaloluwa Wojuade** | `@TBD` | Project lead · optimization loop & Gemini advisor (`optimize.py`, `search/`) |
| **Elijah Sow** | [`@elsow1`](https://github.com/elsow1) | Data pipeline & feature engineering (`data.py`, preprocessing in `models.py`) |
| **Kasaan Dornelus** | [`@KHD-wq`](https://github.com/KHD-wq) | Model architecture & training pipelines (`models.py`, search spaces) |
| **Tariq Lukis** | [`@taluk1`](https://github.com/taluk1) | MongoDB persistence, experiment tracking & evaluation (`store/`, results) |
| **Shane Marks** | [`@freewockyy`](https://github.com/freewockyy) | Streamlit UI, visualization, CI/CD & deployment (`app/`, `.github/`) |

One `@TBD` left — Obaloluwa, add your own username. Role ownership
means *you review PRs touching those files* — not that nobody else may edit them.
Task board: [`docs/TEAM.md`](docs/TEAM.md).

---

## 🚀 Live Demo

* **Application URL:** _TBD — deploy before the presentation, see [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)_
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
git clone https://github.com/<org>/hyperpilot.git
cd hyperpilot

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install required dependencies
pip install -r requirements.txt
```

### Run it

```bash
streamlit run app/Home.py
```

```bash
python -m hyperpilot.cli run --dataset adult --model hist_gradient_boosting --strategy hybrid --trials 20
```

```bash
python -m hyperpilot.cli compare --dataset adult --strategies random,optuna,gemini,hybrid --trials 20
```

**No credentials are required.** With no `.env` file, HyperPilot writes to a local
JSONL store and the Gemini strategy falls back to random draws, clearly labelled
as such. To enable the real backends, copy `.env.example` to `.env` and fill in:

| Variable | Effect when set | Effect when missing |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | LLM proposes configurations | trials labelled `gemini:fallback-random` |
| `MONGODB_URI` | trials/studies/deployments persist to Atlas | local `artifacts/store/*.jsonl` |

---

## 📊 Dataset

* **Source:** [Adult / Census Income (OpenML 1590)](https://www.openml.org/d/1590) — primary · [Breast Cancer Wisconsin](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-dataset) — offline smoke dataset · [German Credit (OpenML 31)](https://www.openml.org/d/31)
* **Description:** Adult is ~48,000 rows and 14 mixed numeric/categorical features (age, education, occupation, hours-per-week, …). The binary target is whether annual income exceeds \$50K; roughly 24% positive, so it is imbalanced enough that accuracy alone would be misleading — ROC-AUC is the optimization objective.
* **Data Pipeline:** Nothing is tracked in git. `hyperpilot.data.load_dataset()` fetches from OpenML on first use and caches under `artifacts/data/`. Breast Cancer ships with scikit-learn and needs no network, which is what CI and the test suite use.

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

> ⚠️ **Preliminary.** The numbers below are from a scaffold-validation run on the
> small offline dataset with the Gemini arms disabled (no API key in CI). They
> prove the pipeline works end to end; they are **not** the final result. The
> headline experiment is Adult with all four strategies — see
> [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for the exact command and replace this
> table with its output.

**Preliminary run** — `breast_cancer`, `hist_gradient_boosting`, 12 trials, seed 472:

| Strategy | Best CV ROC-AUC | Validation ROC-AUC | Test ROC-AUC | Trials to match random | Seconds |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `random` | 0.9917 | 0.9961 | 0.9888 | 10 | 6.8 |
| `optuna` | 0.9924 | 0.9967 | 0.9894 | 12 | 5.1 |
| `gemini` | — | — | — | — | — |
| `hybrid` | — | — | — | — | — |

*Note: Breast Cancer is nearly saturated at ~0.99 AUC, so it cannot separate the
strategies — that is exactly why the headline experiment uses Adult, where there
is room to differentiate.*

**Final results table** — to be filled from `python -m hyperpilot.cli compare --dataset adult --strategies random,optuna,gemini,hybrid --trials 25`:

| Metric | Training Set | Test Set |
| :--- | :--- | :--- |
| ROC-AUC | 0.XX | 0.XX |
| Accuracy | 0.XX | 0.XX |
| F1-Score | 0.XX | 0.XX |
| Log loss | 0.XX | 0.XX |

The primary claim is **not** "the LLM gets a better final score" — with a large
enough budget every strategy converges. It is **trials to reach a given score**,
the `trials to match random` column. Confusion matrices, ROC curves and the
convergence plots belong in `assets/` and should be linked here.

---

## 🧪 Testing

```bash
pip install -r requirements-dev.txt
pytest
```

74 tests, no network and no credentials required. They cover search-space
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
