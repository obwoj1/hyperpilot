# Project Title: HyperPilot — LLM-Guided Hyperparameter Optimization with a Gated Deployment Step

> Hyperparameter search spends most of its budget on configurations an experienced practitioner would never have tried. HyperPilot puts a language model (Claude or Gemini) in the proposal loop — it reads the search space, the dataset shape and the results so far, and suggests the next configuration — then hands over to classical Bayesian optimization (Optuna TPE) once there is enough data to fit a surrogate on. Every proposal is clipped into a declared space and every trial is logged to MongoDB, and the winning model only reaches the serving endpoint if it beats the current champion on a held-out split. The question the project answers with evidence: **does an LLM-guided search reach a good model in fewer trials than random search or TPE alone?**

**Course:** COSC 472 · **Status:** experiments complete, results written up

> **Presenting this, or catching up?** Everything is in one place:
> **[`docs/team-brief.md`](docs/team-brief.md)** — what the project is, how it is
> built, every decision and why, the results including the negative one, and the
> six presentation sections. Plain English throughout; no background assumed.

---

## 👥 Team Members & Contributions

All five team members actively collaborated and committed to this repository across the project lifecycle (see [`docs/TEAM.md`](docs/TEAM.md) for full details):

| Member | GitHub | Role / Focus |
| :--- | :--- | :--- |
| **Obaloluwa Wojuade** | [`@obwoj1`](https://github.com) | [Role / Focus, e.g., System Architecture, LLM Advisors & Optimization Loop] |
| **Elijah Sow** | [`@elsow1`](https://github.com) | [Role / Focus, e.g., Model Pipelines, Data Preprocessing & Benchmarking] |
| **Kasaan Dornelus** | [`@KHD-wq`](https://github.com) | [Role / Focus, e.g., Hyperparameter Tuning, Evaluation & Experiment Analysis] |
| **Tariq Lukis** | [`@taluk1`](https://github.com) | [Role / Focus, e.g., Model Registry, Gated Deployment & API Serving] |
| **Shane Marks** | [`@freewockyy`](https://github.com) | [Role / Focus, e.g., Streamlit Interface, Visualization & Documentation] |

---

## 🚀 Live Demo

* **Application URL:** **<https://streamlit.app>**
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

Follow these steps to set up the environment and run the project locally.

### Prerequisites

* Python 3.10+
* `pip` or `conda`
* Git

### Local Installation

```bash
# Clone the repository
git clone https://github.com/hyperpilot.git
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

* **Source (Headline):** [kc1 (OpenML 1067)](https://openml.org) — 2,109 software modules, 21 numeric code-complexity features, target = did the module turn out to have a defect. 15.5% positive, so accuracy alone would be misleading and ROC-AUC is the optimization objective.
* **Source (Second dataset):** [electricity (OpenML 151)](https://openml.org) — 8,000 rows (subsampled), 8 features, 42.4% positive. Confirms the result is not specific to one table.
* **Offline smoke dataset:** [Breast Cancer Wisconsin](https://scikit-learn.org) — ships with scikit-learn, needs no network, which is what CI and the test suite use. Also available: `adult`, `credit_g`, `madelon`, `jasmine`.
* **Description & Why kc1 over Adult:** A dataset only demonstrates tuning if tuning actually moves the score on it. `scripts/dataset_headroom.py` measures **tuning headroom** — best-of-20-random minus the library default — across every candidate. kc1 scored 0.0222; Adult, the obvious choice, scored 0.0029, which is inside the noise. Running the comparison on Adult would have produced a null result and taught us nothing about the strategies. Full screen: [`assets/results/headroom.csv`](assets/results/headroom.csv).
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
published runs into random search.** See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

**Deployment gate.** `registry.submit()` refits the winner, scores it on the
