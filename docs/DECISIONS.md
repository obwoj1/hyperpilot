# Decisions and deliberate scope cuts

The original concept was a cloud-native microservice platform: GKE for
orchestration, Cloud Build for CI/CD, Atlas for metadata, React for the UI. The
course deliverable is a machine-learning project with a *live, working* demo URL
and a reproducible results table. Those two things pull in different directions,
so here is what we kept, what we swapped, and why.

| Proposed | Built | Why |
| :--- | :--- | :--- |
| Kubernetes / GKE microservices | single Python package + Streamlit app | The graded artifact is a live demo. A cluster adds operational surface and zero evidence for the central claim. `Dockerfile` + `serve/api.py` keep the container path open. |
| React + Google Charts front end | Streamlit + Plotly | Streamlit is deployable to Hugging Face Spaces for free and keeps the UI in the same language as the model code. One less build step between a code change and a working demo. |
| Cloud Build triggers | GitHub Actions (`.github/workflows/ci.yml`) | Same job — lint, test, smoke-run — on the platform the repo already lives on, with no billing account required. |
| MongoDB Atlas | Atlas **or** local JSONL, same interface | The project must run for a grader with no credentials. `store/base.py` is the contract; `MongoStore` is the real backend and gets used in the deployed demo. |
| "Automatic rollback on performance regressions" | validation-gated promotion + one-command rollback | This is the honest version of the claim: the gate refuses a regression before it ships, and `registry.rollback()` reverses a promotion. No anomaly-detection service required. |
| Gemini for "predictive insights" | Gemini as a constrained proposal generator | The LLM proposes configurations inside a declared space, with every output clipped and validated. Vague "insights" are not measurable; proposals are. |
| IAM / RBAC across services | secrets via env vars, `.env` gitignored, no credentials in the repo | There is one service and no multi-tenant access model to enforce. Pretending otherwise would be security theatre. |

## Claims we will not make

The concept document quoted "40% reduction in tuning time" and "60% deployment
efficiency". Those were written before any code existed. The README reports
whatever the comparison on this repo's datasets actually produces, including the
case where the LLM advisor **loses** to TPE — which is a legitimate and
interesting result for a course project, and a much better story than an
unsupported percentage.

## Known limitations

* **Search spaces are hand-written.** Three model families, fixed bounds. The
  advisor cannot invent a parameter that is not declared.
* **Binary classification only.** The objective is ROC-AUC; regression and
  multi-class would need a second metric path.
* **Cost is not modelled.** A Gemini call per batch of proposals is cheap but not
  free, and a fair "time to best score" comparison should eventually include it.
  Right now we report wall clock, which hides it.
* **One LLM.** No ablation across model sizes, temperatures or prompt variants
  beyond what `search/prompts.py` does today.
