# Team, ownership and the task board

Five people on one small codebase will collide unless ownership is explicit.
"Owner" means **you review every PR that touches these files**; it does not mean
nobody else may edit them.

| Member | Owns | Files |
| :--- | :--- | :--- |
| Obaloluwa Wojuade | optimization loop, Gemini advisor, prompts | `src/hyperpilot/optimize.py`, `src/hyperpilot/search/` |
| Elijah Sow | data pipeline, preprocessing, feature handling | `src/hyperpilot/data.py`, `build_preprocessor` in `models.py` |
| Kasaan Dornelus | model families, search spaces, training objective | `src/hyperpilot/models.py`, `src/hyperpilot/spaces.py` |
| Tariq Lukis | persistence, experiment tracking, evaluation & results | `src/hyperpilot/store/`, `src/hyperpilot/registry.py`, `docs/EXPERIMENTS.md` |
| Shane Marks | UI, visualization, CI/CD, deployment | `app/`, `.github/`, `Dockerfile`, `docs/DEPLOYMENT.md` |

Everyone writes tests for their own area. `tests/` has no single owner.

## Task board

Tick these off as PRs land. Each line is roughly one feature branch.

### Phase 1 — make the evidence real
- [ ] **(Tariq)** Create the MongoDB Atlas free-tier cluster, add `MONGODB_URI` to a shared secret store, confirm the sidebar shows `mongodb`
- [ ] **(Obaloluwa)** Get a Gemini API key, run `--strategy gemini` against Adult, confirm `api_calls > 0` and `fallback_random == 0`
- [ ] **(Kasaan)** Review the three search spaces against the scikit-learn docs — are the bounds wide enough to matter?
- [ ] **(Elijah)** Verify the Adult download path end to end; check the categorical encoding handles rare levels sensibly
- [ ] **(Shane)** Deploy to Streamlit Community Cloud, put the URL in the README

### Phase 2 — the experiment
- [ ] **(Tariq)** Run the full comparison on Adult, 25 trials × 4 strategies × 3 seeds; commit the CSVs to `assets/`
- [ ] **(Tariq)** Fill the README results table from the real run
- [ ] **(Obaloluwa)** Prompt ablation: does telling Gemini the fold-to-fold std change anything?
- [ ] **(Kasaan)** Second model family in the comparison so the result is not boosting-specific
- [ ] **(Elijah)** Repeat on German Credit — does the ranking hold on a smaller dataset?

### Phase 3 — submission
- [ ] **(Shane)** Record `assets/demo.gif` — full walkthrough: run → compare → leaderboard → registry → predict
- [ ] **(Shane)** Confirm the live demo works from a phone and from a machine that has never run the repo
- [ ] **(All)** Each member has meaningful commits on `main` — the course requires visible collaboration
- [ ] **(Obaloluwa)** Final README pass: every `TBD` replaced, every number real
- [ ] **(All)** Rehearse the presentation against the live URL, not localhost

## Things that will go wrong, and the fix

| Problem | Fix |
| :--- | :--- |
| Everyone edits `README.md` in the same week | Edit only your section; rebase rather than merge |
| The demo works locally but not deployed | The deployed app has no `.env` — check `docs/DEPLOYMENT.md` secrets section |
| Gemini results are not reproducible | They will not be exactly; report mean over 3 seeds, not a single run |
| Someone commits `.env` | It is gitignored. If it happens anyway, rotate the key immediately — removing the commit is not enough |
| A big CSV or `.joblib` lands in git | `artifacts/` is gitignored; put committed results in `assets/` and keep them small |
