# Team, areas and the task board

**Nothing here is assigned yet.** This page lists the areas of the codebase and
the work that has to happen. Who takes what is for the team to decide together —
treat every line below as unclaimed.

## Team

| Member | GitHub |
| :--- | :--- |
| Obaloluwa Wojuade | [`@obwoj1`](https://github.com/obwoj1) |
| Elijah Sow | [`@elsow1`](https://github.com/elsow1) |
| Kasaan Dornelus | [`@KHD-wq`](https://github.com/KHD-wq) |
| Tariq Lukis | [`@taluk1`](https://github.com/taluk1) |
| Shane Marks | [`@freewockyy`](https://github.com/freewockyy) |

## Areas of the codebase

Five people on one small codebase will collide unless we eventually agree who
reviews what. These are the natural seams. No names attached — fill them in once
the team has talked it through.

| Area | Files |
| :--- | :--- |
| optimization loop, Gemini advisor, prompts | `src/hyperpilot/optimize.py`, `src/hyperpilot/search/` |
| data pipeline, preprocessing, feature handling | `src/hyperpilot/data.py`, `build_preprocessor` in `models.py` |
| model families, search spaces, training objective | `src/hyperpilot/models.py`, `src/hyperpilot/spaces.py` |
| persistence, experiment tracking, evaluation & results | `src/hyperpilot/store/`, `src/hyperpilot/registry.py`, `docs/EXPERIMENTS.md` |
| UI, visualization, CI/CD, deployment | `app/`, `.github/`, `Dockerfile`, `docs/DEPLOYMENT.md` |

Everyone writes tests for what they touch. `tests/` has no single owner.

## Task board

Unclaimed. Put your name on a line when you pick it up, and tick it off as PRs
land. Each line is roughly one feature branch.

### Phase 1 — make the evidence real
- [ ] Create the MongoDB Atlas free-tier cluster, add `MONGODB_URI` to a shared secret store, confirm the sidebar shows `mongodb`
- [ ] Get a Gemini API key, run `--strategy gemini` against Adult, confirm `api_calls > 0` and `fallback_random == 0`
- [ ] Review the three search spaces against the scikit-learn docs — are the bounds wide enough to matter?
- [ ] Verify the Adult download path end to end; check the categorical encoding handles rare levels sensibly
- [ ] Deploy to Streamlit Community Cloud, put the URL in the README

### Phase 2 — the experiment
- [ ] Run the full comparison on Adult, 25 trials × 4 strategies × 3 seeds; commit the CSVs to `assets/`
- [ ] Fill the README results table from the real run
- [ ] Prompt ablation: does telling Gemini the fold-to-fold std change anything?
- [ ] Second model family in the comparison so the result is not boosting-specific
- [ ] Repeat on German Credit — does the ranking hold on a smaller dataset?

### Phase 3 — submission
- [ ] Record `assets/demo.gif` — full walkthrough: run → compare → leaderboard → registry → predict
- [ ] Confirm the live demo works from a phone and from a machine that has never run the repo
- [ ] Every member has meaningful commits on `main` — the course requires visible collaboration
- [ ] Final README pass: every `TBD` replaced, every number real
- [ ] Rehearse the presentation against the live URL, not localhost

## Things that will go wrong, and the fix

| Problem | Fix |
| :--- | :--- |
| Everyone edits `README.md` in the same week | Edit one section at a time; rebase rather than merge |
| The demo works locally but not deployed | The deployed app has no `.env` — check `docs/DEPLOYMENT.md` secrets section |
| Gemini results are not reproducible | They will not be exactly; report mean over 3 seeds, not a single run |
| Someone commits `.env` | It is gitignored. If it happens anyway, rotate the key immediately — removing the commit is not enough |
| A big CSV or `.joblib` lands in git | `artifacts/` is gitignored; put committed results in `assets/` and keep them small |
