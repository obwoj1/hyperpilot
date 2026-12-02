# Start here

Everything from the first working session is in this folder. Open it as your
project and Claude Code reads `CLAUDE.md` automatically.

## Get going

```bash
cd hyperpilot
```

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
```

```bash
pip install -r requirements-dev.txt && pytest
```

253 tests should pass. No API key, no database, no network needed.

```bash
streamlit run app/main.py
```

## Put it on GitHub

```bash
gh repo create hyperpilot --private --source=. --remote=origin --push
```

```bash
for u in elsow1 KHD-wq taluk1 freewockyy; do gh api -X PUT "repos/obwoj1/hyperpilot/collaborators/$u" -f permission=push; done
```

No `gh`? Make an empty repo at https://github.com/new (no README, no .gitignore —
both already exist here), then `git remote add origin <url>` and
`git push -u origin main`. Add the four usernames under Settings → Collaborators.

## Start Claude on it

```bash
npm install -g @anthropic-ai/claude-code
```

```bash
claude
```

Good opening message:

> Read CLAUDE.md and docs/SESSION_NOTES.md, then run
> `python scripts/dataset_headroom.py --trials 20` and tell me which dataset we
> should use.

## What's where

| Path | What it is |
| :--- | :--- |
| `CLAUDE.md` | Project rules Claude reads on startup — the invariants that aren't obvious from the code |
| `docs/SESSION_NOTES.md` | **Read this.** What's built, what has never run live, and the four open threads |
| `docs/DECISIONS.md` | What was cut from the original concept doc, and why |
| `docs/TEAM.md` | Codebase areas and the task board — all unassigned, for the team to divide up |
| `docs/EXPERIMENTS.md` | How to run the real experiment |
| `docs/DEPLOYMENT.md` | Getting the live demo URL and recording the demo GIF |
| `presentation/` | The 3-slide deck, the speaking script, and slide PNGs |
| `scripts/dataset_headroom.py` | Measures whether tuning moves the score on a dataset |
| `scripts/run_experiments.sh` | The full comparison; refuses to run without a Gemini key |

## The honest state of it

A scaffold, deliberately. The optimization loop, the promotion gate and the UI
all work and are tested. But **nothing has run against a live Gemini key or a
real MongoDB cluster**, CI has never executed, and the experiment that the whole
project rests on has not been run.

The biggest open risk is in `docs/SESSION_NOTES.md`: early measurements suggest
hyperparameter tuning may not move the score much on *any* of the candidate
datasets, which would undercut the premise. Settle that before building more —
it's one command.

Nothing here is locked in. The team hasn't fully discussed it, no roles or tasks
have been assigned, and everything is meant as a starting point to argue with.
