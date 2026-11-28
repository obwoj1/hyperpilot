# Deployment

The course requires a **live, working URL** during the presentation. Pick one
target, deploy it early, and test it from a machine that has never run the repo.

## Option A — Streamlit Community Cloud (recommended)

Free, links straight to the GitHub repo, redeploys on push, and has a secrets UI.

1. Push to GitHub with `app/main.py` present.
2. <https://share.streamlit.io> → **New app** → pick the repo and branch.
3. **Main file path:** `app/main.py`
4. **Advanced settings → Secrets**, paste:

   ```toml
   HYPERPILOT_LLM_PROVIDER = "claude"
   ANTHROPIC_API_KEY = "..."
   ANTHROPIC_MODEL = "claude-opus-5-5"
   GEMINI_API_KEY = "..."          # optional second LLM arm
   MONGODB_URI = "mongodb+srv://..."
   MONGODB_DB = "hyperpilot"
   ```

   Streamlit exposes these as environment variables, which is exactly what
   `config.py` reads — no code change needed.
5. Deploy, then **open the URL in a private window** and run a 6-trial study.

If the app sleeps on inactivity, wake it ten minutes before presenting.

## Option B — Hugging Face Spaces

1. Create a Space, SDK **Streamlit**, hardware CPU basic.
2. Push this repo to the Space remote.
3. Add a root `app.py` containing `exec(open("app/main.py").read())`, or set
   `app_file: app/main.py` in the Space's README front-matter.
4. **Settings → Variables and secrets** → add `ANTHROPIC_API_KEY` and `MONGODB_URI`.

## Option C — Docker (for the serving API, or any container host)

```bash
docker build -t hyperpilot .
docker run -p 8501:8501 --env-file .env hyperpilot
```

The same image serves the prediction API:

```bash
docker run -p 8000:8000 --env-file .env hyperpilot \
  uvicorn hyperpilot.serve.api:app --host 0.0.0.0 --port 8000
```

## MongoDB Atlas setup

1. <https://cloud.mongodb.com> → free M0 cluster.
2. **Database Access** → add a user with `readWrite` on the `hyperpilot` database.
   Use a generated password; do not reuse a personal one.
3. **Network Access** → allow `0.0.0.0/0` *only* if the hosting platform has no
   static egress IP (Streamlit Cloud does not). This is acceptable for a course
   project with a throwaway credential and nothing else.
4. Copy the `mongodb+srv://...` connection string into the deploy platform's
   secrets. **Never into the repo.**
5. Confirm: the app sidebar should read `Experiment store: mongodb`.

Indexes (compound, score, and a text index for the search box) are created
automatically on first connect — see `store/mongo.py`.

## Recording the demo GIF

Keep it under about 20 seconds and under 10 MB, or GitHub will not render it inline.

1. Run the app locally with `ANTHROPIC_API_KEY` **and** `MONGODB_URI` set, so the
   sidebar shows both backends live.
2. Pre-run a few studies so the Leaderboard and Registry pages are not empty.
3. Record this path: **Home** (pick hybrid, run a 8-trial study, charts appear)
   → **Compare strategies** (show the convergence curves diverging) →
   **Leaderboard** (search for a tag) → **Registry** (show a rejected candidate
   and a rollback) → **Predict** (edit a row, get a probability).
4. Capture with [LICEcap](https://www.cockos.com/licecap/), [Kap](https://getkap.co),
   or `ffmpeg`:

   ```bash
   ffmpeg -i recording.mov -vf "fps=10,scale=1000:-1:flags=lanczos" -loop 0 assets/demo.gif
   ```

5. Commit it as `assets/demo.gif` — the README already links to that path.

## Pre-presentation checklist

- [ ] Live URL loads in a private browser window
- [ ] Sidebar reads `mongodb` and `live` for Gemini, not the fallback text
- [ ] A fresh study completes in under a minute on the deployed hardware
- [ ] The Registry page has at least one promotion, one rejection and one rollback to show
- [ ] `assets/demo.gif` renders inline on the GitHub README page
- [ ] Every `TBD` in the README is replaced
