# Team 6 — Grade Booster Script
**5 minutes · 3 slides · 5 speakers · ~690 spoken words.**

> Five minutes is ~650–700 words at a normal pace. This is tight on purpose. **Do not ad-lib** — every sentence added costs you about 2.5 seconds.

| Slide | Who | Words | Time |
| :--- | :--- | ---: | ---: |
| 1 — Title & Objective | Obaloluwa | 180 | ~75s |
| 2 — Datasets | Elijah | 125 | ~55s |
| 2 — Tech Stack | Kasaan | 120 | ~50s |
| 3 — Progress | Tariq | 155 | ~65s |
| 3 — Next Steps | Shane | 110 | ~45s |

---

## SLIDE 1 · **Obaloluwa**

> "We're Team 6, and here's our question: **can an LLM cut the number of trials it takes to tune a machine learning model?**
>
> Quick context. When you train a model, most of it is learned from the data — but a few settings you pick yourself, beforehand. Tree depth, learning rate, number of estimators. There's no formula for them, so people guess, train, check, and guess again. Every guess costs a full training run.
>
> The two standard methods both have a gap. Random search has no memory — trial forty is as clueless as trial one. Bayesian optimization does learn, but it needs about ten results before it's any use, so you burn ten trials warming it up.
>
> Our idea: Gemini has read the documentation, the papers, thousands of notebooks. An expert would say *'start around four hundred trees, depth twelve'* — from experience, not a formula. So we let the LLM make the opening guesses, then hand off to Bayesian optimization once there's real data to learn from.
>
> One thing to be clear about: **we are not claiming higher accuracy.** Every method gets there eventually. We're measuring how many trials it takes. Elijah."

---

## SLIDE 2 · left half · **Elijah**

> "Everything we use is public and tabular, so anyone here can reproduce our numbers.
>
> Our main dataset is **Adult** — census income, from OpenML. Forty-eight thousand rows, mixed numeric and categorical. Twenty-four percent positive, so accuracy would lie to you. We optimize ROC-AUC instead.
>
> **Breast Cancer** is our smoke test — ships with scikit-learn, runs offline, it's what our CI uses. It also taught us something: it saturates near 0.99 AUC, so no search method can distinguish itself on it.
>
> **German Credit** is the replication check — smaller, harder, does the ranking still hold.
>
> The line at the bottom matters most. We split every dataset **three** ways, not two. Train for tuning, validation for deciding what deploys, test read exactly once at the end. The deployment decision never touches the data we report on. Kasaan."

---

## SLIDE 2 · right half · **Kasaan**

> "Four tools, each with a job.
>
> **Gemini** is the proposal engine — it returns an actual configuration as JSON, not advice. And because an LLM will confidently make things up, every value gets clipped into a legal range before anything trains. Ninety-nine thousand trees becomes seven hundred. Not a crash, not an eight-hour training run.
>
> **Optuna** is what we have to beat — TPE is the serious classical baseline. Scikit-learn gives us the pipelines, so what we score is exactly what we'd deploy.
>
> **MongoDB** stores every trial and every deployment decision, and falls back to local files so the project runs with zero setup.
>
> **Streamlit** is the live demo, **GitHub Actions** runs our tests on every push. Tariq's going to show you that running."

---

## SLIDE 3 · left + screenshot · **Tariq**

> "That's the app running. Not a mockup.
>
> All four strategies are implemented. Seventy-four tests pass with no API key and no database, so anyone can clone it and go. The deployment gate works — a new model only replaces the current one if it beats it on validation; otherwise it's rejected and logged with a reason. There's rollback. The interface is five pages.
>
> On the right: twelve trials in eight seconds. The orange line is best-score-so-far — it's a staircase because it only moves when a trial beats the record.
>
> Now what this *doesn't* show. Our first comparison came out: random search 0.9917, Optuna 0.9924. A gap of **seven ten-thousandths**. That's noise.
>
> Which is useful — it tells us that dataset is saturated and can't answer our question. That's why Adult is next. So: a pipeline we trust, and the experiment that matters still ahead of us. Shane."

---

## SLIDE 3 · bottom right · **Shane**

> "Two weeks left, mostly evidence. Live Gemini key, all four strategies on Adult, three seeds, twenty-five trials each, report the mean — one run isn't a result. Then we deploy the demo.
>
> But we're here for feedback, so: Is *'trials to match the baseline'* the right headline number? Should we add a second model family, so it isn't just a fact about gradient boosting? And how many seeds would convince you?
>
> The honest risk: the LLM might just lose to Optuna. If it does, we'll report that. We built it so there's one loop, one search space, one split — so a negative result is still a believable result.
>
> That's us. What are we missing?"

---

# If you still have time left — you probably will

Don't fill it. Dr. Dacon said the goal is **brainstorming and feedback**, so silence after Shane's question is the point, not a failure. If nobody speaks for five seconds, Shane prompts once:

> "Specifically — has anyone tuned hyperparameters on a real project? How long did it take you?"

That turns it into a conversation, which scores better than a longer monologue.

---

# Q&A prep

**"Why that dataset — didn't you use Adult before?"**
> "We're swapping it. For this project the dataset criterion isn't 'is it interesting', it's 'does tuning actually move the score'. We ran a measurement across ten candidates to pick one where the gap between a default model and a tuned one is big enough to detect." *(Fill in the winner once the benchmark finishes.)*

**"What happened to Kubernetes / Vertex AI / React?"**
> "Scoped out on purpose. The deliverable is a live demo plus a reproducible result, and a cluster gives us neither. We kept a Dockerfile so the path stays open."

**"Isn't this just prompting an LLM?"**
> "The prompting is one of four arms. The project is the comparison — same search space, same objective, same split, same budget. Without the baselines there'd be nothing to claim."

**"How do you know the LLM isn't making things up?"**
> "We assume it is. Values get clipped, unknown parameters dropped, duplicates rejected. If a call fails, that trial becomes a random draw that's *labelled* random — so our results can't accidentally credit the LLM for something it didn't do."

**"What if it doesn't work?"**
> "Then we report that it doesn't. A clean negative result beats a number we can't defend."

**"Why ROC-AUC and not accuracy?"**
> "The data is 24% positive. A model that says 'no' to everyone scores 76% and is worthless."

---

# Before you walk in
- [ ] One person drives the deck start to finish
- [ ] Everyone reads their own part out loud **once, timed**
- [ ] Running long? Kasaan drops to one sentence per tool. Never cut slide 3.
