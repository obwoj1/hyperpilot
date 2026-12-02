# HyperPilot — the full brief

Everything about this project in one place: what it is, how it is built, every
decision we made and why, what we found, and what we are not claiming.

Written for the team, not for a marker. Where something is technical it is
explained in plain words first. If you only have ten minutes, read **Part 1**
and the section you are presenting.

**Live site:** https://hyperpilot.streamlit.app
**Repo:** the one you were invited to. Accept it and make at least one commit.

---

# Part 1 — What the project is

## The problem, in plain words

Every machine learning model has settings a human has to choose *before* the
model learns anything. Not things the model figures out, things we hand it.

Take the main model we tuned. It has five of these:

| Setting | What it actually controls |
| :--- | :--- |
| learning rate | How big a correction it makes each round. Small is careful and slow, large overshoots. |
| max iterations | How many rounds before it stops. |
| max leaf nodes | How detailed any one round is allowed to get. |
| min samples per leaf | How much evidence a rule needs before it counts. |
| L2 regularization | How hard it gets pulled back towards being simple. |

There is no formula for any of these. The learning rate alone spans a
thousandfold range. Nobody can try every combination, so the honest description
of what everyone does is **guess, try it, guess again**.

The proper name for these settings is **hyperparameters**. The "hyper" just
means they sit above the model, chosen by us rather than learned from the data.

## Why guessing is expensive

Each guess means training the model again from scratch. And we never trust a
single score, because one lucky split of the data can flatter a bad setting. So
every attempt is trained and scored **three separate times** on three different
slices and the scores averaged. That is called **cross-validation**.

So:

- one guess = **3 models trained**
- 25 guesses = **75 models**
- a four-way comparison of 25 guesses each = **300 models**

On our small dataset that is about a minute. On a real dataset it is hours. At
company scale it is money, because somebody is renting the machine by the hour.

## The question we actually tested

> Can an LLM propose hyperparameter configurations that reach a given score in
> **fewer trials** than random search or Bayesian optimization?

Read that twice, because the common misreading sinks the whole presentation.
We are **not** claiming a better final score. We are claiming **fewer attempts
to get there**.

Why not a better score? Because given enough attempts everything converges to
roughly the same place. On our main dataset the four final scores landed within
**0.0044** of each other. On the second, within **0.0012**. A table of
near-identical final scores is not a finding, it is the expected result, and it
would tell you the budget was generous rather than that anyone was better.

So the number we report is: **how many attempts did each method need to reach
the best score that plain random guessing managed?** Lower is better. A method
that never got there inside the budget is reported as never got there.

---

# Part 2 — How it is built

## The one rule the whole thing rests on

Four search strategies share **one** training loop, **one** search-space
definition, **one** objective and **one** data split. Swapping the strategy
changes *which* configurations get tried and **nothing else** about the
measurement.

This is the thing a marker will push on hardest, and the answer is concrete:
there is literally one function in the codebase that fits a model, and all five
strategies call it. If any strategy had its own code path, one of them could be
accidentally advantaged and the comparison would prove nothing.

Concretely:

- **One loop:** `optimize.run_study()` is the only code that fits a model.
- **One space:** `spaces.SEARCH_SPACES` is sampled by random, converted into
  Optuna's own format, and serialized into the LLM's prompt. The AI sees no
  range the others do not.
- **One objective:** `models.cross_validate_params()` scores everything.
- **One split:** loaded once and shared, so a lucky split cannot flatter anyone.

## The five strategies

All five live behind the same small interface (`Advisor`, with one method
`suggest()`), which is exactly what makes them swappable.

| Strategy | What it does | Why it's in the comparison |
| :--- | :--- | :--- |
| **random** | Picks settings out of a hat. Remembers nothing. | This is the bar. Everything has to beat it, and it is harder to beat than people expect. |
| **optuna** (TPE) | The standard tool most people actually use. Builds a statistical picture of what scored well and samples near it. | This is the real competition. Beating only random would prove nothing. |
| **claude** | Gets the dial names, their legal ranges and every result so far, and proposes the next configuration with a written reason. | The thing being tested. |
| **gemini** | Same job, same prompt, different model. | So a result is about the approach, not about one company. |
| **hybrid** | Claude picks the opening moves, Optuna refines from there. | The obvious objection to both is "why not combine them", so we built the combination. |

**Why TPE and not plain grid search:** grid search scales terribly, and nobody
serious uses it on five dials. TPE (Tree-structured Parzen Estimator) is what
Optuna does by default and what a real team would reach for, so it is the
honest comparison.

**Why an LLM might do better at all:** it has read the documentation and the
papers. A statistical method starts from nothing and needs several attempts
before it knows anything about the space. An LLM can start from priors a human
expert would have. That is the hypothesis. Whether it holds is Part 4.

## The code, module by module

```
src/hyperpilot/
  config.py     env-driven settings, safe defaults
  data.py       dataset catalogue + three-way split
  spaces.py     search spaces, sampling, coercion
  models.py     pipelines, metrics, the CV objective
  optimize.py   the study loop
  registry.py   promotion gate + rollback
  explain.py    the Claude explainer panel
  cli.py        python -m hyperpilot.cli
  search/       random · optuna_tpe · claude · gemini · hybrid, + prompts.py
  store/        mongo.py and local.py behind base.py
app/            Streamlit UI, main.py + pages/
tests/          280 tests, all offline
```

**`config.py`** reads everything from environment variables with safe defaults.
Nothing is required to run the project. No database URL, no API key, no `.env`
file, and it still runs. That is deliberate, see "Degrade, never crash" below.

**`data.py`** holds the dataset catalogue and does the three-way split. Each
entry records its row count so the UI can tell you what a run will cost before
you press Run. Large datasets are capped at 12,000 rows (`DEFAULT_MAX_ROWS`) so
a demo on free hosting does not hang.

**`spaces.py`** defines, for each of six model families, which dials exist and
what range each one is allowed. One definition, three consumers: random sampling,
Optuna's distribution objects, and the JSON written into the LLM prompt.

It also has `coerce_params()`, which clips, casts and drops. **Model output is
treated as hostile.** An LLM can return a learning rate of 50, a string where a
number belongs, or a dial that does not exist. Raw LLM output never reaches an
estimator unvalidated. This is not paranoia, it is the difference between a
crash on trial 14 and a completed study.

**`models.py`** builds the pipeline and runs the objective. The pipeline is
preprocessing plus estimator in one object, so the preprocessing is fitted
inside each cross-validation fold and cannot leak information from the data it
is being tested on.

Six model families are supported: logistic regression, random forest,
hist gradient boosting, extra trees, MLP (a small neural net), and SVM. Six
rather than one so a finding can be checked against a different kind of model
instead of assumed to generalise.

**`optimize.py`** is the study loop and the only code that fits a model. It
asks the advisor for a configuration, coerces it, scores it, records the trial,
and repeats. A trial that fails is recorded as failed and the loop continues,
because a search that dies on trial 14 of 20 has wasted the whole budget.

**`registry.py`** keeps one current best model per dataset, and only replaces it
if the challenger beats the champion on the **validation** split by at least
0.002. Every promotion and every rollback is logged with a reason.

**`explain.py`** is the "Ask about this page" panel in the sidebar. It runs on
a separate, cheaper model (`claude-sonnet-5-5`) from the advisor, deliberately,
so making the advisor more capable does not silently change the cost of the
chat panel. **It never touches a trial.** It can read what is on your screen and
explain it; it cannot influence a result.

**`store/`** is two backends behind one interface. MongoDB Atlas if a URL is
set, a local JSONL file if not. The app tells you in the sidebar which one it is
on, so nobody is ever confused about where their results went.

**`app/`** is the Streamlit UI, six pages. `app/_secrets.py` copies Streamlit
Cloud's secrets into environment variables, because the package itself reads
plain environment variables so it stays usable from the command line and from
tests.

## The three-way split, and why it matters

The data is cut into three pieces, **60 / 20 / 20**:

| Piece | What it is for | How often it is read |
| :--- | :--- | :--- |
| **train** (60%) | The search runs here. Every attempt is scored on these rows. | Hundreds of times |
| **validation** (20%) | Picks the winner and drives the promotion gate. | Once per study |
| **test** (20%) | Read once, at the very end, for reporting only. | Once, ever |

**Never let the gate touch test.** That is what makes the published number
honest. The analogy: train is the homework, validation is the practice exam you
use to decide what to revise, test is the real exam. If you revise the actual
exam paper your mark means nothing. A two-way split does exactly that, and it is
the single most common way published ML numbers get quietly inflated.

## The score, and why not accuracy

Everything is scored by **ROC-AUC**. Take one row where the answer is yes and
one where it is no. The score is how often the model ranks the yes row higher.

- **0.50** is a coin flip
- **0.80** means it gets the pair the right way round four times in five
- **1.00** usually means something leaked

We use it instead of plain accuracy because only **15.5%** of our rows are a
yes. A model that answered "no" to every single row would be **84.5% accurate**
and completely useless. That is the clearest example in the whole project of a
number that sounds good and means nothing.

## Never credit the LLM for a random result

If an LLM call fails, or no API key is set, the trial still happens: it becomes
a random draw, and it is **labelled** `<provider>:fallback-random` and counted
in `advisor_stats`. A run whose `fallback_random` count is above zero is not
evidence about the LLM arm. It is a blend, and we report it as one.

This is not a nicety. It caught a real problem, see Part 4.

## Degrade, never crash

Four rules the code follows throughout:

- No `MONGODB_URI` → local JSONL store, app keeps working.
- No API key → random fallback, labelled as such.
- A rate limit → retried with backoff (`call_with_backoff`) and counted in
  `api_retries` **before** it is allowed to become a fallback.
- A failed trial → recorded, loop continues.

## Testing

**280 tests, all offline, no credentials needed.** `pytest` runs them in about a
minute. CI runs exactly `ruff check . && ruff format --check .`.

Two testing decisions worth naming:

- **Shared tests run against every registered strategy.** Add a strategy and the
  existing suite tests it automatically. That is what stops a new strategy
  quietly breaking the fairness rule.
- **We test against mixed numeric/categorical data.** The bundled breast-cancer
  dataset is all numeric and it hid a real bug: `HistGradientBoostingClassifier`
  rejects sparse input, so `OneHotEncoder` needs `sparse_output=False`. That bug
  shipped once. There is now a `mixed_dataset` fixture specifically so it cannot
  ship again.

---

# Part 3 — The decisions, and why

## Why kc1 is the headline dataset

This is the most important decision in the project and it was not in the
proposal.

Before running anything, we asked: **does tuning even matter on this dataset?**
On some datasets every setting scores about the same. There is nothing to find,
so no method can be shown to beat another however good it is.

We measured that gap, which we call **tuning headroom** — the best of 20 random
configurations minus the library's default settings — on **14 candidate
datasets** (`scripts/dataset_headroom.py`, results in `assets/results/`).

| Dataset | Headroom |
| :--- | ---: |
| kc1 (software defects) | 0.0222 |
| madelon | 0.0222 |
| electricity | 0.0104 |
| **adult** (our original pick) | **0.0029** |
| credit-g | negative |

**Adult was our original choice** and it was the obvious one. At 0.0029 the gap
is inside the noise. The entire experiment would have come out flat and we would
have concluded the methods were equivalent, when really the dataset had nothing
in it.

The point to land: **a null result caused by a bad dataset choice looks exactly
like a null result caused by the methods being equivalent.** You cannot tell
them apart afterwards. The only way to know is to measure first.

(credit-g being negative means the library defaults beat everything random
search found in twenty tries. Tuning made it actively worse.)

`electricity` (0.0104) is the second dataset, chosen because it has real but
noticeably less headroom. That turns out to matter in Part 4.

## Why three seeds

We ran everything three times from different starting points (seeds 472, 1, 2).

Three is not a lot, and we say so. But it was enough to expose the thing that
turned out to be the actual finding: on kc1, Optuna had the better average cost
but **failed outright on one seed**. A single-seed table would have hidden that
completely and we would have reported a different, weaker conclusion.

## Why six model families

So the open question — does the effect survive on a model that is not a
boosting model — is a run to do rather than a thing to build. The catalogue
spans boosting, two tree ensembles, a neural net, an SVM and logistic
regression. We have not run that experiment yet. We say so.

## Why Streamlit and not React

The original proposal said React with Google Charts, on Google Cloud, with
Kubernetes and IAM. Here is the honest accounting:

| The proposal asked for | What exists | Verdict |
| :--- | :--- | :--- |
| An LLM advisor | Two: Claude and Gemini | Built as asked |
| A database of every run | MongoDB Atlas, searchable | Built as asked |
| Unit and system testing | 280 tests, all offline | Built as asked |
| Rollback on regression | Real, with reasons logged | Built, different plumbing |
| React + Google Charts | Streamlit + Plotly | Built, different plumbing |
| Kubernetes, microservices, IAM | None of it | Not built, deliberately |

We put this on the Home page of the site rather than hiding it.

The argument for the last row, said out loud rather than waited for: one
service, one experiment, no private data. That infrastructure answers problems
this project does not have, and building it would have cost the weeks that
produced the actual measurement. Meanwhile the thing that mattered most —
screening datasets for tuning headroom — was not in the proposal at all.

If pushed on Kubernetes, answer with a question: what would it have bought a
project with one service and one experiment?

---

# Part 4 — What we found

## Main result: kc1, 25 attempts each, 3 runs

The number is how many attempts each method needed to reach the best score
random guessing managed. Lower is better.

| Method | Attempts to match random | Got there at all | Final test score | Seconds |
| :--- | ---: | :---: | ---: | ---: |
| Random | 12.0 | 3 of 3 | 0.7973 | 64 |
| Optuna | 6.0 | 2 of 3 | 0.8016 | 39 |
| Hybrid | 5.5 | 2 of 3 | 0.7994 | 62 |
| **Claude** | **5.3** | **3 of 3** | 0.8017 | 74 |

**The second column is the finding, not the first.**

Do not let "12 versus 5.3" be the takeaway. It is the easy headline and it is
the weaker claim. Optuna's 6.0 is nearly as good as Claude's 5.3, and that gap
alone proves nothing with three runs.

What does hold up: **Optuna failed outright on one run in three**, never
reaching the bar inside 25 attempts. Claude got there all three times. So what
we observed is **reliability, not speed** — the standard tool was just as fast
on average and twice as fragile.

Final scores: 0.7973, 0.8016, 0.7994, 0.8017. A tie, exactly as predicted.

Per-run costs if anyone asks: random 21, 12, 3. Optuna 2, never, 10. Claude
3, 3, 10.

## Second result: electricity. Nothing worked

| Method | Attempts | Got there at all |
| :--- | ---: | :---: |
| Random | 13.0 | 3 of 3 |
| Optuna | 15.0 | 2 of 3 |
| Hybrid | 11.0 | 2 of 3 |
| Claude | 2.0 | **1 of 3** |

Claude's 2.0 is the best-looking number on the table and it means almost
nothing — it is the average of a single successful run. Walk the room through
that deliberately. It shows you can read your own table.

No method separated from the others in any way we would defend. We report this
as a null result **on purpose**, because only showing the dataset that worked
would make the dataset that worked worthless.

**And the screening predicted it.** Electricity measured 0.0104 of headroom
against kc1's 0.0222, less than half the room to win. The measurement we took
before running anything told us which dataset could show a difference, and it
was right. That is arguably the strongest claim in the project.

## The catch: fewer attempts is not less time

| | Optuna | Claude |
| :--- | ---: | ---: |
| kc1, whole search | 39s | 74s |
| electricity, whole search | 160s | 301s |

Almost all of the difference is waiting on the API, not computing anything.

This flips the moment the model gets bigger. If one attempt takes an hour,
saving seven attempts saves seven hours and a few seconds of network wait is
nothing. On a 2,000-row table it is the other way round.

**The honest advice: on a small, fast model, use Optuna.** The AI advisor earns
its keep when a single attempt is genuinely expensive, which is exactly the case
nobody can afford to test properly.

Say this before anyone asks. Volunteering the weakness is what makes the rest of
the talk credible.

## The Gemini story

Gemini is built, wired in, and missing from the results tables.

Our free-tier quota ran out mid-experiment. Every Gemini trial was silently
falling back to random — and the fallback labelling caught it. Without that
labelling we would have published random guessing as an LLM result and never
known.

We excluded the arm rather than publishing it. That is the labelling rule in
Part 2 doing its job on a real incident, and it is a better story than a third
column of numbers would have been.

## What we are not claiming

- **Three runs is not proof.** Per-run costs scattered from 3 to 21. Three runs
  cannot carry a significance claim. This is suggestive at the scale a semester
  allows, and we wrote that down rather than dressing it up.
- **Two datasets is not a general result.** The effect appears on one and not
  the other.
- **One model family.** All the headline numbers are from boosting. Whether this
  survives on a non-boosting family is the obvious next run.
- **We are not claiming the "40% faster" style figures** from the original
  concept document. Nothing had been measured when those were written. We report
  what the comparison actually produced, including the negative result.

## What we would do next

1. Run it on a model that is not a tree. The catalogue already spans six
   families, so this is a run, not a build.
2. Ten runs instead of three.
3. A third dataset with measured headroom between our two, to test whether
   headroom predicts the effect size rather than just its presence.

---

# Part 5 — The site

Six pages. Every page has a folded **"What is this page doing?"** box in plain
English, and an **AI panel in the left sidebar** (click the arrow, top left)
that answers questions about whatever is on screen.

| Page | What it does |
| :--- | :--- |
| **Run a study** | Pick a dataset and who chooses the settings, press Run, watch the attempts come in live. Tells you what the run will cost before you start it. |
| **Compare strategies** | The actual race. Same data, same budget, different choosers, side by side. |
| **Leaderboard** | Every run ever, with every attempt inside it, saved to the shared database and searchable. |
| **Registry** | One current best model per dataset. Only replaced if the challenger wins on data that was not used to pick it. Rollback with a logged reason. |
| **Predict** | Feed the current best model a row and see what it says. |
| **Your own data** | Upload any spreadsheet and watch the whole thing happen to it. There is a built-in sample so you do not need to find a CSV. |

**Please click around before the presentation** so nobody is seeing it for the
first time live.

If the site is slow during the demo, do not fight it. It is free hosting that
throttles CPU, which is the 300-models point from Part 1. That turns a glitch
into a talking point.

## Running it yourself

```bash
pytest                                    # 280 tests, no credentials needed
streamlit run app/main.py                 # the UI
python -m hyperpilot.cli compare --dataset kc1 --strategies random,optuna --trials 20
```

---

# Part 6 — The presentation

**15 minutes. Six sections. Reply in the chat with the number you want.**
Everybody talks, nobody sits out. 2 to 3 minutes each, do not go over.

### 1 — The problem and the idea (2 min)
Models have settings nobody knows how to set. Guessing is expensive. Can an AI
guess better, in fewer tries. **No technical depth needed, this is the easiest
one.** Source: Part 1.

### 2 — How we made it a fair test (2 min)
The five methods, and the rule that only the chooser changes. Then what we
measure and why it is attempts and not final score. **This one gets the hardest
question**, so be ready: the answer is that there is one training function and
all five call it. Source: Part 2.

### 3 — Screening the datasets (2 min)
The headroom table. Why adult was wrong and kc1 was right. Why measuring this
first is not optional. **Strong section, easy to sound smart in.** Source: Part 3.

### 4 — LIVE DEMO (5 min)
Your own data page, load the sample, press Tune it, talk over the chart. Then
ask the AI panel a question out loud. Then Compare strategies if there is time.
**This has to be live, so it cannot be a recording.** Obaloluwa takes it unless
someone else wants it.

### 5 — The results (3 min)
Both tables. The reliability point, **not** the speed point. Then the null
result, and that we report it on purpose. Source: Part 4.

### 6 — Honesty, the catch, and what is next (1.5 min)
Three-way split, the fallback labelling and the Gemini story, fewer attempts is
not less time, three runs is not proof. Ends on what we would run next.
Source: Part 4.

## Shane and Elijah

Pick a section anyway and record your part at home, send it over and we will
play it in Zoom so you still get credit. Any section except 4 works as a
recording. Shane, 6 is probably yours since you built the storage side. Elijah,
1 needs no technical background at all.

## Questions we will probably get

**How do you know the comparison is fair?**
One shared training function. All five strategies call it. The only thing that
differs is which configuration gets handed to it.

**Why only three runs?**
Time. And we state in the write-up that it is not proof rather than pretending
otherwise.

**Is the AI actually cheaper?**
Fewer attempts, more seconds. Depends entirely on which one you are paying for.
On a small fast model, use Optuna.

**Why is Gemini in the design but not in the results?**
Its quota ran out mid-experiment and every trial was falling back to random. Our
labelling caught it. Publishing it would have been dishonest.

**Did you use Google Cloud like the proposal said?**
Partly. See the table in Part 3, and the panel on the site's Home page. The
short answer: the LLM advisor, the database and the testing were built as
specified, the UI and deployment use different plumbing, and Kubernetes and IAM
were deliberately not built because one service and one experiment do not have
the problems they solve.

**What would make this a real result?**
Ten runs, a third dataset, and a non-boosting model family. We know. It is in
the write-up.
