# Reading the app

Every control and every number, page by page, in order. If a value is on the
screen it is in here.

One thing to hold onto before any of it. The app is not trying to build the
best model in the world. It is testing whether an AI picks good settings in
**fewer attempts** than random guessing or than Optuna. So the number that
settles the argument is not the score, it is **how many attempts it took to get
there**.

---

## What this covers, and what it does not

**Yes/no questions only.** Every dataset, every score and every model in here is
a **binary classification** problem: two possible answers, and the model's job
is to rank one above the other. Will this customer leave. Is this tumour
malignant. Does this module have a defect.

It does not do numbers-on-a-scale (predicting a house price), more than two
categories, time series, text or images.

That is a deliberate narrowing, not a missing feature. The thing being measured
is **whether an AI picks hyperparameters in fewer tries than random search**.
To measure that you need one score that means the same thing on every dataset,
so that a result on one is comparable with a result on another. ROC-AUC does
that for yes/no problems. The moment you mix in regression you need a different
score, which means a different objective, which means the arms are no longer
being compared on identical terms, and the one thing holding the project
together is gone.

The method is not limited to classification. The **experiment** is.

### Why there is a catalogue of datasets rather than one

Seven, actually: `breast_cancer`, `adult`, `electricity`, `kc1`, `jasmine`,
`madelon`, `credit_g`.

Two reasons.

**One result on one dataset is an anecdote.** If Claude beats random on a single
table, the honest reading is that it beat random on that table. A catalogue
means a finding can be checked somewhere else, and the ones where it does not
hold get reported too.

**Datasets differ in whether tuning even matters.** Some are so easy that every
setting scores about the same. The gap between the best and worst settings is
the **tuning headroom**, and it was measured across 14 candidates before any
of this was run:

- `kc1` and `madelon` came out highest, at **0.0222**
- `electricity` came second, at **0.0104**
- `adult`, which was the original pick, came in at **0.0029**, which is noise

That 0.0029 is the whole point. On Adult there is almost nothing for a search to
find, so **no strategy can be shown to beat another there** no matter how good
it is. Running the experiment on it would have produced a flat table and a
wasted month. `kc1` is the headline dataset because it was measured to have room
in it, not because it sounded good.

The rest earn their place by being different in a way that could break a
finding: `jasmine` is mostly categorical columns, `madelon` has 500 features and
most of them are noise, `breast_cancer` ships offline so the app works with no
internet, `adult` is the big one at 48k rows.

---

## The score, once, so it is not re-explained five times

Everywhere you see a score it is **ROC-AUC**, written `roc_auc`.

Take one row where the answer is yes and one row where the answer is no. Hand
both to the model. ROC-AUC is **how often it gives the yes row the higher
score**.

- `0.50` is a coin flip. It learned nothing.
- `0.78` means it gets the pair the right way round 78% of the time.
- `1.00` is perfect and in real data usually means something leaked.

Higher is better. Anything from about 0.70 up is a model that is genuinely
picking up a signal.

---

## Why there are three scores and not one

This trips everyone up, so it goes here rather than buried.

The data is cut into three piles, 60 / 20 / 20.

| Pile | What it does | Seen how often |
|---|---|---|
| **train** (60%) | The settings search runs here. Every attempt is scored on this. | Hundreds of times |
| **validation** (20%) | Picks the winner, and decides whether it is allowed into the registry. | Once per study |
| **test** (20%) | Read once at the very end, for reporting. Nothing is chosen using it. | Once, ever |

The reason is simple. If you try 200 settings and keep the one that scored best,
that best score is **partly luck**. You went looking for whatever happened to
suit those rows. The only way to know what the model is really worth is to show
it rows that had no part in choosing it.

So in the app:

- **Best score** is the search's own number. Flattering.
- **Validation / Held-out check** is the first honest look.
- **Test / Final honest score** is the one you put in the report.

The test number being lower than the best score is **normal and expected**. If
they were equal you would have reason to be suspicious.

---

## Page 1 — Run a study

The main page. One dataset, one strategy, one run.

### The four tiles at the top

| Tile | Meaning |
|---|---|
| **5 strategies** | How many ways of choosing settings are implemented: random, Optuna, Claude, Gemini, hybrid. |
| **60/20/20 data split** | The three piles above. |
| **0.047 AUC between best and worst settings** | The measured headroom. The gap between the best and worst settings on this dataset. It is the whole reason the project can be run at all: if the gap were 0.000 then no search could ever beat another one and there would be nothing to compare. |
| **1 shared loop** | Every strategy trains through the exact same code. Swapping the strategy changes **which** settings get tried and nothing else. That is what makes the comparison fair. |

### The controls

**Dataset.** Which table to tune on. The built-in ones come with scikit-learn or
OpenML so they work with no setup.

**Strategy.** Who proposes the settings for each attempt.

| Strategy | What it does |
|---|---|
| **Random** | Picks settings out of the hat. No memory. The baseline everything is measured against. |
| **Optuna (TPE)** | The standard tool. Looks at what scored well so far and samples near it. Needs some attempts before it has anything to learn from. |
| **Claude** | The search space and the results so far are sent to Claude, which proposes the next settings and says why. |
| **Gemini** | Same, different model. |
| **Hybrid** | The LLM proposes the first few, then Optuna takes over. The idea is a good starting point for the method that is good at refining. |

**Attempts.** How many sets of settings to try. The default is 8, which is
enough to see the search find something. Push it to 20 or more if you want the
curve to flatten out, but read the cost line first.

**The cost line.** Under the controls, the app tells you how many models the run
will actually train before you press anything. It is a number people get wrong,
because it is a product: `attempts x CV folds`, and on the Compare page times
the number of strategies as well. **8 attempts is not 8 models, it is 24.** Six
attempts across three strategies is 54. If the combination is heavy enough to
risk the free tier throttling the app, it says so and tells you what to turn
down.

### Advanced

**Model family.** What kind of model is being tuned. Six of them, and this is
not cosmetic: each family has its own settings, so changing it changes the whole
search space.

| Family | In one line |
|---|---|
| `logistic_regression` | A weighted sum of the columns. Fast, simple, hard to beat on easy data. |
| `random_forest` | Many decision trees voting, each shown a different slice. |
| `hist_gradient_boosting` | Trees built one after another, each fixing the last one's mistakes. Usually the strongest on tables. |
| `extra_trees` | Like a random forest but the splits are picked randomly. More variety, less overfitting. |
| `mlp` | A small neural network. |
| `svm` | Draws the widest possible boundary between the two groups. |

Three of those are tree-based. The other three are deliberately not, so a result
can be checked against a completely different kind of model instead of being
assumed to carry.

**CV folds.** Cross-validation. Rather than score each attempt once, the
training pile is cut into this many parts, the model is trained that many times,
and the scores are averaged. 3 folds means every attempt is actually 3 models.
It costs 3x the time and buys a score that is not an accident of one split.

**Tags / Notes.** Free text. Saved with the run so you can find it again on the
Leaderboard.

**Search space for `<model>`.** The actual dials and their allowed ranges, as
JSON. This exact text is what gets sent to Claude. It is here so you can see the
AI is not getting extra information the other strategies do not have.

### While it runs

A live chart, one dot per attempt, and a step line for the best so far.

The dots are coloured by **who proposed them**. A dot marked as a fallback is a
random draw that happened because the API call failed. That colouring exists for
one reason: **a random result must never be credited to the AI**. If a run is
full of fallbacks it is not evidence about the AI, it is a blend, and it has to
be reported as one.

### After it finishes

| Value | Meaning |
|---|---|
| **Best score** | The best cross-validated score any attempt reached on the training pile. Flattering by construction. |
| **Validation** | That winning setup re-scored on the 20% held back for picking. |
| **Test** | Re-scored again on the 20% nothing has touched. **This is the honest number.** |
| **Time** | Wall-clock seconds for the whole search. |

**All attempts** opens the full table:

| Column | Meaning |
|---|---|
| `trial` | Attempt number, in order. |
| `score` | The cross-validated score for that attempt. |
| `std` | How much the folds disagreed. A big std next to a high score means that score is shaky. |
| `source` | Who proposed it. `claude`, `optuna`, `random`, or `claude:fallback-random` when the API failed and it fell back. |
| `seconds` | How long that one attempt took. |
| `status` | `ok`, or `failed` if that configuration blew up. A failed attempt is recorded and the search keeps going. |
| `p:<name>` | The actual value for each setting. `p:learning_rate`, `p:max_depth` and so on. |
| `rationale` | Only for the LLM strategies. Its stated reason for proposing that configuration. |

Under the table, two JSON blocks: the winning settings, and `advisor_stats`,
which counts API retries and fallbacks. **`fallback_random` above zero means
that run is not clean evidence.**

**Ship it** submits the winner to the registry. It only gets in if it beats the
current champion on **validation**. Never on test.

---

## Page 2 — Compare strategies

The page the whole project exists for. Same dataset, same model, same budget,
different choosers.

**Attempts each.** The budget given to every strategy. Same for all of them,
otherwise the comparison is meaningless.

**The chart.** Best score so far against attempt number, one line per strategy.
Read it left to right. A line that climbs early is finding good settings sooner.
Further left and higher is better.

**The table.**

| Column | Meaning |
|---|---|
| **Strategy** | Who was choosing. |
| **Best score** | Its best training-pile score. |
| **Held-out check** | Validation. The first honest look. |
| **Final honest score** | Test. The reportable number. |
| **Attempts to match random** | **The headline.** How many attempts this strategy needed to reach the best score random search managed in the whole budget. **Lower is better.** |
| **Seconds** | Total time. The LLM strategies are slower per attempt because of the API call, which is a real cost and should be said out loud. |

Why **Attempts to match random** is the one that matters: with a big enough
budget everything converges to roughly the same score. Final scores being close
is not a finding. The claim under test is about **getting there in fewer tries**,
and this column is the only one that measures it.

A blank in that column means the strategy **never reached** random's best inside
the budget. That is a negative result for it and is reported as one.

---

## Page 3 — Leaderboard

Every study ever run, newest first, pulled from the store.

**Served from the `mongo` / `local` experiment store.** Where results are being
saved. `mongo` is the shared Atlas cluster, so the whole team sees the same
rows. `local` is a JSONL file on whatever machine ran it, which means your runs
are invisible to everyone else. If there is no database URI the app falls back
to local instead of crashing, and says so.

The table is one row per study: dataset, model, strategy, attempts, the test
score, and the timestamp.

**Inspect a study.** Pick a `study_id` and get the full per-attempt table for
that run, the same columns as **All attempts** above.

**Search trials.** Free-text across tags, notes, strategies and datasets. For
finding that run from two weeks ago.

---

## Page 4 — Registry

Version control for models. One champion per dataset-and-model pairing.

**Registry key.** Which pairing you are looking at, like `kc1/hist_gradient_boosting`.

| Value | Meaning |
|---|---|
| **champion version** | Which version is currently live. Counts up. |
| **validation roc_auc** | The score it was promoted on. The gate only ever reads this one. |
| **test roc_auc** | Its honest score, recorded for reporting. Never used to decide anything. |
| **registered** | When it was promoted. |

**Champion configuration.** The exact settings it is running, and which study
produced them.

**Version history.** Every version that was ever champion, with both scores. You
can see whether it has actually been improving.

**Rollback.** Put an older version back in charge. Needs a written reason, which
goes in the deployment log. Needs at least two promoted versions to be possible.

**Deployment log.** Every promotion and every rollback, with its reason. This is
the audit trail: you can always answer "why is this the live model".

---

## Page 5 — Your own data

Upload a spreadsheet and watch the whole thing happen to it.

### Why it asks which column is the answer

This is the question you asked, so here it is properly.

The app cannot know what you are trying to predict. A spreadsheet is just
columns. For a table of customers, do you want to predict whether they left, or
whether they upgraded, or which plan they are on? Those are three completely
different models from the same file.

So you tell it. **Which column is the answer** is the thing you want predicted.
Every other column automatically becomes a clue the model is allowed to use.

It does not offer every column, only the ones with **exactly two different
values**. That is the filter. This app does yes/no questions, so a column with
200 different values is not something it can predict two ways, and it would be
worse to let you pick it and then fail halfway through the run.

**Which value counts as "yes"** is the second half of the same question. "Did
they churn" has two answers and you have to say which one the score is about.
ROC-AUC measures how well the model ranks the yes rows above the no rows, so
"yes" has to be defined before any number means anything. Pick the outcome you
actually care about catching.

### The rest of the page

**Read N rows and M columns.** A sanity check that the file parsed the way you
expected.

**Warnings** appear here and do not stop the run. The common one is a column
with a different value in every row, like a customer ID. The model will happily
memorise it and score brilliantly on data it has already seen, then fail on
anything new. The app drops those and tells you.

**Who picks the settings / How many attempts / Model family / Seed.** Same as
page 1. **Seed** is the random number used, kept fixed so the same run gives the
same answer twice. Change it to check a result was not a fluke.

**During the run:** attempt counter, best score so far, and the score of the one
that just finished, with the live chart underneath.

**After the run:**

- The headline score, with the first attempt's score next to it so you can see
  how much the search actually bought you. Nothing changed between those two
  numbers except the settings.
- **What that number means**, written out for the actual column you picked.
- **On rows it had never seen: N%**, the test score. Lower than the headline,
  and that gap is the search fitting the rows it was judged on. The lower one is
  the one to quote.
- **The five dials it turned**, each with its value and a sentence on what it
  controls.
- **Every number, if you want them**, folded away: all the metrics side by side,
  the one picked on and the one never seen.

---

## The sidebar

Open on any page. Two things in it.

**Store status.** Whether results are going to the shared database or to a local
file, and if the database is not being used, which of the two reasons it is: no
URI configured, or the cluster refused the connection. Those need opposite
fixes, so they are named separately.

**The explainer.** A chat on Sonnet that answers questions about whatever is on
the screen. It is handed the page's real current numbers and told not to invent
any others, so if you ask it something the page cannot see it will say so rather
than make a number up. It is deliberately kept out of the experiment code:
nothing it says can ever reach a trial, a score or a table.
