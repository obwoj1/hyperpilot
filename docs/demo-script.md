# Slide 7 + Demo — full script

Everything for the live portion. Stage directions in brackets, spoken words in
quotes.

**Sections 1 to 3 are preparation. Section 4 is slide 7. Section 5 is the demo.
Section 6 is the question bank.**

---

# 1. Pre-flight, the night before

- [ ] Open https://hyperpilot.streamlit.app and leave it open. A cold start is
      30+ seconds of blank screen.
- [ ] Do **one full practice run** on KC1 so the server is warm and the dataset
      is cached.
- [ ] Confirm the sidebar says **Experiment store: mongodb** and
      **Claude advisor: live**.
- [ ] Confirm there is a champion for `kc1__hist_gradient_boosting` in the
      Registry, so the gate has something to reject against.
- [ ] `demo.mp4` on the **Desktop**, not in a folder.
- [ ] `kc1_software_defects.csv` on the Desktop (optional bonus only).
- [ ] Slides open in a separate window, ready to share.

## Do NOT clear the Streamlit cache

There are three cached things in this app and none of them will go stale on you:

| Cached | What it is |
| :--- | :--- |
| `_explainer()` | The chat panel's client. One per session so it is not rebuilt on every keystroke |
| `_load(key, version)` | The champion model file, loaded once |
| `_sample_rows(dataset)` | The 20 held-out rows shown on Predict |

Clearing the cache only makes the first click **slower**, which is the opposite
of what you want on throttled hosting. Leave it alone.

**Also do not clear the Leaderboard.** Three reasons: it is the shared team
database, "every run kept" is the whole point of that page, and an empty
registry means Ship it says "promoted, no champion yet" instead of rejecting,
which loses your best thirty seconds.

---

# 2. Every setting you will touch

## Run a study — the main demo

| Field | Value |
| :--- | :--- |
| **Dataset** | **KC1 software defects (OpenML 1067, 2.1k rows)** |
| **Strategy** | **AI advisor - Claude** |
| **Attempts** | **8** |
| Advanced → Model family | `hist_gradient_boosting` (leave default) |
| Advanced → CV folds | `3` (leave default) |
| Advanced → Tags / Notes | leave blank |

The page will say: **24 models to train (8 attempts x 3 folds), on 2,109 rows.**
Expect roughly 20 to 25 seconds.

## Compare — show only, do not press Run

| Field | Value |
| :--- | :--- |
| Dataset | KC1 |
| Attempts each | leave wherever it is |
| Strategies | leave whatever is selected |

## Registry / Predict

| Field | Value |
| :--- | :--- |
| Registry key | `kc1__hist_gradient_boosting` |
| Champion (Predict) | `kc1__hist_gradient_boosting` |

## Never use in a live demo

- **Adult** or **electricity** — 45,000+ rows, downloaded at runtime
- **Gemini** as a strategy — the quota is dead, so every attempt burns through
  retry-and-backoff before falling back
- **Breast Cancer on the Compare page** — it is saturated at 0.99, everything
  ties, and it will show "No advantage this run"

---

# 3. Why fourteen datasets, and what headroom is

## The question the screening answers

> Does tuning even change the score on this dataset?

If the library's out-of-the-box settings are already near the best anything can
do, then every search strategy ties and the comparison has nothing to measure.
**That is not a failure of the strategies. It is a property of the dataset.**

## How it is measured

For each candidate, `scripts/dataset_headroom.py` does two things:

1. Score the model on the library's **default** settings.
2. Score **20 random configurations** drawn from HyperPilot's own search space.

Then it reports two numbers:

| Number | Formula | The question it answers |
| :--- | :--- | :--- |
| **headroom** | best random − **default** | How much does tuning buy you over out-of-the-box? |
| **spread** | best random − **worst** | How much do these dials move the score at all? |

Slide 7 shows **headroom**. The `0.047` on the app's home page is kc1's
**spread** (0.0468 rounded).

## Why these fourteen

They were not picked at random. Every one is a **binary classification problem
on tabular data** from OpenML, which is the only shape this project handles,
and together they vary deliberately along four axes:

| Axis | Range covered |
| :--- | :--- |
| **Size** | 1,000 rows (credit-g) to 8,000 (capped) |
| **Width** | 5 columns (phoneme) to 1,636 (christine) |
| **Balance** | 11.7% positive (bank-marketing) to 98.2% (APSFailure) |
| **Type** | all-numeric (kc1, madelon) to mostly-categorical (jasmine, 136 of 144) |

The last four in the table were a **second pass**, added to find a bigger
dataset that could answer "does this hold on something more substantial?"

## The results

### First pass, ten candidates

| Dataset | Rows | Features | % yes | Default | Best | **Headroom** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **madelon** | 2,600 | 500 | 50% | 0.8762 | 0.8983 | **0.0222** |
| **kc1** | 2,109 | 21 | 15.5% | 0.7847 | 0.8069 | **0.0222** |
| jasmine | 2,984 | 144 | 50% | 0.8566 | 0.8674 | 0.0108 |
| phoneme | 5,404 | 5 | 29% | 0.9499 | 0.9579 | 0.0081 |
| **adult** | 8,000 | 14 | 24% | 0.9138 | 0.9168 | **0.0029** |
| sylvine | 5,124 | 20 | 50% | 0.9840 | 0.9866 | 0.0026 |
| bank-marketing | 8,000 | 16 | 12% | 0.9148 | 0.9162 | 0.0014 |
| churn | 5,000 | 20 | 14% | 0.9239 | 0.9248 | 0.0009 |
| nomao | 8,000 | 118 | 71% | 0.9908 | 0.9913 | 0.0005 |
| credit-g | 1,000 | 20 | 30% | 0.7851 | 0.7829 | **−0.0022** |

### Second pass, four larger candidates

| Dataset | Rows | Features | % yes | Default | Best | **Headroom** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **electricity** | 8,000 | 8 | 42% | 0.9291 | 0.9395 | **0.0104** |
| christine | 5,418 | 1,636 | 50% | 0.8089 | 0.8140 | 0.0051 |
| MiniBooNE | 8,000 | 50 | 28% | 0.9780 | 0.9806 | 0.0026 |
| APSFailure | 8,000 | 170 | 98% | 0.9842 | 0.9828 | **−0.0014** |

## Why datasets fail, in three different ways

This is the part worth talking about on slide 7. **There is more than one way
for a dataset to be useless**, and they look different.

**1. The ceiling is already hit.** nomao (0.9908 default), sylvine (0.9840),
MiniBooNE (0.9780). The default model is already near-perfect, so there is
almost nothing left to win. You cannot improve on 99%.

**2. The problem is too easy for the dials to matter.** adult, bank-marketing,
churn. Scores around 0.91 to 0.92, and twenty random configurations move them
by less than 0.003. The signal in the data is strong enough that *how* you
build the model barely matters.

**3. Tuning actively makes it worse.** credit-g (−0.0022) and APSFailure
(−0.0014). Twenty random configurations and **not one of them beat the library
defaults**. The defaults are well chosen, and random search in twenty tries is
more likely to find something worse than something better.

**APSFailure is the most interesting failure.** 98.2% of its rows are one class.
Look at its spread: **0.1912**, by far the largest in the table. So the dials
move the score enormously, they just move it *down*. On data that imbalanced,
most configurations are catastrophically bad and the default happens to be in
the small region that works.

## Why kc1 and not madelon

They tied at 0.0222, so the tiebreak was everything else:

| | kc1 | madelon |
| :--- | :--- | :--- |
| Real or synthetic | **Real NASA software** | Artificial benchmark |
| Columns | 21, each meaningful | 500, mostly deliberate noise |
| Explainable to a human | Yes | No |
| Imbalance | 15.5%, realistic | 50%, artificial |
| Screening time | **66s** | 183s |

Three times faster matters when a comparison run trains 300 models.

---

# 4. SLIDE 7 — the script (about 2 minutes)

*[Slide 7 on screen. Headroom chart.]*

> "Before we ran a single experiment, we asked a question that was not in our
> proposal.
>
> **Does tuning even matter on this dataset?**
>
> Because on some datasets it doesn't. Every setting scores about the same. And
> if there is nothing to find, then no method can be shown to beat another, no
> matter how good it is."

*[Point at the chart.]*

> "So we measured it. Fourteen candidate datasets. For each one we scored the
> library's default settings, then twenty random configurations from our own
> search space, and took the difference.
>
> That gap is how much there is to win. We called it **tuning headroom**."

*[Point at the top bar.]*

> "KC1, software defects. 0.0222. Real room to work with.
>
> Electricity, about half that.
>
> And this one."

*[Point at Adult.]*

> "**Adult. 0.0029.** That was our original dataset. It was the obvious choice,
> it is the one everybody uses, and it was named in our proposal.
>
> 0.0029 is inside the noise. There is essentially nothing to win there."

*[Pause. This is the line.]*

> "So if we had run the whole experiment on Adult, we would have got a flat
> table, all four methods tied, and we would have concluded that the methods
> were equivalent.
>
> **When really the dataset was empty.**
>
> And this is what makes it matter: **a null result caused by a bad dataset
> looks exactly like a null result caused by the methods being equal.** You
> cannot tell them apart afterwards. There is no test you can run on the
> finished table that separates them.
>
> The only way to know is to measure first.
>
> Nobody asked us to do this. We found it by doing the work, and it is the
> reason we have a result to report at all."

## Optional extra 20 seconds, if you want to go deeper

> "And two of the fourteen came out **negative**. On those, twenty random
> configurations never once beat the default settings. Tuning made them worse.
>
> One of them, APSFailure, is 98 percent one class. The settings move its score
> by nearly 0.2, which is the biggest range in the whole table. They just move
> it **down**. The default happens to sit in the one small region that works."

---

# 5. THE TRANSITION, slide 7 → slide 8

*[One beat of silence, then:]*

> "So that is what we measured before we started.
>
> Let me just show you the thing that does the measuring."

*[Advance to slide 8, "Let's just run it".]*

> "This is live, right now, at hyperpilot dot streamlit dot app. Anyone can open
> it."

*[Switch screen share to the browser.]*

---

# 6. THE DEMO — 5 minutes

## Step 0 — the backends *(30 sec)*

*[On Run a study. Sidebar open. Point top left.]*

> "Before I run anything, look at this panel down the left. It tells you what
> this app is actually plugged into, on every page, all the time.
>
> **Experiment store: mongodb.** A real database on the internet, not a file on
> my laptop. If this app restarts, everything is still there.
>
> **Claude advisor: live, on Opus 5.5. Gemini advisor: live.** Those are the two
> AI arms, and it says live because the keys are working right now. If a key
> were missing it would say so, and every trial would be labelled a random draw
> instead of being credited to the AI.
>
> **Objective: ROC-AUC. Promotion margin 0.002.** The rules the whole system
> runs by, written where you can see them.
>
> It is on screen rather than buried in a config file because you should never
> have to take my word for what this thing is connected to."

## Step 1 — the dataset *(25 sec)*

*[Dataset dropdown → KC1 software defects.]*

> "This is KC1. 2,109 real pieces of NASA software, and for each one we know
> whether it turned out to have a bug in it.
>
> The columns are standard code measurements. Lines of code. How many branches.
> How complex the logic is. The question is whether we can predict which files
> are the buggy ones."

## Step 2 — the cost line *(15 sec)*

*[Point at "24 models to train".]*

> "Eight attempts. But watch this line.
>
> Every attempt gets scored three separate times, on three different slices of
> the data, so one lucky slice cannot flatter a bad setting. So one attempt is
> actually three models trained.
>
> **24 models for one press of this button.** On the comparison page with four
> strategies it is three hundred."

## Step 3 — press Run, keep talking *(30 sec)*

*[Press Run. Do not go silent.]*

> "While that runs.
>
> The data is cut three ways. Sixty percent to search on. Twenty percent to pick
> the winner. And twenty percent held back and read exactly once, at the very
> end.
>
> That last twenty percent takes no part in any decision anywhere in this
> system. That is what makes the final number honest. If you tune against your
> test set you are revising the exact exam paper, and of course your mark goes
> up."

## Step 4 — the four numbers *(40 sec)*

*[Finished. Point at the boxes.]*

> "Best score, 0.80.
>
> What that means: take a buggy file and a clean file, both at random. The model
> ranks the buggy one higher **eighty percent of the time.** A coin flip would
> be fifty.
>
> We use that instead of plain accuracy because only fifteen percent of this
> data is buggy. A model that just said 'no bug' to everything would be
> eighty-five percent accurate and completely useless."

*[Point at validation and test.]*

> "Validation is a little higher than test, and that is expected, not a problem.
> Validation is what picked this model, so of course it flatters it. **Test is
> the honest number.**"

## Step 5 — All attempts *(50 sec) — NEVER CUT THIS*

*[Open the "All attempts" fold-out.]*

> "This is the part I actually want you to see.
>
> **These five columns are the hyperparameters.** Learning rate. Iterations.
> Leaf nodes. Minimum samples per leaf. Regularisation. Those are the settings a
> human normally just guesses at.
>
> Every row is one guess, and you can see exactly what it tried."

*[Point at the source column.]*

> "And this column says **who** guessed.
>
> It says claude on every row. If an API call had failed, that row would say
> **claude colon fallback dash random**, because we never credit the AI for a
> result it did not produce.
>
> That labelling caught a real problem. Our Gemini quota ran out halfway through
> the experiments and every Gemini trial was quietly falling back to random. We
> would have published random guessing as an AI result. That is why Gemini is
> not in our tables."

*[If a big learning rate scored badly and the next one went small and won:]*

> "And look here. It tried a big learning rate, that went badly, so the next one
> went fifteen times smaller, and that is where the best score came from.
> **That is the reasoning, visible in a table.**"

## Step 6 — Ship it, get rejected *(30 sec)*

*[Press Ship it.]*

> "And it refused.
>
> That is the promotion gate. A new model does not get to replace the live one
> just because it is newer. It has to beat it **by at least 0.002, on data that
> was not used to pick either of them.**
>
> This one did not clear it. So the champion stays live, and the rejection gets
> written to a log with the reason.
>
> It is the only part of this whole system whose job is to say no."

## Step 7 — Registry *(25 sec, first thing to cut)*

*[Click Registry.]*

> "One champion per dataset, and every swap has a written reason. So 'why are we
> running this model' always has an answer. And you can roll back, and the
> rollback gets logged too."

## Step 8 — Leaderboard *(20 sec, second thing to cut)*

*[Click Leaderboard.]*

> "Nothing gets thrown away. Every run anyone has ever done, in a real database,
> and you can open any one of them and see every attempt inside it.
>
> A result nobody can check is not worth much."

## Step 9 — Compare, look only *(15 sec)*

*[Click Compare. **Do not press Run.**]*

> "And this is the race itself. Same data, same budget, different chooser. The
> real version of this ran twenty-five attempts across three seeds, and those
> results are on the next slide."

## Step 10 — the panel *(35 sec)*

*[Open sidebar. Point at "Ask about this page".]*

> "Last thing, and this is the feature I would actually use.
>
> Every page has this. A chat panel that answers questions about **whatever is
> on screen right now.** Not general machine learning questions. This page,
> these numbers."

*[Click "What is ROC-AUC, in plain English?"]*

> "It runs on Claude Sonnet 5.5, deliberately a different model from the
> advisor, because this is a cheaper job done far more often.
>
> And it **never touches a trial.** It can read the screen and explain it. It
> cannot influence a single result.
>
> The part I care about: it answers from the numbers actually on the page, and
> it refuses to invent any that are not there."

*[Let it answer. Read one line out loud.]*

> "So if you are sat in front of this and you do not know what a number means,
> you do not have to go find me."

## Step 11 — hand off *(10 sec)*

*[Stop sharing the browser. Back to the deck.]*

> "That is the tool. Over to Shane for what happened when we ran it properly."

---

## Timings

| # | Step | Time |
| ---: | :--- | ---: |
| 0 | Sidebar backends | 0:30 |
| 1 | Pick KC1 | 0:25 |
| 2 | The 24 models line | 0:15 |
| 3 | Run, talk over it | 0:30 |
| 4 | Best / validation / test | 0:40 |
| 5 | **All attempts** | 0:50 |
| 6 | Ship it, rejected | 0:30 |
| 9 | Compare, look only | 0:15 |
| 10 | **The panel** | 0:35 |
| 11 | Hand off | 0:10 |
| | **Core** | **4:20** |

Registry (0:25) and Leaderboard (0:20) go in the 40 seconds of slack, Registry
first. **Never cut steps 0, 5 or 10.**

## If something breaks

| Problem | Say this, keep moving |
| :--- | :--- |
| Site crawling | "Free hosting throttling the CPU, which is the three hundred models point from earlier." |
| Run errors out | Switch Strategy to **Random guessing**, press Run again |
| Site down | Open `demo.mp4` from the Desktop. "Recorded this morning, same thing." |
| At 5 minutes | Stop wherever you are. "That is the tool, the rest is on the site." Hand off |

---

# 7. Question bank

**How do you know the comparison is fair?**
One training function in the codebase, and all five strategies call it. The only
thing that differs is which configuration gets handed to it.

**What hyperparameters are you tuning?**
Five, on histogram gradient boosting: learning rate (0.01 to 0.5), max
iterations (100 to 600), max leaf nodes (8 to 128), min samples per leaf (5 to
60), L2 regularization (0.000001 to 10).

**Are those the only ones?**
They are the standard set for boosting, and they are what the app shows you for
whichever family you pick. There are more on the model that we left out on
purpose: max depth overlaps with max leaf nodes, and early stopping would have
changed how long each attempt takes, which pollutes the thing we are measuring.
Every dial you add multiplies the search space.

**Does it show the values it found?**
Three places: the All attempts table (every attempt), "The five dials it turned"
on the upload page, and Champion configuration in the Registry.

**How do you know the AI picked them and not random?**
The `source` column says so per attempt, and it says `fallback-random` when a
call fails. That is how we caught the Gemini quota outage.

**Why ROC-AUC and not accuracy?**
Only 15.5% of KC1 is buggy. A model saying "no bug" to everything is 84.5%
accurate and finds nothing.

**Why only three runs?**
Time. And we state in the write-up that three runs cannot carry a significance
claim, rather than pretending otherwise.

**Why kc1 and not madelon? They tied.**
Madelon is a synthetic benchmark with 500 deliberately noisy columns. KC1 is
real software with 21 meaningful ones and a realistic 15% imbalance, and it
screened three times faster.

**Is the AI actually cheaper?**
Fewer attempts, more seconds. Claude took 74s against Optuna's 39 on kc1. It
earns its keep when a single attempt is genuinely expensive, not on small
problems.

**Did you use Google Cloud like the proposal said?**
Partly. The LLM advisor, the database and the testing were built as specified.
The UI and deployment use different plumbing. Kubernetes and IAM were
deliberately not built: one service, one experiment, no private data. That
infrastructure answers problems this project does not have, and building it
would have cost the weeks that produced the measurement. It is on the site's
home page, not hidden.

**Why six model families if everything you report is boosting?**
So the open question is a run to do rather than a thing to build. Every headline
number is from one family, which is a limitation, and whether the effect
survives elsewhere is written down as unanswered.

**Could you trust the breast cancer model on a real patient?**
No, and we would not claim it. It is a 569-row teaching dataset from 1993 with
no clinical validation. What it demonstrates is the pipeline, not a medical
result.

**Isn't it circular to use AI to explain your AI?**
It would be if it touched the results. It is a separate model on a separate code
path that can only read what is already on the page. Nothing it says feeds back
into a trial.

**What if the champion goes stale as data changes?**
We do not handle that. No drift detection, no scheduled retraining. The gate
only answers "is this challenger better than the incumbent right now." Monitoring
a live model over time is a real problem and it is outside what we built.

**What would make this a real result?**
Ten runs instead of three, a third dataset with headroom between our two, and a
non-boosting model family.

## If you do not know

In this order:

1. **"Say more about what you mean?"** Buys five seconds and often turns it into
   a question you can answer.
2. **"We did not test that, so I would be guessing."** This is a strong answer,
   not a weak one. It is the same discipline as reporting the null result and
   excluding Gemini.
3. Fall back to one of three facts that are always true and always relevant:
   one shared training function; headroom measured on 14 datasets before
   anything was run; three runs is not proof and we say so.

**Never invent a number.** Say "roughly" or say you would have to check. One
made-up figure that gets caught costs more than ten honest "I don't knows".
