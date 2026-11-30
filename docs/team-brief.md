# Team brief

Copy everything below the line into GroupMe. It is long on purpose: it is
meant to be the one message nobody has to ask a follow-up question about.

---

Right, everything in one place so we're all on the same page. Presentation is
tomorrow. Read the whole thing, then pick a section at the bottom.

**The site is live and public, no sign in:** https://hyperpilot.streamlit.app

**Everyone needs to be on the GitHub repo.** Invites have been sent. If you
haven't accepted, check your email, including spam. He is grading contribution
and right now the commit counts are lopsided, so **everybody please make at
least one commit**, even a typo fix in the README. It genuinely counts. The
demo GIF is also still not recorded if someone wants to take that.

---

## 1. What the project actually is

**The problem.** Every machine learning model has settings a human has to
choose before it learns anything. How big a correction it makes each round, how
detailed it's allowed to get, how long it keeps going. There is no formula for
these. What everyone actually does is guess, try it, guess again.

**Why that's expensive.** Each guess means training the model again from
scratch. And because every attempt is scored three separate times so the score
isn't a fluke, one guess is really three models trained. Twenty five guesses is
seventy five models. A four way comparison is three hundred. On a small table
that's a minute. On a real one it's hours, and at scale it's money.

**The idea we're testing.** Can an AI guess those settings better than the
standard tools? Specifically: can it reach a good score in **fewer attempts**.
Not a better final score, fewer attempts. That distinction is the whole
project and it's the thing to get right in the presentation.

**Why not a better score.** Because given enough attempts everything converges.
Our four methods finished within 0.0044 of each other. A table of near
identical final scores isn't a finding, it's the expected result.

## 2. What we built

Five ways of choosing settings, all compared on identical terms:

- **Random** - picks out of a hat, remembers nothing. This is the bar.
- **Optuna (TPE)** - the standard tool most people actually use. Looks at what
  scored well and samples near it.
- **Claude** - gets the settings, their legal ranges and all results so far,
  proposes the next one with a written reason.
- **Gemini** - same job, different model.
- **Hybrid** - Claude picks the opening moves, Optuna refines.

**The one rule that makes it a real experiment:** only the chooser changes.
Same rows of data, same split, same model, same number of attempts, and one
single training function that all five call. If anything else differed the
comparison would prove nothing. If we get one hard question tomorrow it will be
this one, and the answer is: there is literally one training function in the
codebase.

## 3. The step that saved the project

Before running anything we measured, on 14 candidate datasets, whether tuning
even changes the score. The gap between the best and worst settings is called
**tuning headroom**:

| Dataset | Headroom |
| :--- | ---: |
| kc1 (software defects) | 0.0222 |
| madelon | 0.0222 |
| electricity | 0.0104 |
| **adult** (our original pick) | **0.0029** |
| credit-g | negative |

Adult was the obvious choice and it was our original one. At 0.0029 there's
basically nothing to find, so the entire experiment would have come out flat
and we'd have concluded the methods were equivalent when really the dataset was
empty. This was never in the project proposal. We found it by doing the work,
and it's probably the strongest thing we can say.

## 4. The results

**Main dataset, kc1. 25 attempts each, run 3 times from different starting
points.** The number is how many attempts each method needed to reach the best
score random guessing managed. Lower is better.

| Method | Attempts to match random | Got there at all | Final score | Seconds |
| :--- | ---: | :---: | ---: | ---: |
| Random | 12.0 | 3 of 3 | 0.7973 | 64 |
| Optuna | 6.0 | 2 of 3 | 0.8016 | 39 |
| Hybrid | 5.5 | 2 of 3 | 0.7994 | 62 |
| **Claude** | **5.3** | **3 of 3** | 0.8017 | 74 |

**The second column is the actual finding, not the first.** Optuna's 6.0 is
nearly as good as Claude's 5.3 and on its own that gap proves nothing. But
Optuna failed completely on one run out of three, never getting there inside 25
attempts. Claude got there all three times. What we found is **reliability, not
speed**, and running it once would have hidden that entirely.

**Second dataset, electricity. Nothing worked.**

| Method | Attempts to match random | Got there at all |
| :--- | ---: | :---: |
| Random | 13.0 | 3 of 3 |
| Optuna | 15.0 | 2 of 3 |
| Hybrid | 11.0 | 2 of 3 |
| Claude | 2.0 | 1 of 3 |

Claude's 2.0 looks like the best number on the table. It's an average of a
single successful run. We're reporting this one as a null result on purpose,
because only showing the dataset that worked would make the dataset that worked
worthless. And the headroom screening predicted it: electricity had 0.0104
against kc1's 0.0222, less than half the room.

**The catch, which we say before anyone asks.** Fewer attempts is not less
time. Claude took 74 seconds against Optuna's 39, and 301 against 160 on the
bigger dataset, almost all of it waiting on the API. On small fast models, use
Optuna. The AI advisor earns its keep when one attempt is genuinely expensive.

**Honesty stuff worth mentioning:** data is split three ways (60% to search on,
20% to pick the winner, 20% read once at the very end), and if an AI call fails
that attempt is a labelled random draw, never credited to the AI. That
labelling caught a real problem: our Gemini quota ran out mid experiment and
every Gemini trial was silently falling back to random. That's why Gemini isn't
in the tables. Without the labelling we'd have published random guessing as an
AI result.

Also, three runs is not proof and we say so in the write up. Per run costs
scattered from 3 to 21.

## 5. What's on the site

Six pages, and every page now has a folded **"What is this page doing?"**
explainer in plain English, plus an AI panel in the left sidebar (click the
arrow top left) that answers questions about whatever is on screen.

- **Run a study** - pick a dataset and who chooses the settings, press Run,
  watch the attempts come in live.
- **Compare strategies** - the actual race. Same data, same budget, different
  choosers.
- **Leaderboard** - every run ever, saved to the shared database, with every
  attempt inside it.
- **Registry** - one current best model per dataset, which only gets replaced
  if it wins on data that wasn't used to pick it. Rollback with a logged reason.
- **Predict** - feed the current best model a row and see what it says.
- **Your own data** - upload any spreadsheet and watch the whole thing happen
  to it. There's a built in sample so you don't need to find a CSV.

Have a click around before tomorrow so nobody is seeing it for the first time
during the presentation.

---

## Presentation plan

**15 minutes total. Roughly 5 minutes of setup, 5 of live demo, 5 of results.**

Six sections. **Reply with the number you want.** First come first served.

**Section 1 - The problem and the idea** (about 2 min)
Models have settings nobody knows how to set. Guessing is expensive. Can an AI
guess better, in fewer tries. No technical depth needed, this is the easiest
one and it sets up everything else.

**Section 2 - How we made it a fair test** (about 2 min)
The five methods, and the rule that only the chooser changes. Also what we
measure and why it's attempts and not final score. This one gets the hardest
question so be ready for it.

**Section 3 - Screening the datasets** (about 2 min)
The headroom table. Why adult was wrong and kc1 was right. Why measuring this
first is not optional. Strong section, easy to sound smart in.

**Section 4 - LIVE DEMO** (about 5 min)
Upload page, load the sample, press Tune it, talk over the chart. Then ask the
AI panel a question out loud. Then the Compare page if there's time.
**This one has to be live, so it can't be a recording.** I'll do it unless
somebody else wants it, just say.

**Section 5 - The results** (about 3 min)
Both tables above. The reliability point, not the speed point. Then the null
result, and that we're reporting it on purpose.

**Section 6 - Honesty, the catch, and what's next** (about 1.5 min)
Three way split, the fallback labelling and the Gemini quota story, fewer
attempts is not less time, three runs is not proof. Ends on what we'd run next.

---

**Shane and Elijah** - I know you two can't make it in person. Pick a section
anyway and record your part at home, we'll play it in Zoom. Any section except
4 works as a recording. Shane, section 6 is probably yours since you built the
storage side. Elijah, section 1 needs no technical background at all.

**Everyone** - 2 to 3 minutes each, don't go over. Pick tonight so we can run
through it once before tomorrow.

Slides are done and I'll send them separately. Every slide has speaker notes
telling you what the one point to land is, so you're not starting from nothing.

Three questions we're most likely to get, so everybody knows the answers:

- *How do you know the comparison is fair?* One shared training function, all
  five strategies call it.
- *Why only three runs?* Time. And we state in the write up that it isn't proof.
- *Is the AI actually cheaper?* Fewer attempts, more seconds. Depends which one
  you're paying for.
