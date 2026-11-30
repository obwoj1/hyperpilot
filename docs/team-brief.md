# Team brief

Copy everything below the line into GroupMe.

---

Alright everyone, presentation is TOMORROW so please actually read this. It's
short.

**Site is live, no login:** https://hyperpilot.streamlit.app

**Accept the GitHub invite** (check spam). Contribution is being graded and the
commit counts are lopsided right now, so **everybody make at least one commit**,
even a typo fix in the README. Takes two minutes. Also the demo GIF still isn't
recorded if anyone wants it.

**THE PROJECT IN 60 SECONDS**

Every ML model has settings a human has to pick before it learns anything. No
formula for them, everyone just guesses and retries. Each guess means training
the model again, and every attempt gets scored 3 times so it isn't a fluke, so
one guess = 3 models trained. 25 guesses = 75. A four way comparison = 300. On
real data that's hours and money.

Our question: can an AI pick those settings in **fewer attempts** than the
standard tools. Not a better final score, fewer attempts. Given enough tries
everything ties anyway, ours finished within 0.0044 of each other. Fewer
attempts is the whole project.

**WHAT WE BUILT**

Five choosers, same everything else: Random (the bar), Optuna (the standard
tool), Claude, Gemini, Hybrid (Claude opens, Optuna refines).

The rule that makes it a real experiment: **only the chooser changes.** Same
data, same split, same model, same budget, one single training function all five
call. That's the hard question we'll get and that's the answer.

**THE STEP THAT SAVED US**

Before running anything we measured, across 14 datasets, whether tuning even
changes the score. That gap is "tuning headroom":

kc1 0.0222 · madelon 0.0222 · electricity 0.0104 · **adult 0.0029** · credit-g negative

Adult was our original pick. At 0.0029 there's nothing there, so the whole
experiment would have come out flat and we'd have wrongly concluded the methods
are equal. This wasn't in the proposal, we found it by doing the work. Probably
our strongest point.

**THE RESULTS**

kc1, 25 attempts each, run 3 times. Number = attempts needed to reach the best
score random guessing got. Lower is better.

| Method | Attempts | Got there | Score | Secs |
| :--- | ---: | :---: | ---: | ---: |
| Random | 12.0 | 3 of 3 | 0.7973 | 64 |
| Optuna | 6.0 | 2 of 3 | 0.8016 | 39 |
| Hybrid | 5.5 | 2 of 3 | 0.7994 | 62 |
| **Claude** | **5.3** | **3 of 3** | 0.8017 | 74 |

**The "got there" column is the finding, not the first one.** Optuna's 6.0 is
basically as good as Claude's 5.3, that gap proves nothing on its own. But
Optuna failed completely on 1 of 3 runs. Claude got there every time. We found
**reliability, not speed.** Running it once would have hidden that.

Second dataset, electricity, nothing worked: Random 13.0 (3 of 3), Optuna 15.0
(2 of 3), Hybrid 11.0 (2 of 3), Claude 2.0 (**1 of 3**). Claude's 2.0 is the
average of one lucky run. We report it as a null result on purpose, because only
showing the dataset that worked makes the one that worked worthless. And the
headroom screening predicted it, electricity had less than half the room.

**The catch, we say it before anyone asks:** fewer attempts is not less time.
Claude 74s vs Optuna 39s, and 301 vs 160 on the bigger set, almost all of it
waiting on the API. On small fast models use Optuna. The AI earns its keep when
one attempt is genuinely expensive.

Also: data split 3 ways (60% search, 20% pick the winner, 20% read once at the
end), and if an AI call fails that attempt is labelled a random draw and never
credited to the AI. That labelling caught our Gemini quota running out mid
experiment, every Gemini trial was silently falling back to random. That's why
Gemini isn't in the tables. And 3 runs is not proof, we say so in the write up.

**THE SITE, 6 pages**

Every page has a folded "What is this page doing?" box and an AI panel in the
left sidebar that answers questions about what's on screen.

Run a study (pick a dataset and a chooser, press Run, watch it live) · Compare
strategies (the actual race) · Leaderboard (every run ever, saved to the shared
DB) · Registry (one best model per dataset, only replaced if it wins on data it
didn't train on) · Predict (feed it a row) · Your own data (upload any
spreadsheet, there's a built in sample).

Please click around tonight so nobody is seeing it for the first time live.

---

**PRESENTATION, 15 MIN. PICK A SECTION, REPLY WITH THE NUMBER.**

Everybody is talking, nobody sits out. 2 to 3 min each, first come first served.

**1 - The problem and the idea** (2 min) Settings nobody knows how to set,
guessing is expensive, can AI do it in fewer tries. No technical depth needed,
easiest one.

**2 - How we made it fair** (2 min) The five methods, only the chooser changes,
and why we measure attempts not final score. Gets the hardest question.

**3 - Screening the datasets** (2 min) The headroom numbers, why adult was wrong
and kc1 was right. Easy to sound smart in.

**4 - LIVE DEMO** (5 min) Upload page, load the sample, press Tune it, talk over
the chart, ask the AI panel something out loud. **Has to be live so it can't be
a recording.** I'll take it unless someone wants it.

**5 - The results** (3 min) Both tables. The reliability point, not the speed
point. Then the null result and that we report it on purpose.

**6 - Honesty and the catch** (1.5 min) Three way split, the Gemini quota story,
fewer attempts is not less time, 3 runs is not proof. Ends on what we'd run next.

**Shane and Elijah** - I know you two can't be there. Pick a section anyway and
**record your part at home**, send it to me and we'll play it in Zoom so you
still get credit. Any section except 4 works as a recording. Shane, 6 is
probably yours since you built the storage side. Elijah, 1 needs zero technical
background.

Slides are done, I'll send them after this. Every slide has notes telling you
the one point to land.

Three questions we'll probably get:
- *How do you know it's fair?* One shared training function, all five call it.
- *Why only 3 runs?* Time, and we state in the write up that it isn't proof.
- *Is the AI actually cheaper?* Fewer attempts, more seconds. Depends which one
  you're paying for.

Pick your number tonight so we can run through it once before tomorrow.
