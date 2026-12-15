# Teachloop: coaching the people who teach robots (simulation only)

Report only. Every number on this page is **MOCK**: it comes from simulated people and simulated robots, and it
depends on settings that are **ASSUMED** (all of them live in `services/teachloop/params.py`). Nothing here was
measured on a real person or a real robot.

## 1. What it is

Ghost's loop is: measure an attempt, pick one change, write down a prediction before the next attempt, measure
again, score the prediction. Teachloop points that loop at people who demonstrate a task to a robot. The question
for the March 2027 study is "coach the teacher": do robots trained on coached people's demonstrations get better
faster than robots trained on demonstrations from people who only practise?

This package builds the whole experiment in simulation first, so the real study can be designed properly. It
also defines one shared record, the **teaching episode**, that works for an athlete's shot and a robot
demonstration alike.

## 2. What it simulates

**The task** (`task.py`). A round pusher (3 cm across) pushes a 10 cm square box on a table to a goal 35 cm
away. The box starts with a random tilt (up to 0.3 rad) and sideways offset (up to 4 cm). Success means the box
ends within 3 cm of the goal and within 0.15 rad (8.6 degrees) of straight.

The physics is quasi-static with damped sliding, at a fixed step of 0.05 s. When the pusher overlaps the box, the
box is pushed out along the contact normal u. With a frictionless contact and the ellipsoidal limit surface:

    moment of the push        m = r x u            (r: contact point from the box centre)
    size of the push          k = d / (1 + m^2 / c^2)   (d: overlap, c = 4 cm: how hard the box is to turn)
    box moves                 k u, and turns by k m / c^2

So a push through the middle slides the box straight, and an off-centre push also turns it. Each step the box
also keeps 75 % of last step's motion, so a fast push makes it slide on after the pusher stops.

**The people** (`demonstrators.py`). Each simulated person copies a hand-written expert controller, with motor
noise (set by a random skill level) and one or two planted habits from a library of five: pushes off-centre,
stops short, approaches too fast, inconsistent from demo to demo, jerky with pauses. Practice slowly removes
noise and habits. A cue on a habit the person has removes a random share of it (on average 60 %, spread 25 %).
A cue on a habit they lack does almost nothing (3 %).

**The coaches** (`coach.py`). They see only measured features of the demos (how crooked the box ends, how short,
how fast in the last 8 cm, how much the final heading varies, how often the pusher stands still), never the
hidden habits.

- (a) practice only: no cue.
- (b) the King's College London style fixed list: all five hand-written cues read to everyone. Five at once each
  land at half the effect of one (ASSUMED).
- (c) Ghost's loop: turn each feature into a severity from 0 to 1, rank habits by predicted robot gain
  (45 points per unit of severity removed, times the 60 % a cue is believed to remove), give ONE cue, seal a
  forecast of the next block's robot gain as a teaching episode, re-measure after 10 demos and switch to the
  next cue if the first hardly moved, then score the forecast.

**The robot** (`learner.py`). Behaviour cloning: a k-nearest-neighbour policy (k = 7) from the state to the
person's action, both in the box's own frame. It is tested on 100 held-out start states, the same for every
robot. From 50 expert demos it succeeds on about 97 % of them; from 50 demos of a person who stops short it
succeeds on none, because it copies the habit.

**The protocol** (`experiment.py`). Each person gives 50 demos, gets their arm's coaching, then gives 50 more.
One robot is trained on each block. Gain = robot success after minus before, in points.
Verdict: diff = mean gain (Ghost) minus mean gain (practice). **PASS** when diff >= 10 points, **KILL** when
diff <= 0, otherwise UNCLEAR.

## 3. The teaching episode record (`episode.py`, schema `teach-episode-v1`)

JSON lines. Every episode is two lines, so the forecast really is written before the attempt:

- `seal`, written before: who (short id), task, attempt index, instruction (`{id, text}` or null), forecast
  (`{value, unit, interval, label, sealed_at}` or null).
- `result`, written after: the seal's hash, measured (`{value, unit, label, measured_at}`), links (for example
  the demo trajectory file).

Every line carries the hash of the line before it and its own SHA-256 hash, the same idea as
`coach/trial_log.py`. The validator rejects a broken chain, a result with no seal before it, a forecast sealed at
or after its result, a time without a time zone, and any number without a label (MEASURED, PREDICTED, MOCK or
ASSUMED).

## 4. Commands

From `services/`, with the environment active:

```
python -m teachloop run --people-per-arm 3 --demos 50 --seeds 1 2 3 4 5 6 7 8 9 10
```
```
python -m teachloop run --people-per-arm 3 --demos 50 --seeds 1 2 3 4 5 6 7 8 9 10 --cue-scale 0
```
```
python -m teachloop power
```
```
python -m teachloop check path/to/episodes.jsonl
```
```
python -m pytest teachloop -q
```

Reports go to `data/processed/frontier/teachloop/` (git-ignored) or to `--out`. A run takes about 35 s for ten
studies of nine people; `power` takes about a minute.

## 5. Results (all MOCK)

**The protocol, ten simulated studies of 3 vs 3** (`run`, seeds 1 to 10):

| world | Ghost minus practice, per study (points) | PASS / UNCLEAR / KILL |
|---|---|---|
| cues work as ASSUMED | +52.3, +18.0, +54.7, +62.7, +6.7, +36.3, +23.7, -1.7, +54.0, +56.0 | 8 / 1 / 1 |
| cues do nothing (`--cue-scale 0`) | -4.3, +3.7, -4.7, 0.0, -13.3, -1.3, -14.0, -7.0, +2.0, +16.0 | 1 / 2 / 7 |

Even when cues do nothing, one study in ten passed the bar. Even when cues work well, one in ten was killed.

Ghost's forecasts were poor: with working cues, mean error +20.9 points (it under-predicted), mean absolute error
31.8 points, and only 43 % of results fell inside its 90 % interval. Its first cue was aimed at a habit the person
really had 90 % of the time. The forecast's settings are priors that need real pilot data.

**The power study** (`power`). A pool of 30 simulated people was run through three blocks three ways (practice
only, cued before block 2, cued before block 3). In that pool, block-1 robot success was 56.5 points on average
(spread 31.3), practice alone gained +7.5 (spread 9.7), and the simulator's own cue effect was +15.6 points
(spread 16.0) between people. Then 4000 studies per cell were drawn from the pool with the true effect set to 0,
5, 10, 15 or 20 points.

"Detects" means a one-sided t-test with p < 0.05. "Passes" means the estimate is at least 10 points (the planned
bar).

| design | people | true 0: detects / passes | true 10: detects / passes / kills | people for 80 % power at 10 |
|---|---|---|---|---|
| between, 3 vs 3 (the plan) | 6 | 0.01 / 0.22 | 0.06 / 0.45 / 0.23 | 60 (30 per arm) |
| between, 10 vs 10 | 20 | 0.03 / 0.09 | 0.34 / 0.49 | |
| crossover, 3 + 3 | 6 | 0.02 / 0.13 | 0.18 / 0.51 / 0.09 | 26 (13 per order) |
| crossover, 10 + 10 | 20 | 0.04 / 0.02 | 0.70 / 0.52 | |
| within, practise then cue (AAB) | 6 | 0.02 / 0.08 | 0.24 / 0.44 / 0.13 | 28, but biased |

What this says in plain words:

1. **3 vs 3 cannot answer the question.** With a true effect of 10 points it reaches p < 0.05 only 6 % of the
   time. By the planned bar it is a coin flip (45 % pass), and with no effect at all it still passes 22 % of the
   time. A pass or a kill from 3 vs 3 would mostly be luck.
2. **A bar equal to the effect you hope for is always a coin flip.** Even with 40 per arm, a true 10-point effect
   passes the ">= 10" bar about half the time. The bar should be "the effect is above zero, tested", plus a
   smallest effect worth caring about for the confidence interval.
3. **The big noise is people, not robots.** People start in very different places (spread 31 points) and some
   are already near 100 %, so they cannot gain. Comparing each person with themselves helps a lot.
4. **The randomised crossover needs fewer than half the people** of the two-group design for the same power
   (26 against 60 at a 10-point effect), at the cost of 150 demos per person instead of 100.
5. **Do not use "practise first, then cue" without randomising the order.** Practice slows down over time, so
   that design under-estimates the effect (about -1 point here, more if practice slows faster).

## 6. Recommended design for the March study

- **Randomised crossover with staggered cue timing.** Each person gives three blocks of demos. A coin decides
  whether they get Ghost's cue before block 2 or before block 3. Per person, d = (gain from block 1 to 2) minus
  (gain from block 2 to 3). The effect is half the difference in mean d between the two orders. Practice that
  slows down cancels out because both orders share it.
- **Pre-register a test, not a threshold.** PASS: one-sided p < 0.05 and the point estimate at least 5 points.
  KILL: the 90 % confidence interval's upper end below 5 points. Anything else: not enough evidence. (This rule
  is a proposal: the power figures above are for the test alone, and the extra conditions were not simulated.)
- **Size.** About 26 people (13 per order) for 80 % power at a 10-point effect in this simulation; aim for 30 to
  allow drop-outs. If only 6 people are possible, call it a pilot: use it to measure the spreads above, Ghost's
  forecast error and the cue hit rate, and do not claim PASS or KILL from it.
- **Screen out ceiling cases.** Anyone whose block-1 robot already succeeds above about 90 % cannot gain much.
- Keep the KCL-style list as a third arm only if there are enough people; it is the fair comparison for
  "automating the cue choice", which is the open step after the KCL study.
- Seal every forecast as a `teach-episode-v1` line before each block, and score them all afterwards.

## 7. What this simulation cannot tell you

- **Real people.** How real demonstrators' habits look, how big they are, and how they respond to a cue are all
  ASSUMED. The 60 % cue effect, the 50 % list dilution and the practice rates drive the result most. A pilot
  should measure them.
- **Real robots.** A k-nearest-neighbour policy on a 2D push is not a real arm with cameras, contact and
  latency. Real learners may be more or less forgiving of bad demos.
- **The measurement.** Here the coach reads features from perfect trajectories. Real tracking adds error, and
  some habits look alike (a fast push and an inconsistent one both scatter the final heading; the coach
  subtracts one from the other, a rule chosen by hand).
- **Large studies.** The power study resamples from 30 simulated people, so estimates for groups larger than 30
  reuse the same people and are optimistic.
- **Buyer interest.** Nothing here says whether robot companies would pay for coached demonstrators.
- I did not build a `validate` command; the checks live in the package's tests.

## 8. Running the real study with people (`session.py`, `page/study.html`)

This turns section 6's design into something you can run on a laptop. Each person pushes the box with the mouse,
trackpad or arrow keys on a web page. Their pushes are real human demonstrations (**MEASURED**). The task and the
robot are still simulated, so every result says "simulated robot". Ghost's forecast is **PREDICTED**. The page
says SIMULATED ROBOT TASK at the top.

**The pieces.**

- `services/teachloop/page/study.html`: one file, no internet, nothing to install. It runs the same physics as
  `task.py` (same 0.05 s step, contact model and goal tolerances; every number comes from the session file,
  which Python writes from `params.py`). It records the state and the action at every step, shows "attempt n of
  50", never shows the robot's score, and shows either Ghost's tip or "short break" between blocks. It keeps
  progress in the browser so a reload does not lose a block, and it downloads a JSON file when each block ends.
- `python -m teachloop session new`: a session folder with `session.json` (participant code, seed, the coin's
  answer, the start of every attempt), `episodes.jsonl` (seal lines for block 1 and the block without the cue)
  and `instructions.txt` (the experimenter's script, also printed).
- `python -m teachloop session cue`: after the block before the cue, measures that block with `coach.measure`,
  picks ONE cue, seals the forecast of the cued block's gain as a `teach-episode-v1` line, and only then writes
  `cue.json` for the page. It does not print the forecast, so the experimenter cannot hint at it.
- `python -m teachloop session score`: re-runs every attempt through `task.py` (the page's own result is only
  checked against it), trains a robot on each block, tests it on the 100 fixed held-out starts, writes one
  MEASURED result line per block, scores the sealed forecast and prints the person's cued-minus-uncued gain.
- `python -m teachloop session pool`: the pre-registered test across people.

**The coin.** Seeds are grouped in fours, and each group of four has exactly two "cue before block 2" and two
"cue before block 3" in a random order. Give seeds 1, 2, 3, ... in the order people arrive and the two orders
stay balanced. The coin is decided by code before the session, from the seed alone.

**What the checks refuse.** The cue step refuses if the cued block has already been played, or if it was sealed
already. Scoring refuses if no forecast was sealed, if any block started before its seal line was written, if
the cued block was played with a different cue file, or if the coin and the page disagree. Changing any line of
`episodes.jsonl` breaks its hash chain (`python -m teachloop check` finds it).

**The test (pool).** Per person, d = (robot gain from block 1 to 2) minus (gain from block 2 to 3). Effect of the
cue = (mean d of people cued before block 2 minus mean d of people cued before block 3) / 2, with a one-sided
Welch t-test: exactly the crossover analysis that `power.py` used to get 26 people. It prints the 95 % interval
and the rule from section 6: PASS if p < 0.05 and the effect is at least 5 points; KILL if the top of the 90 %
interval is below 5; otherwise not enough evidence. With fewer than 26 people it prints **PILOT** first and
claims neither PASS nor KILL.

**Physics parity.** A test runs the page's physics block in node on five scripted pushes and on simulated
people's demos, and compares every state with `task.py`: they agree to about 1e-16 m (the bar is 1e-9). If node
is missing the test skips, and `python -m teachloop page-check` prints the same golden values with a line to
paste into the browser console. Scoring also reports the largest gap between the page and `task.py` for real
attempts, and warns above 1e-6 m.

### How to pilot it on yourself (Mac)

Use a code, not your name, for example `A01`. From the repo:

```
source ~/ghost-env/bin/activate
```
```
cd services
```
```
python -m teachloop session new --participant A01 --seed 1 --out ../data/study/A01
```

`data/` is git-ignored, so nothing you record can be committed by accident. Then open the page:

```
open teachloop/page/study.html
```

Load `data/study/A01/session.json` with the page's button and follow the printed script. When the page asks for
a cue file (after block 1 or block 2, as the coin decided):

```
python -m teachloop session cue --session ../data/study/A01 --demos ~/Downloads/A01-block1.json
```

(use `A01-block2.json` if the cue comes before block 3). Load `data/study/A01/cue.json` in the page. At the end:

```
python -m teachloop session score --session ../data/study/A01 --demos ~/Downloads/A01-all.json
```
```
python -m teachloop session pool --sessions ../data/study/A01
```

A quick dry run with 5 attempts per block takes about five minutes: add `--demos 5` to `session new`. A full
session (3 blocks of 50 attempts of up to 8 s) takes about 30 to 40 minutes with breaks.

### The experimenter script

`session new` prints it and saves it as `instructions.txt`. In short: load the session file; read the on-screen
instructions to the participant and do not coach them yourself; after the block before the cue run `session cue`
and load `cue.json`, and let the participant read the tip without adding to it; after the last block run
`session score`; press "Clear saved progress from this browser"; move the four downloaded files into the
session folder. When every session is done, run `session pool` with all the session folders.

### What data leaves the laptop

None, automatically. The page has no network access (its security policy blocks every connection) and loads
nothing from the internet. It writes only to the browser's own storage on this laptop (cleared by the button at
the end) and to the Downloads folder. The Python commands write only into the session folder. Files hold the
participant code, the seed, the pushes and their times; never a name. Moving any file off the laptop is a
decision for you, under the approved ethics protocol.

### Consent and ethics

You may pilot on yourself at any time. Running anyone else, and keeping their data, needs informed consent
first, under one of two routes: the startup consent and privacy kit (aryan's own venture, UK GDPR) or, for
research use, the university ethics approval. Neither document is in this repository: when one is in force, add
its link here, keep any code-to-name list on paper or where that document says, never in the session folders,
and check that the consent form describes exactly the data above.

### What this does not do

- Ghost gives one cue and does not re-measure and switch mid-block (the simulation's probe step); the study
  protocol has one cue.
- The robot is the same k-nearest-neighbour learner on the same simulated push. A result says how well a
  simulated robot learns from a real person's pushes, not how a real arm would.
- The page was checked in a headless Chrome (a scripted run through all three blocks, the cue file, the
  downloads and a reload with resume), not by a person with a trackpad. Pilot it on yourself before anyone else.
- Ceiling cases (block-1 robot above 90) are listed by `pool` but not removed; removing them would need to be
  added to the pre-registration first.
