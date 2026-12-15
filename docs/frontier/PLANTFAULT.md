# The planted-fault test (plantfault)

Report only. Every swing in this test is simulated (MOCK) and every setting is ASSUMED. Nothing in Ghost imports
this package. Code: `services/plantfault/`.

## 1. What it is

Ghost's loop is: name one fault, pick one fix, seal a prediction of the gain, retest, score. This test asks a
simpler question first: **can that scoring tell a good coach from a bad one at all?**

A simulated arm swings with a fault we planted, so we know the right answer. Coaches (you, club players, AI models,
scripted baselines) see each swing's measured numbers, name the fault, choose a fix, predict its gain and say how
sure they are. Code scores them. **PASS** means the best and worst coach are further apart than two runs of the same
coach. **KILL** means the test cannot tell coaches apart, and then "coach the teacher" has no product.

## 2. How it works

**The arm (arm.py).** A flat four-link chain on a turning pelvis: trunk, upper arm, forearm, hand plus racket. Each
joint turns by a minimum-jerk curve (copied from `feasible/sim.py`):

    q(t) = -start + amount * (10 s^3 - 15 s^4 + 6 s^5),   s = clip((t - t0) / duration, 0, 1)

The link headings add up (theta_0 = pelvis + coil, theta_1 = theta_0 + shoulder, and so on), and the racket's ball
end moves at

    v = sum_k L_k theta'_k (-sin theta_k, cos theta_k).

The ball leaves at 1.15 |v| along v and flies to the front wall under gravity and air drag (copied from
`strike/packs/tennis_serve_world.py`, RK4 steps):

    dv/dt = -K |v| v - g,   K = rho C_d (pi r^2) / (2 m)

Why copied and not imported: `feasible` and `strike` each have a test that fails if any other package imports
them. So the few lines of maths are copied, and the source is named in `arm.py`.

**The score.** shot score (pts) = ball speed (m/s) - 10 x (distance on the front wall from the player's usual
target, m). A fix's gain is the score after the fix minus the score before, with no noise. Each trial is a new
simulated player, and their own fault-free swing sets the target, so the fault is the only thing wrong.

**The faults (faults.py).** Six faults, each with a severity drawn from 0.4 to 1.0:

| fault | what it changes in the arm (per unit of severity, ASSUMED) |
|---|---|
| late_hip | pelvis starts 50 ms later |
| short_backswing | shoulder coil 40% smaller, shoulder swing 15% smaller |
| collapsed_elbow | elbow stops 12% short of straight, contact 8 cm lower |
| early_wrist | wrist release starts 20 ms earlier |
| low_contact | contact 45 cm lower |
| off_balance | 14 cm of sideways sway, which leaks hip and shoulder turn and pulls the ball off line |

A fix moves its fault's severity back by 0.7. On a swing that does not have that fault, it overshoots by 0.7 (a
timing fix makes the motion early, a height fix makes contact too high, and so on), so an unneeded fix makes the shot
worse. "no_change" always gains 0.

**The deck (deck.py).** 200 trials by default: 170 with one fault (each fault about equally often), 15 controls
with no fault (right answer: "none" and "no_change") and 15 with two faults (right answer: the one whose fix gains
most). Coaches see 14 numbers per swing, with measuring noise, and the normal range of each from 60 fault-free
swings of other simulated players. The answer key holds the faults, severities, right answers and the true gain of
every fix. Its sha256 is written into the deck, so the key cannot be changed after the deck is handed out. The deck
never holds the seed: anyone with the seed could rebuild the key.

**Scoring (score.py).** Per trial, three parts from 0 to 1, a third each:

    naming      1 if the named fault is right, else 0
    fix         (gain of chosen fix - worst fix's gain) / (best fix's gain - worst fix's gain)
    prediction  max(0, 1 - |predicted gain - true gain of the chosen fix| / 4 pts)

headline = 100 x the mean over trials. Also reported: naming accuracy, regret (pts), prediction error (pts), a
calibration slope, the Brier score of confidence, and 95% bootstrap intervals over trials.

**Verdict.** spread = best coach's headline - worst coach's headline (a coach's headline is the mean of their runs).
gap = the largest headline difference between two runs of the same coach ("observed"). If nobody did two runs, gap
= a bootstrap estimate: the 95th percentile of the difference between two resamples of one run's trials, largest
over coaches ("bootstrap"). PASS if spread > gap, else KILL. A stricter rule is printed beside it (see section 5).

## 3. The checks (`python -m plantfault selftest`, all MOCK)

The scripted coaches (`baselines.py`): random; base_rate (always the most common fault; it reads the key's base
rate, so it is a reference line); rules (reads only the features, picks the fault whose signature is most sd from
normal); oracle (reads the key: the upper bound); noisy oracle of skill k (right with chance k, else a random
guess). Their headlines on the public 200-trial deck: oracle 100.0, noisy 0.8 86.4 and 86.1, noisy 0.6 74.1 and
73.5, rules 71.6, noisy 0.4 61.3 and 60.0, noisy 0.2 50.5 and 46.0, base_rate 32.4, random 33.1 and 31.2.

| id | what | measured | bar | result |
|---|---|---|---|---|
| S1 | oracle above rules above random | 100.0 > 71.6 > 32.2 | strictly in order | PASS |
| S2 | noisy oracles rank by skill 0.2 to 0.8 | 48.2 < 60.6 < 73.8 < 86.2 | strictly increasing | PASS |
| S3 | scripted field's verdict | spread 67.8 vs gap 4.5 | PASS | PASS |
| S4 | power, skill gap 0.2, 200 trials | 1.00 | >= 0.8 | PASS |
| S5 | two runs of one coach scored as two coaches (bootstrap gap), 200 trials: false PASS | 0.035 | <= 0.05 | PASS |

Power comes from a pool of 1000 simulated trials (its own seed). Two coaches of skill 0.5 and 0.5 + gap each answer
two decks. "Power" is the share of 400 repeats where the verdict is PASS and ranks the better coach first.

| skill gap | 20 trials | 40 | 60 | 100 | 200 |
|---|---|---|---|---|---|
| 0.1 | 0.36 | 0.48 | 0.62 | 0.74 | 0.91 |
| 0.2 | 0.73 | 0.91 | 0.95 | 0.99 | 1.00 |
| 0.3 | 0.94 | 0.98 | 1.00 | 1.00 | 1.00 |
| 0 (false PASS) | 0.23 | 0.17 | 0.20 | 0.21 | 0.23 |

Trials needed for power 0.8 (R1): skill gap 0.1 needs 200, 0.2 needs 40, 0.3 needs 20.

A skill gap of 0.2 means one coach names the right fault (and picks the best fix) 20 percentage points more often
than the other.

## 4. The key finding, plainly

1. **Yes, 200 trials can separate coaches whose skill differs by plausible amounts.** A 0.2 gap is found every time.
   A 0.1 gap is found 91% of the time.
2. **Two runs of the same coach are not split** when the gap is the bootstrap estimate (S5: 3.5% false PASS).
3. **But the verdict rule as written is too easy to pass.** With two equally good coaches who each do two runs, it
   says PASS about 1 time in 5 (0.17 to 0.23, R4), and with five equal coaches about 1 time in 4 (0.25 to 0.29,
   R5). More trials do not fix this: the gap is one noisy difference, so it is often small by luck. A PASS from this
   rule alone is weak evidence.
4. **The stricter rule** (spread > gap AND the paired 95% interval of best minus worst lies above 0) falsely passes
   only 1.0% to 1.8% of the time (R2). Its power at a 0.2 gap is 0.32, 0.60, 0.77, 0.95 and 0.99 at 20, 40, 60, 100
   and 200 trials. It needs 100 trials for power 0.8 at a 0.2 gap, and 40 at a 0.3 gap (R3). I recommend you
   pre-register this stricter rule as the real PASS bar before Fri 12 Feb 2027. The code does not change the
   spec's verdict; it prints both.

## 5. How to take the test

**Recommended human deck: 100 trials.** At an ASSUMED 45 s per trial that is about 75 minutes, so do it as two
sittings of 50. 200 trials (about 150 minutes) is too long for a volunteer, and power at 100 is already 0.99 (plain
rule) and 0.95 (stricter rule) for a 0.2 skill gap. 60 trials (45 minutes) is the fallback: 0.95 and 0.77. Each
person also does a **retest on a second 100-trial deck with a different seed** about a week later, because people
remember answers. The scorer matches each answer file to its deck.

The organiser (not a coach) builds the decks with private seeds. Pick any two numbers and tell nobody. Work from
`services/`, with a short name for the output folder:

```
source ~/ghost-env/bin/activate
```
```
cd services
```
```
D=../data/processed/frontier/plantfault
```
```
python -m plantfault deck --n 100 --seed <private number 1> --out $D/deckA
```
```
python -m plantfault deck --n 100 --seed <private number 2> --out $D/deckB
```

Each folder gets `deck.json`, `deck.csv`, `sheet.html` and `key.json`. Give coaches only `sheet.html` (open it in
any browser; no internet needed; press "Make answer JSON" at the end and save the text as a `.json` file) or
`deck.csv` plus the answer format in `services/plantfault/answers.py`. Keep `key.json` to yourself.

Check an answer file before scoring:

```
python -m plantfault check --deck $D/deckA/deck.json --answers aryan-1.json
```

Score everyone (both decks at once, so retests count):

```
python -m plantfault score --deck $D/deckA/deck.json $D/deckB/deck.json \
  --answers aryan-1.json aryan-2.json club1-1.json club1-2.json --json $D/score.json
```

Add the scripted reference lines (random, rules, noisy_0.5, oracle) to the same score:

```
python -m plantfault baseline --deck $D/deckA/deck.json --coach rules --out rules-1.json
```

**AI models, later, on your Mac.** No API calls are made by this package. Write the prompts (25 trials each):

```
python -m plantfault prompt --deck $D/deckA/deck.json --out $D/promptsA
```

Paste each prompt into the model (or send them with your own script), save each reply as a text file, then:

```
python -m plantfault parse --deck $D/deckA/deck.json --replies reply-*.txt --coach model-x --run 1 --out model-x-1.json
```

Run each model twice (once on each deck) so its retest gap is measured too.

Re-run the self-test any time (about 7 seconds):

```
python -m plantfault selftest
```

## 6. What this cannot tell you (most serious first)

1. **These are not real swings or real players.** The arm is a flat toy chain. The faults, their sizes, the fixes
   and the score are ASSUMED (all in `services/plantfault/params.py`). A coach who is good at real squash may be
   bad at reading 14 numbers from a toy, and the reverse.
2. **Power assumes coaches behave like noisy oracles** (right with a fixed chance, otherwise a random guess). Real
   coaches make structured mistakes, for example always confusing collapsed_elbow with low_contact (both lower the
   contact point). Their run-to-run gap may be larger or smaller than modelled.
3. **The plain verdict rule falsely passes about 1 time in 4 when coaches are equal** (section 4). The stricter
   rule's false-pass rate was measured only for two coaches, not for a field of five, where choosing the best and
   worst after the fact inflates the spread.
4. **Gains are noiseless expected values.** A real retest has shot-to-shot noise; here the true gain is exact.
5. **45 s per trial is a guess.** Time one sitting of 10 trials before booking people.
6. Not built: a rendered skeleton for each trial (coaches see numbers only), and any real-data check.

## 7. Everything ASSUMED that drives the result

All in `services/plantfault/params.py`: the arm's motions, link lengths and player spread; the ball (1.15 x racket
speed, squash ball drag); the score (10 pts per metre off target); the fault sizes and severity range (0.4 to 1.0);
the fix step (0.7); the deck mix (7.5% controls, 7.5% two-fault trials) and measuring noise; the scoring weights
(a third each) and the 4 pts prediction scale; the noisy oracle's prediction noise (3 pts x (1 - skill)); and the
45 s per trial. The public demo deck uses seed 20270212 and the power pool seed 31415; neither is for the real test.
