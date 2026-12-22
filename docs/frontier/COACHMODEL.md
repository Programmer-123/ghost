# coachmodel: a what-if forecast for one cue, tested on simulated players

Report only. Nothing in Ghost imports this package. Every number below comes from simulated players, so every one
is **MOCK**, and every constant of the simulator and of the decision rule was set by hand before any result
existed (**ASSUMED**). The pass bars and kill rules were frozen in the build spec before the first run.

The simulator and the method were designed by the same hands. Passing a bar here shows that the pipeline works
on a world built to have the structure the method expects. It does not show that real players behave this way.

## 1. What it is

A forecast model that answers one question for one player: "if I give this cue at this size, what happens to
this player's own score, in units of their own shot-to-shot spread, and how sure am I?". It is a network that
predicts the body change and the launch change, then plain code that replays the player's own shots through the
ball physics to turn the launch change into a score change, then plain code that decides which cue to try, when
to test it with a short block of shots, and when to keep it.

Where it would sit in Ghost's loop: after measurement (the hit table gives the player's baseline shots) and
before the Claude agent picks a fix. The agent would call it as a tool, quote its what-if card, and log its
prediction; the next block of swings tests it. Ghost's current logic tests the textbook fix and keeps it on a
significance test (M0 below is that logic in miniature). This package asks whether a learned forecast does
better than that and than simple statistical baselines. "Boosted trees match the network, so no custom network
is needed" was always an acceptable answer.

The answer in this simulation: boosted trees match the network (kill rule K1 fired), and the keep rule lets too
many lucky test blocks through when cues do nothing (K2 fired). Section 3 has the numbers.

## 2. How it works

### The simulated world ("ChainSim", `sim.py`, `packs.py`, `tails.py`)

Every sport skill is a "pack": 8 movement slots (4 "shared-rule" slots where every good player sits near the
optimum, 4 "style" slots that are personal), an efficiency curvature `Q`, an aim map `A` (slots to launch
angles), a side-effect pattern `S` (cueing one slot moves others), an incoming ball, and a toy physics tail
("wall" like squash, or "box" like a tennis serve). Three named packs (`wall_drive`, `net_serve`,
`target_pitch`) and any number of random ones come from one generator.

A player has an own optimum `x*`, a habit `h` that is compensated (the player still hits the target, so other
slots absorb a fault), execution noise with a synergy that cancels at the target, compliance `lam`, a range of
motion `R`, personal side effects `S_p`, and a re-aim strength `rho`. One shot:

    w = h + shift + chi c m_p + eps                                    movement (8 slots, in nu)
    v = V_p exp(-0.5 (w - x*)^T Q (w - x*)) (1 + chi c n_v) (1 + noise) speed
    (a, b) = tau_p + o_p + A_p w + chi c (n_a, n_b) + noise            elevation and direction
    score, miss, in = tail(v, a, b)                                    toy ball physics, no drag, no spin

A cue on slot `j` with sign `s` and dose `d` (in the player's own SD of that slot) asks for `T = s d sd_j`. The
player achieves `g = R tanh(lam T / R)`, which drags side effects `raw = g (e_j + S_p[:, j])`, and then the
other slots re-aim to keep hitting the target: `re = -rho Qm^-1 Am^T pinv(Am Qm^-1 Am^T) A_p raw`. During an
instructed block the spread also grows and the synergy weakens. That is the chain
**instruction -> body -> launch -> physics -> outcome**.

The truth for each of 64 candidate cues (8 slots x 2 signs x doses 0.5, 1, 2, 3) is a Monte Carlo pass with the
same random draws with and without the cue: `G = (mean score with cue - mean score without) / baseline score SD`.

Two test variants: a **null** world (cues do nothing) and a **warp** world (the mechanisms differ from the
training prior: dead zones and asymmetry in efficiency, bilinear aim terms, heavy-tailed noise, a different
saturation, dose-dependent side effects, weaker re-aim).

### What a method may see (`features.py`)

Only what Ghost could measure: 60 baseline shots (noisy slots, speed, angles, score, miss), level, three body
covariates, a noisy range-of-motion reading, the pack's public prior, and up to 3 own test blocks (30 cued
shots plus 30 fresh control shots each). A check in `validate` scans the feature code for any hidden parameter.

### The methods (`baselines.py`, `net.py`)

- B0: "no change" (mean 0). B2: population means per (level, shared or style, towards or away, dose).
- B3: the player's own score slope for the slot times the expected achieved shift. B4: the player's own test
  block, scaled to the dose.
- B5: pooled ridge regression on one tabular row per (player, cue). B6: gradient-boosted trees, with a second
  tree model for the variance.
- NET, the coach model: a small transformer. Tokens are the player, the 8 slots and the test blocks; each cue is
  a query that reads them. It predicts the 6 launch shifts and the 8 body shifts, each as a Gaussian. Plain code
  then replays the player's own 60 shots through the pack's tail with the predicted launch shifts (tail mean),
  propagates the predicted spreads by finite differences (tail sd), and a small calibrator network maps these to
  the final mean and sd of `G`.
- NETD: the same network with one direct head for `G` and no tail (an ablation).
- ORACLE: the true `G` (the loop's reference; it still has to pass the keep rule, so it is not a ceiling).
- Two regimes: "specialist" (trained on 6000 simulated players of that sport) and "generalist" (trained on
  1500 random packs x 16 players, never on the three named packs).

### How the settings were chosen

Only on the validation players of a development seed (seed 1), never on a test world. The development numbers
are in the code comments next to each choice (`net.py`, `baselines.py`); they come from scratch runs, not from a
package command. The network keeps the spec's size (d = 96, 3 self-attention layers, 2 cross-attention blocks),
with AdamW, a cosine schedule, up to 40 epochs and early stopping on validation loss. Three changes came out of
development: slot-indexed inputs share one scale (a bug fix: slot ids are shuffled in training), the body head
reads each slot's own token, and stage 1 uses beta-weighted likelihood (beta 0.5). Plain likelihood divides the
error of each mean by its predicted variance, so the largest targets (the cued slot's own shift) were never
learned. The trees: the first full run capped them at 600 iterations, and validation showed they were still
improving there. They now have 63 leaves, at least 20 rows a leaf and up to 3000 iterations, chosen by
validation loss. The bake-off was then run again from scratch. The first run stays on disk, and section 3.7
sets the trees' numbers of both runs side by side. Every other number below is from the second run.

### The what-if card (`card.py`)

For one player and one cue: the instruction in words, the predicted body change on all 8 slots, the predicted
launch change, the predicted score change with an 80% interval, P(better) = P(G > 0), P(worse) = P(G < -0.10),
the envelope margin, the guards it passed and the decision. Every card says `"label": "MOCK"`.

### The decision rule and the try/keep loop (`decide.py`, `protocol.py`)

Plain code, with constants per level (rec, club, elite). Hard limits come first: the pack's forbidden cue is
never offered; the dose must fit the level's budget (rec 3 own-SD on a shared slot, elite 1); the change must
fit the player's range of motion; on a shared slot the cue must point back towards the expected optimum.

A cue may be **tried** when P(G > 0) >= 0.55, P(G < -0.10) <= twice the level's harm cap, and E[G] is at least
half the level's minimum gain. It is **kept** only when, after its own test block, it passes the full bar
(P(G > 0) >= 0.80 / 0.85 / 0.90, harm probability under the cap 0.10 / 0.07 / 0.05, E[G] >= the minimum gain)
AND the player's own measured score change has z >= 1. Among the cues that may be tried it picks the highest
`E[G] - lambda x dose` (lambda grows with level, so elite players get smaller changes). Tests per player: rec 2,
club 3, elite 6. The result is one kept change or "no change".

Compared against: M0 (Ghost's current logic in miniature: test the textbook fix, keep on a one-sided z >= 1.645),
B1 (keep the textbook fix with no test) and B1N (fix whatever slot is furthest from the norm, style included).

### Commands (from `services/`)

    python -m coachmodel simulate --pack wall_drive --players 3
    python -m coachmodel bakeoff --quick
    python -m coachmodel bakeoff --full
    python -m coachmodel card --pack wall_drive --player-seed 7
    python -m coachmodel tabpfn-check
    python -m coachmodel.validate --synthetic --results <results.json>

`--full` writes `data/processed/frontier/coachmodel/bakeoff-full-seed<seed>-<n>/` (git-ignored): `results.json`
and the trained network weights, which `card` loads.

## 3. The checks

Every number here is **MOCK**. The tables of 3.1 to 3.3 are copied from
`python -m coachmodel.validate --synthetic --results <run 2>/results.json`, which took 3 s on one thread and
exits 1 because three bake-off bars fail. The other tables are rows of the same `results.json`, written by
`python -m coachmodel bakeoff --full` (run 2: seed 20261215, 42000 training and 6000 test players, 3255 s on
4 CPUs). The file is `data/processed/frontier/coachmodel/bakeoff-full-seed20261215-2/results.json`.

### 3.1 Known-answer checks (all pass)

| id | what | value | bar |
|---|---|---|---|
| V1 | the compensated habit still hits the target | max error 2.21e-15 deg | <= 1e-8 |
| V2 | h_opt is the optimum among aim-preserving moves | max first-order gain 2.89e-15 | <= 1e-8 |
| V3 | null world: every cue's true gain is 0 | max abs G 0.0 | == 0 |
| V4 | common random numbers: truth repeats, a zero cue replays the baseline | identical | identical |
| V5 | achieved shift is linear in dose with no envelope | max relative error 2.2e-16 | <= 1e-6 |
| V6 | envelope saturation | max g/R 0.9735; g/R at dose x 1e4 1.0000 | <= 1 and >= 0.999 |
| V7 | the aim solver hits the target at the mean speed | max miss 1.98e-14 m | <= 1e-6 |
| V8 | tails against a slow time-stepping reference | wall 4.8e-10 m, box 2.7e-09 m | <= 0.01 m |
| V9 | features see only observed arrays and the pack prior | no simulator import, no hidden argument | none |
| V10 | guards: forbidden, budget, feasibility, shared-rule direction | no violation (0.37 of cues allowed) | none |
| V11 | Gaussian CRPS against numerical integration | max error 8.9e-16 | <= 1e-6 |
| V12 | M0 false-keep rate in a small null world | 10/300 = 0.033 (95% 0.018 to 0.060) | <= 0.12 |

### 3.2 The frozen bars (wall_drive unless named; "specialist" = trained on that sport)

| id | what | value | bar | result |
|---|---|---|---|---|
| P1 | NET CRPS against B5, k = 0 | NET 0.1026, B5 0.1480, ratio 0.693 | ratio <= 0.90 | PASS |
| P2 | NET 80% coverage, k = 0 and 3 pooled | 0.811; rec 0.801, club 0.813, elite 0.819 | see below | PASS |
| P3 | NET loop gain against M0, harm caps | mean G 0.1293 [0.1155, 0.1435], M0 0.1133 | see below | FAIL |
| P4 | kept change size, elite against rec | elite 0.181 nu (31 keeps), rec 0.689 (191) | elite <= rec / 3 | PASS |
| P5 | NET false keeps, null world | 0.106 (127 of 1200) | <= 0.10 | FAIL |
| P6 | generalist against specialist skill | 0.747 / 0.765; 0.690 / 0.724; 0.757 / 0.760 | see below | PASS |
| P7 | NET keeps the naive flaw-fixer's harmful pick | 0 of 466 trap players | <= 0.05 | PASS |
| P8 | warp world | coverage 0.689; harm 0.003, 0, 0.003; CRPS NET 0.1265, B5 0.1735 | see spec | PASS |
| P9 | body-shift MAE against the pack prior | NET 0.1029, prior 0.1390, ratio 0.741 | ratio <= 0.85 | PASS |
| P10 | one own block sharpens the tested cue | CRPS k=1 0.0855, same cues at k=0 0.0998, ratio 0.856 | <= 0.80 | FAIL |

The bars that do not fit in the table: P2, overall coverage in [0.74, 0.86] and each level in [0.70, 0.90];
P3, NET's loop mean G >= 1.15 x M0's and harm at most 0.10 / 0.07 / 0.05 for rec / club / elite (NET's harm
was 0.000 at every level); P6, generalist skill >= 0.80 x specialist skill on at least 2 of the 3 sports
(values are generalist / specialist for wall_drive, net_serve and target_pitch, at k = 0); P8, coverage in
[0.65, 0.92], harm at most 1.5 x the caps, and CRPS NET <= B5.

### 3.3 Kill rules

| id | rule | numbers | verdict |
|---|---|---|---|
| K1 | no custom network needed | see below | **FIRED** |
| K2 | the model may rank tests but not shorten them (P5 fails) | null false-keep 0.106 | **FIRED** |
| K3 | no model-graded advice before real-data calibration (P8 fails) | P8 passes | NOT FIRED |
| K4 | a pack alone is not enough (P6 fails) | P6 passes | NOT FIRED |

K1's numbers: CRPS trees / NET 1.026 at k = 0 and 1.039 at k = 3 (it fires at <= 1.05 on both), and loop mean
G trees 0.1295 against NET 0.1293 (it fires at trees >= 0.95 x NET). Both conditions hold.

REPORT rows: NETD against NET at k = 0: CRPS 0.0994 against 0.1026, coverage 0.825, loop mean G 0.1527 against
0.1293. Generalist NET loop harm 0.000, 0.000 and 0.001 on the three sports. Elite keep rate of the NET loop
0.077. First picks graded "confident": 0.695 of first picks, hit rate 0.954 (all first picks 0.893). Harm and
trap-keep rates: B1 0.027 and 0.011, B1N 0.388 and 1.000, M0 0.000 and 0.000. M0's false-keep rate in the null
world 0.049 (59 of 1200).

### 3.4 Prediction table (wall_drive, specialist, all 64 cues; skill = 1 - CRPS / CRPS of "no change")

| method | CRPS k=0 | coverage k=0 | skill k=0 | CRPS k=3 | coverage k=3 |
|---|---|---|---|---|---|
| B0 no change | 0.4375 | 0.000 | 0.000 | 0.4375 | 0.000 |
| B2 population cells | 0.1470 | 0.840 | 0.664 | 0.1470 | 0.840 |
| B3 own slope | 0.2899 | 0.867 | 0.337 | 0.2899 | 0.867 |
| B4 own block | 0.3369 | 0.784 | 0.230 | 0.3224 | 0.775 |
| B5 pooled ridge | 0.1480 | 0.881 | 0.662 | 0.1471 | 0.873 |
| B6 trees | 0.1053 | 0.858 | 0.759 | 0.0999 | 0.866 |
| NET | 0.1026 | 0.799 | 0.765 | 0.0961 | 0.823 |
| NETD | 0.0994 | 0.825 | 0.773 | 0.0912 | 0.852 |

On the tested cue itself (k = 1, one block): B4 0.1636, B6 0.0888, NET 0.0855, NETD 0.0802. With that cue tested
4 times: B4 0.0910, B6 0.0821, NET 0.0780, NETD 0.0723.

### 3.5 Loop table (wall_drive, specialist, 1200 players; G in own-score-SD, "no change" counts 0)

| method | mean G [95%] | harm rate | keep rate | tests used | kept shift (nu) | regret against ORACLE |
|---|---|---|---|---|---|---|
| B0 no change | 0.000 | 0.000 | 0.000 | 0.00 | - | 0.168 |
| B1 textbook, untested | 0.136 [0.123, 0.150] | 0.027 | 0.448 | 0.00 | 0.61 | 0.032 |
| B1N flaw-fixer, untested | -0.048 [-0.062, -0.034] | 0.388 | 0.930 | 0.00 | 0.42 | 0.217 |
| M0 textbook, tested | 0.113 [0.101, 0.126] | 0.000 | 0.257 | 0.66 | 0.64 | 0.055 |
| B2 population cells | 0.000 | 0.000 | 0.000 | 0.00 | - | 0.168 |
| B3 own slope | 0.116 [0.101, 0.130] | 0.003 | 0.246 | 2.10 | 0.70 | 0.053 |
| B4 own block | 0.000 | 0.000 | 0.000 | 0.00 | - | 0.168 |
| B5 pooled ridge | 0.081 [0.068, 0.093] | 0.002 | 0.179 | 0.47 | 0.76 | 0.088 |
| B6 trees | 0.129 [0.115, 0.144] | 0.003 | 0.323 | 0.89 | 0.49 | 0.039 |
| NET | 0.129 [0.116, 0.143] | 0.000 | 0.286 | 0.73 | 0.56 | 0.039 |
| NETD | 0.153 [0.138, 0.168] | 0.000 | 0.358 | 0.83 | 0.58 | 0.016 |
| ORACLE | 0.168 [0.153, 0.183] | 0.000 | 0.388 | 0.99 | 0.57 | 0.000 |

B2 and B4 never pass the try bar: every population cell's mean gain is about zero or below, and B4 knows nothing
before a block. By level (mean G): rec M0 0.229, B1 0.266 (harm 0.072), NET 0.195, trees 0.185, NETD 0.218,
ORACLE 0.239; club M0 0.108, B1 0.135, NET 0.170, trees 0.176, NETD 0.202, ORACLE 0.214; elite M0 0.003, B1
0.007, NET 0.023, trees 0.028, NETD 0.038, ORACLE 0.053. The ORACLE must also pass the keep rule (own z >= 1
on a noisy block), which is why untested B1 beats it for rec players.

### 3.6 Other worlds (specialist)

CRPS at k = 0, with 80% coverage in brackets:

| world | B5 | B6 trees | NET | NETD |
|---|---|---|---|---|
| net_serve | 0.1266 (0.891) | 0.0861 (0.879) | 0.0835 (0.838) | 0.0790 (0.826) |
| target_pitch | 0.1669 (0.869) | 0.1316 (0.841) | 0.1276 (0.804) | 0.1171 (0.821) |
| wall_drive_warp | 0.1735 (0.796) | 0.1400 (0.746) | 0.1265 (0.689) | 0.1292 (0.725) |

Loop mean G (B1's harm rate in brackets):

| world | B5 | B6 trees | NET | NETD | M0 | B1 | ORACLE |
|---|---|---|---|---|---|---|---|
| net_serve | 0.004 | 0.017 | 0.017 | 0.020 | 0.002 | -0.137 (0.327) | 0.033 |
| target_pitch | 0.036 | 0.073 | 0.076 | 0.083 | 0.067 | 0.065 (0.085) | 0.106 |
| wall_drive_warp | 0.037 | 0.057 | 0.055 | 0.065 | 0.044 | 0.049 (0.077) | 0.086 |

Null world (cues do nothing), share of players with a kept change: M0 0.049, B5 0.096, B3 0.098, NET 0.106,
trees 0.131, NETD 0.146, B1 0.433, B1N 0.921. Generalist at k = 0 on wall_drive: B5 0.1586, trees 0.1149, NET
0.1106, NETD 0.1094; loop mean G trees 0.131, NET 0.135, NETD 0.146.

### 3.7 Trees before and after the retune (run 1 against run 2)

The first full run (`bakeoff-full-seed20261215-1`) fitted the trees with at most 600 iterations. The validation
loss picked 596 of them on the wall_drive specialist, all 600 on the generalist and on target_pitch, and 555 on
net_serve: the cap was binding. That training-side diagnostic triggered a retune, chosen only on the validation
players of a development seed (seed 1): 63 leaves, at least 20 rows a leaf, up to 3000 iterations. It
strengthens the baseline. Nothing else changed. The retune came after the first full run's results had been
seen, and it is the change that fired K1, so both runs are shown here for the reader to judge.

| trees, wall_drive, specialist | run 1 | run 2 |
|---|---|---|
| iterations picked by validation loss | 596 of 600 | 2257 of 3000 |
| CRPS, k = 0 | 0.1097 | 0.1053 |
| CRPS, k = 3 | 0.1043 | 0.0999 |
| loop mean G | 0.0886 | 0.1295 |
| null-world false-keep rate | 0.111 | 0.131 |
| K1: CRPS trees / NET at k = 0 and k = 3 | 1.068, 1.085 | 1.026, 1.039 |
| K1: loop mean G trees / NET | 0.685 | 1.002 |
| K1 verdict | NOT FIRED | FIRED |

A program compared the two `results.json` files row by row. What differs: all 110 trees rows of the prediction
table, all 40 trees rows of the loop table, the 3 trees rows of the transfer table, and kill rule K1. Nothing
else differs: no bar P1 to P10, no other kill rule, no row of any other method or policy (NET, NETD, M0, B1,
ORACLE and the rest), and not the example cards. NET's and NETD's validation-loss histories are identical
between the runs. The generalist trees still used all 3000 iterations in run 2, so they may still be held back.

### 3.8 What this shows, and what it does not

- The chain works as a forecaster here. NET beats the pooled ridge by 31% on CRPS (P1), is calibrated (P2),
  reads the body change better than the pack prior (P9), transfers to sports it never saw (P6), never keeps the
  naive flaw-fixer's harmful pick (P7) and stays safe in the warp world (P8).
- But a custom network is not needed for that (K1 fired). Well-tuned boosted trees on the same features come
  within 2.6% (k = 0) and 3.9% (k = 3) of NET's CRPS and match its loop gain. NETD, the same network without
  the physics tail, beats NET on CRPS for all three named sports and on wall_drive's loop gain; NET is ahead
  only in the warp world (0.1265 against 0.1292). So the tail replay did not earn its place here either.
- The try/keep loop is the weak part, not the forecast. Every model loop keeps a change for about 10% to 15% of
  players in the null world, against 5% for M0 (P5 fails, K2 fired): the keep rule (one block with own z >= 1,
  tried up to 6 times for elite players) lets luck through. NET's loop gain is 1.14 x M0's, just under the bar
  (P3). One 30-shot block sharpens the forecast of the tested cue by 14%, not 20% (P10): a block of 30 against
  30 shots measures the gain with a standard error of about sqrt(2/30) = 0.26 own-SD, which is larger than the
  model's typical error (MAE 0.143 at k = 0).
- For recreational players the untested textbook fix (B1) has the highest mean gain (0.266, harm 0.072 under
  the 0.10 cap). For club and elite players the model loops beat M0 and B1 clearly, but elite gains are tiny
  (NET 0.023 own-SD).
- None of this is evidence about real players (section 5, limit 1).

## 4. The pre-registered test on court data (report only, not run)

No command exists yet, and `validate` has no `--real` mode. The test needs instructed blocks that have not been
recorded: for one player, a baseline of at least 60 forehand drives, then blocks of 30 drives with one cue and
30 without, for several cues and doses.

- Hypothesis: for cues the model has not seen tested for this player, its forecast of the player's own score
  change is calibrated and sharper than the population baseline.
- Metric: for each recorded block, the measured score change in own-SD with its standard error, against the
  forecast widened by that standard error. Coverage of the 80% interval, and CRPS against B2 and B5 on the same
  blocks.
- Pass bar (fixed now): over at least 40 blocks from at least 4 players, coverage in [0.70, 0.90] and CRPS at
  most 0.90 x B2's. A sham block (the "cue" is "play as normal") is kept by the loop at most 10% of the time.
- What would falsify it: coverage below 0.70 (the model is over-confident on real bodies), or CRPS no better
  than B2 (the network adds nothing over population averages), or sham blocks kept more than 10% of the time.

## 5. Limits and assumptions, most serious first

1. **Same designer for the world and the method.** ChainSim has exactly the chain the network is built to read
   (cue, body, launch, physics, score), with Gaussian-ish noise and smooth saturation. A real body may not
   factor this way. Every pass here is evidence that the code works, not that the idea works on people.
2. **Same-session effect only.** The simulator has no learning curve. A change that is worse today and better
   after a week of practice looks harmful here, so the loop is biased towards "no change" and small changes.
3. **The 8 slots are made up.** Their names carry no physics; each pack's matrices give them a role. Ghost does
   not measure these 8 numbers per shot today. Mapping the hit table's real columns onto slots is not built.
4. **Toy physics.** The tails have no drag and no spin. One departure from the spec: the ball's height at the
   wall (or over the net) is clamped at the floor (0 m). Without it, a near-zero speed sent the height to minus
   infinity, and in a development check a few simulated players got a score SD in the millions, which made
   their `G` meaningless (see the note in `tails.py`).
5. **The generalist's "new sports" come from the same generator.** The three named packs are the random
   generator run from fixed seeds with a few settings overwritten, so zero-shot transfer here is transfer
   inside one family of made-up sports, not to a sport the designer did not imagine.
6. **One warp.** The warp world is one specific set of mismatches chosen in advance. Other mismatches could
   break the model in other ways.
7. **Test blocks are long.** One block is 30 cued and 30 control shots; an elite player may use 6 blocks (360
   shots). That is a full session or more on court.
8. **Few network trials.** The network's settings were chosen on the validation split with a handful of
   development runs (section 3 lists what changed). A wider search might help NET or the trees.
9. **Not built:** a `--real` mode, any link into Ghost's agent or app, a learning curve, real slot measurement,
   and the TabPFN baseline (its weights' host is blocked here, so `tabpfn-check` prints NOT RUN).

## 6. Architecture zoo

Phase 2 asked whether a different network, or an exact update on top of one, beats phase 1's NET and boosted
trees. Five ideas were built, each with one hypothesis, one simple control and one bar, all written down and
frozen in `ZOO.md` before any phase-1 or zoo result existed. Every number here is **MOCK**: simulated players
only. The tables are copied from `python -m coachmodel zoo --full` (seed 20261215, run directory
`data/processed/frontier/coachmodel/zoo-full-seed20261215-2/`) and its transfer add-on (6.7); the complete file is
`zoo_results_with_transfer.json` there, and the main run's own `zoo_results.json` lacks only the transfer rows.
The rows the reviewer added afterwards (6.12) are in `zoo_results_with_review.json`.
The main run took 2604 s on 4 CPUs; one specialist training (NET, seed 1) took 149 s. Rows marked (a) were
added by the lead after the phase-1 results were known: they are REPORT rows with no bar, and they change no
verdict.

### 6.1 The five ideas

- **Z-SYN.** NET whose slot tokens also get the player's joint-correlation features, and whose self-attention
  between slots gets a learned bias from pair features (correlation, the "quiet" subspace, the pack's matrices).
  Hypothesis: knowing which joints vary together helps, most of all for elite players, whose own shots say
  little. Controls: NET, and the boosted trees given the same 7 synergy columns (`trees_syn`).
- **Z-TWIN.** NET whose launch forecast goes through one personal map from body to ball: launch shift = J x body
  shift, minus a speed cost. Hypothesis: a single personal response map predicts the cues the player has not
  tested better than a free head. Control: NET.
- **Z-RAW.** NET whose 9 context tokens first read all 60 raw baseline shots through one cross-attention block.
  Hypothesis: learned summaries of the raw shots add to the hand-made ones. Control: NET.
- **Z-XPERT.** Phase 1's generalist NET with only its output heads retrained on n players of a new sport.
  Hypothesis: a shared core plus a small head per sport needs few players to come close to a specialist.
  Controls: the same network trained from scratch on the same n players, and phase 1's specialist.
- **Z-KAL.** Exact Gaussian updating of the forecast after the player's own test blocks, wrapped round NET or the
  trees, with three correlation models over the 64 cues: none (`conj`), an empirical matrix per level (`emp`),
  and a learned player-specific matrix (`kal`). Hypothesis: an exact update beats the base's learned update, and
  joint structure across cues adds to it. Control: the base's own update (block tokens for NET, block columns
  for the trees).

Z-COMBO (every option that passes ZB1, in one network) is built only if two or more options pass; only one did,
so it was not built. Z-EKG was cut (6.7).

### 6.2 How the ideas were judged

- A new validation world, `wall_drive_val` (600 players, 200 per level, seeds never used before), picks
  everything: which variants count as validated, the best `conj` / `emp` / `kal` rung, COMBO, and `phi`, the
  scale of the block noise. Its score `V` is the mean CRPS over all 64 cues and the contexts k = 0, 1 and 3.
- Every network variant and the NET reference is trained with two seeds. The seed-0 NET is phase 1's saved
  network. A variant may add at most 20% parameters (SYN +0.2%, TWIN +0.3%, RAW +19.4%).
- The test worlds (wall_drive, wall_drive_warp, wall_drive_null, net_serve, target_pitch) are then scored once
  per method, with nothing tuned on them.
- `phi` came out at 1.25 at every level, for both bases and both NET seeds.

### 6.3 Validation table (`wall_drive_val`, specialist; two-seed methods show the seed mean and each seed)

| method | V | V per seed | coverage | CRPS k0 | CRPS k1 | CRPS k3 | elite CRPS k0 |
|---|---|---|---|---|---|---|---|
| NETD (a) | 0.0949 | 0.0956, 0.0942 | 0.833 | 0.0985 | 0.0945 | 0.0916 | 0.0954 |
| TWIN | 0.0955 | 0.0951, 0.0958 | 0.797 | 0.0987 | 0.0953 | 0.0924 | 0.1021 |
| conj_netd (a) | 0.0981 | 0.0989, 0.0972 | 0.823 | 0.0985 | 0.0982 | 0.0975 | 0.0954 |
| RAW | 0.0999 | 0.0995, 0.1004 | 0.808 | 0.1032 | 0.1000 | 0.0965 | 0.1019 |
| NET | 0.1005 | 0.1001, 0.1010 | 0.803 | 0.1040 | 0.1005 | 0.0971 | 0.1027 |
| emp_net | 0.1011 | 0.1007, 0.1016 | 0.795 | 0.1040 | 0.1018 | 0.0976 | 0.1027 |
| kal_net | 0.1012 | 0.1008, 0.1017 | 0.792 | 0.1040 | 0.1017 | 0.0981 | 0.1027 |
| emp_trees | 0.1013 | 0.1013 | 0.865 | 0.1043 | 0.1019 | 0.0978 | 0.1007 |
| kal_trees | 0.1018 | 0.1018 | 0.859 | 0.1043 | 0.1023 | 0.0987 | 0.1007 |
| trees | 0.1019 | 0.1019 | 0.866 | 0.1043 | 0.1018 | 0.0998 | 0.1007 |
| trees_syn | 0.1025 | 0.1025 | 0.857 | 0.1045 | 0.1027 | 0.1003 | 0.1001 |
| conj_net | 0.1035 | 0.1030, 0.1039 | 0.793 | 0.1040 | 0.1036 | 0.1028 | 0.1027 |
| conj_trees | 0.1038 | 0.1038 | 0.864 | 0.1043 | 0.1039 | 0.1032 | 0.1007 |
| SYN | 0.1103 | 0.1091, 0.1115 | 0.804 | 0.1159 | 0.1097 | 0.1053 | 0.1087 |

The updating rungs leave k = 0 unchanged, so their k0 column equals their base's. NET's seed-to-seed spread in
`V` is 0.0009.

### 6.4 The frozen bars

| id | what | value | bar | result |
|---|---|---|---|---|
| ZB1 | SYN validated | V ratio 1.097 [1.089, 1.106]; coverage 0.804; gain -0.0098 | see below | FAIL |
| ZB1 | TWIN validated | V ratio 0.950 [0.940, 0.959]; coverage 0.797; gain 0.0050 | see below | PASS |
| ZB1 | RAW validated | V ratio 0.994 [0.990, 0.998]; coverage 0.808; gain 0.0006 | see below | FAIL |
| ZB2 | TWIN confirmed | k0 0.0981 / NET 0.1033 (0.950); k3 0.0917 / 0.0966 (0.948); coverage 0.801 | see below | PASS |
| ZB2 | SYN (not validated) | k0 0.1158 / 0.1033 (1.122); k3 0.1049 / 0.0966 (1.086); coverage 0.808 | - | REPORT |
| ZB2 | RAW (not validated) | k0 0.1029 / 0.1033 (0.996); k3 0.0965 / 0.0966 (0.999); coverage 0.812 | - | REPORT |
| ZB3a | conj_net vs NET, val. | k1 0.1036 / 0.1005; k3 0.1028 / 0.0971 | <= NET at k1, k3 | FAIL |
| ZB3b | kal_net vs conj_net, val. | k1 0.1017 / 0.1036 (0.982); k3 0.0981 / 0.1028 (0.953) | <= 0.98 at k1, k3 | FAIL |
| ZB3a | conj_net vs NET, test | k1 0.1029 / 0.1009; k3 0.1021 / 0.0966 | <= NET at k1, k3 | FAIL |
| ZB3b | kal_net vs conj_net, test | k1 0.1014 / 0.1029 (0.986); k3 0.0974 / 0.1021 (0.954) | <= 0.98 at k1, k3 | FAIL |
| ZB3c | coverage of emp_net, test | k1 0.801, k3 0.806, k1x4 0.802 | in [0.74, 0.86] | PASS |
| ZB4 | loop, emp_net | mean G 0.1318 (NET 0.1293); harm 0, 0, 0; null false keeps 0.119 | see below | FAIL |
| ZB4 | loop, TWIN | mean G 0.1405 (NET 0.1293); harm 0, 0, 0; null false keeps 0.096 | see below | PASS |
| ZB5 | expert head, n = 300 | net_serve 0.696 / 0.724 (0.961), scratch 0.634 | see below | PASS |
| | | target_pitch 0.753 / 0.760 (0.990), scratch 0.691 | | |
| R-NETD | NETD (a) | V 0.0949; test k0 0.0982, k3 0.0906; loop 0.1527; null false keeps 0.146 | - | REPORT |
| R-conj_netd | conj_netd (a) | V 0.0981; test k0 0.0982, k3 0.0971; loop 0.1527; null false keeps 0.159 | - | REPORT |
| R-P6-TWIN | TWIN transfer (P6) | generalist / specialist 0.763 / 0.776, 0.715 / 0.724, 0.783 / 0.786 | - | REPORT |

ZB1: `V` <= 0.98 x NET's, the 95% interval of the ratio (1000 bootstrap resamples of validation players) below
1, validation coverage in [0.70, 0.90], and the gain in `V` larger than NET's seed spread (0.0009). ZB2: test
CRPS on wall_drive <= 0.98 x NET's at k0 and k3, coverage inside P2's bands; TWIN's levels are rec 0.785, club
0.802, elite 0.816. ZB2 is judged only for validated variants; the other two are REPORT rows. ZB4: loop mean G at
least NET's, harm at most 0.10 / 0.07 / 0.05 (rec / club / elite), false keeps in the null world at most 0.10,
and P8 on the warp world (coverage in [0.65, 0.92], CRPS below B5's, harm at most 1.5 x the caps). On warp,
TWIN has coverage 0.658, CRPS 0.1258 against B5's 0.1735 and harm 0, 0, 0.003; emp_net has 0.689, 0.1265 and
0.007, 0, 0.003 (ZB4 uses the seed-0 models, like every loop row). emp_net therefore fails ZB4 on its null-world
false keeps alone: 0.119, against TWIN's 0.096 (115 of 1200 players). ZB5: the
retrained head at n = 300 reaches at least 0.95 x the specialist's skill and beats the scratch network at n = 300
by at least 0.05 skill, on both sports. Skill = 1 - CRPS / CRPS of "no change". The best rung on each base is
the one with the lowest `V`: `emp` on NET (0.1011; `kal` 0.1012, `conj` 0.1035) and `emp` on the trees (0.1013;
`kal` 0.1018, `conj` 0.1038).

### 6.5 Kill rules

| id | rule | numbers | verdict |
|---|---|---|---|
| ZK1 | architecture is not the lever (no variant passes ZB1) | SYN FAIL, TWIN PASS, RAW FAIL | NOT FIRED |
| ZK2 | trees plus exact updating is enough | emp_trees / TWIN: CRPS k0 1.074, k3 1.078; mean G 0.893 | NOT FIRED |
| ZK2-NETD | the same, against NETD (a) | emp_trees / NETD: CRPS k0 1.073, k3 1.091; mean G 0.822 | REPORT |
| ZK3 | no case for a bigger raw-shot network (RAW fails ZB1) | RAW ZB1 FAIL | **FIRED** |
| ZK4 | a sport needs its own full training (ZB5 fails) | ZB5 PASS on both sports | NOT FIRED |

ZK2 fires if the best trees rung comes within 1.05 x the best network method's CRPS at k0 and k3 and reaches at
least 0.95 x its loop mean G. The frozen reading compares with the best validated network method, TWIN. The
REPORT line ZK2-NETD counts the lead's NETD rows as well; it would not fire either.

### 6.6 Test worlds (each scored once)

Prediction, wall_drive, all 64 cues (two-seed methods: the mean of the two seeds' CRPS):

| method | CRPS k0 | cov k0 | CRPS k3 | cov k3 | k1 tested | k1 untested | k3 untested | k1x4 tested | warp k0 (cov) |
|---|---|---|---|---|---|---|---|---|---|
| TWIN | 0.0981 | 0.787 | 0.0917 | 0.815 | 0.0845 | 0.0961 | 0.0919 | 0.0775 | 0.1270 (0.659) |
| NETD (a) | 0.0982 | 0.827 | 0.0906 | 0.849 | 0.0790 | 0.0953 | 0.0912 | 0.0698 | 0.1332 (0.700) |
| conj_netd (a) | 0.0982 | 0.827 | 0.0971 | 0.828 | 0.0735 | 0.0982 | 0.0982 | 0.0590 | 0.1332 (0.700) |
| RAW | 0.1029 | 0.800 | 0.0965 | 0.824 | 0.0855 | 0.1010 | 0.0970 | 0.0782 | 0.1339 (0.664) |
| NET | 0.1033 | 0.799 | 0.0966 | 0.820 | 0.0861 | 0.1012 | 0.0971 | 0.0789 | 0.1286 (0.685) |
| conj_net | 0.1033 | 0.799 | 0.1021 | 0.799 | 0.0769 | 0.1033 | 0.1032 | 0.0613 | 0.1286 (0.685) |
| emp_net | 0.1033 | 0.799 | 0.0972 | 0.806 | 0.0769 | 0.1017 | 0.0981 | 0.0613 | 0.1286 (0.685) |
| kal_net | 0.1033 | 0.799 | 0.0974 | 0.800 | 0.0769 | 0.1018 | 0.0984 | 0.0613 | 0.1286 (0.685) |
| trees_syn | 0.1047 | 0.861 | 0.0995 | 0.863 | 0.0890 | 0.1032 | 0.1000 | 0.0821 | 0.1396 (0.743) |
| trees | 0.1053 | 0.858 | 0.0999 | 0.866 | 0.0888 | 0.1034 | 0.1004 | 0.0821 | 0.1400 (0.746) |
| conj_trees | 0.1053 | 0.858 | 0.1041 | 0.858 | 0.0788 | 0.1054 | 0.1053 | 0.0614 | 0.1400 (0.746) |
| emp_trees | 0.1053 | 0.858 | 0.0988 | 0.863 | 0.0788 | 0.1035 | 0.0997 | 0.0614 | 0.1400 (0.746) |
| kal_trees | 0.1053 | 0.858 | 0.0993 | 0.851 | 0.0788 | 0.1036 | 0.1003 | 0.0614 | 0.1400 (0.746) |
| SYN | 0.1158 | 0.805 | 0.1049 | 0.811 | 0.0932 | 0.1107 | 0.1055 | 0.0880 | 0.1368 (0.718) |
| B5_pooled_ridge | 0.1480 | 0.881 | - | - | - | - | - | - | 0.1735 (0.796) |

"k1 tested" is the cue the player's one block tested; "untested" is the other 63; "k1x4" is four blocks of the
one tested cue. Seed 0 of NET, NETD and the trees gives exactly phase 1's numbers (6.9).

Per level at k0 (test CRPS), and coverage after updating (test):

| method | rec | club | elite | cov k1 | cov k3 | cov k1x4 |
|---|---|---|---|---|---|---|
| TWIN | 0.0828 | 0.1095 | 0.1020 | 0.798 | 0.815 | 0.807 |
| NETD (a) | 0.0870 | 0.1109 | 0.0967 | 0.838 | 0.849 | 0.833 |
| conj_netd (a) | 0.0870 | 0.1109 | 0.0967 | 0.827 | 0.828 | 0.827 |
| RAW | 0.0926 | 0.1141 | 0.1019 | 0.811 | 0.824 | 0.815 |
| NET | 0.0929 | 0.1142 | 0.1027 | 0.808 | 0.820 | 0.814 |
| conj_net | 0.0929 | 0.1142 | 0.1027 | 0.799 | 0.799 | 0.799 |
| emp_net | 0.0929 | 0.1142 | 0.1027 | 0.801 | 0.806 | 0.802 |
| kal_net | 0.0929 | 0.1142 | 0.1027 | 0.799 | 0.800 | 0.797 |
| trees_syn | 0.0958 | 0.1166 | 0.1019 | 0.858 | 0.863 | 0.861 |
| trees | 0.0955 | 0.1182 | 0.1023 | 0.862 | 0.866 | 0.858 |
| conj_trees | 0.0955 | 0.1182 | 0.1023 | 0.858 | 0.858 | 0.858 |
| emp_trees | 0.0955 | 0.1182 | 0.1023 | 0.860 | 0.863 | 0.859 |
| kal_trees | 0.0955 | 0.1182 | 0.1023 | 0.855 | 0.851 | 0.847 |
| SYN | 0.1062 | 0.1318 | 0.1094 | 0.806 | 0.811 | 0.810 |
| B5_pooled_ridge | 0.1271 | 0.1656 | 0.1514 | - | - | - |

Loop, wall_drive (1200 players, seed-0 models; `_strict` = keep only at a 1.645 SD gain, M0's threshold):

| method | mean G [95%] | harm rec, club, elite | keep rate | tests used | regret |
|---|---|---|---|---|---|
| ORACLE | 0.1684 [0.1531, 0.1834] | 0.000, 0.000, 0.000 | 0.388 | 0.99 | 0.0000 |
| conj_netd (a) | 0.1527 [0.1384, 0.1682] | 0.003, 0.000, 0.000 | 0.365 | 0.87 | 0.0157 |
| NETD (a) | 0.1527 [0.1380, 0.1678] | 0.000, 0.000, 0.000 | 0.358 | 0.83 | 0.0157 |
| NETD_strict (a) | 0.1421 [0.1274, 0.1579] | 0.000, 0.000, 0.000 | 0.297 | 0.94 | 0.0263 |
| TWIN | 0.1405 [0.1260, 0.1552] | 0.000, 0.000, 0.000 | 0.309 | 0.82 | 0.0279 |
| emp_net | 0.1318 [0.1178, 0.1462] | 0.000, 0.000, 0.000 | 0.293 | 0.76 | 0.0366 |
| kal_net | 0.1306 [0.1161, 0.1448] | 0.000, 0.000, 0.000 | 0.290 | 0.76 | 0.0378 |
| trees | 0.1295 [0.1154, 0.1441] | 0.005, 0.003, 0.000 | 0.323 | 0.89 | 0.0389 |
| NET | 0.1293 [0.1155, 0.1435] | 0.000, 0.000, 0.000 | 0.286 | 0.73 | 0.0391 |
| kal_trees | 0.1256 [0.1124, 0.1397] | 0.003, 0.000, 0.000 | 0.315 | 0.90 | 0.0428 |
| emp_trees | 0.1255 [0.1125, 0.1400] | 0.003, 0.000, 0.000 | 0.313 | 0.91 | 0.0429 |
| emp_net_strict (a) | 0.1223 [0.1086, 0.1365] | 0.000, 0.000, 0.000 | 0.246 | 0.85 | 0.0461 |
| trees_strict (a) | 0.1211 [0.1071, 0.1359] | 0.003, 0.000, 0.000 | 0.262 | 1.01 | 0.0473 |
| NET_strict (a) | 0.1188 [0.1059, 0.1327] | 0.000, 0.000, 0.000 | 0.240 | 0.82 | 0.0496 |
| emp_trees_strict (a) | 0.1154 [0.1021, 0.1298] | 0.003, 0.000, 0.000 | 0.262 | 1.02 | 0.0530 |
| M0_textbook_tested | 0.1133 [0.1012, 0.1257] | 0.000, 0.000, 0.000 | 0.257 | 0.66 | 0.0551 |

ORACLE is the reference, not a ceiling: it knows the true `G` but still has to pass the keep rule. Regret is
ORACLE's mean G minus the method's.

Loop, warp and null worlds (the null world has no real gain, so every keep there is a false keep):

| method | warp mean G [95%] | warp harm rec, club, elite | null false keeps | null tests used |
|---|---|---|---|---|
| ORACLE | 0.0861 [0.0765, 0.0963] | 0.000, 0.000, 0.000 | 0.000 | 0.00 |
| conj_netd (a) | 0.0660 [0.0576, 0.0755] | 0.010, 0.000, 0.003 | 0.159 | 1.23 |
| NETD (a) | 0.0651 [0.0566, 0.0747] | 0.007, 0.000, 0.003 | 0.146 | 1.17 |
| TWIN | 0.0618 [0.0538, 0.0714] | 0.000, 0.000, 0.003 | 0.096 | 1.15 |
| kal_trees | 0.0581 [0.0499, 0.0671] | 0.005, 0.000, 0.000 | 0.131 | 1.12 |
| emp_trees | 0.0580 [0.0498, 0.0673] | 0.005, 0.000, 0.000 | 0.130 | 1.13 |
| trees | 0.0571 [0.0487, 0.0663] | 0.003, 0.000, 0.003 | 0.131 | 1.15 |
| NETD_strict (a) | 0.0567 [0.0483, 0.0660] | 0.003, 0.000, 0.000 | 0.051 | 1.31 |
| NET | 0.0554 [0.0470, 0.0647] | 0.003, 0.000, 0.003 | 0.106 | 0.99 |
| kal_net | 0.0553 [0.0472, 0.0646] | 0.007, 0.000, 0.003 | 0.127 | 1.03 |
| emp_net | 0.0548 [0.0466, 0.0641] | 0.007, 0.000, 0.003 | 0.119 | 1.03 |
| trees_strict (a) | 0.0501 [0.0423, 0.0591] | 0.000, 0.000, 0.000 | 0.043 | 1.27 |
| emp_net_strict (a) | 0.0485 [0.0404, 0.0575] | 0.000, 0.000, 0.000 | 0.043 | 1.12 |
| emp_trees_strict (a) | 0.0484 [0.0408, 0.0575] | 0.003, 0.000, 0.000 | 0.052 | 1.23 |
| NET_strict (a) | 0.0480 [0.0401, 0.0572] | 0.000, 0.000, 0.000 | 0.037 | 1.09 |
| M0_textbook_tested | 0.0442 [0.0369, 0.0512] | 0.005, 0.000, 0.000 | 0.049 | 0.64 |

TWIN keeps the naive flaw-fixer's harmful pick for 0 of the 466 trap players (P7's check), and its loop mean G is
1.24 x M0's.

Z-XPERT (test world of each sport, k = 0; "specialist" is phase 1's network, whose first stage saw 4200 players):

| sport | kind | n | skill | CRPS | coverage | seconds |
|---|---|---|---|---|---|---|
| net_serve | generalist, zero-shot | 0 | 0.690 | 0.0939 | 0.862 | - |
| net_serve | specialist | 4200 | 0.724 | 0.0835 | 0.838 | - |
| net_serve | head | 100 | 0.675 | 0.0984 | 0.818 | 6.2 |
| net_serve | full | 100 | 0.679 | 0.0971 | 0.796 | 6.9 |
| net_serve | scratch | 100 | 0.599 | 0.1214 | 0.785 | 7.3 |
| net_serve | head | 300 | 0.696 | 0.0920 | 0.832 | 6.5 |
| net_serve | full | 300 | 0.712 | 0.0873 | 0.825 | 9.3 |
| net_serve | scratch | 300 | 0.634 | 0.1107 | 0.834 | 16.0 |
| net_serve | head | 1000 | 0.698 | 0.0915 | 0.819 | 7.7 |
| net_serve | full | 1000 | 0.711 | 0.0876 | 0.821 | 10.8 |
| net_serve | scratch | 1000 | 0.631 | 0.1117 | 0.822 | 13.3 |
| target_pitch | generalist, zero-shot | 0 | 0.757 | 0.1297 | 0.800 | - |
| target_pitch | specialist | 4200 | 0.760 | 0.1276 | 0.804 | - |
| target_pitch | head | 100 | 0.749 | 0.1339 | 0.771 | 6.2 |
| target_pitch | full | 100 | 0.751 | 0.1325 | 0.781 | 9.8 |
| target_pitch | scratch | 100 | 0.669 | 0.1761 | 0.779 | 6.3 |
| target_pitch | head | 300 | 0.753 | 0.1316 | 0.793 | 8.3 |
| target_pitch | full | 300 | 0.756 | 0.1301 | 0.796 | 12.8 |
| target_pitch | scratch | 300 | 0.691 | 0.1646 | 0.792 | 21.5 |
| target_pitch | head | 1000 | 0.754 | 0.1309 | 0.791 | 11.0 |
| target_pitch | full | 1000 | 0.757 | 0.1292 | 0.802 | 22.6 |
| target_pitch | scratch | 1000 | 0.714 | 0.1524 | 0.805 | 46.2 |

The zero-shot generalist and the specialist reproduce phase 1's P6 skills exactly.

Transfer of the validated variant (the P6 table, k = 0, skill on each sport's test world). TWIN is trained once
on phase 1's generalist world and once on each sport's specialist world, both seeds; the NET rows are phase 1's:

| sport | method | seed | generalist skill | specialist skill | ratio | generalist coverage |
|---|---|---|---|---|---|---|
| wall_drive | TWIN | 0 | 0.762 | 0.777 | 0.981 | 0.810 |
| wall_drive | TWIN | 1 | 0.764 | 0.775 | 0.987 | 0.822 |
| wall_drive | TWIN | mean | 0.763 | 0.776 | 0.984 | 0.816 |
| wall_drive | NET (phase 1) | 0 | 0.747 | 0.765 | 0.976 | - |
| net_serve | TWIN | 0 | 0.718 | 0.734 | 0.977 | 0.877 |
| net_serve | TWIN | 1 | 0.712 | 0.714 | 0.996 | 0.868 |
| net_serve | TWIN | mean | 0.715 | 0.724 | 0.987 | 0.872 |
| net_serve | NET (phase 1) | 0 | 0.690 | 0.724 | 0.953 | - |
| target_pitch | TWIN | 0 | 0.785 | 0.785 | 1.000 | 0.832 |
| target_pitch | TWIN | 1 | 0.782 | 0.788 | 0.992 | 0.840 |
| target_pitch | TWIN | mean | 0.783 | 0.786 | 0.996 | 0.836 |
| target_pitch | NET (phase 1) | 0 | 0.757 | 0.760 | 0.995 | - |

P6's reading (generalist >= 0.80 x specialist on at least 2 of 3 sports) would pass on all three; it is a
phase-1 bar for NET, so here it is REPORT.

### 6.7 What was cut, and departures from ZOO.md

Cut, in ZOO.md's order: Z-EKG; the `RAW-only` and `SYN-feat` ablation rows; and `obs = replay` (all three by the
lead, from the start, for time). Nothing on ZOO.md's never-cut list was cut, and no seed, XPERT row or added
REPORT row was cut. The generalist transfer rows of validated variants were cut from the main run before it
started (one generalist training takes several hundred seconds a seed, so with two validated variants and COMBO
the run could have passed its 150-minute budget), then restored once the main run had finished, by
`python -m coachmodel zoo --add-transfer <run directory>`, which reuses the cached run and adds only those rows:
six trainings (1057 s) and 107 s of scoring. Its first call trained all six and then stopped at the write,
because phase 1's writer never overwrites a file under `data/processed`; so the rows go to
`zoo_results_with_transfer.json` beside the main file, and a second call loaded the six saved networks.

Departures, each with its reason:
- Seeds: a two-seed method is scored on the test worlds by the mean of its two seeds' CRPS (ZB2, ZB3, ZK2).
  The trees and the three trees rungs have one seed (phase 1's). Every loop row uses the seed-0 model.
- ZB3a and ZB3b ("validation, then test") are judged twice, once on each, as separate rows.
- "The best KAL rung" is the rung with the lowest `V`, per base.
- Standardised residuals are clipped to [-8, 8] before `emp`'s correlation and `kal`'s likelihood, so that
  one heavy-tailed player cannot dominate a 64 x 64 estimate. ZOO.md does not ask for this.
- `emp` for NET uses the stage-2 and validation-split players. NET's calibrator was trained on the stage-2
  players, so their residuals are in-sample for it (the calibrator is small, as ZOO.md allows); the residuals
  of the validation-split players are not.
- The trees' out-of-fold priors use B6's own three player-grouped folds over stage 1 and stage 2, each fold
  refitted with the full fit's iteration counts (no new early-stopping search), the variance trees fitted on
  the squared out-of-fold residuals. These priors feed `phi`, `emp` and `kal` for the trees. They took 77 s
  for the three folds.
- Z-SYN's pair-bias network (6 -> 16 -> one value per head) is a separate small network in each encoder layer.
- Z-TWIN works in NET's launch units: the composed means and variances are standardised with NET's launch
  scaler, as ZOO.md says.
- The generalist version of `emp` (relation classes) is built and tested but not used: no zoo row wraps a
  generalist model in an update.
- ZB2 is judged only for validated variants; SYN's and RAW's ZB2 rows are REPORT.
- Threads: networks train with 3 torch threads (`--net-threads 3`); the trees, the update fits and all scoring
  use 4 (`--procs 4`). With 4 torch threads and one other busy process on the machine, one training epoch took
  about 20 times longer, so the first full attempt was stopped after it had trained NETD seed 0 (211 s) and
  the run resumed from its cache (`--resume`). The trees keep 4 threads because their fits depend on the thread
  count, and phase 1 used 4.
- Two phase-1 files changed beyond new optional arguments: the torch allowlist of `tests/test_isolation.py`
  gained `zoo_net.py` and its test, and `params.py` gained new names. Phase 1's numbers are unchanged (6.9).

### 6.8 Rows the lead added after the phase-1 results

These answer questions raised by phase 1; they are REPORT rows with no bar, marked (a) above:
- NETD (phase 1's direct-head network) with two seeds on validation and on the wall_drive test, and
  `conj_netd`, the exact update wrapped round it. Retrained NETD seed 0 repeats phase 1's validation-loss history
  epoch for epoch (32 epochs) and its test numbers exactly.
- `_strict` loop rows (keep only at a 1.645 SD gain) for NET, NETD, the trees, and the best rung on each base,
  on all three loop worlds.
- ZK2 read a second time against NETD (ZK2-NETD).
- The null-world false-keep rate of every looped method (6.6), since NET failed P5. The adoption rule itself is
  unchanged and left to the reviewer.
- Direct-head versions of SYN or RAW were to be trained if either passed ZB1; neither did, so none was.

### 6.9 Checks

- Seed 0 of NET (phase 1's saved weights), the retrained trees and the retrained NETD give exactly phase 1's
  test CRPS at k0 and k3 and phase 1's loop mean G (10 checks, all PASS, in `zoo_results.json`).
- `python -m coachmodel bakeoff --quick` gives the same bars, prediction and loop tables before and after the
  zoo code (16 bars, 770 prediction rows and 340 loop rows, compared value for value: all identical).
- `python -m coachmodel.validate --synthetic` passes V1 to V12 and the zoo's Z1 to Z8: the synergy features find
  a planted quiet subspace; the exact update matches a brute-force joint Gaussian; `conj` on one block is
  precision weighting and leaves untested cues alone; every correlation matrix has a unit diagonal and is
  positive definite; no blocks means no change; TWIN's composition matches its formula; a zero last layer of
  the pair bias changes nothing; and every option off is NET, weight for weight and output for output.
- The coachmodel tests pass (53 tests; the 17 zoo tests take about 7 s on one thread), and so do the other
  packages' tests that scan the whole tree (826 passed, 2 expected failures). The review module of 6.12
  adds 9 tests, so the package now has 62.
- The reviewer ran `python -m coachmodel bakeoff --quick` on the phase-1 code and on the zoo branch: bars,
  prediction, loop, transfer and card tables are identical (16, 770, 340, 15 and 3 rows).
- `python -m coachmodel zoo --quick --procs 1` runs in 85 s on one thread (ZOO.md asks for under 6 minutes).

### 6.10 What it shows, idea by idea

- **Z-TWIN** is the one architecture idea that passed its own bars (the review of 6.12 then withheld its
  adoption, because its body-shift forecast is worse than NET's): validated (V 5% below NET's, the interval
  well below 1, a gain five times NET's seed spread), confirmed on the test world (5% better at k0 and k3,
  coverage inside the bands), and in the loop it gains 9% more than NET with no harm. Its null-world false
  keeps (0.096) are the
  only rate under the 0.10 bar among the methods that use phase 1's keep threshold; only the `_strict` rows (a)
  and M0 are lower. The gain is largest for recreational players (0.0828 against
  0.0929); for elite players it is small (0.1020 against 0.1027). Its warp coverage, 0.658, is just inside P8's
  band, and lower than NET's 0.685: the forced body-to-ball map is less forgiving when the world is not the one
  it learnt. The direct-head NETD (a) is close to TWIN on CRPS and ahead of it in the loop (0.1527 against
  0.1405), but with 0.146 false keeps on the null world. Trained as a generalist, TWIN also transfers better
  than phase 1's NET on all three sports (zero-shot skill 0.763, 0.715, 0.783 against 0.747, 0.690, 0.757).
- **Z-SYN** failed clearly: 10% worse than NET on validation and 12% worse on test, at every level, elite
  included. The inputs are well scaled and the pair biases moderate, but stage 1 stopped early at a much worse
  validation loss; the cut `SYN-feat` ablation would have told the features apart from the pair bias, so the
  cause is not known. `trees_syn` is within 0.6% of the trees: the 7 synergy columns add almost nothing there.
- **Z-RAW** is slightly better than NET (0.6% on validation; on test 0.4% at k0, 0.1% at k3), but the gain is
  smaller than NET's seed spread, so it fails ZB1 and ZK3 fires: the raw shots, read this way, add little to the
  hand-made summaries.
- **Z-KAL**: the exact update is a mixed result. On the cue the player tested it is much better than the
  networks' learned update (k1 tested 0.0769 against NET's 0.0861; after four blocks 0.0613 against 0.0789), so
  the learned block tokens use a test block poorly. But `conj` changes nothing for the other 63 cues, so on all
  64 cues it is worse than NET at k1 and k3 and ZB3a fails. Joint structure (`emp`, `kal`) recovers most of
  that: it helps the untested cues and passes coverage (ZB3c), but `kal` is not 2% better than `conj` at k1, so
  ZB3b fails. `emp_net`'s `V` is still 0.6% above NET's, and `kal` is no better than the simpler `emp`. In the
  loop, emp_net gains a little over NET (0.1318 against 0.1293) with more false keeps (0.119), so it fails ZB4.
  On the trees, updating makes the loop worse (0.1255 against 0.1295).
- **Z-XPERT** passes ZB5 as written: a retrained head on 300 players reaches 0.96 and 0.99 of the specialist's
  skill and beats the scratch network by more than 0.05. But the zero-shot generalist is already at 0.690 and
  0.757, so the head itself adds +0.006 on net_serve and -0.004 on target_pitch at n = 300: almost all of the
  pass comes from the shared core, not from the head. Retraining the whole network on 300 players does better
  than the head on net_serve (0.712).
- **ZK2** did not fire: trees with the best exact update stay about 7% behind TWIN on CRPS and 11% behind in the
  loop, so the networks still earn their place in this world.

### 6.11 Limits of the zoo

- The simulator builds in exactly the kind of joint compensation SYN looks for, an exactly unbiased test block
  for KAL, and a launch that responds to the body to first order, as TWIN assumes. A win here shows an idea
  works when its assumption holds, not that the assumption holds for real players. TWIN's win in particular may
  say more about how ChainSim is built than about squash.
- Several ideas were tried. That is why selection used separate validation players, the bars were frozen before
  any result, and the test worlds were scored once per method. Even so, five ideas and three rungs on one seed
  pair leave room for a lucky pass; TWIN's margins (5%, intervals well clear of 1) make that unlikely for it,
  but not impossible.
- Two seeds measure seed spread only roughly. The trees and their rungs have one seed.
- Everything is simulated (**MOCK**). Nothing here has been checked on real players.

### 6.12 The review, and the rows the reviewer added after the zoo results

The reviewer (the lead who froze `ZOO.md`) read all the zoo code, ran the package's tests and known-answer
checks again, compared every number in 6.3 to 6.6 with `zoo_results_with_transfer.json`, and repeated the run's
loop rows from its cached models: all 96 came out identical. What the review found:

- **Adoption: withheld.** `ZOO.md`'s rule: an idea enters the design only if it is validated, confirmed, and
  causes no regression on the phase-1 bars NET passed (P2, P5, P7, P8 and the harm caps). On the bars that list
  names, Z-TWIN is clean: coverage 0.801 (P2), null false keeps 0.096 where NET's 0.106 had failed (P5), the
  trap pick kept for 0 of 466 (P7), P8 passed on the warp world, and no harm cap broken. But the list was
  written before phase 1 had a result (it names P5, which NET then failed), and the rule's words cover every
  bar NET passed: P1, P2, P4, P6, P7, P8 and P9. The zoo read none of P1, P3, P4, P9 and P10 for TWIN. Read
  after the run (the last table of this section), P9 is a regression: TWIN's body-shift forecast misses the
  bar on both seeds (0.852 and 0.900 against 0.85) where NET passes on both (0.741 and 0.763). The reviewer
  takes the rule by its words and not by its list, so TWIN does not enter the design. It stays a candidate for
  the court-data test of section 4, beside the trees and NETD. The reviewer first read the rule by its list and
  reported TWIN as adopted; the bar table below was read an hour later and reversed that.
  ZK1 and ZK2 still did not fire, and that stands: a network with one extra assumption beats the tuned trees on
  CRPS by 7% at k0 and 8% at k3. So phase 1's K1 reading ("no custom network") is not confirmed in this world,
  and no network has earned the place either.
- **Narrow passes.** Three of TWIN's passes sit within 10% of their thresholds. Null false keeps are 0.096
  against 0.10: 115 of 1200 players, where 121 would fail, and the binomial 95% interval is about 0.080 to
  0.114. Warp coverage is 0.658 against the band's lower edge, 0.65. Its kept elite change is 0.317 of the
  recreational one against P4's third. Kill rule K2 therefore stays as phase 1 left it: the model ranks what to
  test, and the strict test decides what is kept.
- **The warp world.** TWIN's CRPS lead over NET shrinks from 5.0% on wall_drive to 1.2% under the warp (0.1270
  against 0.1286, seed means; NET's two seeds differ by 0.004 there), and its 80% ranges cover 66%, the least of
  any method. Its lead over the trees holds (0.1270 against 0.1400, 9%). TWIN's assumption is also how ChainSim
  builds a launch (6.11), so its lead over NET is the part of this result most likely to be an artefact.
- **Levels.** For recreational players today's textbook-first logic (M0) still gains more than any model-ranked
  loop (0.2293 against TWIN's 0.2110 and NETD's 0.2182). The models earn their place from club level up.
- **A departure 6.7 does not list.** `ZOO.md` asks Z1 for "principal angles under 15 degrees". The check passes
  on the 95th percentile of its trials (12.9 degrees); the largest angle it saw was 15.1.
- **NETD.** The direct-head network is not pre-registered and has no bar. It ties TWIN on CRPS and beats it in
  the loop under both keep rules, with more false keeps (0.146, or 0.051 strict). Under the warp its CRPS falls
  behind both TWIN and NET (0.1332), though it still leads the loop (0.0651). Read against phase 1's bars
  (below) it does as well as any model here. It should go to the court-data test of section 4 as a challenger;
  this run does not adopt it, because a reading made after the results is not a test.

Rows added after the zoo results were known (post hoc, **MOCK**, REPORT only: no frozen bar and no kill rule
changed), by `python -m coachmodel zoo --add-review <run directory>` (`zoo_review.py`, 190 s). The run held no
`_strict` row for TWIN, which is the one configuration K2 allows for it, and its intervals are per method, so
they cannot say whether two methods differ on the same players. The command reloads the cached seed-0 models,
first repeats the loop rows the run already holds (96 rows, all identical), then adds TWIN_strict on the three
loop worlds, paired bootstrap differences in loop mean G (1000 resamples of the same 1200 players), and phase
1's bars read for each model. It writes `zoo_results_with_review.json`: the run's tables untouched, the new rows
under the key `review`. It stops at once if that file is already there.

| world | method | mean G [95%] | keep rate | harm | rec | club | elite |
|---|---|---|---|---|---|---|---|
| wall_drive | TWIN_strict | 0.1286 [0.1136, 0.1438] | 0.255 | 0 | 0.1817 | 0.1823 | 0.0218 |
| wall_drive_warp | TWIN_strict | 0.0537 [0.0453, 0.0629] | 0.151 | 0 | 0.0688 | 0.0791 | 0.0131 |
| wall_drive_null | TWIN_strict | 0 | 0.0275 (33 of 1200) | 0 | 0 | 0 | 0 |

| world | a - b (loop mean G, same players) | difference [95%] | rec | club | elite |
|---|---|---|---|---|---|
| wall_drive | TWIN - NET | +0.0112 [+0.0073, +0.0150] | +0.0160 | +0.0172 | +0.0006 |
| wall_drive | TWIN - trees | +0.0110 [+0.0060, +0.0159] | +0.0259 | +0.0117 | -0.0045 |
| wall_drive | TWIN - M0 | +0.0272 [+0.0172, +0.0368] | -0.0182 | +0.0797 | +0.0201 |
| wall_drive | TWIN - NETD | -0.0121 [-0.0164, -0.0082] | -0.0071 | -0.0142 | -0.0151 |
| wall_drive | TWIN_strict - NET_strict | +0.0098 [+0.0054, +0.0142] | +0.0108 | +0.0195 | -0.0010 |
| wall_drive | TWIN_strict - trees_strict | +0.0076 [+0.0019, +0.0128] | +0.0193 | +0.0093 | -0.0060 |
| wall_drive | TWIN_strict - M0 | +0.0153 [+0.0058, +0.0250] | -0.0475 | +0.0746 | +0.0188 |
| wall_drive | TWIN_strict - NETD_strict | -0.0134 [-0.0185, -0.0089] | -0.0119 | -0.0122 | -0.0162 |
| wall_drive | TWIN_strict - TWIN | -0.0119 [-0.0152, -0.0088] | -0.0293 | -0.0051 | -0.0013 |
| wall_drive | trees - NET | +0.0002 [-0.0047, +0.0051] | -0.0099 | +0.0054 | +0.0051 |
| wall_drive | NET - M0 | +0.0160 [+0.0067, +0.0252] | -0.0342 | +0.0626 | +0.0196 |
| wall_drive | NET_strict - M0 | +0.0055 [-0.0040, +0.0151] | -0.0584 | +0.0552 | +0.0197 |
| wall_drive | trees_strict - M0 | +0.0077 [-0.0014, +0.0174] | -0.0669 | +0.0653 | +0.0248 |
| wall_drive | NETD_strict - M0 | +0.0287 [+0.0188, +0.0386] | -0.0356 | +0.0868 | +0.0350 |
| wall_drive_warp | TWIN - NET | +0.0064 [+0.0031, +0.0096] | +0.0031 | +0.0132 | +0.0029 |
| wall_drive_warp | TWIN - trees | +0.0047 [+0.0013, +0.0079] | +0.0071 | +0.0065 | +0.0005 |
| wall_drive_warp | TWIN_strict - trees_strict | +0.0036 [+0.0004, +0.0068] | +0.0056 | +0.0050 | +0.0001 |
| wall_drive_warp | TWIN_strict - M0 | +0.0095 [+0.0027, +0.0161] | -0.0058 | +0.0227 | +0.0115 |
| wall_drive_warp | TWIN_strict - NETD_strict | -0.0031 [-0.0057, -0.0004] | -0.0008 | -0.0038 | -0.0045 |

What the added rows show:
- With the strict rule, TWIN's ranking keeps a sham change for 2.75% of null-world players, fewer than M0 (4.9%)
  and than every other row, and harms nobody on wall_drive or under the warp. It gains 13.5% more than M0 and 6%
  more than the trees under the same rule. The strict rule costs TWIN 8% of its gain (0.1286 against 0.1405).
- Under the strict rule, NET's and the trees' rankings are not clearly better than M0: both intervals include 0.
  Only TWIN's and NETD's are. So K2's configuration is clearly worth having only with one of those two.
- TWIN's loop lead over NET and over the trees is clear on the same players in both worlds, but it is small
  (about 0.01 own-score SD) and it comes from recreational and club players. For elite players TWIN is not ahead
  of the trees (-0.0045, and -0.0060 strict).
- Each interval covers the sampling of players only, with one model seed and one simulation seed. The paired
  rows were chosen after the results were seen, so they describe this run; they are not a new test.

Phase 1's bars, read for each model (key `phase1_bars`). Phase 1 judged its ten bars for NET alone, and the zoo
read only P2, P5, P7 and P8 for TWIN. This table puts each model in NET's place, with `bakeoff.judge`'s
formulas and value texts. As a check, NET's nine rows came out identical to phase 1's own bars, text for text.
A PASS or FAIL for another model is a reading of a phase-1 formula after the results, not a verdict of
`SPEC.md` or `ZOO.md`. Seed 0 of each network; the "strict" rows use the keep rule K2 leaves in force.

| bar | what it asks | NET | trees | NETD | TWIN |
|---|---|---|---|---|---|
| P1 | CRPS at k0 at most 0.90 x B5's | PASS 0.693 | PASS 0.712 | PASS 0.671 | PASS 0.659 |
| P2 | 80% coverage, k0 and k3 pooled, in [0.74, 0.86] | PASS 0.811 | FAIL 0.862 | PASS 0.838 | PASS 0.799 |
| P3 | loop mean G at least 1.15 x M0's, harm inside the caps | FAIL 1.141 | FAIL 1.143 | PASS 1.347 | PASS 1.240 |
| P3, strict | the same | FAIL 1.049 | FAIL 1.068 | PASS 1.254 | FAIL 1.135 |
| P4 | elite kept change at most a third of rec's | PASS 0.262 | PASS 0.271 | PASS 0.299 | PASS 0.317 |
| P4, strict | the same | PASS 0.260 | PASS 0.270 | PASS 0.289 | PASS 0.313 |
| P5 | null-world false keeps at most 0.10 | FAIL 0.106 | FAIL 0.131 | FAIL 0.146 | PASS 0.096 |
| P5, strict | the same | PASS 0.037 | PASS 0.043 | PASS 0.051 | PASS 0.028 |
| P6 | generalist skill at least 0.80 x specialist's, 2 of 3 sports | PASS 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 |
| P7 | trap pick kept for at most 0.05 of trap players | PASS 0.000 | PASS 0.002 | PASS 0.000 | PASS 0.000 |
| P8 | warp: coverage in [0.65, 0.92], harm, CRPS under B5's | PASS 0.689 | PASS 0.746 | PASS 0.725 | PASS 0.658 |
| P9 | body-shift MAE at most 0.85 x the pack prior's | PASS 0.741 | no body forecast | PASS 0.748 | FAIL 0.852 |
| P10 | tested cue: CRPS after one own block at most 0.80 x before | FAIL 0.856 | FAIL 0.865 | FAIL 0.843 | FAIL 0.908 |
| read as passed | phase 1's keep rule | 7 of 10 | 5 of 9 | 8 of 10 | 8 of 10 |
| read as passed | the strict rule | 8 of 10 | 6 of 9 | 9 of 10 | 7 of 10 |

P6 is not recomputed by the review: NET's row is phase 1's bar, the trees' and NETD's come from phase 1's
transfer table (ratios 0.93 to 0.99 and 0.91 to 0.97), and TWIN's from R-P6-TWIN (6.4). P7 and P8 pass under
the strict rule too. The second seed of each network, for the bars that need no loop (key `second_seed`):

| network | P1 ratio, seed 0 / 1 | P2 coverage | P9 ratio | P10 ratio |
|---|---|---|---|---|
| NET | 0.693 / 0.702 | 0.811 / 0.809 | 0.741 / 0.763 | 0.856 / 0.856 |
| NETD | 0.671 / 0.655 | 0.838 / 0.837 | 0.748 / 0.706 | 0.843 / 0.839 |
| TWIN | 0.659 / 0.666 | 0.799 / 0.803 | 0.852 / 0.900 | 0.908 / 0.893 |

What the bars show:
- TWIN is the only network that fails P9, and it fails on both seeds. Its body-shift error is 0.1184 against
  NET's 0.1029 on seed 0 (15% more) and 0.1250 against 0.1061 on seed 1 (18% more); the pack prior alone gives
  0.1390. The forced map ties the launch forecast to the body forecast, so the body head is pulled towards
  whatever makes the launch right. TWIN's better outcome forecast is bought with a worse forecast of how the
  body compensates, and that is the part of the chain the what-if card shows the player.
- TWIN learns the least from an own test block. On the cue the player tested, one block cuts its CRPS by 9%
  (seed 1: 11%), against 14% for NET and 16% for NETD; the bar asks for 20% and every model fails it. After one
  block TWIN leads NET on that cue by under 1% (0.0848 against 0.0855), so its 5% lead is a lead before any own
  test.
- TWIN's kept elite change is the largest beside the recreational one: 0.317 of it, against 0.262 for NET and a
  bar of a third, on 25 elite keeps where the bar needs 20 to be judged at all.
- Under the strict rule only NETD still passes P3 (1.25 x M0). TWIN reaches 1.135 x against the 1.15 asked.
- NETD reads as passing every bar but P10 under the strict rule, and every bar but P5 and P10 under phase 1's
  rule, where it has the most false keeps of all (0.146). Its body forecast is as good as NET's on both seeds.
- The trees' ranges are slightly too wide (coverage 0.862 against the band's 0.86), and they have no body
  forecast to show a player.
