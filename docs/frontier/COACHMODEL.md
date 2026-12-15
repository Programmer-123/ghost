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
