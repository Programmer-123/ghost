# Strike: one kernel, many sports

Report only. Every number below was printed by `python -m strike.validate` or `python -m strike.demo` on
4 Dec 2026, with two exceptions: the calibration table in section 2 was printed by `--calibrate` on 3 Dec 2026
(none of the code it runs has changed since, apart from one comment), and the chance-failure rates in section 5
are binomial sums, given with their formula.
Numbers from synthetic worlds and the fixture are **MOCK**. None is MEASURED: no court session with a hit table
exists yet.

## 1. What it is

Strike is Ghost's core with the squash taken out: a kernel that learns one player's own link between what the
body did at the strike and what the ball did, from blocks of deliberate variation, checks it on held-out blocks,
and picks the smallest change predicted to help. A sport is a pack that declares its numbers (unit, sensor, cue,
safe range), what a good result is, its block protocol and a toy world for tests; squash is one pack and gives
exactly today's numbers, while golf iron and tennis serve run on made-up physics, which proves the plumbing, not
the sport. In Ghost's loop it sits between the hit table and the coach (hit table, then learn, held-out check,
smallest fix, prediction, then the coach and the retest), but only beside the loop: nothing in the coach, the
trial runner, the measuring code or the trial model imports it (check K5c).

What a new sport costs (code lines, not blank lines, comments or docstrings; from `python -m strike.demo`):

```
Lines of code (not blank, comments or docstrings): the kernel 651, shared by every pack.
The kernel stands on 924 code lines of today's code it imports by name (whole files: coach/hits.py 150,
model/data.py 111, model/evaluate.py 181, model/fix.py 213, model/learners.py 269).
Importing the kernel loads 33 of the repo's modules, squash code included (packages: acoustic, capture, coach,
measure, model, physics, pipeline).
pack          features  changeable  outcomes  pack lines  world lines  title
squash               9           5         3         107           79  Squash forehand straight drive
golf_iron            5           5         4          47           96  Golf iron shot (toy world, MOCK)
tennis_serve         6           6         5          61          147  Tennis first serve (toy world, MOCK)

Sensors each pack needs:
  squash: watch on the hitting wrist, phone video, 240 fps, phone video and sound
  golf_iron: launch monitor, impact tape or the launch monitor's impact location
  tennis_serve: phone video (pose), racket sensor (an inertial sensor in the handle), radar gun, phone video
  (ball track), line call or ball track
```

(Long demo lines are wrapped here.) Read the line counts with care. The pack and world lines are what a new sport
adds on top of the kernel, but the kernel's 651 lines are not the whole cost: it imports 924 lines of today's code
by name (the line above counts whole files, though it calls only part of `model/fix.py` and `model/data.py`, and
it calls `model/fix.py`'s private `_draw_changes`), and importing it loads 33 of the repo's modules, squash code
among them. So "free of sport words" holds only in the sense of check K5a: the kernel's own files hold no sport
word. Taking the kernel out of this repo would mean taking those modules with it, or cutting the imports.

## 2. How it works

**A strike** is a `StrikeEvent`: id, player, session, block, time, `features` (name to number), `outcomes`
(name to number), quality flags and a label (MEASURED, PREDICTED or MOCK). The kernel only ever sees names, so
it never needs the sport. The files are `services/strike/kernel/` (event, pack, data, learn, search, columns,
lint); a test proves none of them contains a sport word or imports a pack.

**Usable strikes.** A strike is used when it passes every gate of its pack (squash: a drive, and `clean` is the
bool True) and every feature and outcome is a finite number. The rest are counted with the reason, exactly as
`model/data.py`'s `select_rows` does.

**Held-out evaluation.** The kernel puts its arrays in `model/data.py`'s `Dataset` and calls
`model/evaluate.py`'s own `lobo`, `held_out_predictions`, `score_table` and `shuffle_test`: wrapped, never
copied. One block is held out at a time; the average, ridge and the Gaussian process (GP) train on the rest.
The shuffle test refits on S shuffles of the outcomes:

    p = (1 + number of shuffles whose held-out MAE <= the real MAE) / (S + 1)

**The smallest fix** follows `model/fix.py`'s rule in feature space. For each feature the player can change and
each way it may move, with the strikes' median m and the player's own range [P10, P90] of the training strikes:

    room  = min(distance from m to the own-range edge that way, the feature's largest step)
    sizes = 0.25, 0.5, 0.75 and 1 times room   (none when room < the feature's smallest step)
    keep a size only when the median after the change stays inside the own range and the safe range
    gain_k = mean over strikes of [ L(y) - L(y + dy_k) ],   k = 1 .. 400 draws of the GP's joint uncertainty
             about the change dy in each target outcome (added to the strikes' own outcomes, so bias cancels)

Each feature and way keeps the size with the highest 10th percentile of gain; the best fix is the highest 10th
percentile above zero, else none. Every gain is PREDICTED on MEASURED strikes and MOCK on MOCK ones.

**Targets** (the loss L each pack's fix lowers):

    squash   L = 100 * sqrt((wall_x - x*)^2 + (wall_y - y*)^2)    cm, model/fix.py's miss distance
    golf     L = sqrt((carry - c*)^2 + (offline - o*)^2)           m, from the player's usual landing
    tennis   L = sqrt(d_depth^2 + d_side^2 + (3 d_clearance)^2 + (0.25 max(v* - v, 0))^2)   m (weights MOCK)

**Golf toy world (MOCK).** The D-plane (Jorgensen, The Physics of Golf, 1999): the ball starts mostly along the
face and curves with face-to-path. With club speed S, path P, face F, attack A (degrees) and impact i (mm):

    v = (1.33 - 0.0003 i^2) S          launch = 0.75 * 24 + 0.25 A          start = 0.75 F + 0.25 P
    tilt = atan2(F - P, 24 - A)        carry = v^2 sin(2 launch) / g        spin = 4 (24 - A) v
    offline = carry tan(start) + 0.5 carry sin(tilt) - 0.3 i

**Tennis toy world (MOCK).** A projectile with quadratic drag and no spin over an ITF net (0.914 m high,
11.885 m from the baseline; service line 6.40 m beyond it), integrated with fourth-order Runge-Kutta in 5 ms steps:

    dv/dt = -K |v| v - g,    K = rho C_d pi r^2 / (2 m) = 0.0203 per m   (1.21 kg/m^3, C_d 0.55, 33.5 mm, 57.7 g)

The ball leaves at 1.4 times the racket speed along the face. Toss height changes nothing on purpose. I added a
fifth outcome, landing side, because "in or out" cannot be called without it.

**Faults for the fix check.** Each simulated player learns from their own ten blocks, then hits five strikes
with one planted fault. A shift counts as a fault only when a perfect predictor (the world's noiseless rules in
place of the GP) picks its undo in at least 95% of players on seeds the checks never use
(`python -m strike.validate --calibrate golf_iron` and `tennis_serve`, 40 players each, MOCK):

| world | fault | perfect predictor picks the undo | a fault? |
|---|---|---|---|
| golf_iron | faster, slower, face-open, face-closed | 100% (40/40) each | yes |
| golf_iron | in-to-out / out-to-in | 48% (19/40) / 40% (16/40) | no |
| golf_iron | steeper | 2% (1/40) | no |
| golf_iron | toe / heel | 85% (34/40) / 78% (31/40) | no |
| tennis_serve | slower, face-up, aim-wide, aim-centre | 100% (40/40) each | yes |
| tennis_serve | faster | 30% (12/40) | no |
| tennis_serve | reach-up / low-contact | 52% (21/40) / 57% (23/40) | no |
| tennis_serve | face-down | 92% (37/40) | no |
| tennis_serve | lean-in | 8% (3/40) | no |

The others have a second fix that makes up the miss as well (the face for a path fault, speed for lost carry).

**The fault choice was not blind.** Before the builder chose this rule, they had already seen the GP's results on
seeds 0 to 19 for three of the faults later kept (all 20 of 20). K4 scores seeds 0 to 14, so those players are
among the ones K4 scores. The rule itself uses only the perfect predictor, on seeds 1000 to 1039.

**All nine shifts, with no bar (K4ba, K4ca).** So that the filter hides nothing, validate also puts every shift
back: 5 players per shift (45 per world) on seeds 2000 to 2004, which no other check uses and which were fixed
before the run. The GP picks the same fix as the perfect predictor for 39 of 45 golf players (87%) and 39 of 45
tennis players (87%): below the 90% that K4 asks of the kept faults. Measured by value, the GP's pick gets at least
90% of the best true gain for 96% of golf players and 93% of tennis players (median 1.00; lowest 0.82 for golf,
0.80 for tennis). So where several fixes work, the GP usually picks one that works nearly as well as the best,
but not always the same one. The misses are in-to-out 2/5, out-to-in 3/5 and steeper 4/5 for golf; faster 4/5,
reach-up 2/5 and low-contact 3/5 for tennis (all MOCK).

**The importer.** A launch monitor's CSV goes through a column map the user writes (which column is which field,
in which unit); units convert by their exact definitions (1 mph = 0.44704 m/s, 1 yd = 0.9144 m, 1 in = 25.4 mm).
A mapped column the file lacks is refused by name. Unmapped columns ride along, so the file round trips in
value, not in text: text columns come back identical and numbers within 1e-9, but a number is written back the way
Python prints it (not the way the device did), and a missing cell such as "-" comes back as the map's first
missing value (an empty cell in the made-up map). No vendor's map ships, because I am certain of none.

**The squash default target.** A pack declares a default target for the lint. The squash pack's is aimed at
`model/synthetic.py`'s made-up target point, so it is labelled MOCK in its name. Every fix the checks compute, and
every fix on a real session, uses that session's own target, as `model/fix.py` does.

## 3. The checks

`python -m strike.validate --synthetic`, copied from its output (every number MOCK):

| id | what | value | bar | status |
|---|---|---|---|---|
| K1 | squash: kernel = model.evaluate (average, ridge, GP; leave one block out) on model.synthetic.session() (MOCK) | data path (rows, reasons, arrays, folds): largest difference 0.0e+00 over 4,060 numbers; evaluation (the same model/evaluate.py code on both sides): largest difference 0.0e+00 over 5,052 numbers (184 strikes, 10 folds, 1000 shuffles, MOCK) | <= 1e-09, same rows, folds and counts | PASS |
| K1b | squash: the same on the MOCK fixture (coach/tests/fixtures) | data path (rows, reasons, arrays, folds): largest difference 0.0e+00 over 350 numbers; evaluation (the same model/evaluate.py code on both sides): largest difference 0.0e+00 over 705 numbers (23 strikes, 3 folds, 200 shuffles, MOCK) | <= 1e-09, same rows, folds and counts | PASS |
| K1c | squash: the same on odd rows (shadow swings, None, NaN, text, numpy numbers) (MOCK) | data path (rows, reasons, arrays, folds): largest difference 0.0e+00 over 1,473 numbers; evaluation (the same model/evaluate.py code on both sides): largest difference 0.0e+00 over 2,271 numbers (81 strikes, 6 folds, 200 shuffles, MOCK) | <= 1e-09, same rows, folds and counts | PASS |
| K2 | squash rows round trip through the adapter (synthetic, fixture and odd rows) (MOCK) | 316 rows, 13,631 values: 0 rows changed | every value the same object, in the same column and order | PASS |
| K3a | squash: planted relations found, GP shuffle test, 1000 shuffles (MOCK) | largest p 0.0010 (speed_launch_mps) of 3 outcomes, 184 strikes | every p < 0.01 | PASS |
| K3b | golf_iron: planted relations found, GP shuffle test, 1000 shuffles (MOCK) | largest p 0.0010 (carry_m) of 4 outcomes, 150 strikes | every p < 0.01 | PASS |
| K3c | tennis_serve: planted relations found, GP shuffle test, 1000 shuffles (MOCK) | largest p 0.0010 (speed_mps) of 5 outcomes, 150 strikes | every p < 0.01 | PASS |
| K3d | golf_iron null world: runs with GP shuffle p > 0.05 (600 runs, 99 shuffles, 60 strikes each) (MOCK) | 95.2% (571/600) | >= 93% | PASS |
| K3e | tennis_serve null world: runs with GP shuffle p > 0.05 (600 runs, 99 shuffles, 60 strikes each) (MOCK) | 94.8% (569/600) | >= 93% | PASS |
| K3f | squash null world: runs with GP shuffle p > 0.05 (150 runs, 99 shuffles, 58 strikes each) (MOCK) | 93.3% (140/150) | >= 93% | PASS |
| K4r | squash: the kernel's fix search = model.fix.search with no skeleton files (13 blocks, 400 draws) (MOCK) | largest difference 1.4e-14 over 929 numbers | <= 1e-09, same fixes, best and strikes | PASS |
| K4a | squash: the fix search finds the planted fix (32 trials of 8 simulated players, faults late, early, open, closed) (MOCK) | 100.0% (32/32); by fault {'late': '8/8', 'early': '8/8', 'open': '8/8', 'closed': '8/8'} | >= 90% | PASS |
| K4ao | squash: a perfect predictor (the world's own rules) picks the planted fix, and the GP's pick matches it (MOCK) | planted 4/4, GP = perfect 4/4 | the planted fix is the true best | REPORT |
| K4b | golf_iron: the fix search finds the planted fix (60 simulated players, 4 of 9 shifts (oracle-filtered): faster, slower, face-open, face-closed) (MOCK) | 100.0% (60/60); by fault {'faster': '15/15', 'slower': '15/15', 'face-open': '15/15', 'face-closed': '15/15'} | >= 90% | PASS |
| K4bo | golf_iron: a perfect predictor (the world's own rules) picks the planted fix, and the GP's pick matches it (MOCK) | planted 60/60, GP = perfect 60/60 | the planted fix is the true best | REPORT |
| K4ba | golf_iron: all 9 shifts, not only the 4 K4 faults (45 simulated players, seeds 2000 to 2004): the GP's pick against a perfect predictor's (MOCK) | same fix 39/45 (87%); GP pick's true gain / best true gain: median 1.00, lowest 0.82, >= 0.9 in 96% of 45 players; same fix by shift {'faster': '5/5', 'slower': '5/5', 'face-open': '5/5', 'face-closed': '5/5', 'in-to-out': '2/5', 'out-to-in': '3/5', 'steeper': '4/5', 'toe': '5/5', 'heel': '5/5'} | no bar: what the oracle filter leaves out of K4 | REPORT |
| K4c | tennis_serve: the fix search finds the planted fix (40 simulated players, 4 of 9 shifts (oracle-filtered): slower, face-up, aim-wide, aim-centre) (MOCK) | 100.0% (40/40); by fault {'slower': '10/10', 'face-up': '10/10', 'aim-wide': '10/10', 'aim-centre': '10/10'} | >= 90% | PASS |
| K4co | tennis_serve: a perfect predictor (the world's own rules) picks the planted fix, and the GP's pick matches it (MOCK) | planted 20/20, GP = perfect 20/20 | the planted fix is the true best | REPORT |
| K4ca | tennis_serve: all 9 shifts, not only the 4 K4 faults (45 simulated players, seeds 2000 to 2004): the GP's pick against a perfect predictor's (MOCK) | same fix 39/45 (87%); GP pick's true gain / best true gain: median 1.00, lowest 0.80, >= 0.9 in 93% of 45 players; same fix by shift {'faster': '4/5', 'slower': '5/5', 'reach-up': '2/5', 'low-contact': '3/5', 'face-up': '5/5', 'face-down': '5/5', 'aim-wide': '5/5', 'aim-centre': '5/5', 'lean-in': '5/5'} | no bar: what the oracle filter leaves out of K4 | REPORT |
| K5a | the kernel's modules contain none of the words squash, wall, racket, golf, club, tennis, serve (any case, inside any word) | 0 of 8 files: none | 0 files | PASS |
| K5b | the kernel imports nothing of strike's but the kernel (no pack, demo, check or io) | 0 files: none | 0 files | PASS |
| K5c | report only: no module outside services/strike imports strike | 0 modules: none | 0 modules | PASS |
| K5d | pack lint: every feature has a unit, a sensor and cues; changeable ones a safe range and steps; outcomes, target, gates, blocks and world declared | 0 problems in 3 packs | 0 problems | PASS |
| K6 | python -m strike.demo runs and prints the table | exit 0, 37 lines; rows per pack {'squash': 5, 'golf_iron': 6, 'tennis_serve': 7} | exit 0, every pack in all three tables, labelled MOCK | PASS |
| K7a | golf_iron CSV importer: a made-up launch-monitor file (20 strikes, 12 columns, mph, in and yd) through a column map and back, in memory (MOCK) | largest relative difference 2.0e-16; 0 other differences; labels ['MOCK'] | text identical, numbers within 1e-09, missing cells kept | PASS |
| K7b | the importer refuses the file without the mapped column 'Mock spin', naming it | refused: the column map names ['Mock spin'], but the file has no such column; its columns are ['Mock shot', 'Mock block', 'Mock note', 'Mock club speed', 'Mock club path', 'Mock face angle', 'Mock attack angle', 'Mock impact', 'Mock carry', 'Mock offline', 'Mock launch'] | refused, the message names the column | PASS |

Summary line: `26 checks: 21 PASS, 0 FAIL, 5 REPORT, 0 NOT RUN, in 227 s`

**What K1 tests.** K1 prints two numbers. The data path (which rows the adapter and the pack's gates keep, why the
rest are left out, the arrays, the groups and the folds: 4,060 numbers on the synthetic session) is what K1
really tests. The evaluation numbers (5,052 held-out predictions, scores and shuffle results) come from the same
`model/evaluate.py` functions on both sides, so they agree whenever the data path does. They are printed apart so
that nobody reads them as an independent test: an error inside `model/evaluate.py` would be on both sides, and K1
would not see it.

**K3f, the squash null world**, runs 150 null sessions, not 600 like the toy worlds, because making a squash
session (the front-wall flight of every ball) is far slower, and 600 would push validate well past four minutes.
It passed at 93.3% (140/150), only just above the 93% bar, and with 150 runs it is a weaker check than K3d and K3e
(section 5, limit 7).

The squash fix check (K4a) is 8 simulated players who each hit the blind trial's four faults, as aryan will;
golf and tennis players each have one fault. Tests: 46, in `services/strike/tests/`, the fast version of every
bar (about 17 s on one shared thread).

## 4. The pre-registered test on court data (for after Saturday)

- **Hypothesis.** Through the squash pack, the kernel computes exactly what `model/evaluate.py` computes on the
  first real court session: the same usable rows and reasons, the same folds, the same held-out predictions,
  scores and shuffle test (average, ridge, GP, 1000 shuffles), and every row round trips without loss.
- **Metric.** The largest absolute difference over every number compared (R1); rows changed by the round trip (R2).
- **Pass bar.** R1: at most 1e-9, with identical rows, folds and counts. R2: 0 rows changed.
- **Falsified by** any difference above 1e-9, any row, fold or count that differs, or any value that changes in
  the round trip. That would mean real rows hold something the adapter or the gates treat differently from
  `model/data.py`.
- **Command**, from `services/`, naming the first court session that has clean drives (always give `--session`):

      python -m strike.validate --real --session <first court session with clean drives> --json

  Without `--session` it reads the newest session with a `hits.parquet`, which may be a pilot or test recording
  with no clean drives. That is why the session must be named.
- **Not run is not a pass.** When `model/evaluate.py` and the kernel both refuse the table (fewer than two usable
  strikes, for example a session with no clean drives), R1 is NOT RUN: nothing was compared. The command then
  prints a NOT RUN line and exits with code 3 (1 means a check failed, 0 means every check ran and none failed),
  and the JSON report's label is NOT RUN. Only a run that exits 0 with R1 PASS counts as the test passing.
- **In this container**, where no session exists, `python -m strike.validate --real` prints
  `R0   | a real court session's hit table for the pre-registered check | no court session with a hit table exists
  yet (/home/user/wt/strike/data/processed/sessions holds no hits.parquet) | runs on the first session | REPORT`
  (line wrapped here) and exits 0; its JSON label is NOT RUN, because nothing was read.
- **Report only.** It is a code-equivalence check, not a claim about squash. Its numbers are MEASURED inputs and
  PREDICTED outputs, and they never reach the coach, the trial or `docs/showcase/results.json`.

## 5. Limits and assumptions, most serious first

1. **The toy worlds prove the plumbing, not the sport.** Their constants are made up, the golf carry is a vacuum
   projectile and the tennis ball has no spin. Nothing here says the kernel works on real golf or tennis data.
2. **K4's 100% is on 4 of 9 shifts per toy world (oracle-filtered), chosen after some GP results were seen.**
   Five of nine golf shifts and five of nine tennis shifts were left out because another feature makes up the miss
   as well. On all nine (K4ba, K4ca) the GP picks the perfect predictor's fix for 87% of players in each world,
   below 90%, though its pick gets at least 90% of the best true gain for 96% (golf) and 93% (tennis). Real sports
   are full of such trade-offs; there the kernel picks whichever fix the model predicts best, which may not be the
   textbook one.
3. **K1 proves equivalence, not correctness.** The kernel calls the very functions it is compared with, so an error
   inside `model/evaluate.py` would be in both. K1's data-path number, and the odd-rows table (K1c), are what test
   the adapter and the gates.
4. **The generic search shifts one feature directly.** It has no skeleton edits, so K4r compares it with
   `model/fix.py` only when no skeleton files exist; the two sport-specific models (physics, grey box) are out.
5. **Squash safe ranges are ASSUMED and wide** except elbow, stance and contact height; the own range binds first.
6. **No vendor map.** A real launch-monitor export needs a column map written against the real file's header.
7. **The null checks are deterministic here, but each is one draw.** With fixed seeds, validate gives the same
   result every time. A fresh seed set would fail a perfect null by chance: K3d or K3e (600 runs each) about 1.3%
   of the time per world, P(Binomial(600, 0.05) >= 43); K3f (150 runs) about 13% of the time,
   P(Binomial(150, 0.05) >= 11); and one of the three about 15% of the time. K3f's pass at 93.3% (140/150) is
   therefore weak evidence either way.
8. **The kernel stands on today's squash repo.** It imports 924 lines of `model/` and `coach/` code by name and
   loads 33 of the repo's modules (section 1), so the pack line counts are the cost of a new sport inside this
   repo, not of a kernel on its own.

What a real second sport would still need that a toy world hides: measurement code for its features (pose for the
body, a launch monitor or ball tracking for the ball), a block protocol tried on real players, a target coaches
agree with, and safe ranges and cues from coaches rather than guesses.
