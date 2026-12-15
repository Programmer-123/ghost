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
trial runner, the measuring code or the trial model imports it (check K5c; the report-only cricketpack reads
the v2 engine core, docs/frontier/CRICKET.md).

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
| K5c | report only: no module outside services/strike imports strike, but the report-only cricketpack | 0 modules: none | 0 modules | PASS |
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

## 6. Five more sport packs (added 15 Dec 2026)

Report only, and every number in this section is **MOCK** (toy worlds) or **ASSUMED** (constants and the
measurability judgements). None is MEASURED. The validate numbers below were printed by
`python -m strike.validate --synthetic` on 15 Dec 2026 (56 checks: 40 PASS, 1 FAIL, 15 REPORT, 0 NOT RUN, in 432 s);
the calibration numbers by `--calibrate <pack>` the same day. Every check in sections 1 to 5 printed the same value
as before, so the squash pack's numbers have not changed.

### What was added

Five packs, each two files in `services/strike/packs/` like the first three (`<sport>.py` declares the numbers,
`<sport>_world.py` holds the toy world), plus `toy.py`, the session and simulated-player plumbing the five share
(105 code lines; `tennis_serve_world.py` and `golf_iron_world.py` are left as they were):

| pack | features (all at the strike) | outcomes | target the fix lowers | toy physics |
|---|---|---|---|---|
| tennis_forehand | racket speed, swing path, face tilt, contact height, contact in front, knee bend | ball speed, spin, net clearance, landing depth, landing side | distance from the usual drive (m) | drag and Magnus lift, C_L = 1/(2 + v/(r omega)) (Cross and Lindsey; Watts and Ferrer 1987), ITF court |
| badminton_smash | racket speed, face tilt, face aim, contact height, contact in front, distance from the net (measured, not changeable) | shuttle speed, net clearance, landing depth, landing side | distance from the usual smash (m) | quadratic drag only, K = g/U^2 with U = 6.7 m/s (Cohen et al. 2015), BWF court |
| cricket_bowling | run-up speed, front knee angle, release height, release angle, release aim, trunk tilt | release speed, length, line | length error, line x3, lost pace (m) | a straight-line release-speed model (run-up and front-knee bracing, after Portus et al. 2004, Worthington et al. 2013), drag flight to the bounce |
| boxing_punch | hip rotation speed, step, elbow angle, punch line, guard height (measured, never a fix) | hand speed, impact proxy (effective mass x hand speed), depth error, side error | cm from the usual punch, plus lost impact | a straight-line hand-speed model and a mass-on-arm proxy (arm about 5% of body mass, Dempster); reach by the law of cosines |
| javelin_throw | run-up speed, block knee angle, release angle, release height, release aim, trunk lean | release speed, distance, side | pack: metres short of the usual throw (further is better); fix check: landing distance from the usual throw | a straight-line release-speed model (Bartlett et al. 1996), drag and lift in an ASSUMED fixed ratio (2.0), best angle about 37 degrees |

Each feature has a unit, a sensor, a cue each way, a safe range and a largest and smallest step; each pack has ten
blocks of deliberate variation, one feature each. Every constant that is not a published standard is marked
ASSUMED in its world file's docstring and on its line (for example `BALL_PER_RACKET = 1.1`, `SPIN_SHARE = 0.7`,
`SHUTTLE_PER_RACKET = 1.5`, `ARM_MPS = 25.0`, `KNEE_MPS_PER_DEG = 0.15`, `ARM_KG = 3.8`, `STEP_KG_PER_M = 8.0`,
`PAD_M = 1.20`, `K_D_PER_M = 0.004`, `LIFT_PER_DRAG = 2.0`). Each world has one number that changes nothing on
purpose (knee bend, trunk tilt, trunk lean, guard height), as the serve's toss height does.

**Safety.** The boxing and javelin cues stay inside narrow ASSUMED safe ranges with small steps: the elbow at
impact 120 to 165 degrees (never locked), hip rotation at most 60 deg/s per cue, a step change at most 5 cm; the
javelin run-up at most 0.3 m/s per cue, the block knee at most 5 degrees, the release angle 20 to 45 degrees.
Guard height is measured but never offered as a fix, so a fix can never trade defence for power. Bowling's run-up
and front-knee cues are narrow too, because fast bowling loads the lower back and the front knee. **Boxing,
javelin and fast bowling need a coach present for any change**: boxing on pads or a bag with wraps and gloves,
never sparring; javelin with a cleared sector; bowling within the bowler's workload limits. These ranges are
guesses for a toy, not coaching advice, and a real pack needs them from coaches.

### Which faults the fix check uses (calibration, 40 players per shift, seeds 1000 to 1039, MOCK)

As in section 2, a shift counts as a fault only when a perfect predictor picks its undo in at least 95% of players:

| world | fault (perfect predictor picks the undo) | not a fault |
|---|---|---|
| tennis_forehand | faster 100%, slower 100%, brush-up 95%, early 98%, late 100% | flatter 70%, face-open 88%, face-closed 48%, high-contact 2% |
| badminton_smash | slower, steeper, flatter, aim-right, aim-left 100% each | faster 60%, reach-up 80%, in-front 28%, behind 15% |
| cricket_bowling | knee-bent 100%, fuller 100%, shorter 100%, off-side 98%, leg-side 100% | run-faster 2%, run-slower 28%, knee-braced 25%, taller 15% |
| boxing_punch | step-short 95%, line-left 100%, line-right 100% | hips-faster 0%, hips-slower 65%, step-in 82%, extend 2%, more-bend 48% |
| javelin_throw | aim-left 95% | run-faster 10%, run-slower 5%, block-firmer 88%, knee-gives 90%, higher 8%, lower 38%, aim-right 92%, taller 0% |

Several "not a fault" rows are not failures of anything: a boxer who turns their hips faster hits harder, which
the target does not punish, so there is nothing to undo; a faster smash or bowler is the same. Others have a second
fix that does as well (the elbow reaches the pad as well as the step).

**Two changes I made after a first run, and why.** (1) The first forehand and smash packs had an in-or-out outcome.
In both toy worlds a usual strike lands metres inside the lines, so in-or-out is 1 for nearly every strike and K3
failed on it (forehand p = 0.035, smash p = 1.0 with 1000 shuffles). An outcome that never varies has nothing to
learn, so I dropped it from both packs (the worlds still call it from the landing; the measurability table keeps it
as an extra). No constant or bar was changed. (2) With the javelin's honest target, "further is better", the
perfect predictor picks the planted undo for at most one shift in nine (knee-gives 90%; aim-left and aim-right 0%):
the toy's biggest safe lever, a firmer block, wins for nearly every thrower whatever went wrong. So there is no
planted answer to check. The fix check's simulated throwers use a consistency target instead (land where your usual
throw lands, `repeat_target`); the pack's own target stays "further". That is a real finding about the loop, not
about javelin: in a sport where more is always better, the smallest fix is whatever the biggest safe lever is, and
a coach's cue order matters more than the model.

### Per-pack validate results (MOCK)

| pack | K3 planted: largest p (1000 shuffles, 150 strikes) | K3 null: p > 0.05 (600 runs) | K4: planted fix found | K4 o: perfect predictor agrees / GP = perfect | K4 a: all shifts, GP = perfect | KD determinism |
|---|---|---|---|---|---|---|
| tennis_forehand | 0.0010 PASS | 93.8% (563/600) PASS | 100% (50/50) PASS | 25/25, 25/25 | 39/45 (87%), gain ratio >= 0.9 in 100% | PASS |
| badminton_smash | 0.0010 PASS | 93.3% (560/600) PASS | 100% (50/50) PASS | 25/25, 25/25 | 40/45 (89%), >= 0.9 in 91% (lowest 0.00) | PASS |
| cricket_bowling | 0.0010 PASS | 95.2% (571/600) PASS | 96% (48/50) PASS | 24/25, 24/25 | 39/45 (87%), >= 0.9 in 93% | PASS |
| boxing_punch | 0.0010 PASS | 93.8% (563/600) PASS | 93.3% (28/30) PASS | 14/15, 15/15 | 38/40 (95%), >= 0.9 in 95% | PASS |
| javelin_throw | 0.0010 PASS | 94.7% (568/600) PASS | **80% (8/10) FAIL** | 5/5, 3/5 | 37/45 (82%), >= 0.9 in 80% (lowest 0.00) | PASS |

K3 planted is the shuffle test on held-out blocks (leave one block out), so a pass means the GP learnt the link on
the training blocks and it held on the block it never saw. K4 a has no bar (section 2 explains it). KD runs the
same seed twice and compares the session, the null session, the simulated player and the fix, and checks that the
next seed differs. `python -m strike.validate --new-packs` runs only these 30 checks (about 5 minutes).

**K4jt fails, and I have left it failing.** The javelin has one fault (aim-left) and the GP picks its undo for 8 of
10 throwers; the other two get a firmer block or a faster run-up instead (for seed 0 the perfect predictor says the
firmer block helps too, 0.35 m of the best 0.38 m). Ten players on one fault is also a small sample. Not tuned: the bar, the constants and
the fault list are as calibrated above. Two smaller weak spots: K3bsn passes at exactly 93.3% (560/600), and the
smash's and javelin's all-shift reports each have a player whose GP pick gets none of the best true gain (lowest
0.00).

### What a phone and a watch can measure (`python -m strike.sports`, every cell ASSUMED)

A judgement per number for a phone at 240 fps plus an Apple Watch Series 4 (about 100 Hz motion); NEEDS KIT means
a common extra would do it, NOT MEASURABLE means it needs lab kit. Speeds per frame are computed from ASSUMED
typical speeds. Short form (the command prints every cell with its reason):

| pack | MEASURABLE | NEEDS KIT | NOT MEASURABLE | the main reason something can't be measured |
|---|---|---|---|---|
| squash | 12 (all) | 0 | 0 | none: the showcase's own setup (no court session MEASURED yet) |
| golf_iron | 1 (launch angle) | 8 (launch monitor, impact tape) | 0 | a 38 m/s club head moves 16 cm a frame and blurs; face and path are degree-level at impact |
| tennis_serve | 6 | 5 (racket sensor, radar, a second camera) | 0 | racket head at 35 m/s (15 cm a frame); serve speed from two or three frames is rough |
| tennis_forehand | 6 (pose, swing path, ball speed, net clearance) | 5 (racket sensor; a second camera for the far bounce) | 1: spin | spin needs a 1000 fps camera or ball tracking; racket speed and face need a racket sensor (the watch gives the wrist) |
| badminton_smash | 7 (pose, net clearance, landing) | 3 (racket sensor) | 1: shuttle speed | a 100 m/s shuttle moves 42 cm a frame and halves its speed within metres |
| cricket_bowling | 6 (run-up, knee, release, speed side on) | 3 (a second camera behind for line and aim; length marks) | 1: seam and swing (extra) | sideways numbers need a view down the pitch; seam angle needs 1000 fps |
| boxing_punch | 6 (pose, hand speed by watch and video, impact proxy) | 3 (a second camera in front, a marked pad) | 1: impact force (extra) | force needs a sensor in the bag; the watch may clip at impact; the proxy is not a force |
| javelin_throw | 6 (run-up, knee, release angle, height, speed) | 3 (a tape for distance and side, a second camera for aim) | 1: angle of attack (extra) | it lands 30 m away out of frame; the javelin's attitude in flight needs two views |

### Blunt

These toy worlds prove that the same loop (measure, pick one change, seal a prediction, re-measure) runs across
eight sports with no sport in the kernel: the same learning, held-out check, null check, fix search and
determinism. They do not prove that Ghost measures any of these sports well. Every relation the kernel found was
put there by me, in made-up constants; the cues, safe ranges and targets are guesses; and the measurability table
is a judgement no recording has tested. The javelin shows a limit of the loop itself (with "more is better" the
smallest fix is just the biggest lever), and badminton shows a limit of the phone (the shuttle's speed is out of
reach at 240 fps). Each sport needs one real recording before anything here means more than plumbing, and the
first real test per sport should be the cheapest one that exercises its measurable numbers. My order:

1. **tennis_forehand**, through aryan's tennis contact: one side-on phone at the net line and the watch, one
   session of the ten blocks; measures pose, swing path, ball speed and net clearance with no extra kit.
2. **boxing_punch**, watch only (plus the phone): pad work with a coach holding the pads; hand speed from the
   watch is the one outcome that needs nothing else, and the impact proxy stays a proxy.
3. **badminton_smash**: phone and watch for pose, net clearance and landing; shuttle speed stays NOT MEASURABLE.
4. **cricket_bowling**: a net session, side-on phone, length marks on the pitch, a second phone behind for line.
5. **javelin_throw**: last, because it needs a coach, a cleared sector and a tape for every throw, and gives the
   fewest strikes per hour.

### Existing lines I changed, and why

- `services/strike/packs/__init__.py`: the import line and `packs()` list the five new packs after the first
  three (and a `NEW` tuple); the docstring says eight.
- `services/strike/checks.py`: `KERNEL_WORDS` gains the new sports' words (forehand, badminton, shuttle, smash,
  cricket, bowl, boxing, punch, javelin), so K5a still proves the kernel holds no sport; `k6` reads the pack list
  from `strike.demo.packs` instead of its own import, so it checks the packs the demo actually printed (the K6 test
  swaps the demo's packs for three quick ones; without this it would have demanded all eight); a new `kd` check.
- `services/strike/validate.py`: `new_pack_checks` and `--new-packs`; `--synthetic` now runs them too (about 7
  minutes instead of 4). The existing checks run first, in the same order, with the same ids.
- `services/strike/demo.py`: "three sports" became the number of packs shown.
- `services/strike/__init__.py`: the docstring names the eight packs and `strike.sports`.
