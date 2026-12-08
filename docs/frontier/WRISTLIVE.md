# wristlive: the camera-taught wrist model, made ready to run on the watch

Report only. Nothing in Ghost's coach, trial runner, measuring code, trial model or apps imports this package, and
there is no Swift and no app change in it. **Nothing here has run on a watch.** Every result below was printed by
`python -m wristlive.validate`, and every one of them is MOCK (simulated), because no court session with a watch
exists in this container. Planted sizes that no recording has measured are marked ASSUMED.

## 1. What it is

wristnet (merged) learns, offline, what the raw watch signal around contact predicts, on windows lined up with the
camera's contact time. wristlive builds what a later Swift port needs to run that model live on the watch, where
there is no camera and no sound: a plain model file, a float32 streaming version of the predictor, a contact
finder that works from the watch's own motion, a compute and memory count, and golden test vectors. It sits beside
Ghost's loop, after `measure/build.py` and wristnet, and changes nothing in it.

## 2. How it works

**The model file** (`modelfile.py`). One versioned JSON document (`ghost-wristlive-model`, version 1) holds a
fitted wristnet model: the 84 kernels (the three positions that weigh 2; the other six weigh -1), the dilations,
each kernel and dilation pair's channels and whether it pools over the zero-padded output, the 9,996 biases, each
feature's training mean and spread, the ridge weights and intercept, the window layout (71 samples at 100 a
second, contact at sample 50, six channels and their units), the target and its label (PREDICTED), and the
finder's rule. Each number is the shortest decimal that gives back the exact float64 value, so the file is
lossless. A port reads each number as a Double and rounds it to Float. The file carries the CRC-32 of each array's
float32 bytes, so a port can prove it read the same bits. A damaged file is refused with a reason. No fitted model
is committed: tests and validate fit a small one each time.

**The streaming float32 predictor** (`stream.py`). A ring buffer keeps the last 128 samples (1.28 s) of the six
channels, each rounded to float32 as it arrives. When the finder fires, the 71-sample window is read from 72
buffer rows. Every step is float32, in a fixed order that a Swift port follows line by line, with no fused
multiply-add and no reordering of sums:

    W  window     x[c][k] = a + f (b - a),  a = buffer row k, b = row k + 1, f = how far contact lies past the sample
    1  channels   s[t] = 0, then s[t] = s[t] + x[c][t] for each of the pair's channels, ascending
    2  kernel     C[t] = w0 s[t - 4d], then C[t] = C[t] + wj s[t + (j - 4) d] for j = 1..8 (s = 0 outside)
    3  PPV        count = number of t with C[t] > b (strictly); ppv = Float(count) / Float(n)
    4  scale      z = (ppv - mean) / spread
    5  ridge      acc = 0; acc = acc + z_i w_i for i in feature order; prediction = intercept + acc

Where float32 and float64 can differ by more than rounding: **step 3**. An output that lies within rounding of a
bias can fall on the other side of it in float32, and the feature then jumps by 1/n (n is 71, or 71 - 8d for a
pair that skips the padded ends). That is a jump, not a rounding error, and row L1f counts it. The finder's
threshold tests and its choice of the best shift (below) are the same kind of step: a float32 port and a float64
version can disagree near a tie. Everything else (the window, the sums, the scaling) differs only by rounding.

**The contact finder** (`finder.py`). A fixed rule on the rotation rate (rad/s) and the user acceleration (g) only:

1. Sharpness: the second difference of the acceleration, squared and summed over the three axes. A racket's knock
   bends the acceleration sharply within a sample or two; the swing's own pull, a heel strike felt through the
   arm and a slow bend do not, or not as hard.
2. A contact is a sample whose sharpness is at least (2 g)^2, is the largest within 5 samples either side, while
   the largest turn rate within 5 samples is at least 8 rad/s (458 deg/s: the arm is mid-swing), and at least
   1.0 s after the last contact.
3. Timing to 1 ms: the 13 acceleration samples around it are fitted, axis by axis, with a smooth swing
   (1, t, t^2) plus a knock starting at each shift from -40 to +20 ms. The knock's shape is sync/synth.py's
   (a 15 ms raised-cosine rise, then a 15 ms ring-down). The shift with the smallest residual wins. The fit uses
   a float32 orthonormal basis for each shift, stored in the model file, so a port does not recompute it.
4. The decision for a sample is made 6 samples (60 ms) after it.

The rule and its thresholds were settled on development seeds 900000 to 900009, which validate never uses. A
template-free timing rule (the largest one-sample jump in acceleration, less a fixed lag) was tried there first
and dropped, because it was not accurate enough. **I scored the chosen rule on those development seeds, in both
the MAIN and the SOFT world, and compared the float32 and float64 predictors there, before the design commit
a89ce05.** git shows that commit; it cannot show what I ran before it.

**The template knows the simulator's own knock shape, so L2 is favoured by construction.** The registered mismatch
world (row M1) shows what happens when the real knock is softer and slower.

**The MOCK streams** (`worlds.py`). A stream is one continuous watch recording at 100 samples a second, with
jittered time stamps resampled to an even grid as `wrist/load.py` does. It has 10 blocks of 20 forehands
(wristnet's swings: its draw, its motion and its racket knock, called from wristnet, not copied) and, spread at
random between them, 60 planted movements that are not hits: 20 practice swings with no ball (the same swing
draw, no knock), 20 bouts of walking and 20 ball pick-ups. Their sizes (rows A2 to A4) are ASSUMED: no real watch
recording of a player walking or picking up a ball has been seen.

**The mismatch world** (SOFT), registered with the design in a89ce05 before any validate result: the same streams
with knocks of 2.5 to 5 g (ASSUMED) and a slower shape (25 ms rise, 30 ms ring-down) instead of 6 to 10 g and
15/15 ms. It shows how much L2 and L3 rest on the simulator's knock.

**The int8 variant** (`quant.py`, REPORT). The scaling is folded into the ridge weights, the weights are rounded
to int8 with one step for the whole vector, and the biases stay float32.

**Golden vectors** (`golden.py`). `python -m wristlive.golden --out FOLDER` writes two new files: `model.json` (a
model fitted on a MOCK stream) and `golden.json` (a MOCK stretch of samples as float32 bit patterns, every
contact the finder decides on it, and for the first contacts the buffer rows, the fraction, the window, the PPV
counts and the prediction, as float32 bit patterns). The same command gives the same bytes. They are never
committed. A second, deliberately plain implementation (`golden.plain_predict`, scalar loops) must reproduce them
bit for bit, and so must the per-sample finder.

## 3. The checks

Commands, from `services/`:

    python -m wristlive.validate --synthetic                 # seed set 0, the verdict
    python -m wristlive.validate --synthetic --seed-set 1    # every check again on fresh streams
    python -m wristlive.validate --real                      # court sessions with a watch (section 4)

Seed set 0 uses streams 1000 to 1009 and seed set 1 uses streams 1010 to 1019 (row D1). Each set makes 10 MOCK
streams (2000 hits and 600 planted non-hit movements in all), pairs them into 5 train and test pairs, and fits
wristnet's model on each train stream. Every number is MOCK. Both sets exit 0: 7 PASS (0 MARGINAL), 0 FAIL,
27 REPORT, 0 NOT RUN, in 126 s (set 0) and 122 s (set 1) on one thread. MARGINAL would mean a pass within 10% of
its bar.

| Row | What | Bar | Set 0 (MOCK) | Set 1 (MOCK) | Result |
|---|---|---|---|---|---|
| L2 | finder within 10 ms of true contact | >= 95% | 99.15% (1983 of 2000) | 99.35% (1987 of 2000) | PASS |
| L2b | false fires per planted non-hit (ASSUMED) | <= 0.010 | 0 in 600 | 0 in 600 | PASS |
| L1 | float32 streaming = float64 batch | <= 1e-4, 1e-3 | 4.4e-08, worst 6.9e-05 | 4.4e-08, worst 5.9e-05 | PASS |
| L3 | held-out R2 drop, finder vs camera | <= 20% | +14.4% (+0.106 to +0.091) | +16.3% (+0.138 to +0.115) | PASS |
| L4 | weight bytes; multiply-adds (ASSUMED) | 262,144; 2e6 | 173,616 B; 570,186 | 173,616 B; 570,186 | PASS |
| L5 | JSON round trip, bit-identical float32 | True | True (100 windows) | True (100 windows) | PASS |
| L6 | package tests, one thread (wall time) | < 25 s | 15.4 s (54 passed) | 12.5 s (54 passed) | PASS |

L1's values are the median and worst relative difference over 500 windows; L4's budgets are 256 KB and 2,000,000.
The REPORT rows (no bar, no verdict):

| Row | What | Set 0 (MOCK) | Set 1 (MOCK) |
|---|---|---|---|
| L2c | found within 100 ms; error median, 95th pct | 2000 of 2000; +0.23, 2.45 ms | 2000 of 2000; +0.04, 2.36 ms |
| L2d | false fires: practice / walk / pick-up / hit / quiet | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| L1f | windows where a float32 output crossed a bias | 6 of 500; most 1 feature | 5 of 500; most 1 feature |
| L1n | what L1 is checked against | wristnet.predictor | wristnet.predictor |
| L3n | test hits scored of all test hits; planted share | 1000 of 1000; 0.25 | 1000 of 1000; 0.25 |
| L3c | finder timing, wristnet's float64 batch: R2 | +0.091 (drop +14.4%) | +0.115 (drop +16.3%) |
| L3e | added after results: finder error vs roll timing: r; slope | +0.00; +0.000 | +0.01; +0.001 |
| L3d | added after results: camera + random +-2.5 ms: R2 | +0.103 (drop +2.4%) | +0.138 (drop -0.6%) |
| L3f | added after results: camera + finder errors shuffled: R2 | +0.095 (drop +9.9%) | +0.126 (drop +8.8%) |
| L3g | added after results: within 10 ms: R2 camera, finder | +0.103, +0.097 (994 hits) | +0.135, +0.118 (994 hits) |
| L3b | camera hand speed: R2 camera, finder | +0.845, +0.843 (+0.2%) | +0.852, +0.850 (+0.3%) |
| L4a | multiply-adds: window / channels / convolution / ridge | 852 / 129,930 / 429,408 / 9,996 | the same |
| L4b | comparisons / divisions / subtractions; all ops | 585,060 / 19,992 / 9,996; 1,185,234 | the same |
| L4c | bytes: weights / finder / ring buffer / scratch | 160,896 / 12,720 / 3,072 / 40,552 | the same |
| L5b | imported back into wristnet's float64 model, twice | True | True |
| I8 | int8: bytes; R2 float32 to int8; worst change | 50,944 B; +0.101 to +0.076; 7.68 cm | +0.127 to +0.051; 9.80 cm |
| M1 | mismatch (registered): soft knocks within 10 ms | 27.8% (650 of 1000 found) | 24.2% (584 of 1000 found) |
| M1b | mismatch: false fires per planted non-hit | 0 in 300 | 0 in 300 |
| M1d | added after results: soft hits never 2 g sharp | 350 of 1000 | 416 of 1000 |
| M1c | mismatch: R2 camera timing to on-watch path | +0.124 to -0.298 | +0.168 to -0.248 |
| G1 | golden: same bytes twice; plain loops; per-sample finder | True; True; True | True; True; True |
| A1 | hit knock (ASSUMED, wristnet's): height, rise, decay | 6-10 g, 15/15 ms | the same |
| A2 | practice swings (ASSUMED): per stream; knock | 20; 0 g | the same |
| A3 | walking (ASSUMED): cadence, turn, sway, heel knock | 1.6-2.2/s, 1-3 rad/s, 0.2-0.5 g, 1-3 g | the same |
| A4 | pick-up (ASSUMED): turn, spread, tap | 2-5 rad/s, 0.25 s, 1-5 g | the same |
| A5 | Series 4 budgets (ASSUMED) | 256 KB; 2,000,000 | the same |
| D1 | development seeds; validate streams | 900000-900009; 1000-1009 | 900000-900009; 1010-1019 |

The `--real` run in this container: `0 of 0 hits found`, NOT RUN, exit 3 (section 4).

What the rows mean, in plain words:

- **L2 (finder).** On both seed sets the finder found every one of the 2000 MOCK hits within 100 ms, and timed
  99.15% and 99.35% of them within 10 ms, with no fire on any of the 600 planted practice swings, walks or
  pick-ups. **This is favoured by construction**: the timing template is the simulator's own knock shape (A1),
  and the non-hit sizes are ASSUMED (A2 to A4). M1 shows how much rests on that.
- **L1 (float32).** The float32 streaming path, from buffer rows to prediction, matches wristnet's own float64
  batch predictor to a median relative difference of 4.4e-08 on both sets (worst 6.9e-05 and 5.9e-05). The
  reference is wristnet's code (L1n), not a second copy written here. In 6 and 5 of the 500 windows a float32
  output fell on the other side of a bias, moving one feature by 1/n (L1f). That is the step 3 jump above, the
  one place where the two can differ by more than rounding.
- **L3 (timing).** With the finder's timing instead of the camera's, held-out R2 for the planted wall height fell
  from +0.106 to +0.091 (14.4%) on set 0 and from +0.138 to +0.115 (16.3%) on set 1. Both pass the 20% bar.
  wristnet's float64 code at the finder's timing gives the same R2 (L3c), so the fall is about timing, not
  float32. Four rows were added after these results to look for the cause:
  - the finder's errors are not tied to the planted roll timing (L3e: r +0.00 and +0.01);
  - a random +-2.5 ms shift of the camera's timing costs little (L3d: drop +2.4% and -0.6%);
  - the finder's own errors, shuffled among the same hits, cost most of the fall (L3f: drop +9.9% and +8.8%), so
    it is the size of the errors, not which hits get them;
  - keeping only the hits the finder timed within 10 ms (994 of 1000) narrows the gap on set 0 (+0.103 to
    +0.097) but not on set 1 (+0.135 to +0.118).

  So the cause is only partly explained. The R2 being compared is small, and wristnet's own row W3
  (WRISTNET.md) also found its gain sensitive to timing. The camera's hand speed, which the simulator ties to
  the peak turn rate, loses almost nothing (L3b).
- **L4 (budget).** The model's float32 weights and the finder's tables take 173,616 bytes (160,896 model, 12,720
  finder), under the ASSUMED 256 KB. One prediction takes 570,186 multiply-adds, under the ASSUMED 2,000,000. It
  also takes 585,060 comparisons (the strict tests of step 3), 19,992 divisions and 9,996 subtractions: 1,185,234
  operations in all (L4b). These are counted from the model's layout, not timed on a watch. The ring buffer is
  3,072 bytes and a prediction needs 40,552 bytes of scratch (L4c).
- **L5 (model file).** Writing the model to JSON and reading it back gives bit-identical float32 predictions on
  100 windows. **This is true by construction**: each number is written as the shortest decimal that gives back
  its float64 value, so the round trip is lossless. L5b checks the same for the float64 model rebuilt from the
  file. Damaged files are refused in the package tests.
- **I8 (int8, REPORT).** int8 weights take 50,944 bytes, but held-out R2 fell from +0.101 to +0.076 (set 0) and
  from +0.127 to +0.051 (set 1), and one prediction moved by up to 7.68 cm and 9.80 cm.
- **M1 (mismatch world, registered in a89ce05 before any result).** With softer, slower knocks (2.5 to 5 g,
  25 ms rise and 30 ms ring-down, ASSUMED) the finder timed only 27.8% and 24.2% of 1000 test hits within 10 ms.
  350 and 416 of the 1000, as many as it did not find at all, never reach the 2 g sharpness threshold within
  50 ms of contact (M1d, added after results). On the hits it did find, held-out R2 went from +0.124 to -0.298
  and from +0.168 to -0.248 (M1c): worse than predicting the mean. There were still no false fires (M1b).
- **G1 (golden vectors).** The golden command gives the same bytes twice, the plain scalar loops reproduce every
  stored prediction bit for bit, and the per-sample finder decides the same contacts as the batch finder.
- **L6.** The package's 54 tests took 15.4 s and 12.5 s on one thread inside the two runs.

## 4. The pre-registered test on court data (report only, PREDICTED)

- **Hypothesis.** On a real court session with the watch, the finder, run over each whole watch recording (not
  over camera-synced windows), finds the hit table's contacts within the 10 ms of L2, and the on-watch path gives
  the same predictions as wristnet's batch predictor at the camera's timing.
- **Metrics.** "N of M hits found" (a fire within 100 ms of the camera's contact on the watch's clock, M being the
  hits whose contact lies inside a watch recording and outside its gaps); the timing error, finder minus camera
  (median and 95th percentile of its size); fires matched to no hit between the first and last hit; and the
  median difference between the on-watch prediction (finder timing, float32) and wristnet's batch prediction
  (camera timing, float64) of wall height, for a model fitted on that session's own hits (in sample).
- **The bar, stated before any court data.** The spec gives the real run no pass bar, so it prints REPORT rows
  and no verdict. As a reading guide: at least 95% of M found within 10 ms would agree with L2. Under 80% would
  falsify the claim that the MOCK knock stands in for the real one, and the finder's rule would have to be
  settled again on real hits, on a different session from the one it is then tested on. The camera's own
  contact time has its sync uncertainty (sync_unc_ms, in the JSON), so a timing error of a few ms is not all the
  finder's.
- **No verdict without hits.** No data session, or no hit with a watch recording around its contact, prints NOT
  RUN with "0 of 0 hits found" and exits 3. A damaged hit table, sync file or watch file, or a session name
  without the data or pilot role, exits 2. It never exits 0 after comparing nothing.
- **Command**, from `services/`, once the sessions are built:

      python -m wristlive.validate --real --json

  (or `--session 2026-12-05-data1` for one session). It never opens `data/processed/trials/`: every folder and
  file is resolved before it is opened, a session folder must resolve directly inside the resolved sessions
  folder with the data or pilot role, and anything that resolves into a trials folder or a trial session, in any
  letter case, is refused.
- **Today** (8 Dec, in this container) it prints `R1 ... 0 of 0 hits found ... NOT RUN` and exits 3, because no
  court session exists here.

## 5. Limits and assumptions, most serious first

1. **No real data, no watch, no Swift.** Every result above is MOCK. Nothing here has run on a watch, and no Swift
   exists. The streaming code is a reference for a port, not the port.
2. **The finder rests on the simulator's knock.** Its timing template is the planted knock's own shape, so L2 is
   favoured by construction. With softer, slower knocks (M1, registered before any result) it found far fewer
   hits within 10 ms, and the on-watch path's R2 collapsed (M1c). M1d shows why: many soft knocks never reach the
   2 g sharpness threshold. A real racket's knock at the wrist, at 100 samples a second, has not been measured.
   The court test in section 4 is the check.
3. **The predictor is sensitive to small timing errors, and the cause of L3's fall is only partly explained.**
   The finder's timing error was a couple of milliseconds at the 95th percentile (L2c), yet held-out R2 fell by
   14.4% and 16.3% (L3). The fall is not float32 (L3c). It is not tied to the planted roll timing (L3e). A random
   +-2.5 ms shift costs little (L3d), while the finder's own errors shuffled among the hits cost most of it (L3f).
   So the spread of the finder's errors matters, not which hits get them; which part of that spread does the harm
   is not settled, because keeping only the hits timed within 10 ms helps on one seed set and not the other
   (L3g). The R2 itself is small, and the wall-height link to roll timing is wristnet's planted, ASSUMED world.
   The camera's hand speed loses almost nothing (L3b).
4. **The non-hit movements are ASSUMED** (rows A2 to A4). The zero false fires rest on them: a pick-up that turns
   the wrist faster than 8 rad/s while tapping something harder than 2 g of sharpness would fire. No real
   recording of walking or picking up a ball has been seen.
5. **The Series 4 budgets are ASSUMED** (plan.py says what they rest on). The counts are worked out from the
   model's layout, not timed. Comparisons are not multiply-adds and are printed beside them (L4b).
6. **The buffer treats samples as evenly spaced at 100 a second.** Offline, `wrist/load.py` resamples the watch's
   jittered time stamps to an even grid; on the watch, the port would have to do the same, or accept the jitter.
   The live loop does not yet refuse a window that spans a gap in the samples; `--real` drops fires in gaps.
7. **int8 loses a lot** (row I8): one step for the whole weight vector is too coarse here.
8. **The real-session reader is tested only on MOCK sessions written to a temporary folder.** On real data the
   predictions are compared in sample (the model is fitted on the same session's hits).
9. **It calls three private wristnet functions** (`_draw_swing`, `_HitMotion`, `_watch_signals`) to make the
   swings, so a change inside wristnet's simulator changes these worlds.
10. **Not built.** Swift, the watch app, gap handling in the live loop, quantised biases, and any battery or
    timing measurement on a watch.
