# wristlive: the camera-taught wrist model, made ready to run on the watch

Report only. Nothing in Ghost's coach, trial runner, measuring code, trial model or apps imports this package, and
there is no Swift and no app change in it. **Nothing here has run on a watch.** Every result below was printed by
`python -m wristlive.validate`, and every one of them is MOCK (simulated), because no court session with a watch
exists in this container. Planted sizes that no recording has measured are marked ASSUMED.

**Read this first: how much of it rests on the simulator.**

- **L2 is favoured by construction.** The finder timed 99.15% and 99.35% of MOCK hits within 10 ms, but its timing
  template is the planted knock's own shape.
- **L2b holds by construction.** No false fire in 600 planted non-hits, because the planted walks and pick-ups
  turn the wrist at about 3 and 5 rad/s at most (ASSUMED), far under the finder's 8 rad/s gate, and practice
  swings carry no knock (row L2e prints the largest values).
- **With softer, slower knocks it fails.** In the registered soft-knock world the finder timed only 27.8% and
  24.2% of hits within 10 ms (M1), and the on-watch R2 went negative (M1c: +0.124 to -0.298, +0.168 to -0.248).
- **L3 is undecided at this sample size.** It passes as point values (+14.4% and +16.3% against a 20% bar), but
  its block-bootstrap 95% interval spans the bar on both seed sets (L3i: +3.3% to +44.6% on set 0, +8.6% to
  +34.8% on set 1). The registered verdict stays PASS; it is not a decided result.
- **The court test carries an offset by definition** (section 4).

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
a89ce05.** git shows that commit; it cannot show what I ran before it. Since the review, `python -m
wristlive.devseeds` re-runs that scoring. On this machine it prints (these numbers come from devseeds, not
validate): MAIN 2000 of 2000 found, 99.05% within 10 ms, 0 spare fires; SOFT 1272 of 2000 found, 27.35% within
10 ms, 0 spare fires.

**The finder's float32 order** is written in finder.py's docstring, as stream.py's is for the predictor (added
after the review; the code did not change). For each of the 61 shifts and each axis, the four projections are
summed over the 13 samples in order, each sample's fit is summed over the four columns in order, and the squared
residuals are added axis by axis and sample by sample, with no fused multiply-add. The smallest residual wins;
on an exact tie, the earliest shift.

**The template knows the simulator's own knock shape, so L2 is favoured by construction.** The registered mismatch
world (row M1) shows what happens when the real knock is softer and slower. **L2b holds by construction too**:
the planted walks and pick-ups never reach the 8 rad/s turn gate (L2e: at most 3.04 and 5.00 rad/s on set 0),
whatever their knocks, and practice swings never reach 2 g of sharpness (L2e: 1.20 g), because they carry no knock.

**The MOCK streams** (`worlds.py`). A stream is one continuous watch recording at 100 samples a second, with
jittered time stamps resampled to an even grid as `wrist/load.py` does. It has 10 blocks of 20 forehands
(wristnet's swings: its draw, its motion and its racket knock, called from wristnet, not copied) and, spread at
random between them, 60 planted movements that are not hits: 20 practice swings with no ball (the same swing
draw, no knock), 20 bouts of walking and 20 ball pick-ups. Their sizes (rows A2 to A4) are ASSUMED, with no
source: no real watch recording of a player walking or picking up a ball has been seen. The knock (A1) is
wristnet's and sync/synth.py's, also ASSUMED with no source, and since the review it is read from wristnet's own
constants; a package test pins a hash of one small MOCK stream, so a change inside wristnet fails a test instead of
moving these numbers silently. **Squash movements that are not planted**, though they give a sharp knock with a
fast wrist: bouncing the ball on the strings, a wrist flick to scoop the ball up, the racket hitting the floor or
the wall in a lunge, and other strokes.

**The mismatch world** (SOFT), registered with the design in a89ce05 before any validate result: the same streams
with knocks of 2.5 to 5 g (ASSUMED) and a slower shape (25 ms rise, 30 ms ring-down) instead of 6 to 10 g and
15/15 ms. It shows how much L2 and L3 rest on the simulator's knock.

**The int8 variant** (`quant.py`, REPORT). The scaling is folded into the ridge weights, the weights are rounded
to int8 with one step for the whole vector, and the biases stay float32. About half of its apparent saving is the
folding alone: folded with float32 weights the model takes 80,928 bytes (I8b), against 50,944 for int8 and
160,896 unfolded.

**Gaps and uneven time stamps, the rule for a port** (added after the review). The buffer assumes one sample every
10 ms. The watch's stamps jitter, and samples can drop. The live loop (`stream.Live`) takes each sample's time
stamp: a step longer than 15 ms (1.5 samples) marks a gap, and a contact whose 72 window rows span a gap gets no
prediction (it is listed as refused, never guessed). Jitter under 15 ms is taken as even spacing. The other choice,
resampling to an even grid as `wrist/load.py` does offline, is left to the port. `--real` reads the resampled
grid and leaves out any hit or fire whose window (0.5 s before, 0.2 s after) touches a gap.

**Golden vectors** (`golden.py`). `python -m wristlive.golden --out FOLDER` writes two new files: `model.json` (a
model fitted on a MOCK stream) and `golden.json` (a MOCK stretch of samples as float32 bit patterns, every
contact the finder decides on it, and for the first contacts the buffer rows, the fraction, the window, the PPV
counts and the prediction, as float32 bit patterns). The same command gives the same bytes on the same machine
and numpy build; elsewhere the finder's basis (numpy's QR) and the ridge solve (the BLAS) can differ in the last
bit, so a port checks against the files it is given, not against a rebuild. They are never committed. A second,
deliberately plain implementation (`golden.plain_predict`, scalar loops) must reproduce every vector bit for bit
(G1 checks every one since the review), and so must the per-sample finder.

## 3. The checks

Commands, from `services/`:

    python -m wristlive.validate --synthetic                 # seed set 0, the verdict
    python -m wristlive.validate --synthetic --seed-set 1    # every check again on fresh streams
    python -m wristlive.validate --real                      # court sessions with a watch (section 4)
    python -m wristlive.devseeds                             # the finder's scoring on its development seeds

Seed set 0 uses streams 1000 to 1009 and seed set 1 uses streams 1010 to 1019 (row D1). Each set makes 10 MOCK
streams (2000 hits and 600 planted non-hit movements in all), pairs them into 5 train and test pairs, and fits
wristnet's model on each train stream. Every number is MOCK. After the review fixes (run on bed9201) both sets
exit 0: 7 PASS (0 MARGINAL), 0 FAIL, 32 REPORT, 0 NOT RUN, in 122 s (set 0) and 119 s (set 1) on one thread. Every
registered row printed the same value as before the review; only the five rows marked "added after the review"
are new. MARGINAL, as validate's header prints it: a pass within 10% of its bar, that is, for an at-most bar a
value of at least 0.9 times the bar, and for a share bar a miss of at least 90% of the allowed miss (for L2's 95%,
a pass below 95.5%).

| Row | What | Bar | Set 0 (MOCK) | Set 1 (MOCK) | Result |
|---|---|---|---|---|---|
| L2 | within 10 ms (by construction: template) | >= 95% | 99.15% (1983 of 2000) | 99.35% (1987 of 2000) | PASS |
| L2b | false fires per non-hit (by construction) | <= 0.010 | 0 in 600 | 0 in 600 | PASS |
| L1 | float32 streaming = float64 batch | <= 1e-4, 1e-3 | 4.4e-08, worst 6.9e-05 | 4.4e-08, worst 5.9e-05 | PASS |
| L3 | held-out R2 drop, finder vs camera | <= 20% | +14.4% (+0.106 to +0.091) | +16.3% (+0.138 to +0.115) | PASS |
| L4 | weight bytes; multiply-adds (ASSUMED) | 262,144; 2e6 | 173,616 B; 570,186 | 173,616 B; 570,186 | PASS |
| L5 | JSON round trip, bit-identical float32 | True | True (100 windows) | True (100 windows) | PASS |
| L6 | package tests, one thread (wall time) | < 25 s | 11.4 s (72 passed) | 11.6 s (72 passed) | PASS |

L1's values are the median and worst relative difference over 500 windows; L4's budgets are 256 KB and 2,000,000.
The REPORT rows (no bar, no verdict):

| Row | What | Set 0 (MOCK) | Set 1 (MOCK) |
|---|---|---|---|
| L2c | found within 100 ms; error median, 95th pct | 2000 of 2000; +0.23, 2.45 ms | 2000 of 2000; +0.04, 2.36 ms |
| L2d | false fires: practice / walk / pick-up / hit / quiet | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| L2e | added after the review: largest turn, sharpness: walk | 3.04 rad/s, 3.78 g | 3.03 rad/s, 3.85 g |
| L2e | the same: pick-up / practice swing | 5.00, 6.01 / 27.77, 1.20 | 5.01, 6.24 / 26.91, 1.28 |
| L2s | added after the review: sync knock time - contact | +5.6 ms | +4.9 ms |
| L2s | the same: within 10 ms of contact + it; less median | 99.2%; 99.2% (2000 hits) | 99.4%; 99.4% (2000 hits) |
| L2t | added after the review: vs each knock's own time | 71.2%, 75.2%; sd 10.4 ms | 70.0%, 73.2%; sd 10.6 ms |
| L1f | windows where a float32 output crossed a bias | 6 of 500; most 1 feature | 5 of 500; most 1 feature |
| L1n | what L1 is checked against | wristnet.predictor | wristnet.predictor |
| L3n | test hits scored of all test hits; planted share | 1000 of 1000; 0.25 | 1000 of 1000; 0.25 |
| L3c | finder timing, wristnet's float64 batch: R2 | +0.091 (drop +14.4%) | +0.115 (drop +16.3%) |
| L3e | added after results: finder error vs roll timing: r; slope | +0.00; +0.000 | +0.01; +0.001 |
| L3d | added after results: camera + random +-2.5 ms: R2 | +0.103 (drop +2.4%) | +0.138 (drop -0.6%) |
| L3f | added after results: camera + finder errors shuffled: R2 | +0.095 (drop +9.9%) | +0.126 (drop +8.8%) |
| L3g | added after results: within 10 ms: R2 camera, finder | +0.103, +0.097 (994 hits) | +0.135, +0.118 (994 hits) |
| L3i | added after the review: L3 drop, 95% interval; over 20% | +3.3% to +44.6%; 27% | +8.6% to +34.8%; 29% |
| L3b | camera hand speed: R2 camera, finder | +0.845, +0.843 (+0.2%) | +0.852, +0.850 (+0.3%) |
| L4a | multiply-adds: window / channels / convolution / ridge | 852 / 129,930 / 429,408 / 9,996 | the same |
| L4b | comparisons / divisions / subtractions; all ops | 585,060 / 19,992 / 9,996; 1,185,234 | the same |
| L4c | bytes: weights / finder / ring buffer / scratch | 160,896 / 12,720 / 3,072 / 40,552 | the same |
| L5b | imported back into wristnet's float64 model, twice | True | True |
| I8 | int8: bytes; R2 float32 to int8; worst change | 50,944 B; +0.101 to +0.076; 7.68 cm | +0.127 to +0.051; 9.80 cm |
| I8b | added after the review: folded float32 bytes | 80,928 B (5 pairs) | 80,928 B (5 pairs) |
| M1 | mismatch (registered): soft knocks within 10 ms | 27.8% (650 of 1000 found) | 24.2% (584 of 1000 found) |
| M1b | mismatch: false fires per planted non-hit | 0 in 300 | 0 in 300 |
| M1d | added after results: soft hits never 2 g sharp | 350 of 1000 | 416 of 1000 |
| M1c | mismatch: R2 camera timing to on-watch path | +0.124 to -0.298 | +0.168 to -0.248 |
| G1 | golden: same bytes (this machine); all 4 plain; finder | True; True; True | True; True; True |
| A1 | knock (ASSUMED, no source): height, rise, decay | 6-10 g, 15/15 ms | the same |
| A2 | practice swings (ASSUMED, no source): per stream; knock | 20; 0 g | the same |
| A3 | walking (ASSUMED, no source): cadence, turn, sway, heel | 1.6-2.2/s, 1-3 rad/s, 0.2-0.5 g, 1-3 g | the same |
| A4 | pick-up (ASSUMED, no source): turn, spread, tap | 2-5 rad/s, 0.25 s, 1-5 g | the same |
| A5 | Series 4 budgets (ASSUMED) | 256 KB; 2,000,000 | the same |
| D1 | development seeds; validate streams | 900000-900009; 1000-1009 | 900000-900009; 1010-1019 |

The `--real` run in this container: `0 of 0 hits found`, NOT RUN, exit 3 (section 4).

What the rows mean, in plain words:

- **L2 (finder).** On both seed sets the finder found every one of the 2000 MOCK hits within 100 ms, and timed
  99.15% and 99.35% of them within 10 ms, with no fire on any of the 600 planted practice swings, walks or
  pick-ups. **L2 is favoured by construction**: the timing template is the simulator's own knock shape (A1).
  **L2b holds by construction**: the largest turn rate in any planted walk or pick-up was 3.04 and 5.00 rad/s on
  set 0 (3.03 and 5.01 on set 1), under the 8 rad/s gate whatever the knock, and practice swings never reached
  2 g of sharpness (1.20 and 1.28 g) because they carry no knock (L2e). M1 shows how much rests on the knock.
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
    +0.097) but not on set 1 (+0.135 to +0.118);
  - added after the review: drawing the 50 test blocks with replacement (2000 draws), the drop's 95% interval is
    +3.3% to +44.6% on set 0 and +8.6% to +34.8% on set 1, and 27% and 29% of draws are over the 20% bar (L3i).

  **L3 passes as point values, but it is undecided at this sample size**: the interval spans the bar on both seed
  sets. The registered PASS stands as printed.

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
  from +0.127 to +0.051 (set 1), and one prediction moved by up to 7.68 cm and 9.80 cm. I8's R2 is the mean of
  the 5 pairs' R2, while L3's is pooled over all test hits, so the two are not on the same footing. With the
  scaling folded in and float32 weights the model takes 80,928 bytes (I8b), so about half of int8's apparent
  saving over the 160,896 unfolded bytes is the folding.
- **M1 (mismatch world, registered in a89ce05 before any result).** With softer, slower knocks (2.5 to 5 g,
  25 ms rise and 30 ms ring-down, ASSUMED) the finder timed only 27.8% and 24.2% of 1000 test hits within 10 ms.
  350 and 416 of the 1000, as many as it did not find at all, never reach the 2 g sharpness threshold within
  50 ms of contact (M1d, added after results). On the hits it did find, held-out R2 went from +0.124 to -0.298
  and from +0.168 to -0.248 (M1c): worse than predicting the mean. There were still no false fires (M1b).
- **G1 (golden vectors).** The golden command gives the same bytes twice on this machine, the plain scalar loops
  reproduce all 4 stored vectors bit for bit (every vector is checked since the review; before, only the first),
  and the per-sample finder decides the same contacts as the batch finder.
- **L2s and L2t (added after the review, MOCK): what a court test would compare against.** sync times each watch
  knock where its rise crosses half its height. On MOCK streams that time is +5.6 ms (set 0) and +4.9 ms (set 1)
  after true contact, as a median. A court session's contact on the watch clock is the camera's contact carried
  through a clock line fitted to those knock times, so it sits about that offset from true contact. Against true
  contact plus the offset, the finder lands within 10 ms on 99.2% and 99.4% of hits, raw and with the median
  error removed alike (L2s). Against each knock's own sync time instead (no line), only 71.2% and 70.0% raw, and
  75.2% and 73.2% with the median removed (L2t), because the half-height time itself scatters around contact (sd
  10.4 and 10.6 ms). The hit table uses the line, not each knock's time, but the line is only as good as its
  pairs. The camera's own timing error of contact is left out of both rows.
- **L6.** The package's 72 tests took 11.4 s and 11.6 s on one thread inside the two runs.

## 4. The pre-registered test on court data (report only, PREDICTED)

**Registered on 8 Dec 2026, after the independent review and before any of aryan's court data is read.** It
replaces the version in 5dee452, which read the raw share against the reading guide below.

- **What a court session's contact is on the watch clock.** The hit table's contact time (camera and sound),
  less the sound's travel time, carried through the clock line that sync fitted between the phone's sharp sounds
  and the watch's own knocks (`measure/watch.py` `clock_fit_from_sync`). sync times each watch knock where its
  rise crosses half its height (`sync/watch.py`), and the line's intercept is a robust median
  (`sync/clocks.py`). The finder times the start of the knock. **So a constant offset between the finder and the
  hit table's contact is expected and says nothing about the finder**: on MOCK streams sync's half-height time
  is +5.6 ms and +4.9 ms after true contact (median, L2s), and it depends on the knock's shape.
- **The agreement is partly by construction.** The clock was fitted to the same watch knocks the finder times. A
  good match shows that the finder and sync see the same knocks in the same place, not that either one is right
  about the instant of contact.
- **Hypothesis.** On a real court session with the watch, the finder, run over each whole watch recording (not
  over camera-synced windows), finds the hit table's contacts, and once the median offset is removed it times
  them within 10 ms as in L2. The on-watch path gives the same predictions as wristnet's batch predictor at the
  camera's timing.
- **Metrics.** "N of M hits found" (a fire within 100 ms of the hit table's contact on the watch's clock, M being
  the hits whose window lies inside a watch recording and touches no gap); the timing error, finder minus hit
  table: its median (the offset) and the 95th percentile of its size (R2); **the share within 10 ms of the error
  minus its median, the registered measure**, printed beside the raw share and the median (R2b); fires matched to
  no hit between the first and last hit (R3); and the median difference between the on-watch prediction (finder
  timing, float32) and wristnet's batch prediction (camera timing, float64) of wall height, for a model fitted on
  that session's own hits, in sample (R4).
- **The reading guide, on the offset-removed share** (no pass bar: REPORT rows, no verdict). At least 95% would
  agree with L2. Under 80% would falsify the claim that the MOCK knock stands in for the real one, and the
  finder's rule would have to be settled again on real hits, on a different session from the one it is then
  tested on. On MOCK streams, with the clock line modelled as true contact plus sync's median offset, the
  offset-removed share is 99.2% and 99.4% (L2s), so the guide does not misread a perfect finder there. It would if
  the finder were compared with each knock's own sync time (L2t: 75.2% and 73.2%), because that time scatters by
  about 10 ms around contact. A clock line fitted on few knocks carries some of that scatter into its intercept
  and drift, and the camera's own contact time has its sync uncertainty (sync_unc_ms, in the JSON): a few ms of
  the error are not the finder's.
- **No verdict without hits.** No data session, or no hit with a usable watch window, prints NOT RUN with "0 of
  0 hits found" and exits 3. A damaged hit table, sync file (including a `source` that is not an object) or
  watch file, a session name without the data or pilot role, or a `--sessions-dir` or `--raw-dir` that is given
  but missing, exits 2 and prints "0 of 0 hits found or compared". It never exits 0 after comparing nothing. With
  M above 0 and no fire found, it exits 0 with "0 of M hits found": a real result for the finder, though no
  prediction is then compared.
- **Which finder.** `--real` runs the batch finder (`finder.find`) over each whole recording, not the
  sample-by-sample loop (`stream.Live`); the package tests check that the two decide the same contacts on MOCK
  streams.
- **Left out, with a reason in the JSON:** hits with no contact time or no clock fit, a watch file whose rate is
  not 100 Hz (the finder and the buffer assume 10 ms a sample), and hits and fires whose window (0.5 s before,
  0.2 s after) touches a gap in the watch samples.
- **Labels.** Every row says PREDICTED on real data, and MOCK (top level, every row, and the printed text) when
  any input is MOCK.
- **Command**, from `services/`, once the sessions are built:

      python -m wristlive.validate --real --json

  (or `--session 2026-12-05-data1` for one session). It never opens `data/processed/trials/`: every folder and
  file is resolved before it is opened; a session folder must resolve directly inside the resolved sessions
  folder with the data or pilot role and must not itself be a link; a watch export folder is walked, links not
  followed, before the wrist loader reads anything in it, and any link inside it, anything that resolves outside
  it, or anything in a trials folder or a trial session's folder, in any letter case, is refused (exit 2).
- **Today** (8 Dec, in this container) it prints `R1 ... 0 of 0 hits found ... NOT RUN` and exits 3, because no
  court session exists here.

## 5. Limits and assumptions, most serious first

1. **No real data, no watch, no Swift.** Every result above is MOCK. Nothing here has run on a watch, and no Swift
   exists. The streaming code is a reference for a port, not the port.
2. **The finder rests on the simulator's knock.** Its timing template is the planted knock's own shape, so L2 is
   favoured by construction. With softer, slower knocks (M1, registered before any result) it found far fewer
   hits within 10 ms, and the on-watch path's R2 collapsed (M1c). M1d shows why: many soft knocks never reach the
   2 g sharpness threshold. A real racket's knock at the wrist, at 100 samples a second, has not been measured.
   The court test in section 4 is the check, and it is partly by construction, because sync's clock was fitted to
   the same watch knocks.
3. **The predictor is sensitive to small timing errors, and the cause of L3's fall is only partly explained.**
   The finder's timing error was a couple of milliseconds at the 95th percentile (L2c), yet held-out R2 fell by
   14.4% and 16.3% (L3). The fall is not float32 (L3c). It is not tied to the planted roll timing (L3e). A random
   +-2.5 ms shift costs little (L3d), while the finder's own errors shuffled among the hits cost most of it (L3f).
   So the spread of the finder's errors matters, not which hits get them; which part of that spread does the harm
   is not settled, because keeping only the hits timed within 10 ms helps on one seed set and not the other
   (L3g). The R2 itself is small, and the wall-height link to roll timing is wristnet's planted, ASSUMED world.
   The camera's hand speed loses almost nothing (L3b). And L3 itself is undecided at this sample size: its
   block-bootstrap interval spans the 20% bar on both seed sets (L3i).
4. **The zero false fires hold by construction, on ASSUMED movements** (rows A2 to A4, no source). No planted walk
   or pick-up reaches the 8 rad/s turn gate (L2e), so L2b could not fail. A pick-up that turns the wrist faster
   than 8 rad/s while tapping something harder than 2 g of sharpness would fire. The squash movements most likely
   to do that are not planted: bouncing the ball on the strings, a wrist flick to scoop the ball up, the racket
   hitting the floor or the wall, and other strokes. No real recording of these has been seen.
5. **The Series 4 budgets are ASSUMED** (plan.py says what they rest on). The counts are worked out from the
   model's layout, not timed. Comparisons are not multiply-adds and are printed beside them (L4b).
6. **The buffer treats samples as evenly spaced at 100 a second.** Offline, `wrist/load.py` resamples the watch's
   jittered time stamps to an even grid. On the watch, the live loop refuses a window that spans a step of more
   than 15 ms between time stamps (added after the review), and takes smaller jitter as even spacing; a port may
   resample instead. How much jitter under 15 ms moves a prediction has not been measured here. `--real` leaves
   out hits and fires whose window touches a gap, and watch files not at 100 Hz.
7. **int8 loses a lot** (row I8): one step for the whole weight vector is too coarse here.
8. **The real-session reader is tested only on MOCK sessions written to a temporary folder**, including the guard
   cases the review found (a CSV in the watch export linked into trials, a linked session folder, a sync `source`
   that is not an object, missing folders, a watch file at 50 Hz, a broken session.yaml). The guards are tested on
   Linux only, not on the case-insensitive disk of aryan's Mac. On real data the predictions are compared in
   sample (the model is fitted on the same session's hits).
9. **It calls three private wristnet functions** (`_draw_swing`, `_HitMotion`, `_watch_signals`) to make the
   swings, so a change inside wristnet's simulator changes these worlds. Since the review a package test pins a
   hash of one small MOCK stream and the knock read from wristnet, so such a change fails a test.
10. **Not built.** Swift, the watch app, resampling on the watch, quantised biases, and any battery or timing
    measurement on a watch.
