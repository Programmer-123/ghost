# balltrack: a small learned ball finder for the front wall

**The learned finder works on its own renderer only, so far.** It passes B1 to B4 on the simulated world it was
built in. On the mismatch world (a fainter ball, longer exposure, more noise; fixed before any validate-seed result,
also scored on development seeds while building) it is within 3 px on 24.3% / 36.6% of visible frames (seed sets
0 / 1) and finds an impact on 4 of 22 / 7 of 26 clips. On the same frames wall_point.py's darkest candidate keeps
73.0% / 59.9%, and its turn fit finds 19 of 22 / 17 of 26.

Report only. Nothing in Ghost's coach, trial runner, measuring code, model or web app imports this package, and
nothing it prints changes a hit table. Every number below was printed by `python -m balltrack.validate`, except
pytest's own test time, which pytest prints. Numbers from simulated clips are MOCK. Sizes planted in the simulation,
which nobody measured, are marked ASSUMED. No data session with hand clicks exists on the machine this was built
on, so the court test in section 4 has not been run: `--real` prints NOT RUN and exits 3.

## 1. What it is

measure/wall_point.py finds the ball at the front wall with a hand-written detector: a background, dark blobs of a
ball's size, tracks, and a two-sided turn fit. This package builds a small learned detector instead (boosted trees
on the features of candidate spots) and compares the two on the same frames, through wall_point.py's own link and
turn fit. It sits in the measuring step of Ghost's loop, next to wall_point.py, but only as a report. On real
frames, the court test adds aryan's own hand clicks on /ghost/fix to the MOCK training rows, but they are a small
share of the rows, with no extra weight, and the calibration stays MOCK. So it mostly tests the MOCK-trained finder on
real frames. Its outputs there are PREDICTED.

## 2. How it works

### The MOCK renderer (`balltrack/render.py`)

A pinhole camera stands behind the player, 8.8 to 9.5 m from the front wall, with a 1080p phone's focal length
(1386 px, ASSUMED). Only a 160 x 128 px crop of the full-scale frame is drawn, around the wall region where the
ball strikes, to keep the build lean. The crop's corner is placed at random, so the impact is not at a fixed spot.
A clip is the 41 frames that wall_point.py reads: 20 either side of the frame nearest the wall sound's moment.

The ball (40 mm) strikes a point on the forehand half of the wall (3.8 to 5.9 m from the left wall, 0.7 to 2.6 m high)
at 15 to 50 m/s and comes back keeping 0.25 to 0.45 of its speed into the wall and 0.6 to 0.85 of its speed along it,
under gravity. Each frame averages the ball over its exposure (motion blur), then adds a lens blur, red lines, still
ball marks, short-lived dark distractor spots, a capsule player with a racket (ring and shaft) crossing the crop in 60%
of clips, 100 Hz flicker with rolling bands, and sensor noise, and rounds to 8 bits. 20% of clips have no ball. The wall
sound's moment is the true impact plus a normal error of sd 0.5 frame. All planted sizes are printed at the top of every
`--synthetic` run, marked ASSUMED. Frames are made in memory; nothing is read from or written to a file.

The truth of each frame is the ball centre's projection at the middle of the exposure. A frame is VISIBLE when at
least 0.6 of the ball's disc is in view and its centre is in the crop, ABSENT (ball-free) when under 0.05 is in
view or the clip has no ball, and PARTIAL otherwise.

### Spots and features (`balltrack/features.py`)

For one window of frames F_k:

- background B: each pixel's 90th percentile over the window. A median fails here: seen from behind, the ball's
  image near the wall moves a pixel or two a frame, so it can sit on one pixel for half the window.
- darkness D_k = B - F_k / g_k, where g_k is the frame's median ratio to B (flicker).
- spots: local maxima of the difference of Gaussians DoG_k = G(s1) * D_k - G(s2) * D_k, with s1 = d / 2.8 and
  s2 = 2 s1 (d the ball's diameter in pixels), above 3 robust noise sds and 2 grey levels, at most 30 a frame.
- position: the DoG-weighted centre of the pixels above half the spot's peak that are joined to it, within one
  ball of it, so a ball beside the player or a line is not pulled towards it.
- features (74 a spot): the DoG and smoothed darkness in grey and in noise sds; darkness on a ring at 1.5 balls;
  the share of a 4-ball box that is also dark; the blob's area and elongation; its distance to a dark region far
  bigger than a ball (the player or racket, using wall_point.py's own size limits of 12 discs and 6 balls long);
  background brightness and edge strength; frame differences and the strongest spot nearby 1, 2 and 4 frames
  before and after; and a 7 x 7 patch of smoothed darkness divided by its peak.

### The detector (`balltrack/detector.py`)

Training labels come from the truth: a spot within 2 px of a ball in view is the ball, a spot more than 4 px away
(or on a ball-free frame) is not, and spots in between are left out. The model is scikit-learn's
HistGradientBoostingClassifier (150 trees of at most 15 leaves, fixed settings). It has no n_jobs setting and runs
on OpenMP threads, so since the review fitting and scoring run inside threadpoolctl's limit of one thread.

Each frame's answer is its spot with the highest tree score s. On separate calibration clips an isotonic
regression maps s to the share of frames whose best spot is right (a ball in view and the spot within 3 px). That
map is the confidence c(s). A frame with c(s) below 0.5, or with no spot, says "not found".

The model is small and is trained again every time it is needed (each test run and each validate run). It is
never written to a file.

### The comparison (`balltrack/compare.py`)

The same frames go through wall_point.py's own code: `candidates` (its background, darkness and blob rules, the
whole crop as the wall mask), `link` (with measure_clip's own step limit) and `best_turn`. The turn fit models
the ball's image near the wall as x(tau) = (p0 + v tau) / (1 + w tau), tau = t - t0, one such path before the
impact and one after, sharing p0. It is called as measure_clip's pass 2 calls it: around the wall sound's moment,
with the sound as a one-frame prior. A clip has one hit, so by wall_point.py's own rule (3 clear turns needed) the
clip's offset is 0. The learned finder's finds (one a frame, confidence in place of darkness) go through the same
link and turn fit. The found pixel p0 is mapped to the wall by the synthetic camera itself.

Not called: measure_clip's last checks on a found point (the far-turn refusal, and the off-the-wall and
uncertainty limits), which need a session's wall mapping. The wall mapping's own error is not in these numbers.

### Splits and seeds

A clip's side (train, calibrate, test, mismatch) comes from its seed's place, fixed before any result, so no
frame of a clip is ever on two sides. Validate uses 96 training, 32 calibration and 60 test clips of the verdict
world, and 40 test clips of the mismatch world. Seed set k uses seed base 20261208 with k. Development used seed
base 777 only, and the tests use base 4242, so no clip is shared between the three.

## 3. The checks

How each bar is read is fixed in the code (the validate.py docstring) and was committed in da38079, before the
first validate run (see "What git shows" in section 5).

| Bar | Spec bar | Set 0 (MOCK) | Set 1 (MOCK) | Mismatch world, set 0 / set 1 |
|---|---|---|---|---|
| B1 visible, within 3 px | at least 90% | 91.3%, PASS, MARGINAL | 90.4%, PASS, MARGINAL | M1: 24.3% / 36.6% |
| B2 ball-free, false find | below 2% | 1.97%, PASS, MARGINAL | 1.23%, PASS | M2: 0.14% / 1.08% |
| B3 impact error, turn in view | at most 5 cm | 0.15 cm, PASS | 0.13 cm, PASS | M3: infinite / infinite |
| B4 finds at 90%+, within 3 px | at least 85% | 99.8%, PASS | 99.5%, PASS | M4: 100.0% / 100.0% |
| B5 test time, one thread | under 25 s, no model file | proxy 7.9 s, PASS | proxy 8.0 s, PASS | pytest: 16.07 s |

The counts behind the table:

- B1: 1369 of 1499 and 1058 of 1170. M1: 206 of 849 and 382 of 1044.
- B2: 17 of 861 and 15 of 1222. M2: 1 of 738 and 6 of 555.
- B3: 0.15 cm over 33 clips (29 found) and 0.13 cm over 25 clips (23 found). M3: a point found on 4 of 22 and 7
  of 26 clips, so more than half failed and the median is infinite.
- B4: 1296 of 1299 and 996 of 1001. M4: 59 of 59 and 83 of 83.

A PASS on B1 to B4 means that the pipeline works on the renderer it was built on. It does not mean that it finds
squash balls. Since the review, each B1 to B4 row in validate's output quotes its M row.

B5's time is validate's proxy: the tests' main pipeline (render, train, calibrate, score at the tests' sizes). It is
a lower bound on the tests' own time, since pytest also runs the court-path tests and the rest. pytest's own time
for the package tests, on one thread on this machine at load average about 2.0 (TIMING, printed by pytest), was
16.07 s for 47 tests at commit b2d1980. The reviewer saw 35.8 s at load about 2.5, at commit cf00811, before the
tests were sped up (the court-path tests now reuse the session's MOCK rows, and each frame is padded once). A busier
machine may still bring it near the bar. The bar and its reading are as registered.

Summary lines, at commit b2d1980: set 0 "5 PASS, 0 FAIL, 11 REPORT; MARGINAL: B1, B2 in 68 s; exit 0"; set 1 "5
PASS, 0 FAIL, 11 REPORT; MARGINAL: B1 in 68 s; exit 0". `--synthetic` fits in COMMON.md's 4 minutes on one thread.

How to read them:

- **B1 and B2 pass narrowly.** B1 is MARGINAL on both seed sets, and B2 is 1.97% against a bar of 2% on set 0. MARGINAL
  means, as coded: a share that must reach its bar and is at or above it by less than the smaller of 10% of the bar and
  half the room left to 100%; or a value that must stay below its bar and is within 10% of it. They are not robust
  passes. The split row D1 shows where the misses are: on set 0, B1 is 87.1% with the player and racket in the crop and
  97.1% without; every false find of B2 (17 of 642 ball-free frames, 2.65%) is in a clip with the player. On set 1, B1
  is 90.1% with the player and 90.8% without.
- **The ball itself is easy.** The planted ball contrast over noise sd is 9.0 / 14.9 / 21.4 (10th / 50th / 90th
  percentile, set 0, ASSUMED). A clean, fully visible ball is easy by construction. On set 0 most misses are in
  clips with the player and racket (row D1); on set 1 the split is even, so other parts of the scene (the red
  lines, the distractor spots, a ball partly hidden) also cost finds. No printed row splits those further.
- **B3 is easy by construction where the turn is seen.** The renderer's flight is the turn fit's own model (a
  straight path at a steady speed, but for gravity), so a found point is about 0.15 cm off. The scale is 0.668 cm
  per pixel at the wall (set 0, ASSUMED from the synthetic camera), with the ball 6.04 px across. B3 says nothing
  about real flights, real blur or a real wall mapping.
- **B3's reading.** B3 counts held-out clips whose turn is in view (from the truth only: the ball VISIBLE on at
  least 3 frames each side of the impact within 6 frames, as many as the turn fit needs), with a clip where no
  point is found counted as infinite. This reading was chosen during development, after DEV-seed runs showed the
  player hiding the ball at the impact in many clips, and before any validate run. Row B3a gives the reading over
  every clip with a ball, the turn in view or not: 0.20 cm over 52 clips (set 0; 19 of them without the turn in
  view) and 0.20 cm over 41 clips (set 1; 16 without), so the verdict would be the same either way.
- **B4 and the reliability table (R1).** Most finds get a confidence near 1: on set 0, 1299 of 1392 finds are at
  0.9 or more, and 99.8% of them are right. The lower bins are small (42 finds at 0.7 to 0.8, share right 0.762; 49 at
  0.8 to 0.9, share right 0.898). The calibration is fitted and tested on the same world, so it is calibrated for
  MOCK frames only.

### The comparison with wall_point.py (REPORT, MOCK)

This is a REPORT, not a verdict on wall_point.py. wall_point.py was tuned on real footage, so MOCK frames may
favour or disfavour either detector.

**The like-for-like result is W2, and the two are level.** Through the same turn fit, on the same clips, the median
impact error is 0.15 cm for both on set 0, with a point found on 29 (learned) and 28 (wall_point.py) of 33 clips.
On set 1 it is 0.13 cm against 0.15 cm, with 23 and 22 of 25 found.

| Row | What | Set 0 | Set 1 |
|---|---|---|---|
| W2 | impact error, same turn fit, same clips | 0.15 cm, 28 of 33 found | 0.15 cm, 22 of 25 found |
| W2 | both found: learned nearer; median difference | 15 of 27; -0.01 cm | 16 of 22; -0.02 cm |
| W1 | darkest candidate (not wall_point's answer) within 3 px | 1177 of 1499 (78.5%) | 990 of 1170 (84.6%) |
| W1 | ball-free frames with any of up to 8 candidates | 274 of 861 (31.8%) | 423 of 1222 (34.6%) |

W1 is not like for like, so 91.3% against 78.5% is not a win for the learned finder:

- The learned finder's per-frame answer is one calibrated pick that also looks at frames 1, 2 and 4 before and
  after.
- wall_point.py's darkest candidate is a one-frame pick by darkness, and it is not wall_point.py's answer. Its
  answer is the turn of a track.
- The ball-free row compares one thresholded find (1.97% on set 0) with "any of up to 8 candidates" (31.8%).

### The mismatch world (REPORT; fixed before any validate-seed result, also scored on development seeds)

The mismatch world (render.MISMATCH) has a lighter ball (contrast 20 to 45 grey instead of 50 to 110), longer
exposures (0.6 to 1 frame instead of 0.12 to 0.5, so more blur) and more noise (sd 6 to 12 grey instead of 3 to 8).
The model is trained on the verdict world and tested here unchanged.

| Row | Reading | Set 0 | Set 1 |
|---|---|---|---|
| M1 | B1's reading, learned finder | 206 of 849 (24.3%) | 382 of 1044 (36.6%) |
| M2 | B2's reading, learned finder | 1 of 738 (0.14%) | 6 of 555 (1.08%) |
| M3 | B3's reading, learned finder | infinite, 4 of 22 found | infinite, 7 of 26 found |
| M4 | B4's reading, learned finder | 59 of 59 (100.0%) | 83 of 83 (100.0%) |
| V1 | wall_point.py's darkest candidate within 3 px | 620 of 849 (73.0%) | 625 of 1044 (59.9%) |
| V2 | wall_point.py's impact error through the turn fit | 0.20 cm, 19 of 22 found | 0.25 cm, 17 of 26 found |

This is the most important result in the package. When the frames differ from the ones it was trained on, the
learned finder mostly says "not found" (it stays honest: M2 and M4 are fine), but it finds the ball on only a
quarter to a third of visible frames, and the turn fit fails on most clips. wall_point.py's hand-written rules
lose much less. The pass of B1 to B4 depends on the renderer matching the frames, which is exactly what real
footage will not do. A learned finder for court use would need training on real frames. The court test in section 4
adds the hand clicks to training, but only as a small share of the rows, with no extra weight, and with MOCK-only
calibration. So it mostly measures the MOCK-trained finder on real frames.

The mismatch world was fixed in code before any validate-seed result. A development script also scored it on
development seeds while building, before the first commit. Git shows only that render.MISMATCH is in da38079 and
its values are unchanged since.

## 4. The pre-registered court test (report only)

Fixed on Tue 8 Dec 2026, in code (validate.py: REAL_MIN_FRAMES, REAL_SHARE, REAL_FOLDS), before any data session
with hand clicks exists.

- **Data.** Every data session (role data in its name, measure/session_name.py) with a
  data/processed/sessions/<name>/fixes.jsonl, read only; `--session` may also name a pilot session, never a trial's.
  Each wall click in force (measure.fixes.in_force) is one labelled frame: the hand click is a label a person gave, not
  a MEASURED ball position. The frames are the 20 either side of the clicked frame, read with wall_point.py's own reader
  (read_windows) on measure/frames.py's frame clock, and cropped to wall_point.py's own wall crop (the session's
  pilot_eye.yaml wall clicks). The ball's size is wall_point.py's (pilot_eye.yaml ball_px_across, else 40 mm through the
  wall mapping).
- **Training and holding out.** Clips are sorted by session and name; clip i is in fold i % 2. For each fold, the
  learned finder is trained on the MOCK training clips plus the hand clicks of the other fold's clips (spots
  within 2 px of the click are the ball, those more than 4 px away are not), and calibrated on the MOCK
  calibration clips. It is then run on the fold's own clicked frames. No clip is ever on both sides.
- **How much it learns from the clicks.** Little. A click gives its frame's spots as rows (at most 30 spots a frame):
  those within 2 px of the click are ball rows. That is against 47138 MOCK rows (2367 ball), the training rows
  `--synthetic` set 0 prints, and the click rows carry no extra weight. The row prints each fold's share since the
  review. So the court test mostly measures the MOCK-trained finder on real frames, not a finder trained on aryan's
  clicks.
- **Added after the review, before any court data.** The row also prints, for each fold, the MOCK rows and the
  hand-click rows it trained on, and it says so when a fold trains on zero hand clicks (when only one clip has
  clicks). It also prints a 95% Wilson interval on each share. No registered value moved. With only 20 compared
  frames that interval is wide.
- **Hypothesis.** On held-out clips, the learned finder reports a find within 3 px of the hand click on at least
  80% of the clicked frames, and on at least as many as wall_point.py's darkest candidate on the same frames.
- **Metric.** The share of compared clicked frames with a find within 3 px of the hand click, for each detector.
  The row prints "N of M clicked frames compared": M is every wall click in force, N is what actually entered
  the comparison (frames read and both detectors run on them).
- **Falsified by.** A share below 80%, or below wall_point.py's share. Then the row prints FAIL and the command
  exits 1.
- **Not run.** Fewer than 20 compared frames gives NOT RUN and exit 3, with no effect size printed (the numbers
  stay in the JSON, marked not a result). On the machine this was built on there is no data session, and the
  command prints "NOT RUN: no data session with a fixes.jsonl in data/processed/sessions; 0 of 0 clicked frames
  compared" and exits 3.
- **Errors.** These exit 2 with the reason:
  - a malformed fixes.jsonl line;
  - a wall click whose frame_size is not two positive whole numbers (until the review, a null exited 1);
  - a YAML file that will not parse;
  - a missing session folder;
  - a trial session's name, or a name holding a path;
  - any symlink into a trials folder;
  - a refused `--json` path, now checked before the run starts.
- **How the path is tested.** The tests run it on a fake data session in a temporary folder (MOCK). No test
  reads or writes a video file: the clips are empty placeholders, their frames are made in memory, and a stand-in
  replaces wall_point.py's frame reader. So these tests do not exercise decoding a clip; measure/tests/
  test_wall_point.py does, through measure_clip, which reads with the same read_windows. On the clean fake both
  finders are right on every clicked frame, and a test asserts that. Other tests check that no held-out clip's
  clicks are in its own fold's training, and that a fold with zero hand clicks says so.

The exact command, from services/, once the data sessions have hand clicks:

```
OMP_NUM_THREADS=1 python -m balltrack.validate --real --json
```

or, for one session:

```
OMP_NUM_THREADS=1 python -m balltrack.validate --real --session 2026-12-05-data1 --json
```

This is report only: whatever it prints changes no hit table, no trial and no coach output. Its outputs on real
frames are PREDICTED.

## 5. Limits and assumptions, most serious first

1. **The learned finder does not survive a change of world.** M1 is 24.3% (set 0) and 36.6% (set 1) on the
   mismatch world, against 91.3% and 90.4% on the world it was trained on. Nothing here shows it would work on
   real footage. Court use would need training on real frames; the court test only adds a small share of
   hand-click rows to the MOCK ones.
2. **No real frame was ever seen.** Every bar is MOCK. The renderer leaves out what makes real frames hard:
   video compression (HEVC blocks), the ball's shading and shadow on the wall, real rolling-shutter skew of a fast
   ball, glass and side walls, other balls and marks that move, and a player who is a person, not a capsule.
3. **B1 and B2 are narrow passes.** B1 is MARGINAL on both seed sets and B2 on set 0. Another seed set could fail
   either. Every B2 false find on both seed sets is in a clip with the player and racket (row D1: 17 of 642 and 15
   of 798 ball-free frames with the player, 0 of 219 and 0 of 424 without).
4. **B3 is easy by construction.** The renderer's flight is the turn fit's own model, so a found point is about
   0.15 cm off. B3 checks that the finds feed the turn fit well, not that the turn fit is right on court.
5. **The calibration is only valid in the world it was fitted on.** On real frames, the confidence comes from a
   calibration on MOCK clips. It is a PREDICTED number with no calibration on real data. In the court test the
   real hand clicks are a small share of the training rows, with no extra weight, so the trees mostly reflect the MOCK
   world.
6. **B3's reading was chosen during development.** Counting only clips whose turn is in view was decided after
   DEV-seed runs, before any validate run. Row B3a, over every clip with a ball, passes the same bar on both seed
   sets, but a reviewer should know the reading was not the first one written.
7. **A hand click is not the truth.** The court test's 3 px is measured against a person's click, which has its
   own error, not measured here, on a ball about 6 px across; a share below 80% could come from the clicks.
8. **The comparison leaves part of wall_point.py out.** measure_clip's far-turn refusal and its off-the-wall and
   uncertainty limits are not called, and the found pixel is mapped by the synthetic camera, not by a clicked wall
   mapping. The per-frame comparison (W1) compares the learned finder's answer with wall_point.py's darkest
   candidate, which is not wall_point.py's answer.
9. **The crop is small.** Frames are a 160 x 128 px crop around the impact, not the whole wall. On real frames the
   court test uses wall_point.py's whole wall crop, which is far bigger, so it will be slower and show the
   finder more distractors than it trained on.
10. **The planted sizes are guesses.** Every number printed as ASSUMED (camera, speeds, contrast, noise, blur,
    distractors, the player's share of clips) was chosen, not measured.
11. **One thread.** Since the review, the trees fit and score inside threadpoolctl's limit of one thread
    (threadpoolctl ships with scikit-learn), whatever OMP_NUM_THREADS says, and a test checks it. Before that, one
    thread relied on OMP_NUM_THREADS. Elsewhere:
    - validate sets OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1 when they are unset;
    - validate and the tests' session fixture set OpenCV to one thread;
    - NumPy outside the trees follows the caller's environment, as the commands above show.

### What was not built

- No live use: the finder is wired into nothing, and no tool or page shows its output.
- No sub-frame impact time, no 3D ball path, no ball speed: only the wall point through wall_point.py's own fit.
- No training on real frames yet: the court test is where that first happens.

### Choices made during development, on development seeds only

All of these were made while building, on seed base 777, before the first validate run, and none changed a bar.
The mismatch world was also scored on development seeds while building (section 3).

- spots per frame raised to 30, after the player's and racket's edges pushed the ball out of a smaller cap;
- the background changed from the median to the 90th percentile, after the ball sat on the same pixels for half
  the window and vanished into a median background;
- the position worked out on the DoG over joined pixels only, after the player's edge pulled positions;
- spot features 2 and 4 frames away, and the distance to a big dark region, added for short-lived spots and the
  racket;
- training clips raised to 96 from half that, after B2 sat near its bar on development seeds;
- B3's reading (clips whose turn is in view) and the REPORT rows B3a and D1 added, as in section 3.

### What git shows, kept apart from what is claimed

What git shows: commit da38079 holds the package with the bar readings in validate.py's docstring and code, and
its message says no validate run had been made at that commit. Commit ab8e4b3 changes only how B2 and M2 are
printed (two decimals, since 17 of 861 printed as 2.0%) and makes the read guard stricter; no bar, world, seed or
reading changed. Commits 12a394d, 6316d76 and f57b884 only add printed lines to the header (the seed bases, the
fixed settings, and every planted size). render.MISMATCH and render.VERDICT are in da38079, and their values are
unchanged since; b2d1980 rewords only the comment above MISMATCH. 5babe79 is this document's first version. cf00811
changes only files under services/balltrack/tests/: the fake session's frames are made in memory, and no test may
open a video file. b2d1980 holds the fixes after the review:

- the frame_size input error;
- the wording of the mismatch world and of B4, B5, W1 and MARGINAL;
- the court test's fold rows and intervals;
- the one-thread limit;
- a features change that pads each frame once instead of once a spot;
- tests.

It moves no bar, threshold, seed, world or reading constant.

What is claimed and git cannot show:

- that no validate run was made before da38079;
- that the development choices above were made on development seeds only;
- that the renderer's World settings were not changed after the development script scored the mismatch world;
- that the features change gives the same values: a hash of the spot features of 12 clips on the tests' seeds (6
  of each world) was the same before and after, and the validate numbers above match the runs at f57b884 except
  the timings.

The numbers above are from the runs of `python -m balltrack.validate --synthetic`, `--synthetic --seed-set 1` and
`--real` at commit b2d1980. The earlier runs printed the same results, since the seeds are fixed. B2 printed 2.0%
at da38079, and the timings differ.
