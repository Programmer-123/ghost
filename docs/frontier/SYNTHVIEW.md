# synthview: what a frozen video encoder could read from the back-wall view

Report only. Every number on this page is either MOCK (made from synthetic renders) and printed by
`python -m synthview.validate --synthetic`, or a setting, plan size or bar printed by validate. Every MOCK result
uses the STAND-IN encoder, a fixed hand-made feature map: it says nothing about how well a real video encoder
would do. No real encoder has run anywhere for this page.

## 1. What it is

Ghost films from behind the player. From there the pose model loses the feet at contact and blurs the racket
hand. synthview draws synthetic back-wall clips of a forehand where the truth is exact, defines one feature
contract that a stand-in encoder and a real frozen video encoder both write, and trains two small heads on it:
T1 finds the contact frame, T2 finds the hitting wrist's 2D point at contact. It sits beside Ghost's loop, not in
it: nothing in the coach, the trials, the measuring code or the apps imports it, and its court test only compares
its contact frame with the one the racket's sound already gives.

## 2. How it works

**The renderer** (`render.py`, `scene.py`, `camera.py`; numpy and opencv, all in memory).
- The 3D truth is fusion.synth's forehand (imported, not copied): 12 joints plus head, hands and feet, a known
  smooth curve per joint angle, contact at t = 0. A half turn about the vertical takes its swing-file frame
  (hip-centred, y up, z away from the phone) into court coordinates (physics/ball.py). The hips move with
  fusion.synth's own shift and drop curves over planted feet. The player stands so the racket's sweet spot at
  contact is over the hitting spot.
- The racket is rigid with fusion.synth's forearm frame. At contact it points at the forehand side wall, tilted
  and turned by ASSUMED angles, its face to the front wall. The ball comes in to the sweet spot, and after
  contact leaves partly along the racket head's path at 1.31 x the head's speed (physics/ball.py's estimate).
- The camera is a pinhole with one radial term, in OpenCV's conventions:
  `x = Xc/Zc, y = Yc/Zc, d = 1 + k1 r^2 + k2 r^4, u = fx x d + cx, v = fy y d + cy`, with `Xc = R X + t`.
  It stands at the back wall and aims at the player's middle with a small jitter.
- Each frame is drawn at several moments across the exposure and averaged (a box shutter): 1920 moments per
  second of exposure, at least 2. Then lighting (gain, warmth, vignette), sensor noise and JPEG compression.
- The court is drawn once per clip, cut to a box a little wider than the image so the distortion never folds.
  Body parts are capsules drawn far to near.
- Truth per frame: the 12 joints in 3D and their 2D projections at the exposure's centre. Per clip: the contact
  frame `c` and the wrist's 2D point at frame `c`'s exposure centre. Frame `k` is exposed around
  `t_k = (k - c) / 240 + phase`, with `|phase|` under half a frame, so frame `c` is the frame nearest contact.
  Every drawn point and every 2D truth comes from the same `Camera.project`.
- Every render setting, its value and its source is printed by validate (the `S` lines). Almost all are
  ASSUMED, no source: nothing in the repo measures how aryan's court looks on camera. After the review, the
  colour ranges drawn for every look (wall hue, clothes, shoes, racket, ball, the two skin ends) and the court,
  body and ball constants that were in code (torso side capsules, hoop thickness, wall height, line width, ankle
  height, heel drop, camera aim point, the ball's direction draws) moved into settings.py, so they print too; no
  value changed (a hash of renders from all four looks is the same before and after; see the commit). Small drawing
  proportions stay in render.py and are not printed: where sleeves and thighs split, how capsules taper, the
  grip's colour and length, and the shading of the walls and body parts.

**The feature contract** (`encoder.py`). One array per clip, `(frames, dims)` float16, with
`dims = grid_h x grid_w x channels`, plus a small JSON: encoder, version, label, frames, grid, channels, dims,
input size, dtype, `report_only`. On disk the pair lives only in data/processed/frontier/synthview/ (git-ignored),
written through the guard below. The heads read only this, so they cannot tell encoders apart.

**The STAND-IN encoder.** Fixed and not learned, chosen before any head was trained. Each frame is shrunk to
320x180 and cut into 32 x 18 cells. Per cell, 14 channels: 9 HOG bins (the share of the cell's gradient in each
orientation), the log gradient energy, the log mean grey change since the previous frame, the brightness and two
chroma values. It is labelled STAND-IN in every row that uses it.

**T1, the contact frame** (`heads.py`). Each frame becomes a pooled descriptor: per channel, the mean, maximum and
spread over cells, and the means over a 3 x 3 split of the grid, plus the change since the previous frame. These
are standardised and reduced by PCA (both fitted on training frames only), stacked over +-w frames, and a
logistic regression with balanced classes scores "this is the contact frame". The clip's answer is
`argmax_k (s_{k-1} + 2 s_k + s_{k+1}) / 4` of the scores' log-odds `s`.

**T2, the wrist point.** Each cell's channels are standardised and reduced by PCA (fitted on training cells). A
cell is described by its 3 x 3 neighbourhood at the frame and at the frames either side, plus its place in the
grid. A logistic regression scores "the wrist is in this cell" (positives: the true cell; negatives: 48 random
cells and the 8 neighbours). A ridge regression from the winning cell's description gives the offset inside it.

**Head settings** were chosen by `python -m synthview.devtune` on development seeds 900000 to 900199 only, and
copied into `heads.HEADS` before the first validate run; validate prints them.

**V3's baseline** (`baseline.py`, stated before the first run): the difference-weighted centroid of the moving
blob nearest the wrist's TRUE 2D point one frame earlier. It is given that truth; the heads never see any truth
from a test clip.

**Calibration.** The calibration clips give split-conformal 90% radii for T1 and T2 (the
`ceil(0.9 (n + 1)) / n` quantile of the calibration errors); validate prints their coverage on the test clips.

**The guards** (`io.py`). Writes go only to new files (O_CREAT | O_EXCL | O_NOFOLLOW) inside
data/processed/frontier/synthview/ or outside data/. The allow-list is compared exactly; case folding is used only
for the deny checks (data/raw, any "trials" part, results.json); an own folder that resolves elsewhere is refused.
Reads come only from data sessions; every folder and file is resolved and must sit at exactly its own place, with
no symlink on the way and no "trials" part in any case. A sessions or raw folder given as the base that is, or
resolves into, a trials folder is refused before anything lists or looks inside it (added after the review). The
hit table is read with coach.hits.read_parquet, session.yaml with yaml.safe_load and clips with cv2.VideoCapture,
each on a checked path. A clip is decoded in order from frame 0 in one pass, never by seeking (added after the
review): frames outside every window are grabbed, frames inside one are read, so a window's frame i is frame index
start + i in the same ordered frame table measure's `index_of` uses, as measure.body.pose_clip reads it. A clip
whose frame count reads 0 is refused.

**The Mac runner** (`run_encoder.py`) writes the same contract from a real frozen encoder. It imports torch only
inside its run function and exits 2 without it. Its model calls are NOT CHECKED against the released code. After
the review: when the hub returns a tuple, as V-JEPA 2's entry returns (encoder, predictor), it keeps the encoder,
and any failure to load or call a model exits 2 with "model call failed (NOT CHECKED): ...".

## 3. The checks

`python -m synthview.validate --synthetic` (seed set 0) and `--seed-set 1` (from services/, one thread), run once
each on commit bec9b05, after the review's fixes. Every value below is copied from their output; all are MOCK,
from the STAND-IN encoder. The bars were written into validate before its first run and none was changed. A PASS
within 10% of its bar is printed as MARGINAL (validate prints the rule); none was.

Summary lines:
- set 0: `7 PASS (0 MARGINAL), 2 FAIL (V2, V4), 13 REPORT, 0 NOT RUN in 208 s; exit 1`
- set 1: `7 PASS (0 MARGINAL), 2 FAIL (V2, V3a), 13 REPORT, 0 NOT RUN in 204 s; exit 1`

| Row | Bar | Seed set 0 | Seed set 1 |
|---|---|---|---|
| V1 | at most 0.5 px | 1.18e-11 px, PASS | 1.10e-10 px, PASS |
| V2 | at least 90% | 60.0%, FAIL | 61.0%, FAIL |
| V2r | REPORT | 36.0% | 34.0% |
| V3a | at most 6 px | 5.32 px = 0.83% of width, PASS | 6.09 px = 0.95% of width, FAIL |
| V3b | at least 20% below | 5.32 vs 26.78 px, 80.1% below, PASS | 6.09 vs 28.03 px, 78.3% below, PASS |
| V3r | REPORT | 2.38 px | 2.31 px |
| V3c | REPORT | 9.45 px | 8.54 px |
| V4 | at most 10 points | 60.0% to 40.0%, drop 20.0, FAIL | 61.0% to 56.7%, drop 4.3, PASS |
| V4w | REPORT | 10.41 px | 11.02 px |
| V4f | REPORT | 74.0% to 28.3% (45.7); T2 2.10 to 31.02 px | 70.0% to 46.7% (23.3); T2 3.53 to 131.55 px |
| M1 | REPORT | V2 58.0%; T2 3.57 px | V2 62.0%; T2 5.10 px |
| K1 | REPORT | T1 +-7 frames, 94.0%; T2 17.4 px, 91.0% | T1 +-10 frames, 94.0%; T2 129.2 px, 98.0% |
| V5a | no torch module | none loaded, PASS | none loaded, PASS |
| V5b | both run; mixing refused | 2 of 2 refused, PASS | 2 of 2 refused, PASS |
| V5c | all pass, at most 25 s | 75 passed in 16.19s; 17.3 s wall, PASS | 75 passed in 16.60s; 17.6 s wall, PASS |
| V5d | only .py and .md | PASS | PASS |

The rows: V1, the renderer's 2D truth against cv2.projectPoints on the same 3D joints and camera, worst of 38400
points in 100 test clips. V2, T1's contact frame within 2 frames (8.3 ms at 240 fps) on 100 test clips from the
training looks; V2r, always guessing frame 16. V3a, T2's median wrist error at the true contact frame; V3b, T2
against the baseline stated before the first run; V3r, carrying the TRUE previous wrist point forward one frame;
V3c, T2 at T1's frame (end to end). V4, the drop in V2's rate on 60 clips of the held-out look; V4w, T2 there;
V4f, the same for a head trained on one fixed look (its own look's 50 clips, then the held-out look). M1, the
mismatch world (exposure 1/240 s, twice the top of the ASSUMED range), 50 clips. K1, 90% split-conformal radii
from 40 calibration clips and their coverage on the test clips. V5a, importing every module in a fresh
interpreter; V5b, the STAND-IN and a fake encoder (random fixed features, 3456 dims) through the same heads, and
STAND-IN features refused by the fake-trained heads; V5c, the package tests; V5d, the package's and this page's
files.

V2's mean absolute error was 2.93 frames (set 0) and 3.00 frames (set 1); V3a's 90th percentile was 14.0 px and
76.5 px. Each full run took 208 s and 204 s on one thread, inside the 4-minute budget.

**What the results say.**
- **V2 fails on both sets.** The STAND-IN T1 head beats always guessing the middle (60.0% against 36.0%, 61.0%
  against 34.0%) but is far from 90%. V2e prints the error spread: most errors are within 3 frames, with a tail
  at 9 frames or more (V2e clips at 9).
- **V3a is not a stable pass.** It passes on set 0 (5.32 px) and fails on set 1 (6.09 px). Set 1's 90th
  percentile of 76.5 px suggests T2 sometimes picks the wrong cell entirely.
- **V3b passes, but the baseline is weak and a simpler rival wins.** On both sets, carrying the true previous
  wrist point forward one frame (V3r: 2.38 px, 2.31 px) beats T2 (5.32 px, 6.09 px). The baseline and V3r are
  given that truth and T2 is not, so this is not like for like. It does mean that knowing the wrist one frame
  earlier is worth more than T2 on these renders. A tracker that keeps such a point over many frames was not
  tested.
- **V4 fails on set 0 and passes on set 1** (drops of 20.0 and 4.3 points). With 100 test clips and 60 held-out
  clips, one draw does not settle a 10-point bar. The one-look head (V4f) falls further on both sets (45.7 and
  23.3 points) and its T2 breaks (31.02 px and 131.55 px), so the randomized looks do help.
- **M1, registered before any result:** twice the longest ASSUMED exposure changed T1's rate by at most 2 points
  (58.0% and 62.0% against 60.0% and 61.0%), and T2's error went down (3.57 px and 5.10 px against 5.32 px and
  6.09 px). This is not explained, and nothing is claimed from it. The review suggests one possible cause: the
  box shutter draws a longer exposure as more, overlapping copies of the racket and arm.
- **K1:** T1's 90% radius (+-7 and +-10 frames) is too wide to be of use; T2's radius moves from 17.4 px to
  129.2 px between sets, which fits set 1's wrong-cell tail.

**Rows added after the results were seen** (printed with "ADDED AFTER THE RESULTS WERE SEEN"; they change no
verdict). I wrote P1 to P4 after set 0's first full run, to explain V2 and V4. P5 was added after the review
(synthview_review.md), from its oracle probe, and is marked so in its row.

| Row | What | Seed set 0 | Seed set 1 |
|---|---|---|---|
| P1 | T1 on its own 150 training clips; T1 fitted on 75 and scored on the test clips | 63.3%; 58.0% | 71.3%; 60.0% |
| P2 | held-out floor colour only, 40 clips: V2 rate (drop), T2 | 55.0% (5.0), 3.37 px | 57.5% (3.5), 6.70 px |
| P3 | held-out light only, 40 clips | 47.5% (12.5), 6.22 px | 52.5% (8.5), 6.79 px |
| P4 | held-out camera height only, 40 clips | 45.0% (15.0), 6.89 px | 40.0% (21.0), 8.03 px |
| P5 | oracle on TRUE 2D data, V2's test clips: joints only; joints plus the ball track | 76.0%; 99.0% | 64.0%; 100.0% |

**Why V2 fails** (rewritten after the review). On these renders fusion.synth draws each joint curve's timing
relative to contact at random, so the body's motion does not fix the contact frame; only the ball does. P5 shows
it: a logistic head given the TRUE 2D positions of all 12 joints, with no pixels and no noise, reaches only 76.0%
and 64.0%, while the same head given the joints plus the TRUE 2D ball track reaches 99.0% and 100.0%. So V2 on
these renders asks whether an encoder sees the ball, a 40 mm ball a few pixels across at 640x360. A body-only
reader, MediaPipe included, is capped near the joints-only rate even with perfect joints. The STAND-IN's T1
descriptor pools each channel over the whole grid and a 3 x 3 split, which averages a ball that small away. P1
agrees that this is not a matter of more data: T1 scores only 63.3% and 71.3% on the clips it was fitted on, and
fitting on half the clips costs little (58.0% and 60.0%). P2 to P4, from 40 clips each: the camera height costs
the most on both sets, then the light; the floor colour costs least.

**Registered for a future run, not applied here.** Restricting T1's argmax to the contact range, frames 8 to 23,
where contact can be in both the renders and the court windows. The review's probe suggests it helps. This
run's V2, and every verdict above, keep the unrestricted argmax they were registered with.

**Passes by construction.** V1 compares two implementations of the same pinhole and radial model, so it checks
conventions, not whether the model fits an iPhone. V5a holds because no module imports torch at its top. V5d
holds while no data file is added. V5b's refusal is the head code checking its own record of the encoder.

**What git shows, kept apart from what I claim.**
- Git shows this order: 3461ce6 (renderer, look ranges and held-out look, mismatch world, seeds, STAND-IN,
  heads with their settings, baseline, guards), then 86d948f (validate, the runner, tests), bfa6e3e (a cap on
  T2's negatives that only acts on grids smaller than 32 x 18), d5a1107 (P1 to P4 and a printing fix),
  2c5ab46 (C2 and the runner's --court mode, written after both seed sets had been run), 4699cce (C2 refuses
  a symlinked feature folder), cbba066 (this page's first full version). After the review: 7310809 (in-order clip
  reading, trials bases refused, the V-JEPA 2 tuple, the court test's skips), 62eb8db (render constants and
  colour draws printed, values unchanged), 5cbc2b2 (fast scoring tests and P5), bec9b05 (a faster test), then
  this page.
- I claim, and git cannot show: devtune ran on development seeds before 3461ce6 (its output was not
  committed); before validate was committed, one smoke run scored a few of set 0's seeds (said in 86d948f's
  message); set 0's first full run, made before the P rows existed, printed the same value in every row the
  final run shares with it, except V5c's test count, the run time and a MARGINAL flag wrongly printed on the
  REPORT rows V4f and M1 (the printing fix in d5a1107); set 1 was first run after the P rows were added. The
  runs on 4699cce and the final runs on bec9b05 print the same value in every row they share, except V5c (more
  tests) and V5d's file count (one more test file).

## 4. The pre-registered court test (report only)

Registered here before any data session was read. Nothing has run it: this machine has no data session.

- **Hypothesis.** The STAND-IN T1 head, trained only on MOCK renders, finds the contact frame of a real clean
  forehand drive within 2 frames of the racket sound's contact_frame (MEASURED).
- **Hits.** In every data session named (default: every data session with a hit table; a name given twice counts
  once), the session player's rows (session.yaml's `player`, else player1), not in a REF or T01-style block, with
  `event` drive, `clean` true, a whole-number `contact_frame`, a positive `fps_real` and the clip present in
  data/raw/sessions/<session>/phone/. A left-hander's frames are mirrored first. Added after the review, before
  any data session was read: a hit whose `fps_real` is more than 5% off the renders' 240 fps is skipped, and so
  is a hit whose window would end past the clip's frame count ("contact too near the clip's end"), each with its
  reason. A clip that can't be opened, or whose frame count reads 0, is an input error (exit 2).
- **Window.** 32 frames, with the sound's contact frame at place 8 + (CRC-32 of the hit id mod 16), so the head
  never finds the sound's frame at one fixed place. Frames are decoded in order from frame 0, never by seeking,
  so window frame i is measure's frame index start + i (section 2), and shrunk to 640x360. The head is trained
  on seed set 0's 150 MOCK training clips.
- **Metric.** The share of hits within 2 frames, and the median absolute gap in ms (frames x 1000 / fps_real).
  The head's frames are PREDICTED. A REPORT row C1r gives the share for always guessing the window's middle.
- **Pass bar.** At least 90% within 2 frames, with at least 20 hits compared. **Falsified** by a share under
  90% (FAIL, exit 1). Fewer than 20 hits compared is NOT RUN (exit 3), with no effect size printed or stored.
- **Expectation, stated before the test.** On MOCK the STAND-IN head already fails V2 (section 3), so C1 is
  expected to FAIL. A C1 FAIL says nothing about a real encoder.
- **C2, the same test for a real encoder.** One row per model whose features sit in the package's own folder:
  T1 is trained on that encoder's features of the same 150 MOCK training clips, then compared on the same
  windows, with the same metric and bar. A feature file whose frames are not its window's is refused and not
  counted. C2 rows count in the exit code. Until the Mac runner has run, C2 is NOT RUN. If reading a real
  encoder's features fails after C1 has finished, C1's rows are printed first and the run exits 2.
- **What a C2 result will mean** (from P5, section 3). On the renders the contact frame is fixed by the ball,
  not the body, so a real encoder can pass the MOCK V2 only by seeing the ball. On court, the body's timing may
  carry more than fusion.synth's random timing does; C2 is the test of that.
- **Commands**, once the sessions exist (from services/). On aryan's Mac, for each model, first:

      python -m synthview.run_encoder --model dinov2 --synthetic-train 150
      python -m synthview.run_encoder --model dinov2 --court 2026-12-05-data1 --court 2026-12-06-data2

  Then, anywhere the sessions are:

      python -m synthview.validate --real --session 2026-12-05-data1 --session 2026-12-06-data2 --json

  On this machine, with no data session, `python -m synthview.validate --real --json PATH` printed
  `0 of 0 hits compared; 0 PASS (0 MARGINAL), 0 FAIL, 0 REPORT, 1 NOT RUN in 0 s; exit 3`.
  Exit codes: 3 when C1 is NOT RUN; otherwise 1 when C1 or a C2 row fails, else 0; 2 for an input error (a
  refused path, a trials folder given as a base, a damaged hit table, video, session.yaml or feature file, or a
  bad command line). Every path prints "N of M hits compared". `--json` writes the table to
  data/processed/frontier/synthview/ as a new file.

## 5. Limits and assumptions, most serious first

1. **The STAND-IN encoder says nothing about a real one.** Every MOCK row measures a fixed hand-made feature map.
   A real frozen encoder could do much better or worse. Only C2 would say; validate --synthetic has no option
   yet to rerun V2 to V4 on a real encoder's features. No real encoder has run. On these renders only the ball
   fixes the contact frame (P5), so the MOCK V2 tests ball-seeing, which may matter less on court.
2. **The renderer's looks are ASSUMED.** Colours, light, camera place, lens, exposure, noise and JPEG ranges are
   guesses with no measurement of aryan's court behind them. V4 and P2 to P4 show how much a look the heads
   never saw costs; the real court may be further away than the held-out look.
3. **The body is capsules and spheres on fusion.synth's one forehand.** No clothes, no hair, no shadows, no
   second player, no glass wall reflections, one swing shape with small random changes. Real players differ more.
4. **The wrist rows have a strong simple rival.** V3r (carry the true previous wrist point forward one frame)
   beats T2, and V3's baseline is given the previous truth too. T2 never sees truth from a test clip, so the
   comparison is not like for like, but a tracker started from one good point might be all that is needed.
5. **The racket's angle in the forearm is ASSUMED**, held fixed through the swing, so the racket's look before
   and after contact is simpler than a real wrist's.
6. **Right-handers only.** The court test mirrors a left-hander's frames; nothing checks that the mirror is fair.
7. **The court window trusts that cv2 decodes the frames measure counts.** After the review, clips are decoded in
   order from frame 0 with no seek, the way measure.body.pose_clip reads them, so window frame i is measure's
   frame index start + i. On the review's H.264 clip with dropped frames, every frame of the windows checked
   matched measure's index (a scratch check, not a package test; the package test uses a stub that fails on any
   seek). synthview does not compare the clip's frame count with measure's frame-time table as pose_clip does.
8. **The Mac runner is NOT CHECKED.** Its hub names, input sizes and calls are written from memory of the
   released code, not run. The review checked them against the fetched hub code and found one crash, now fixed:
   V-JEPA 2's hub entry returns (encoder, predictor). It may still fail on the Mac or write features from the
   wrong layer; any such failure exits 2 with "model call failed (NOT CHECKED)". VideoMAE v2 has no loader yet
   (exit 2 before torch loads). torch.hub fetches weights over the network on first use. V-JEPA 2's README says it
   relies on decord, which does not support macOS (see the licence notes below). C2 holds every training
   clip's features in memory at once, which for a large encoder is gigabytes on the Mac.
9. **Small samples.** 100 test clips, 60 held-out clips, 50 per REPORT world, 40 per post-hoc look. V3a and V4
   pass on one seed set and fail on the other, so neither verdict is firm. A PASS within 10% of its bar is
   marked MARGINAL; no row was, which does not make the passes firm either.

**Licences** of the real encoders, needed before any use beyond this report. Read on 2026-12-08 from copies of
each project's own files, fetched by the review (synthview_review.md); every quote is from those files.

| Model | Code licence | Weights licence | Commercial use | Licence file address | Date read |
|---|---|---|---|---|---|
| V-JEPA 2 | MIT | NOT CHECKED | code yes (MIT); weights NOT CHECKED | see below | 2026-12-08 |
| VideoMAE v2 | MIT | NOT CHECKED (request form) | code yes (MIT); weights NOT CHECKED | see below | 2026-12-08 |
| DINOv2 | Apache 2.0 | Apache 2.0 | yes for DINOv2; not XRay-DINO, Cell-DINO | see below | 2026-12-08 |

- **V-JEPA 2.** https://raw.githubusercontent.com/facebookresearch/vjepa2/main/LICENSE: "MIT License, Copyright
  (c) Meta Platforms, Inc. and affiliates." The README
  (https://raw.githubusercontent.com/facebookresearch/vjepa2/main/README.md) says "The majority of V-JEPA 2 is
  licensed under MIT, however portions of the project are available under separate license terms", naming three
  dataset utility files "licensed under the Apache 2.0 license". Neither file names a licence for the weights
  separately. The README also says: "V-JEPA 2 relies on decord, which does not support macOS".
- **VideoMAE v2.** https://raw.githubusercontent.com/OpenGVLab/VideoMAEv2/master/LICENSE: "MIT License,
  Copyright (c) 2023 OpenGVLab." For the weights, docs/MODEL_ZOO.md
  (https://raw.githubusercontent.com/OpenGVLab/VideoMAEv2/master/docs/MODEL_ZOO.md) says to fill out the
  "VideoMAE V2 Download Request Form", which "asks for some information about your organization and how you plan
  to use the model"; the README (.../master/README.md) says "Checkpoints have been migrated to Hugging Face".
  Neither states a licence for the weights.
- **DINOv2.** https://raw.githubusercontent.com/facebookresearch/dinov2/main/LICENSE is the Apache License 2.0.
  The README (https://raw.githubusercontent.com/facebookresearch/dinov2/main/README.md): "DINOv2 code and model
  weights are released under the Apache License 2.0." The same repo's XRay-DINO and Cell-DINO are not: for both,
  "Model weights are released under the FAIR Noncommercial Research License", and Cell-DINO's "Code is released
  under the CC BY NC License". The runner uses dinov2_vits14 only.
