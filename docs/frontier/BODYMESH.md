# bodymesh: a body mesh model's joints, refined with 240 fps, fixed bones and the watch

Frontier build 19. Code: `services/bodymesh/`. Owner: aryan.

**REPORT ONLY.** Nothing here is read by the coach, the trial runner, the measuring code, the model or the web
app, and it never changes the counted skeleton or any number in the hit table. Every result on this page was
printed by `python -m bodymesh.validate` and carries its label, except a few development-seed numbers that say
they come from `python -m bodymesh.tune`: **MOCK** for the simulated swings; on court data
the refined joints are **PREDICTED** (the smoother's output for a real swing) and MediaPipe's are **MEASURED**.
Every planted simulation size is printed and marked **ASSUMED**. Settings (a 2 mm bone tolerance, say) are
design choices, not results, and carry no label.

## 1. What it is

A body mesh model (SAM 3D Body for single frames and hands, GVHMR for world-frame motion) gives a whole body
with consistent bones, but it is slow, so it runs on only some frames. This package takes those mesh joints and
refines them into a 240 fps skeleton with one least-squares fit over the clip that also uses the phone's 2D
joints on every frame, bones that keep one length, smooth motion and the watch's turn rate, after testing each
mesh frame for a left-right swap. It then compares the result with MediaPipe on the same hits, with the repo's
own functions for the swing numbers.

Where it sits in Ghost's loop: beside it. The model itself never runs here (PyTorch is allowed only on aryan's
Mac, after the Thu 10 Dec submission), so everything is tested on MOCK swings until the Mac runner has written
model outputs.

```
phone clip -> MediaPipe -> swing file -> metrics -> coach               the loop today, unchanged
     |                         |
     +-> mesh model (Mac) ---> bodymesh.refine (+ 2D joints, bones, watch) -> compare with MediaPipe  (report only)
```

## 2. How it works

### The unknowns and the cost

The unknowns are every refined joint's 3D position in the camera frame (x right, y down, z along the lens) at
every frame of the clip, X[t, j], one length L[b] per bone for the clip, and one number gamma, the mesh model's
depth scale. Fifteen joints are refined: the nose, both shoulders, elbows, wrists, index points, hips, knees and
ankles. Fourteen bones are held: fusion's twelve (shoulder width, hip width, the two trunk sides, the four arm
bones, the four leg bones) and wrist to index on each hand. The nose has no bone, because the head turns.

The fit minimises a sum of squared residuals, each divided by its noise size:

```
2D        (pi(X[t, j]) - uv[t, j]) / sd_2d                         every frame with a 2D joint; pi the pinhole camera
mesh      (S (X[t, j] - hip(X[t])) - (M[m, j] - hip(M[m]))) / sd    frames m where the mesh model ran, hip-centred,
                                                                   S = diag(1, 1, gamma), sd across / along the lens
root      (hip(X[t]) - hip(M[m])) / root_sd                        weak: the mesh's absolute place
bones     (|X[t, a] - X[t, b]| - L[b]) / bone_sd                   every frame, every bone (bone_sd = 2 mm)
lengths   (L[b] - L0[b]) / length_sd                               L0 the median mesh bone (or the player's own)
depth     (gamma - 1) / 0.2                                        weak prior on the mesh's depth scale
smooth    a[t, j] / acc_sd * sqrt(h / h240)                        a the second difference on the frames' own times
watch     (|u[k+1] - u[k]| / h - w_perp(t)) / watch_sd             u the forearm's direction elbow to wrist
```

with pi(x, y, z) = (fx x / z + cx, fy y / z + cy). The 2D, mesh and smoothness terms use Huber's loss (squares
inside the threshold, straight lines beyond), so a thrown 2D point, a bad mesh joint or the arm's large
acceleration near contact is not squared. a[t] = 2 ((X[t+1] - X[t]) / h2 - (X[t] - X[t-1]) / h1) / (h1 + h2),
so uneven frame times (a swing file keeps every 4th frame outside contact) are handled.

Two things the mesh gets wrong that the fit can see are handled before and inside it:

- **Absolute depth.** A body of the right size placed too far along its sight lines looks smaller. The ratio of
  the 2D joints' spread to the projected mesh joints' spread (median over the mesh frames) moves the mesh's hip
  centre to depth / ratio before the fit.
- **Squeezed depth.** A single-view model often flattens depth offsets from the hip. gamma scales the refined
  joints' depth offsets before they are compared with the mesh's, and the 2D joints with fixed bones say how
  much.

The main MOCK world (section 3) plants exactly these two systematic errors, a pure scale along the sight lines
and a pure depth squeeze, plus white mesh noise: the fit's own error model. So the main world is the friendly
case; X1 and X2 are the worlds built to break that model.

### The watch

fusion's watch reader (`fusion.io.watch_window_or_reason`, read only) gives the gyro on the swing file's clock
when fusion can tie the clocks. The gyro's turn rate across the forearm's axis, |w - (w . a) a|, does not depend
on the forearm's roll or on the camera, so it can be compared with how fast the refined forearm's direction
turns. The axis a in the watch's own axes starts at fusion's nominal mounting and its two free numbers are
fitted to the first pass's forearm (a robust fit), because a watch can sit up to 25 degrees off nominal and the
forearm's fast roll would leak into the term. Samples near the gyro's range are left out, and the
clock fit's uncertainty widens each sample's noise size (|dw_perp/dt| times the sync uncertainty). This is the
turn rate, not the full orientation: the watch's roll is invisible to joints.

### Left-right swaps

Each mesh frame is tested for swaps before its joints are fused at full weight. A first pass fits everything
except the watch with a stricter Huber threshold on the mesh (1.5 sizes), so a swapped frame is mostly ignored.
Then for each mesh frame and each group (arms with the shoulders; legs with the hips) the score is the RMS
distance of the mesh group from the first pass (hip-centred) less the same distance with that group's left and
right exchanged. A score above swap_tau calls the group swapped; it is exchanged back and the final pass runs.

### Solving it

Gauss-Newton with Levenberg-Marquardt damping, Huber by reweighting. The joints are stored frame by frame, so
the normal equations are banded (a frame touches only its neighbours) with a dense border of 15 numbers (the
bone lengths and gamma); a banded Cholesky factorisation and the Schur complement solve each step. A test checks
the analytic Jacobian against central differences on 40 random joint columns and every border column of a small
clip. validate's progress lines (on stderr) print each world's time on one thread.

The final pass stops at the first of three things: 12 steps (a registered setting); a step that cuts the cost by
less than 1e-6 of itself ("converged"); or six damping tries in a row (each 4 times the last) that find no lower
cost ("stalled"). Before the review a stall was counted as converged; it is not a minimum, only a damping that
had not grown enough. C3 now counts the three apart. The review found that the 12-step limit acts as a hidden
regulariser: stopping early helps the elbow angle (M4) and hurts bone steadiness (M2). The registered verdicts
keep the 12-step solve; row M2v (section 3) shows a solve allowed to converge.

### Settings, chosen on development seeds only

`python -m bodymesh.tune` chose them on development seeds (50,000 and up); validate uses seeds 0 to 59 for seed
set 0 and 1,000,000 to 1,000,059 for set 1, so no validate clip was tuned on. The rule (fixed in tune.py before
any validate run): one setting at a time from the starting values, keep the value with the lowest median 3D
error among those whose median elbow error at contact is at most 5 degrees. What I say about the order of
work, which git cannot show: a first rule chose by the 3D error alone; I changed it to this one while still on
the development seeds, before any validate run, when the elbow error there stayed well above 5 degrees. Git shows
only the final rule, in the first commit (33a1ac6), which has no validate output in it. The swap threshold is
the smallest value that flagged no clean development frame. The same commit fixed the MediaPipe-style
baseline's calibration (tune.calibrate_mp, below) and the two mismatch worlds.

One more thing git does not show: the first `--smoke` run used validate's seeds 0 to 2 (3 clips) before smoke
got its own seeds (900,000 and up, second commit). Nothing was changed after it except the smoke seeds.

The tuning traded 3D error for the elbow: on the development clips the rule raised the median 3D error from
20.1 to 23.1 mm to bring the elbow error at contact under 5 degrees (from tune.py's printout, which the review
re-ran; validate does not print these). That costs M1b a few millimetres.

| setting | start | chosen (12 dev clips) |
|---|---|---|
| Huber threshold on smoothness (sizes) | 2 | 1 |
| acceleration size, elbow, wrist, index (m/s^2) | 150 | 600 |
| acceleration size, other joints (m/s^2) | 40 | 40 |
| mesh noise along the lens (m) | 0.06 | 0.10 |
| 2D noise (px) | 5 | 3 |
| swap threshold (m, 40 dev clips) | 0.05 | 0.02 |

On the development clips the chosen threshold caught 91.7% of swapped (frame, group) pairs with no false flag
(printed by `python -m bodymesh.tune`, not by validate); that is below M3's 95%, before any validate run.

### The mapping table (mesh joints to the repo's layout)

`bodymesh.core.MAPPING`, one table. SMPL and SMPL-X share their first 22 body joints and their order; SAM 3D
Body names its keypoints, and the runner looks each name up in the model's own list at run time and stops if one
is missing. The SAM 3D Body names are COCO-style names, NOT CHECKED against the release.

| repo joint (MediaPipe number) | SMPL / SMPL-X (GVHMR) | SAM 3D Body keypoint | note |
|---|---|---|---|
| nose (0) | SMPL-X nose landmark; SMPL has none | nose | SMPL's head joint is the skull centre |
| left / right shoulder (11, 12) | 16 left_shoulder, 17 right_shoulder | left_shoulder, right_shoulder | |
| left / right elbow (13, 14) | 18, 19 | left_elbow, right_elbow | |
| left / right wrist (15, 16) | 20, 21 | left_wrist, right_wrist | |
| left / right index (19, 20) | SMPL 22, 23; SMPL-X left/right_index1 | index base (NOT CHECKED) | approximate |
| left / right hip (23, 24) | 1, 2 | left_hip, right_hip | a body model's hip sits inside the pelvis |
| left / right knee (25, 26) | 4, 5 | left_knee, right_knee | |
| left / right ankle (27, 28) | 7, 8 | left_ankle, right_ankle | |

### The model-output contract and the Mac runner

One JSON per hit, `data/processed/frontier/bodymesh/outputs/<session>/<hit_id>.json` (git-ignored): for each
processed frame its time on the swing file's clock, its clip frame, the 15 joints in the camera frame in metres
with a confidence each (read and checked, but the smoother does not use them), the camera intrinsics given to the
model with where they came from (intrinsics_source: given, ASSUMED or model), and optionally a world-frame root
path. Every joint must be
three finite numbers, so a null joint is a damaged file. `contract.from_named_keypoints` converts SAM 3D Body's
named keypoints; `contract.from_smpl_joints` converts the joints GVHMR's SMPL-X (or SMPL) parameters give through
the body model, on the Mac. Neither model is imported here.

`python -m bodymesh.run_model --session S --model sam3d_body|gvhmr [--every 8]` checks every output path first,
then imports torch and the model inside the function; with no torch it exits 2 with a plain message and writes
nothing. For SAM 3D Body it follows the README's entry point (`notebook.utils.setup_sam_3d_body`, then
`process_one_image`) with the Hugging Face hub set offline, so only checkpoints aryan downloaded himself are used;
GVHMR's call is a placeholder. Both are NOT CHECKED against the released code (never run), and an answer in
another shape exits 2 with a message. No swing file in the repo carries a focal length, so the runner always
ASSUMES one: the repo's own guess, 1400 px at 1920 px wide (pipeline/process.py), recorded as ASSUMED in the
contract and shown in R0. The README's default instead estimates the field of view with MoGe2; if the model
ignores the camera it is given, the recorded intrinsics are not the ones it used. It never downloads weights or
body-model files, and nothing it writes is committed.

### The candidate models and their licences

Read on 8 Dec 2026 from each project's own published files (L1 to L5 below). Each cell says what the text read
says; this is not legal advice.

| model | code licence | weights licence | body-model dependency | commercial use |
|---|---|---|---|---|
| SAM 3D Body | SAM License (L1) | SAM License (L2) | MHR: Apache License 2.0 (L3) | not barred, with conditions (L1) |
| SAM 3D Body's detector (ViTDet, or SAM3) (L6) | NOT CHECKED | NOT CHECKED | | NOT CHECKED |
| SAM 3D Body's field-of-view model, MoGe2 (L6) | NOT CHECKED | NOT CHECKED | | NOT CHECKED |
| GVHMR | research and non-profit only (L4) | NOT CHECKED (L5) | SMPL-X and SMPL (L5); terms NOT CHECKED | no (L4) |
| GVHMR's DPVO checkpoint (optional) (L7) | NOT CHECKED | NOT CHECKED | | NOT CHECKED |
| GVHMR's HMR2 checkpoint (L7) | NOT CHECKED | NOT CHECKED | | NOT CHECKED |
| GVHMR's ViTPose checkpoint (L7) | NOT CHECKED | NOT CHECKED | | NOT CHECKED |
| GVHMR's YOLOv8 checkpoint (L7) | NOT CHECKED | NOT CHECKED | | NOT CHECKED |

- **L1.** https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE, read 8 Dec 2026: the SAM License,
  last updated 19 Nov 2025. It has no non-commercial clause; it grants use, copying, distribution and derivative
  works, with conditions (trade controls, no military or ITAR uses, acknowledge it in publications, pass the
  licence on). Three more conditions, quoted from the same file (the review's copy, fetched on 8 Dec 2026 from
  raw.githubusercontent.com): 1.b.iv, "Your use of the SAM Materials will not involve or encourage others to
  reverse engineer, decompile or discover the underlying components of the SAM Materials."; 5.b, "If you
  institute litigation or other proceedings against Meta [...] alleging that the SAM Materials, outputs or results
  [...] constitutes infringement of intellectual property or other rights owned or licensable by you, then any
  licenses granted to you under this Agreement shall terminate"; 8, "Meta may modify this Agreement from time to
  time [...] All such changes will be effective immediately."
- **L2.** https://github.com/facebookresearch/sam-3d-body/blob/main/README.md, read 8 Dec 2026: "The SAM 3D Body
  model checkpoints and code are licensed under SAM License". The checkpoints need an access request on Hugging
  Face.
- **L3.** https://github.com/facebookresearch/MHR/blob/main/LICENSE, read 8 Dec 2026: Apache License 2.0 for the
  Momentum Human Rig, the body model SAM 3D Body uses. Apache 2.0 allows commercial use.
- **L4.** https://github.com/zju3dv/GVHMR/blob/main/LICENSE, read 8 Dec 2026: "educational, research and
  non-profit purposes only. Any modification based on this work must be open-source and prohibited for
  commercial use". Commercial use needs the authors' permission (the licence gives a contact).
- **L5.** https://github.com/zju3dv/GVHMR/blob/main/docs/INSTALL.md, read 8 Dec 2026: GVHMR predicts SMPL-X
  parameters and uses SMPL for rendering and evaluation; downloading the pretrained models means agreeing to
  "the corresponding licences", which I could not read. The SMPL and SMPL-X terms are NOT CHECKED
  (smpl-x.is.tue.mpg.de and smpl.is.tue.mpg.de were unreachable from here).
- **L6.** The SAM 3D Body README (L2's address), read 8 Dec 2026: its demo runs "with default ViTdet detector and
  MoGe2 FOV model", or SAM3 as the detector. Each has its own licence, not read: NOT CHECKED.
- **L7.** GVHMR's docs/INSTALL.md (L5's address), read 8 Dec 2026: the checkpoints folder holds dpvo/dpvo.pth
  (DPVO is marked optional), hmr2/, vitpose/vitpose-h-multi-coco.pth and yolo/yolov8x.pt. Each has its own
  licence, not read: NOT CHECKED.

## 3. The checks

Commands, from `services/`, on one thread (`OMP_NUM_THREADS=1`):

    python -m bodymesh.validate --synthetic --json                 # seed set 0, the pre-registered run
    python -m bodymesh.validate --synthetic --seed-set 1 --json    # every check again on 60 fresh clips
    python -m bodymesh.validate --real --json                      # the court comparison (section 4)
    python -m bodymesh.validate --smoke                            # 2 clips on their own seeds; prints SMOKE only

Seed set 0 uses seeds 0 to 59 and set 1 uses 1,000,000 to 1,000,059. Each MOCK clip runs from 300 ms before
contact to 120 ms after at 240 fps (S0). Errors are 3D distances per joint and frame after both skeletons are
hip-centred, pooled over the clips. The REPORT worlds (M1g without the watch, X1, X2, and after the review M1k,
X3 and R1m) use the first 30 clips of each set, and their rows print the main world's figures on those same
clips where they compare with it. MARGINAL means a PASS within 10% of its bar, as validate prints it: "at least
20% below" is MARGINAL under 22%, "at most 1%" above 0.9%, "at most 2%" above 1.8%, "at least 95%" when the miss
rate is within 10% of the 5% allowed (caught under 95.5%), and "at most 5 deg" above 4.5 deg.

**What git shows.** `validate.py` first appears in 0ea52b1 (8 Dec, 05:29 UTC) with every bar (M1 to M5), the
seeds and the REPORT worlds. The settings, the planted sizes, the baseline's calibration and the two mismatch
worlds are in 33a1ac6 (05:22 UTC), which has no validate code. 6070043 (05:32 UTC) added rows M1h and M2c and
changed M2's description to "by construction for long bones only"; no bar, world, setting or seed changed.
066eea0 added row S0 and made S4 read fusion.synth's defaults. After the independent review (MERGE AFTER FIXES),
commits 2af7b31, ae93187, 0b78afc, ef38fe7 and 0aad875 fixed the guards and the court path, removed M2's wrong
"by construction" note, split C3, and added the REPORT rows marked "added after the review" (M1k, X3, R1m, M2v,
N3s). refine.py's only change is that the solver now reports why it stopped and takes the number of damping
tries as a setting whose default is the old fixed 6, so every registered row prints what it printed before.

**The builder's own statement, which git cannot check.** The first full set 0 run was on 0ea52b1's code; its
JSON (git-ignored) has the same value as the final run below for every bar except M5c's wall time. After it I
added M1h and M2c (each says it was added after the results were seen) and reworded M2; no bar, world, setting
or seed changed. The first `--smoke` run used validate's seeds, as section 2 says. After the review, the
registered rows printed the same values as before on both sets (checked with a diff of the outputs).

### 3.1 The MOCK world: every planted size ASSUMED, and where each level comes from

| row | planted (ASSUMED) | where the level comes from |
|---|---|---|
| S0 | -300 to +120 ms at 240 fps; hips up to 0.3 m off the lens axis; lens 0.25 m above the hips | plain assumption |
| S1 | the mesh model on every 8th frame | the spec's MOCK world |
| S1 | mesh noise 2.5 cm per axis, hip-centred, white | plain assumption; no paper's error was read here |
| S1 | depth offsets from the hip squeezed to x0.85 | plain assumption (a single view's flat depth) |
| S1 | the whole mesh body +8% too far along its sight lines | plain assumption |
| S1b | swaps on 5% of mesh frames: both groups 0.5, arms 0.25, legs 0.25 | plain assumption |
| S2 | 2D noise 4.5 px per axis | near fusion's brief of 1.5 cm across the image (M1e) at S2's focal and range |
| S2 | 2% of 2D points thrown 40 px; 3% missing | the shares are fusion's brief (fusion/synth.py); 40 px is assumed |
| S2 | 1400 px focal length; hips 4 to 5.5 m away | plain assumption (a phone behind the player) |
| S3 | MediaPipe-style 0.58 cm across, 2.32 cm in depth | fusion's brief (1.5 / 6 cm) scaled to FUSION.md R1a's 5.06% |
| S3 | its depth error first-order Markov, 0.9 per 1/240 s | fusion's brief; FUSION.md R5c reports a wandering depth |
| S3 | whole-body swaps on 2% of frames; 3% missing | swaps: plain assumption, no measured rate; gaps: fusion's brief |
| S4 | watch: 2 deg/s, 100 Hz, bias <= 1 deg/s, mounting <= 25 deg, clock <= 3 ms | fusion.synth's defaults |
| X1 | mesh noise correlated 0.9 between mesh frames | an assumption chosen to break the white-noise model |
| X2 | a fixed depth offset per joint and clip, 4 cm sd | a joint-definition mismatch the 2D joints cannot see |
| M1k | 2D noise 1.74 px (4.5 px x k = 0.387), added after the review | the baseline's scale factor, on the 2D |
| X3 | whole-body left-right swaps in the 2D joints on 2% of frames, added after the review | the baseline's swap rate |

The MediaPipe-style scale was fixed on development seeds by `tune.calibrate_mp` so that its median bone wobble
matches the 5.06% FUSION.md R1a measured on raw pose-model output. That measurement is of broadcast-rate video
of professional players (FUSION.md's pro_shape windows), not of the 240 fps phone, and it is the median of
fusion's 12 bones, where bodymesh calibrates its own 14. M1f prints the wobble it gives on the validate clips.
X1 and X2 were registered, with their rows, before any validate result.

### 3.2 Results

Every number is MOCK and was printed by validate. Rows marked * were added after the results were seen; rows
marked + were added after the review. A bar of "20% below" means at least 20% below; "<=" means at most.

| Id | What (all MOCK) | Bar | Set 0 | Set 1 | Result |
|---|---|---|---|---|---|
| M1a | median error vs raw mesh (mesh frames) | 20% below | 20.0 vs 54.9 mm: 63.6% | 20.1 vs 55.4 mm: 63.7% | PASS |
| M1b | median error vs MP-style (every frame) | 20% below | 20.2 vs 20.3 mm: 0.8% | 20.1 vs 20.9 mm: 3.7% | FAIL |
| M1c | raw mesh with swap corrections only (mm) | REPORT | 53.8 | 54.3 | REPORT |
| M1d | raw mesh by straight lines, every frame (mm) | REPORT | 49.6 | 50.7 | REPORT |
| M1e | MP-style at the brief sizes: its error; refined below | REPORT | 52.6 mm; 61.7% | 54.1 mm; 62.8% | REPORT |
| M1f | MP-style median bone wobble (repo: 5.06%) | REPORT | 4.95% | 5.05% | REPORT |
| M1h* | across; along lens (mm): refined vs MP | REPORT | 7.3; 17.2 vs 7.9; 17.6 | 7.4; 17.2 vs 7.9; 18.2 | REPORT |
| M1g | no watch: below mesh; below MP-style (main: 64%; 2%) | REPORT | 61.8%; -2.4% | 63.7%; 2.3% | REPORT |
| X1 | correlated mesh noise: below mesh; below MP-style | REPORT | 52.8%; -23.8% | 53.7%; -24.4% | REPORT |
| X2 | hidden depth offsets: below mesh; below MP-style | REPORT | 50.8%; -47.1% | 51.6%; -51.6% | REPORT |
| M1k+ | 2D noise x k: refined vs MP-style, below | REPORT | 15.6 vs 20.5 mm: 23.9% | 15.2 vs 20.8 mm: 26.7% | REPORT |
| X3+ | 2D swaps: mesh; MP; caught; false | REPORT | 60.5%; -6.3%; 18/18; 0/366 | 61.2%; -4.0%; 19/19; 0/365 | REPORT |
| R1m+ | R1 on MOCK: refined; MP; truth; R1 | REPORT | 4.80; 10.56; 0.30; 0.454 | 4.97; 10.28; 0.40; 0.484 | REPORT |
| M2 | worst bone's length sd / mean, any clip (median clip) | <= 1% | 7.165% (0.304%) | 4.898% (0.315%) | FAIL |
| M2c* | clips over 1%; the worst clip's seed | REPORT | 3 of 60; seed 50 | 2 of 60; seed 1000030 | REPORT |
| M2b | same, medians: raw mesh; MP-style | REPORT | 34.52%; 25.57% | 36.04%; 23.47% | REPORT |
| M3a | swaps caught (95% interval) | >= 95% | 31 of 32: 96.9% (83.8 to 99.9) | 35 of 35: 100% (90.0 to 100) | PASS |
| M3b | false swaps, clean mesh frames (95% interval) | <= 2% | 0 of 737 (0.0 to 0.5%) | 0 of 730 (0.0 to 0.5%) | PASS |
| M3c | missed swaps (seed:mesh frame), printed when any | REPORT | 50:11 | none, not printed | REPORT |
| M4 | elbow at contact: median abs error (90%) | <= 5 deg | 4.96 deg (9.1) | 3.76 deg (10.5) | PASS (MARGINAL set 0) |
| M4b | the same: raw mesh by lines; MP-style (deg) | REPORT | 7.24; 6.94 | 7.58; 6.34 | REPORT |
| C1 | 8 joint angles, median abs error: refined; MP (deg) | REPORT | 2.94; 3.42 | 3.01; 3.40 | REPORT |
| C2 | jitter m^2: truth; refined; MP | REPORT | 1.31e-07; 1.07e-04; 2.98e-01 | 1.14e-07; 1.07e-04; 2.93e-01 | REPORT |
| N1 | elbow_at_contact_deg: refined; MP; mesh by lines | REPORT | 4.96; 6.94; 7.24 | 3.76; 6.34; 7.58 | REPORT |
| N2 | wrist_at_contact_deg (MOCK hand rigid) | REPORT | 8.85; 10.9; 14.8 | 9.32; 11.7; 14.6 | REPORT |
| N3 | shoulder_turn_deg | REPORT | 4.98; 185; 11.3 | 3.91; 95; 11.8 | REPORT |
| N3s+ | shoulder turn: MP swaps off; MP with swaps; refined | REPORT | 4.44; 185; 4.98 | 5.2; 95; 3.91 | REPORT |
| N4 | wrist_release_ms (MOCK hand rigid) | REPORT | 79.8; 91.9; 88.5 | 94.1; 97.5; 98.7 | REPORT |
| N5 | stance_open_deg | REPORT | 6.92; 10.4; 9.81 | 6.83; 10.5; 12.5 | REPORT |
| N6 | hand_vs_front_foot_m | REPORT | 0.0291; 0.0237; 0.0313 | 0.0251; 0.0305; 0.0286 | REPORT |
| N7 | hand_speed_mps | REPORT | 0.58; 0.583; 0.808 | 0.478; 0.58; 0.965 | REPORT |
| N8 | contact_height_m | REPORT | 0.00815; 0.0057; 0.0288 | 0.00695; 0.0056; 0.023 | REPORT |
| C3+ | final solve: converged; stalled; at the step limit | REPORT | 2%; 10%; 88% | 2%; 13%; 85% | REPORT |
| M2v+ | converged solve: M2; M4; M1b below MP | REPORT | 0.414%; 5.12 deg; 0.9% | 0.450%; 3.75 deg; 3.4% | REPORT |
| M5a | importing bodymesh imports no torch or body-model package | none | none | none | PASS |
| M5b | files in services/bodymesh that are not .py or .md | none | none | none | PASS |
| M5c | package tests, one thread | pass, <= 25 s | 58 passed, 1 xfailed; 17.8 s | 58 passed, 1 xfailed; 19.2 s | PASS |

Set 0 printed "7 PASS (1 MARGINAL), 2 FAIL, 36 REPORT, 0 NOT RUN in 320 s; exit 1" and set 1 "7 PASS (0
MARGINAL), 2 FAIL, 35 REPORT, 0 NOT RUN in 308 s; exit 1" (the two ran side by side, with other work on the
machine). That is over the spec's 4 minutes; the converged-solve row M2v takes about two minutes of it (limit
11). In M2v, 60 of 60 and 59 of 60 final solves converged.

The N rows are median absolute errors against the truth over 60 clips, each skeleton measured with the repo's own
functions in its own metres. C3 replaces an earlier C3 ("stopped on its own": 12% and 15% before the review), which
counted stalls as convergence.

**Why M2 fails: the solver stops early, not the bone term.** Until the review this page blamed the 2 mm bone term;
that was wrong. Row M2v runs the same clips with the final solve allowed to converge (150 steps, 25 damping tries):
the worst bone falls from 7.165% to 0.414% on set 0 and from 4.898% to 0.450% on set 1, so M2 would pass on both,
and the same 2 mm term then holds the short wrist-to-index bone too. The registered solve stops after 12 steps on
most clips (C3: 88% and 85% at the step limit) or stalls when six damping tries find no lower cost (10% and 13%).
The review traced set 0's worst clip, seed 50 (M2c), to a stall that started from the one missed leg swap (M3c
50:11). The registered M2 FAIL stands, because the 12-step solve is the registered setting.

**The 12-step limit is a hidden regulariser.** The same converged solve moves M4 the other way: 5.12 deg on set 0,
above the 5 deg bar, and 3.75 deg on set 1 (M2v). So the early stop helps the elbow angle and hurts bone steadiness,
and the registered M4 PASS (MARGINAL on set 0) leans on it as well as on the tuning rule, which used the same 5 deg
as its limit on development seeds. M1b barely moves (0.9% and 3.4% below).

**Why M1b fails, and why that verdict is fragile.** Three things push it towards FAIL and one pulls the other way;
before the review this page named only the first:
- The baseline's size. Its noise was scaled down (by k = 0.387) until its bone wobble matched the 5.06% of
  FUSION.md R1a (M1f prints 4.95% and 5.05%). That figure was measured on broadcast-rate video of professional
  players, not on the phone, and bone wobble sees only the fast part of an error. At fusion's brief sizes the
  refined joints are 61.7% and 62.8% below the baseline (M1e).
- The 2D input keeps the brief's full noise (4.5 px, S2) while the baseline that stands for the same MediaPipe
  has its noise across the image cut by k, so the simulated MediaPipe 3D is 1/k, about 2.6 times, more precise
  across the image than MediaPipe's own 2D. With the 2D noise scaled by the same k, M1b gives 23.9% and 26.7% below
  on 30 clips (M1k), above the bar. M1h shows where the error sits: mostly along the lens, for both.
- The tuning traded 3D error for the elbow: on development clips it raised the median 3D error from 20.1 to
  23.1 mm (tune.py's printout as the review re-ran it, section 2) to bring the elbow under 5 deg.
- In the other direction, the baseline's white noise at 240 fps is kind to the smoother; real MediaPipe errors
  on neighbouring frames are correlated.

So M1b's FAIL says: against a baseline this precise, with 2D joints this noisy, the refinement does not win.
Real MediaPipe's 3D error on the phone, and its 2D noise, are both unmeasured; the court test (section 4) is what
can settle it.

**What reads as weak even where it passes.** M3a passes on its point estimate, but the 95% interval of set 0 (83.8
to 99.9%) reaches far below 95%: 32 and 35 swapped frames cannot show a 95% rate firmly. M3b's threshold was chosen
as the smallest that flagged no clean development frame, and every value in the tuning grid flagged none (tune.py's
printout as the review re-ran it), so no false swap is what the tuning aimed at. M5a and M5b check structure, not
accuracy, and pass by construction of the package. M1a compares against the raw mesh, which the smoother starts
from, so a pass is expected; its size is the result.

**N3's MediaPipe-style column (185 and 95 deg).** Row N3s, added after the review, prints the baseline's
shoulder-turn error on the same clips with its planted whole-body swaps switched off: 4.44 deg on set 0 and 5.2 deg
on set 1, against 185 and 95 with them. A swapped frame turns the shoulder line by half a turn, and physics.metrics'
shoulder_coil takes the frame furthest from the heading at contact, so a few swapped frames dominate the number.
Without swaps the baseline and the refined joints are close on this number: the baseline is better on set 0 (4.44
against 4.98 deg) and worse on set 1 (5.2 against 3.91 deg). The review's probe, on 12 clips, found the swap-free
baseline better; set 1 does not repeat that. Either way, the 185 and 95 against 4.98 and 3.91 contrast exists only
because the baseline gets swaps and the refined joints' 2D input does not.

**When the 2D joints swap too (X3).** With whole-body swaps in 2% of the 2D frames, the refined joints stay 60.5%
and 61.2% below the raw mesh but fall to -6.3% and -4.0% against the baseline (from 2.5% and 2.4% on the same clips
without them, M1k's comparison), and the swap test still caught 18 of 18 and 19 of 19 planted mesh swaps with no
false ones (0 of 366 and 0 of 365). So isolated 2D swaps cost accuracy but did not make the swap test relabel a
correct mesh frame on these clips; long runs of swapped 2D frames were not simulated (limit 5).

**The court test on MOCK (R1m).** The registered R1 metric, run on 30 MOCK clips with the nominal watch axis and a
refit without the watch, gives 0.454 and 0.484 on set 0 and set 1 (refined 4.80 and 4.97 rad/s, the baseline 10.56
and 10.28); the truth scores 0.30 and 0.40 rad/s. So the registered test can pass and is not swamped by roll leaking
through the nominal axis, at least in MOCK.

### 3.3 The court run

`--real` printed row R0, "0 of 0 clips have model outputs; 0 entered", NOT RUN, and the summary "0 PASS (0
MARGINAL), 0 FAIL, 0 REPORT, 1 NOT RUN in 0 s; exit 3". No model output exists yet, so it compared nothing.
Section 4 is the test it will run once the Mac runner has written outputs.

## 4. The pre-registered court test (check R1), registered before any model output exists

Report only, labelled PREDICTED. It needs the Mac runner's outputs, so it cannot run before Thursday.

- **Hypothesis.** On real hits, the refined forearm turns at the rate the watch measures more closely than
  MediaPipe's forearm does.
- **Metric.** For each data-session hit with a model output and a watch window fusion can tie to the clip's
  clock: refit **without** the watch term (so the gyro is held out), then the median over the gyro's samples of
  |forearm turn rate from the joints - the gyro's turn rate across the forearm's nominal axis| for the refined
  joints and for MediaPipe's joints from the swing file. The nominal axis is used for both (no fit to either), so
  the gyro is not used to choose anything. R1 = median over hits of the refined error / median over hits of
  MediaPipe's error.
- **Pass bar.** R1 <= 0.8 (at least 20% closer, M1's margin) over at least 20 hits. Fewer than 20 hits with a
  watch window: NOT RUN, exit 3, and no ratio is given anywhere, the JSON included (it keeps the hit count only;
  changed after the review, which found the ratio written there).
- **What would falsify it.** R1 above 0.8 on 20 or more hits: the refinement does not make the forearm's motion
  more right than MediaPipe on court, whatever the MOCK checks say.
- **The comparison rows** (REPORT): the worst bone's length spread, the hitting wrist's jitter, the 8 joint
  angles' differences, and the 8 swing numbers computed both ways with the repo's own functions.
- **Exact command**, from `services/`, once the runner has written outputs for the data sessions:

```
python -m bodymesh.run_model --session 2026-12-05-data1 --model sam3d_body
python -m bodymesh.validate --real --json
```

The default `--real` run reads every data session (role `data` in the folder name) and is the registered test;
`--session` picks a subset; `--raw-dir` says where the raw session folders are (fusion's watch reader opens them).
It never opens data/processed/trials: before fusion reads a hit's sync file and raw session folder, both are
checked as every other file is, and the watch is skipped with its reason when either fails (added after the
review). It exits 3, never 0, when nothing was compared, and 2 on any damaged or missing input (a session.yaml,
a sync file or a model output that cannot be read, or a missing folder given on the command line), never 1,
which means R1 FAIL.

## 5. Limits and assumptions, most serious first

1. **M1b fails, and the verdict rests on two unmeasured things.** The MediaPipe-style baseline was scaled
   (before any validate run) so its bone wobble matches 5.06%, the one MediaPipe measurement the repo has
   (FUSION.md R1a), which comes from broadcast-rate video of professional players, not from the phone. That
   makes its median 3D error 20.3 and 20.9 mm, next to the refined joints' 20.2 and 20.1 mm (M1b, M1h). The 2D
   input keeps the brief's full noise while the baseline's is cut by k; with both scaled alike M1b gives 23.9%
   and 26.7% (M1k, added after the review). At fusion's brief sizes (an assumption in the brief) the refined
   joints are 61.7% and 62.8% below (M1e). The tuning also gave up about 3 mm of 3D error on development clips
   for the elbow (section 2). The court test (section 4) is what can settle it.
2. **The registered solve stops early, and that decides two bars.** The final pass stops at 12 steps on most
   clips, or stalls (C3). M2 fails because of it (M2v: a converged solve gives 0.414% and 0.450%, a pass on
   both sets), and M4 passes partly because of it (M2v: 5.12 deg and 3.75 deg when converged). The registered
   verdicts keep the 12-step solve; changing it now would be choosing a setting after the results, so it is
   reported, not changed. The earlier claim on this page that M2 fails "by construction" on the short
   wrist-to-index bone was wrong, and is withdrawn.
3. **The mesh model's errors are assumed, and the main world matches the fit's own error model.** Every planted
   size of the stand-in mesh model (S1, S1b) is a plain assumption: no paper's reported error was read for this
   build (web reading was for licences only). The main world plants exactly the two systematic errors the fit
   models (a scale along the sight lines, a depth squeeze) and white noise. M1a passes in the main world and in
   both mismatch worlds (X1, X2), but against the baseline the mismatch worlds lose badly (X1, X2).
4. **One simulator for the truth.** The true swing is fusion.synth's: a right-hander, planted feet, the hand
   rigid with the forearm. So the wrist angle never changes in the MOCK world and its rows (N2, N4) only show
   noise. The main world's 2D joints never swap; X3 (added after the review) adds whole-body 2D swaps at 2% and
   shows what they do, but real MediaPipe may swap more often, or one limb at a time.
5. **The swap test trusts the 2D labels.** It compares each mesh frame with a first pass that follows the 2D
   joints. Where the 2D joints themselves swap for many frames in a row, the first pass follows them and the test
   would "fix" a correct mesh frame into the wrong labels. X3's isolated 2% swaps did not do that on these clips.
6. **A mesh joint is not MediaPipe's landmark.** A body model's hip sits inside the pelvis and its hand joint is
   not MediaPipe's index point. X2 plants a fixed hidden depth offset per joint to show what such a mismatch
   does; a fixed offset across the image is not simulated (the 2D joints would pull it, and their own landmark
   definition would win). Shoulder width and hip width are held to 2 mm, as in fusion: fine in MOCK, where bones
   are rigid, but these are the least rigid pairs on real MediaPipe output.
7. **The watch term uses the turn rate across the forearm only**, not its roll or full orientation, and the
   forearm's axis in the watch is fitted to the first pass. In the MOCK world it changes little (M1g against
   M1a and M1b).
8. **The real path is untested on real files.** --real, the contract reader and the runner's conversions are
   tested on MOCK files under pytest's tmp_path only. The runner's model calls and the SAM 3D Body keypoint names
   are NOT CHECKED against the released code. No swing file carries a focal length, so the runner always
   ASSUMES the repo's guess (1400 px at 1920 px wide) and records it as ASSUMED; if the model ignores the camera
   it is given (its README's default estimates its own), the recorded intrinsics are not the ones it used. The
   contract's per-joint confidences are checked but not used.
9. **"The 12 numbers".** The spec asks for the 12 numbers; the repo defines no list of twelve. The comparison
   uses the 8 skeleton numbers the repo computes (physics.metrics.measure's five, hand_vs_front_foot, and
   measure.body.body_numbers' hand speed and contact height), each skeleton in its own metres.
10. **Licences.** GVHMR's weights licence, the SMPL and SMPL-X terms, and the licences of GVHMR's other
   checkpoints (DPVO, HMR2, ViTPose, YOLOv8) and of SAM 3D Body's detector and MoGe2 are NOT CHECKED. Read them
   before running either model, even for research.
11. **Run time.** With the rows added after the review, each `--synthetic` run takes 320 s and 308 s on one thread
   (the converged-solve row M2v alone takes about two minutes), over the spec's 4 minutes and under 10.
12. **What was not built:** no model run, no GVHMR world-frame root path used by the smoother (the contract keeps
   it), no per-player bone lengths from a session (the smoother takes them when given), no second camera.
