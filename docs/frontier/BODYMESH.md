# bodymesh: a body mesh model's joints, refined with 240 fps, fixed bones and the watch

Frontier build 19. Code: `services/bodymesh/`. Owner: aryan.

**REPORT ONLY.** Nothing here is read by the coach, the trial runner, the measuring code, the model or the web
app, and it never changes the counted skeleton or any number in the hit table. Every result on this page was
printed by `python -m bodymesh.validate` and carries its label: **MOCK** for the simulated swings; on court data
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

### The watch

fusion's watch reader (`fusion.io.watch_window_or_reason`, read only) gives the gyro on the swing file's clock
when fusion can tie the clocks. The gyro's turn rate across the forearm's axis, |w - (w . a) a|, does not depend
on the forearm's roll or on the camera, so it can be compared with how fast the refined forearm's direction
turns. The axis a in the watch's own axes starts at fusion's nominal mounting and its two free numbers are
fitted to the first pass's forearm (a robust fit), because a watch can sit up to 25 degrees off nominal and the
roll rate (up to 2,500 deg/s) would leak into the term. Samples near the gyro's range are left out, and the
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
the analytic Jacobian against central differences on every column of a small clip. One clip of 101 frames takes
about half a second.

### Settings, chosen on development seeds only

`python -m bodymesh.tune` chose them on development seeds (50,000 and up); validate uses seeds 0 to 59 for seed
set 0 and 1,000,000 to 1,000,059 for set 1, so no validate clip was tuned on. The rule (fixed in tune.py before
any validate run): one setting at a time from the starting values, keep the value with the lowest median 3D
error among those whose median elbow error at contact is at most 5 degrees. The first rule chose by the 3D
error alone; it was changed to this one on the development seeds, before any validate run, when the elbow error
there stayed near 9 degrees (git shows both versions only in the final form, inside one commit). The swap
threshold is the smallest value that flagged no clean development frame.

| setting | start | chosen (12 dev clips) |
|---|---|---|
| Huber threshold on smoothness (sizes) | 2 | 1 |
| acceleration size, elbow, wrist, index (m/s^2) | 150 | 600 |
| acceleration size, other joints (m/s^2) | 40 | 40 |
| mesh noise along the lens (m) | 0.06 | 0.10 |
| 2D noise (px) | 5 | 3 |
| swap threshold (m, 40 dev clips) | 0.05 | 0.02 |

On the development clips the chosen threshold caught 91.7% of swapped (frame, group) pairs with no false flag;
that is below M3's 95% before any validate run.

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
| left / right index (19, 20) | SMPL 22, 23 (hands); SMPL-X left/right_index1 | the index base keypoint (NOT CHECKED) | approximate point |
| left / right hip (23, 24) | 1, 2 | left_hip, right_hip | a body model's hip sits inside the pelvis |
| left / right knee (25, 26) | 4, 5 | left_knee, right_knee | |
| left / right ankle (27, 28) | 7, 8 | left_ankle, right_ankle | |

### The model-output contract and the Mac runner

One JSON per hit, `data/processed/frontier/bodymesh/outputs/<session>/<hit_id>.json` (git-ignored): for each
processed frame its time on the swing file's clock, its clip frame, the 15 joints in the camera frame in metres
with a confidence each, the camera intrinsics used, and optionally a world-frame root path. Every joint must be
three finite numbers, so a null joint is a damaged file. `contract.from_named_keypoints` converts SAM 3D Body's
named keypoints; `contract.from_smpl_joints` converts the joints GVHMR's SMPL-X (or SMPL) parameters give through
the body model, on the Mac. Neither model is imported here.

`python -m bodymesh.run_model --session S --model sam3d_body|gvhmr [--every 8]` checks every output path first,
then imports torch and the model inside the function; with no torch it exits 2 with a plain message and writes
nothing. Its two model calls are NOT CHECKED against the released code. It never downloads weights or
body-model files, and nothing it writes is committed.

### The candidate models and their licences

Read on 8 Dec 2026 from each project's own published files. "Allowed" means what the text read says; this is
not legal advice.

| model | code licence | weights licence | body-model dependency | commercial use |
|---|---|---|---|---|
| SAM 3D Body | SAM License, last updated 19 Nov 2025 (https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE, read 8 Dec 2026) | the same SAM License: the README says "The SAM 3D Body model checkpoints and code are licensed under SAM License" (https://github.com/facebookresearch/sam-3d-body/blob/main/README.md, read 8 Dec 2026); checkpoints need an access request on Hugging Face | Momentum Human Rig (MHR): Apache License 2.0 (https://github.com/facebookresearch/MHR/blob/main/LICENSE, read 8 Dec 2026) | the SAM License text has no non-commercial clause; it grants use, copying, distribution and derivative works, with conditions (trade controls, no military or ITAR uses, acknowledge it in publications, pass the licence on). MHR: Apache 2.0 allows it |
| GVHMR | "educational, research and non-profit purposes only. Any modification based on this work must be open-source and prohibited for commercial use" (https://github.com/zju3dv/GVHMR/blob/main/LICENSE, read 8 Dec 2026) | NOT CHECKED: docs/INSTALL.md says downloading the pretrained models means agreeing to "the corresponding licences", which I could not read | SMPL-X (it predicts SMPL-X parameters) and SMPL (rendering and evaluation), per docs/INSTALL.md (https://github.com/zju3dv/GVHMR/blob/main/docs/INSTALL.md, read 8 Dec 2026); their terms NOT CHECKED (smpl-x.is.tue.mpg.de and smpl.is.tue.mpg.de were unreachable from here) | No for the code, by its licence; commercial use needs the authors' permission (the licence gives a contact) |

## 3. The checks

RESULTS_PLACEHOLDER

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
  watch window: NOT RUN, exit 3, the ratio kept in the JSON marked not a result.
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
`--session` picks a subset. It never opens data/processed/trials, and it exits 3, never 0, when nothing was
compared.

## 5. Limits and assumptions, most serious first

LIMITS_PLACEHOLDER
