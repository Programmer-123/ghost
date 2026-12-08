# synthview: what a frozen video encoder could read from the back-wall view

Report only. Everything on this page with a number is either MOCK (made from synthetic renders) and printed by
`python -m synthview.validate --synthetic`, or a setting printed by the same command. Every MOCK result uses the
STAND-IN encoder, a fixed hand-made feature map: it says nothing about how well a real video encoder would do. No
real encoder has run anywhere for this page.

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
  ASSUMED, no source: nothing in the repo measures how aryan's court looks on camera.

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
no symlink on the way and no "trials" part in any case. The hit table is read with coach.hits.read_parquet,
session.yaml with yaml.safe_load and clips with cv2.VideoCapture, each on a checked path.

**The Mac runner** (`run_encoder.py`) writes the same contract from a real frozen encoder. It imports torch only
inside its run function and exits 2 without it. Its model calls are NOT CHECKED against the released code.

## 3. The checks

TBD

## 4. The pre-registered court test (report only)

TBD

## 5. Limits and assumptions, most serious first

TBD
