# courtunit: two checks for the court ball unit session

**Report only.** Nothing in the coach, the trials, the measuring code or the model imports `courtunit`. It reads
files and prints a verdict. It writes a file only where you say (`--json`, `--out`), and never over an existing one.

**Tested on MOCK frames only.** Every frame in the tests is a court drawn by code from a known camera. No real court
frame has been through `courtunit place` yet. Treat its first real use, on Fri 15 Jan 2027, as its test.

Labels on this page and in every output:

- **MEASURED**: found in this frame (line pixels), clicked by a person, typed from the radar gun, or the measuring
  code's speed from a real recording.
- **PREDICTED**: worked out by a camera fitted to this frame, with the standard court sizes.
- **ASSUMED**: a standard court size, or a threshold chosen by hand.
- **MOCK**: a drawn court or made-up shots (all the tests).

## Why it exists

The 11 Dec court session gave no ball outcomes. In camera A's view the left front corner sat about 17 px outside the
frame, the out line was above the top edge, and no short line or T was visible. So the wall and floor maps could not
be solved, and the wall point stayed PREDICTED. `courtunit place` catches that at the court, from one frame, before
any ball is hit. `courtunit radar` checks the speed against a radar gun, shot by shot.

## How it splits the work with placement

- **placement** (`python -m placement plan`, PLACEMENT.md) plans the phone's spot **before** you go: where to put
  the tripod, how high, which way to aim. It works from a model. It has no frame.
- **courtunit place** checks a **real frame at the court**: is everything actually in view? GO or MOVE THE PHONE.
  PLACEMENT.md lists "a check of a real first frame" as not built. This is that check.

placement refuses outside importers, so courtunit copies the numbers it needs and credits them (the 20 px edge
margin, its fitted 11 Dec placement for the bad MOCK view, its ranked 1x spot for a test).

One difference to know. You asked for the out line's two ends in camera A's view. placement's ranked 1x spot gives
up the out line (4 wall marks, no self-check). So on that spot `courtunit place` says MOVE THE PHONE (the out line is
above the frame), and `--no-out-line` says GO (tested on a MOCK frame of that spot). Decide which you want before the
day.

## 1. `courtunit place`: is everything in view?

Run from `services/` with the environment active. Clamp the phone, start recording (or take one still from the
same spot), copy the clip or still to the laptop, then:

```
python -m courtunit place --frame ~/Desktop/IMG_0001.MOV --camera A
```

For the iPad (camera B, at twoview's spot by the front wall):

```
python -m courtunit place --frame ~/Desktop/IPAD_0001.MOV --camera B
```

It takes about 5 seconds for a good view, and up to about 15 seconds when it also works out how to move.

- `--frame` takes a still (PNG or JPEG) or a clip. With a clip it tries 4 frames a second from the start, for up
  to 5 seconds, and uses the first frame it can judge.
- `--fov 69` gives the lens's field of view in degrees. Without it, a clip's GhostCapture sidecar is read. With
  neither, the fit tries 60 to 100 degrees, which leaves it looser.
- `--json ~/Desktop/placeA.json` also saves the report.
- Exit code: 0 GO, 2 MOVE THE PHONE, 3 CANNOT TELL, 1 a problem with the input.

### What each check means (camera A, behind the court, facing the front wall)

| Check | Why it matters |
|---|---|
| left front corner at floor level | the floor map and the wall map both use it |
| right front corner at floor level | the same |
| left and right ends of the out line | the wall map's self-check (two more marks than it needs) |
| left and right ends of the short line | floor points for the floor map |
| the T | a floor point for the floor map |
| the floor 5 to 9 m from the front wall, wall to wall | drives land there (BOUNCE.md); bounce's grid, all 25 points |

Camera B (by the front wall, facing back): 6 or more court landmarks in view (twoview calibrates from 6), the T,
the hitting spot (5.0 m from the front wall, 4.7 m from the left wall, 1 m up) within 30% of the frame's size of its
middle, and the long side level (roll within 3 degrees). This list is ASSUMED from TWOVIEW.md.

### What the words mean

- **seen (MEASURED)**: two court lines running different ways were found meeting where the point should be.
- **in view**: seen, and at least 20 px inside every edge (at 1920 px wide; ASSUMED, as placement).
- **not seen; 17 px outside the left edge (PREDICTED)**: the point was not found, so the fitted camera says where it
  is. If the lines leave the camera loose, every camera that fits them is asked, and the range is printed.
- **should be in view but not found**: the fit puts it inside the frame, but no lines meet there. Someone may be
  standing on it. Clear it and run again.

### The verdict

- **GO**: every check passes.
- **MOVE THE PHONE**: something is outside, or within 20 px of an edge. It says which way (pan, tilt, step back),
  then the smallest pan and tilt that would fit everything. If no turn fits, it gives the smallest step back (and
  up or down), and the same for a 100 degree lens (the 0.5x lens, if it films at the frame rate you need). All
  PREDICTED. Move, then run it again.
- **CANNOT TELL**: the frame is too dark, burnt out, flat, blurred or has no court lines (it says which, with the
  number), or the lines do not fix the camera.

### How it works, in short

1. **The frame.** Brightness, contrast and line sharpness are measured first. The painted lines are found as thin
   dark bands in a "grey less redness" picture (a black-hat filter), and the wall and floor edges as brightness
   steps. This is autocal's method, copied in part (autocal refuses outside importers).
2. **The camera.** A grid of camera positions and aims near where camera A or B stands projects the standard court
   onto the frame. Each pose scores how much court line lands on found lines. The 8 best are refined by robust least
   squares. A pose counts only if 3 or more court lines match, in 2 or more directions, half the in-view line is
   found, and at most 40% of the found line pixels lie off its court lines. That last rule stops a far-away camera
   squeezing the whole court onto the two lines it can see. Every other pose within 10% of the best is kept, and
   the checks must hold for all of them.
3. **The checks.** Each point is projected: `(u, v) = f (Xc_x, Xc_y) / Xc_z + (cx, cy)` with `Xc = R (X - C)`.
   Its distance inside the frame is the smallest of u, W - 1 - u, v and H - 1 - v (negative is outside).

### If the lines are not enough: `--clicks`

Click the marks on mapclick's page (MAPCLICK.md) and save. Copy its `pilot_eye_clicks.yaml` (in
`data/processed/mapclick/<session>/`) to the Desktop, then:

```
python -m courtunit place --frame ~/Desktop/IMG_0001.MOV --clicks ~/Desktop/pilot_eye_clicks.yaml
```

A plain YAML file also works: one line per mark, `t_point: [960, 820]`, with the names mapclick uses, plus
`not_in_view: [front_left, out_left]` for marks you looked for and could not see. Clicked marks are MEASURED (a
person's clicks; nothing checks they are on the right mark). With 4 or more clicks the camera is fitted to them (rms
6 px allowed). With fewer, marks listed under `not_in_view` still give MOVE THE PHONE, without a direction.

## 2. `courtunit radar`: does the speed agree with a radar gun?

Before hitting, write the sheet (one row per shot, the reading blank):

```
python -m courtunit radar-template --out ~/Desktop/radar.csv --shots 60
```

Type the gun's reading for each shot in mph. After `measure.build` has made the session's hit table:

```
python -m courtunit radar --hits ../data/processed/sessions/<session>/hits.parquet --radar ~/Desktop/radar.csv
```

- It pairs each typed reading with **speed_launch_mps** for the same shot: the launch speed with drag removed
  (measure/build.py). Shot ids match the hit number, or the hit_id, or the hit_id's last number.
- Units come from the column name: `radar_mph`, `radar_kmh` or `radar_mps`, or give `--units`.
- **The bar (ASSUMED):** the measured speed within 10% of the radar on 9 shots in 10, over 50 or more paired
  shots: **PASS**. Fewer than 9 in 10: **FAIL**. Fewer than 50 pairs: **NOT ENOUGH SHOTS**.
- **speed_wall_mps is refused.** It is the speed at the front wall, after drag, so it is always lower. Pairing it
  (`--column speed_wall_mps`) prints a loud warning and the verdict NOT VALID.
- **Off-axis gun.** A gun aimed theta degrees off the ball's line reads v cos(theta), so it reads low, never high.
  If the radar is low on 3 shots in 4 and the median ratio is under 0.97, it prints the angle that would explain it,
  theta = arccos(median ratio). The bar is not corrected. A radar reading high is flagged (units? shot ids?).
- **Shot ids out of step.** If moving every reading 1 to 3 shots would make far more agree, it warns. It never
  shifts them itself. Ids that match no hit, and ids typed twice, are listed and left out.
- Exit code: 0 PASS, 2 FAIL, 3 NOT ENOUGH SHOTS, 4 NOT VALID, 1 a problem with the input.

## 3. The court day, in order (Fri 15 Jan 2027)

1. Clamp the iPhone (camera A, behind, central, 240 fps) and the iPad (camera B, at twoview's spot). Use placement's
   plan for where.
2. Take a frame from each and run `courtunit place` on each (camera A, then camera B). Move until both say GO.
   Do not touch the clamps after that.
3. Clap (both devices hear it) to tie the recordings together.
4. Click the court with mapclick for each spot (MAPCLICK.md section 2).
5. Hit. One person reads the radar gun after every shot and types it into the radar sheet.
6. Build the session, then run `courtunit radar` on the hit table and the sheet.
7. Then the existing steps: bounce and its court test (BOUNCE.md section 4), then shotq (SHOTQ.md).

## 4. The checks behind this page (all MOCK)

`python -m pytest courtunit -q` runs 41 tests in about 20 s on one thread.

| Test | Result |
|---|---|
| A good camera A view (3.25 m behind the back wall, 1.0 m up, 1x lens) | GO; every point seen (MEASURED) |
| ... the fitted lens position | within 0.5 m of the drawn one |
| The 11 Dec-like view (below) | MOVE THE PHONE |
| ... the left front corner | "outside the left edge" (drawn 16 px out; found 8 to 14 px out) |
| ... the out line's ends; the T; the bounce zone | above the top edge; below the bottom; 0 of 25 points |
| ... the advice | "step back" |
| The same view, no field of view given | MOVE THE PHONE (4 runs: 2 seeds, with and without a player; not a test) |
| placement's ranked 1x spot | MOVE THE PHONE (only the out line); GO with `--no-out-line` |
| Camera B at twoview's spot | GO |
| A spot panned 12 deg too far right | advice "pan left" |
| Dark, flat, blurred, line-free and tiny frames | refused in plain words (CANNOT TELL from the command) |
| A clip that starts dark | the first usable frame is used; an all-dark clip says how many frames were tried |
| Clicks: true clicks on the good view; 3 clicks on the 11 Dec view plus `not_in_view` | GO; MOVE THE PHONE |
| Clicks: too few, or two 300 px mis-clicks | CANNOT TELL; refused as "do not agree with one camera" |
| Radar: perfect readings in mph, km/h, m/s; by hit_id | PASS; converted |
| Radar: 49 shots; 50 shots with 45 or 44 within 10%; exactly 10% off | NOT ENOUGH SHOTS; PASS; FAIL; counts as within |
| Radar: speed_wall_mps | NOT VALID, with the warning |
| Radar: every reading one shot late | warned, not shifted; FAIL |
| Radar: gun 25 deg off-axis | angle 25 deg reported; FAIL (cos 25 = 0.906 is 10.4% off) |
| Paths under data/raw or data/processed/trials; an existing output | refused |
| Nothing imports courtunit; it imports no frontier package | holds |

The 11 Dec-like view is placement's fitted 11 Dec placement (PLACEMENT.md section 4, 69 deg row): the lens 0.76 m
from the right wall, 7.51 m from the front wall, 1.40 m up, yaw -2.0, pitch 0.4.

## 5. Limits, most serious first

1. **No real frame yet.** The drawn court has clean red lines, even light and no glass. A real court has worn
   paint, a glass back wall with reflections and frames, HLG colour, people and a ball. The thresholds (all ASSUMED)
   may refuse a real frame, or find lines that are not there. `--clicks` is the way round it.
2. **A loose view can give a narrow wrong range.** On the 11 Dec-like view the fitted cameras put the left corner
   8 to 14 px outside; the drawn truth is 16 px outside. The verdict was right, the pixel number was not exact.
   Read "N px" as a direction and a rough size.
3. **The checks hold for all plausible cameras, but a camera can be wrong in a consistent way** (two lines can fit a
   mirror or a shifted court). The 40% rule caught the cases seen in the tests; it is not proof.
4. **The advice is a model's.** It moves a fitted camera. Lens distortion is ignored, and the steps back assume the
   room behind the glass exists. Run `place` again after every move. For planning, use placement.
5. **Requirement lists are choices.** The out line is required by default, unlike placement's ranked 1x spot. The
   20 px margin, the 30% centre band and the 3 degree roll are ASSUMED.
6. **Radar.** The 10% and 9 in 10 bar is the session plan's, not measured. Shot ids are typed by hand. The cos
   model assumes the gun reads the ball's peak speed near the racket; a gun that reads later in flight reads lower
   for another reason too.
7. Not built: a live camera preview, portrait frames, lens distortion, a check of the player's box in view
   (placement models it), and any use of a real court frame.
