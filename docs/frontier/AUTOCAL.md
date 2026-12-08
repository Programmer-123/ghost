# autocal: place the phone from the court lines, with no tape measure (`autocal`)

**Report only.** Nothing in the coach, the trials, the measuring code, the model or the web app imports
`autocal`. It writes new files to a folder you name with `--out`, never overwrites a file, and never edits
session.yaml or pilot_eye.yaml.

**Verdict on the simulation (MOCK).** A1, A2, A3 and A6 hold on both seed sets. A4 (an honest error bar)
and A5 (no confident wrong answer on hard views) passed on seed set 0 and failed on seed set 1, so they are
not met: one view's error was 10.8 times its stated sd, and two hard views were reported found more than
50 cm off. No real court frame has been through it. Details in section 3.

Labels used on this page:

- **MOCK**: simulated. Every number in section 3 is MOCK: it comes from rendered court views.
- **PREDICTED**: what autocal says for a real recording. There is no court recording in the container yet,
  so no PREDICTED number appears on this page.
- **MEASURED**: only the tape-measured phone position in session.yaml and the hand-clicked wall points in
  pilot_eye.yaml, which `--real` compares against. autocal itself measures nothing.
- **ASSUMED**: a setting chosen by hand. Each one is named where it is used.

## 1. What it is

Today every session needs a tape measure: the phone's distance from the front wall, from the forehand side
wall and its height (session.yaml `phone:`), plus four wall points clicked by hand in a frame
(pilot_eye.yaml `wall_px`). autocal finds the court's painted lines and wall corners in a few frames of the
phone's own clip, matches them to the standard squash court with no clicks, and solves where the phone stands
and where those four wall points are, each with an error bar. In Ghost's loop (film, measure, predict, pick a
fix, test it) it sits beside the measure step as a check on the tape. It does not replace the tape: the court
test (section 4) has not been run, and seed set 1 shows confident wrong answers (A5).

How to run it on one clip (from `services/`):

```
python -m autocal.place --clip ../data/raw/sessions/<name>/phone/<clip>.MOV --out ../data/processed/frontier/autocal/x
```

It prints and writes new files `suggested.yaml` and `suggested.json`: a `phone:` block and a `wall_px:` block
to compare with your tape and your hand clicks. Each block carries the key
`source: autocal PREDICTED (not tape, not hand clicks)` inside it, so the label survives a paste, and the JSON
is labelled PREDICTED with `report_only: true`. **Never paste them into a session.yaml or pilot_eye.yaml that
the trials or results.json use**: the measuring code would take them for tape and hand clicks. The lens
position carries an sd; the wall points' `sd_px` is printed with a note that it is not calibrated (about 3.6
times too small in simulation, the REPORT under A4). If the lines do not fix the phone well enough it says
"not found" and why, and suggests nothing; but a "found" is not proof (A5 on seed set 1).

## 2. How it works

### The court it looks for

Court coordinates are the repo's: x across from the left wall (0) to the right wall (6.40) as you face the
front wall, y up, z from the front wall (0) to the back wall (9.75), in metres.

| Size | Value | Source in the repo |
|---|---|---|
| Court length, width | 9.75 m, 6.40 m | `physics/ball.py` COURT_LENGTH_M, COURT_WIDTH_M |
| Tin top, front and back out lines | 0.48 m, 4.57 m, 2.13 m | `physics/ball.py` TIN_M, FRONT_OUT_M, BACK_OUT_M |
| Short line, front edge from the front wall | 5.44 m | `physics/ball.py` SHORT_LINE_M |
| Front-wall service line | 1.78 m | `acoustic/geometry.py` SERVICE_LINE_M |
| Line width, service box inside size | 50 mm, 1.60 m | WSF numbers as typed in `twoview/court.py` (copied as numbers) |
| Short line from the back wall | 4.26 m (9.75 - 5.44 - 0.05) | follows from the two rows above; matches the spec |
| The wall points | tin, service line and out line ends | `measure/pilot.py` KNOWN_WALL_POINTS (imported) |

Which edge of each 50 mm band sits at the quoted height is ASSUMED: the tin's top edge at 0.48 m, the lower
edge of the service line at 1.78 m and of the out lines at 4.57 m and 2.13 m, the front edge of the short line
at 5.44 m. A court painted the other way moves a line by 5 cm.

The model has 11 painted bands (tin, service line, front out line, both side out lines, short line, half
court line, the four service-box lines) and 5 corners where surfaces meet (both front corners, and the floor
along the front and both side walls).

### Finding the lines (`autocal/lines.py`, cv2 only)

Several frames of a clip are first combined by their per-pixel median, which removes the moving player. The
painted lines are thin bands darker than what is round them (red on white walls and on a wooden floor, and
still darker in a grey frame). A black-hat filter (a morphological closing less the image, with a 41 px
window at 1920 x 1080) keeps exactly the dark structures narrower than its window, whatever the background's
brightness: so a band lights up on the wall and on the floor alike, while the walls' shading and a wide body
do not. Its threshold sits 6 robust sds above the frame's typical response, so noise and blur do not count as
line (a frame where more than 15% looks like line is refused). Wall corners have no paint; they are steps in
brightness, found as the peak of the grey's derivative across them. All of these numbers are ASSUMED.

### Matching to the court with no clicks (`autocal/solve.py`)

1. **Search.** Every pose on a grid (7 x 5 x 3 lens spots across, along and up; yaw -48 to 48 degrees and
   pitch -36 to 12 degrees in 4 degree steps; three focal lengths without a sidecar) projects points every
   0.45 m along the court model into a quarter-size frame. A point scores 1 - d / tau when the nearest found
   line pixel running the same way in the picture (within 30 degrees) is d pixels away (tau = 12), and
   -0.25 when none is that close. The six best poses that differ by 0.8 m or 8 degrees go on.
2. **Chamfer.** Each is moved by least squares to bring model points onto found lines of their direction, on
   the quarter-size and then the half-size picture.
3. **Fine fit.** In the full-size frame the line finder looks along each model line's image normal, every
   5 cm along the line, for the band's centre (the centroid of its black-hat response) or the corner's step.
   Gauss-Newton with Huber weights then fits 21 numbers: rotation (3), lens position (3), log focal length,
   the lens's k1, the principal point (2), and one offset for each painted band (paint is never exactly
   where the plan says). The search radius narrows from 30 px to 2 px over eight rounds.

The residual of a model point P_i is its distance across the found line:

    r_i = n_i . ( pi(P_i + o_b(i) s_i ; R, C, f, k1, cx, cy) - q_i )

where pi is the camera (pinhole plus k1, as in `twoview/camera.py`), q_i the found point, n_i the line's image
normal, s_i the direction across band b(i) and o_b its offset. Priors: log f about the sidecar's field of view
(sd 3%; 15% for the nominal 69.4 degrees when there is no sidecar), k1 about 0 (sd 0.02), the principal point
about the frame's middle (sd 25 px), each band's offset about 0 (sd 1 cm). The first three are
`twoview/calibrate.py`'s CalibPrior numbers; the 1 cm is ASSUMED.

What came from `twoview/calibrate.py`: the focal length from the sidecar's field of view,
f = (long side / 2) / tan(fov / 2), the camera model and the prior sizes. They are **copied, not imported**,
because twoview is another frontier package. The matching to the court and the line-based fit are new.

### The error bar

Points along one line do not err independently: blur, the paint's edge and any lens error the model leaves
out move neighbours together. So the covariance is the cluster-robust sandwich

    Cov = k^2 H^-1 ( c sum_c g_c g_c' + P ) H^-1,   H = J' W J + P,   g_c = sum over cluster c of w_i r_i J_i'
    c = G / (G - 1) x (n - 1) / (n - 10)

with clusters of 50 px of line (G of them, n points), P the priors' information and W the Huber weights. The
10 in c counts the camera's numbers only, not the 11 band offsets. The sandwich grows with the scatter of the
residuals, **not with a bias**: a lens or principal-point error the model leaves out moves every point the
same way and leaves the stated sd small (seed set 1: largest |z| 10.8 on a fit with every line matched). The
scale k = 1.5 was set on 40 development views (seeds 992000 to 992039, never used by validate), where the
sandwich alone gave z-scores too wide by about that factor. That calibration is simulation only and is
ASSUMED for a real court. The phone block's sd and the wall points' sd come from this covariance.

### When it says "not found"

All of these must hold, or it refuses and says which failed (all ASSUMED, fixed before seed sets 0 and 1):
three or more court lines matched (6 or more points, and 30% of those in view, within 2 px), two or more of
them painted, lines in two or more of the court's three directions, 40% of the in-view points matched, the
lens position's largest sd at most 0.20 m, no painted line in view seen a steady 4 px or more away from the
fit, at most 40% of the clearly found line pixels lying off every court band in the answer, the lens inside
the court's neighbourhood, and the runner-up pose from another start scoring under 85% of the best.

## 3. The checks

### The simulated world, registered first

The world is in `autocal/synth.py` and was committed (`3a4c671`) before validate was ever run; it was not
changed after. Phones stand behind the court (70%, some behind a glass back wall) or beside it (30%), 0.8 to
1.8 m high, landscape 1920 x 1080, aimed at the front part of the court. Each frame has a capsule player with
a motion-blurred racket arm, worn lines (each band missing with chance 0.10), paint off plan by up to 1.5 cm,
uneven light, shake and optical blur, noise and JPEG compression. Every frame is turned grey before it is
solved, as the real path reads frames.

**Partly idealised.** The renderer and the solver share the pinhole + k1 camera and the same court model (ideal
50 mm bands, flat even walls, clean corner steps), so A1 to A3 measure the solver in an idealised picture: a
ceiling, not what a real frame will give. The frames do carry some things the solver is not told: lens k2 up to
0.005 (the solver has no k2 term), a real focal length 2% sd off the sidecar's, the principal point 8 px sd off
centre, paint off plan drawn uniform to 1.5 cm while the solver assumes a 1 cm normal, the worn lines and the
player. What a real 240 fps frame has that the renderer leaves out: ball marks and scuffs on the walls and floor
(thin dark marks that the black-hat filter will light up like paint), banding from mains light flicker at 240
fps, HEVC compression, an electronic stabilisation crop that changes the true field of view against the
sidecar's 3% prior, glass reflections and doors, and more than one person in the frame.

### Results

Both seed sets were run once each, with the code of commit `4ea81b4`: seed set 0 (pre-registered) started a
few minutes before that commit, which changed only docstrings, a test, this page and the `--real` clip
finder, none of which a synthetic run uses; seed set 1 (fresh seeds) started after it. Every value is MOCK
and is printed by `python -m autocal.validate --synthetic [--seed-set 1]`. The code's bars are the spec's.

| bar | what | bar | seed set 0 | seed set 1 | met? |
|-----|------|-----|------------|------------|------|
| A1 | lens position error, median over 50 spots | <= 10 cm | 1.7 cm PASS | 1.5 cm PASS | yes |
| A2 | lens height error, median over 50 spots | <= 5 cm | 0.1 cm PASS | 0.2 cm PASS | yes |
| A3 | wall points, median error over 184 points | <= 3 px | 0.45 px PASS | 0.49 px PASS | yes |
| A4 | sd of the position z-scores, pooled | 0.7 to 1.4 | 1.24 PASS | 1.59 FAIL | **no (flip)** |
| A5 | wrong answers (over 50 cm) found, of 200 hard | 0 | 0 PASS | 2 FAIL | **no (flip)** |
| A6 | package tests on one thread | <= 25 s, all pass | 22.3 s PASS | 18.5 s PASS | yes (close) |
| A1n | REPORT: lens error, no sidecar, 15 spots | none | 1.4 cm | 1.7 cm | report |
| T | REPORT: seconds per solve, median and worst | none | 2.1 s, 3.9 s | 1.9 s, 5.1 s | report |

The summary lines: seed set 0 `6 PASS, 0 FAIL, 2 REPORT in 725 s; exit 0`; seed set 1
`4 PASS, 2 FAIL, 2 REPORT; FAILED: A4, A5 in 646 s; exit 1`. Pooled over both seed sets by
`python -m autocal.validate --pool SET0.json SET1.json` (REPORT rows, never a verdict): the sd of the position
z-scores is 1.43 over 273 z-scores (RMS about zero 1.44), and 2 of 400 hard views were found more than 50 cm
off (73 found).

More of what validate printed, seed set 0 then seed set 1:

- **A1, A2.** Found in 46 and 45 of 50 views (a "not found" counts as an infinite error). Over the found
  views, p90 5.8 and 3.5 cm, worst 17.9 and 12.4 cm.
- **A3.** Over the found views, p90 0.63 and 0.67 px, worst 4.16 and 2.01 px.
- **A4.** 138 and 135 z-scores. Per component (across, height, from the front wall): 1.15, 0.86, 1.56 on
  set 0 and 1.94, 1.68, 0.98 on set 1; the largest |z| was 5.8 and 10.8. Without the scale k = 1.5 the sd
  would be 1.85 and 2.39. REPORT: the wall points' z-scores have sd 3.59 (344 coordinates) and 3.60 (328),
  so the wall points' stated sd is about 3.6 times too small. The rerun after the review also prints the RMS
  of z about zero (no mean removed): 1.26 and 1.59; the components outside 0.7..1.4 are from the front wall
  (1.56) on set 0, and across (1.94) and height (1.68) on set 1.
- **A5**, per kind of hard view (views; median court lines in view; found on set 0 / set 1; of those, worse
  than 50 cm):

  | kind | views | lines | found | worse than 50 cm |
  |------|-------|-------|-------|------------------|
  | front wall middle, zoomed | 34 | 3 | 0 / 0 | 0 / 0 |
  | one front corner, zoomed | 34 | 4 | 5 / 3 | 0 / 0 |
  | floor near the phone | 33 | 5 | 11 / 9 | 0 / 0 |
  | a side wall | 33 | 7 | 13 / 12 | 0 / **1** |
  | 60-85% hidden close to the lens | 33 | 10 | 0 / 0 | 0 / 0 |
  | faded paint, heavy blur and noise | 33 | 10 | 8 / 12 | 0 / **1** |

  The worst error among the found hard views was 23.9 cm on set 0 and 182.1 cm on set 1. None of the wrong
  answers was the court's left/right twin. Kinds 3 and 4 aim mostly outside the search's range, so their
  refusals say little, but a find there counts as much as anywhere: the 182.1 cm wrong answer was kind 4, a
  side wall.

**What the flips mean.** A4: the stated sd is not reliable view by view. On seed set 1 one view's error was 10.8
of its stated sds (the largest |z|), and that single view carries most of the pooled sd; the worst component
also changes between the sets (from the front wall on set 0, across on set 1). A scale on the covariance cannot
fix an sd that is far too small on a few views. A5: two answers that passed every test of the found rule were
wrong, one side-wall view by 182.1 cm and one faded view by over 50 cm. The found rule is not strong enough for
views that see few painted lines. Neither bar was loosened, and no threshold, scale or covariance was changed
after these runs; the cases are diagnosed in the builder report, not fixed.

**Marginal results.** No PASS is within 10% of its bar by the code's rule, but two are close: A6 on set 0
(22.3 s against 25 s) and A4 on set 0 (1.24 against 1.4). Validate does not meet the ten-minute aim for one
mode either: 725 s and 646 s.

### How it got here (what was looked at before the verdict)

The solver was built and debugged on development seeds (990000 onwards), never on seed sets 0 or 1. On them
these changes were made, in this order: direction-aware matching (the plain distance score picked wrong
poses), a wider first search radius and the "displaced line" rule (a view converged off with a line ignored),
a noise-aware line threshold (a faded, noisy view matched noise everywhere and was found far off), the "two
painted lines" and "unexplained line" rules (a floor view and a faded view were found over a metre off), the
uncertainty scale k = 1.5, and solving grey frames as the real path does. Seed set 1's failures were looked
at afterwards (builder report) and no threshold, scale or covariance was changed.

**When the verdict runs started.** No run of seed set 0 started before commit `7c352a3` (grey frames).
What git shows: the commit times of `7c352a3` and `4ea81b4`, and that `4ea81b4` changed only docstrings, a
test, this page and the `--real` clip finder, none of which a synthetic run uses. What git cannot show, and
the builder states: seed set 0 was run once, starting just after `7c352a3` and before `4ea81b4`; seed set 1
was run once, after `4ea81b4`. After the review both seed sets were rerun once with the code committed with
this version of the page (write and read guards, exit codes, the smoke mode, extra printed lines; nothing that
moves an answer). Every status and every value matched the verdict runs; only the timing rows moved: seed set
0 `6 PASS, 0 FAIL, 2 REPORT in 606 s; exit 0`, seed set 1 `4 PASS, 2 FAIL, 2 REPORT; FAILED: A4, A5 in 618 s;
exit 1`.

## 4. The pre-registered test on court data (report only)

- **Hypothesis.** From the phone's own clip, autocal places the lens where the tape says, and the wall
  points where the hand clicks are, within their stated errors.
- **Metric and bar, R1.** For each pilot spot (A from session.yaml `phone:`, B from `pilot.spot_b`), the 3D
  difference between autocal's lens position (PREDICTED) and the tape's (MEASURED) must be at most
  2 x sqrt(tape_unc_m^2 + autocal's sd^2), tape_unc_m being session.yaml's (0.10 m when missing). A verdict
  needs both spots compared; one spot gives UNDECIDED.
- **Metric and bar, R2.** The median pixel distance between autocal's wall points and the hand-clicked
  wall_px points of the compared spots must be at most 5 px. A verdict needs 4 or more clicked points.
- **What falsifies it.** Either spot outside its R1 limit, or an R2 median over 5 px, with the minimums met.
  A "not found" on a spot is not a pass: that spot is not compared and the count shows it.
- **No session yet.** `--real` prints NOT RUN with "0 of M" and exits 3; it never exits 0 after comparing
  nothing. Run in this build with no folder: R1 `NOT RUN: 0 of 0 spots compared`, R2
  `NOT RUN: 0 of 0 clicked points compared`, summary `0 PASS, 0 FAIL, 2 NOT RUN in 0 s; exit 3`.

The exact command, once a session with its clips, session.yaml and pilot_eye.yaml exists (read only; the
JSON name must be new, because autocal never overwrites a file):

```
cd services
python -m autocal.validate --real ../data/raw/sessions/<name> --json ../data/processed/frontier/autocal/real_<name>.json
```

It reads frames through `measure/wall_point.py` (the same autorotated pixels the wall clicks use), the
GhostCapture sidecar's field of view through `capture/sidecar.py`, session.yaml through
`acoustic/geometry.py` and pilot_eye.yaml through `measure/pilot.py`, and writes only the JSON, as a new file.
It guards every file it opens, not only the folder: a session.yaml, pilot_eye.yaml, sidecar or clip that
resolves (symlinks followed, case ignored) into `data/processed/trials` is refused before it is opened. An
output that resolves into `data/raw`, `data/processed/trials` or `docs/showcase`, already exists, or is a
symlink is refused. Exit codes: 2 for a bad input (a refused path, a missing folder, a file given as the
folder, YAML that will not parse), 3 when the session was read but too little could be compared.

## 5. Limits and assumptions, most serious first

1. **A4 and A5 are not met.** Both passed on seed set 0 and failed on seed set 1. The stated sd can be far
   too small on a single view (largest |z| 10.8), and the found rule let through two hard views 50 cm or
   more off (worst 182.1 cm). Until that is fixed, a "found" is a suggestion to check against the tape, not
   a replacement for it.
2. **No real court frame has ever been through it.** Every number above is MOCK, from a renderer that draws
   clean flat walls, a crisp tin, ideal 50 mm bands and a capsule player. Real courts have scuffs, ball marks,
   glass reflections, doors, shadows and lines of uneven width. The line finder's thresholds and the found
   rule were set on the simulation and are ASSUMED for a real court.
3. **The error bar's scale k = 1.5 is calibrated on the simulation, and did not hold there.** A4 was 1.24 on
   seed set 0 and 1.59 on seed set 1 (1.85 and 2.39 without the scale), and the wall points' stated sd is
   about 3.6 times too small on both sets (the REPORT under A4). On a real court the stated sd may be wrong
   either way; R1 is the first real test of it.
4. **The band-edge convention is ASSUMED** (tin top edge, service line lower edge, and so on). If the court's
   paint is the other way, lines move by 5 cm, and the hand clicks may follow a different edge than the model.
5. **The search covers a phone facing the front of the court**: its grid runs over yaw -48 to 48 degrees,
   pitch -36 to 12 degrees, roll level, lens spots 6.0 to 10.8 m from the front wall and 0.8 to 1.8 m high
   (the fit can move off the grid, but an answer with the lens outside -0.3 to 6.7 m across, 3 to 12 m from
   the front wall or 0.1 to 3 m high is refused). Placements far outside that are refused, not solved.
6. **A1n is easy by construction.** Every simulated normal view has the nominal 69.4 degree field of view
   (focal length 2% sd), so with no sidecar the prior's centre is still right and only its width (15%) is
   tested; A1n (1.4 and 1.7 cm) says nothing about a phone at another zoom with no sidecar. Distance from the
   front wall trades against the focal length, so the sidecar's field of view matters on a real phone.
7. **Speed.** About 2 s a frame on one thread (row T), so `--synthetic` took 725 s and 646 s, over the ten
   minutes the brief aims for and the four minutes COMMON.md asks for. It cannot be much shorter without
   fewer views than the spec requires. `--synthetic --quick` is a smoke run of 8 normal and 18 hard views and
   the tests, about a minute: every row says SMOKE, never PASS or FAIL, it exits 0 (it ran) or 3 (nothing was
   found), and its JSON name ends in `_quick`. It is never the verdict.
8. **Not built:** portrait clips are not tested; lens k2 and tangential distortion are not fitted; the
   back-wall lines are not in the model (a phone behind the court does not see them); nothing chooses the
   best frames of a clip beyond a median of seven spread over its first ten seconds.
9. **Future work, not done here** (both seed sets have been seen, so each would need a fresh seed set 2,
   registered in a commit before it is run):
   - a model-mismatch floor on the covariance: the sensitivity of the lens position to the lens k2 and the
     principal point the solver cannot pin down, added to the sandwich, so a bias shows in the stated sd;
   - a prior-fight check: refuse an answer whose fitted focal length or principal point sits several prior
     sds from its prior (the 182.1 cm wrong answer had left its focal prior far behind);
   - a real runner-up hypothesis: the best start with the lens more than a metre from the answer, fitted as
     carefully as the answer, in place of the second of two fine-fitted starts.
