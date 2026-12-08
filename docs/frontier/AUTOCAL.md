# autocal: place the phone from the court lines, with no tape measure (`autocal`)

**Report only.** Nothing in the coach, the trials, the measuring code, the model or the web app imports
`autocal`. It writes suggestions to a folder you name with `--out` and never edits session.yaml or
pilot_eye.yaml.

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
fix, test it) it sits before the measure step, as a check on the tape today and a replacement for it later.

How to run it on one clip (from `services/`):

```
python -m autocal.place --clip ../data/raw/sessions/<name>/phone/<clip>.MOV --out ../data/processed/frontier/autocal/x
```

It prints and writes `suggested.yaml` and `suggested.json`: a `phone:` block and a `wall_px:` block, both
labelled PREDICTED with `report_only: true` and an sd for every number. If the lines do not fix the phone
well enough it says "not found" and why, and suggests nothing.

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

    Cov = k^2 H^-1 ( sum_c g_c g_c' + P ) H^-1,   H = J' W J + P,   g_c = sum over cluster c of w_i r_i J_i'

with clusters of 50 px of line, P the priors' information and W the Huber weights. It grows with the actual
misfit. The scale k = 1.5 was set on 40 development views (seeds 992000 to 992039, never used by validate),
where the sandwich alone gave z-scores with sd 1.50. That calibration is simulation only and is ASSUMED for a
real court. The phone block's sd and the wall points' sd come from this covariance.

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

**Not by construction.** The renderer and the solver share the pinhole + k1 camera, so the frames carry
things the solver is not told: lens k2 up to 0.005 (the solver has no k2 term), a real focal length 2% sd off
the sidecar's, the principal point 8 px sd off centre, paint off plan drawn uniform to 1.5 cm while the solver
assumes a 1 cm normal, the worn lines and the player.

RESULTS_TABLE

### How it got here (what was looked at before the verdict)

The solver was built and debugged on development seeds (990000 onwards), never on seed sets 0 or 1. On them
these changes were made, in this order: direction-aware matching (the plain distance score picked wrong
poses), a wider first search radius and the "displaced line" rule (one view converged 43 cm off with a line
ignored), a noise-aware line threshold (a faded, noisy view matched noise everywhere and was found 7 m off),
the "two painted lines" and "unexplained line" rules (a floor view and a faded view were found 1.0 and 1.6 m
off), the uncertainty scale k = 1.5, and solving grey frames as the real path does. Seed set 0 and then seed
set 1 were each run once, at the end, with the committed code.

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
  nothing. Run in this build: REAL_RESULT

The exact command, once a session with its clips, session.yaml and pilot_eye.yaml exists (read only):

```
cd services
python -m autocal.validate --real ../data/raw/sessions/<name> --json ../data/processed/frontier/autocal/real_<name>.json
```

It reads frames through `measure/wall_point.py` (the same autorotated pixels the wall clicks use), the
GhostCapture sidecar's field of view through `capture/sidecar.py`, session.yaml through
`acoustic/geometry.py` and pilot_eye.yaml through `measure/pilot.py`, and writes only the JSON. It refuses any
path under `data/processed/trials`, and any output under `data/raw`.

## 5. Limits and assumptions, most serious first

1. **No real court frame has ever been through it.** Every number above is MOCK, from a renderer that draws
   clean flat walls, a crisp tin, ideal 50 mm bands and a capsule player. Real courts have scuffs, ball marks,
   glass reflections, doors, shadows and lines of uneven width. The line finder's thresholds and the found
   rule were set on the simulation and are ASSUMED for a real court.
2. **The error bar's scale k = 1.5 is calibrated on the simulation.** On a real court the stated sd may be
   too small or too large; R1 is the first real test of it.
3. **The band-edge convention is ASSUMED** (tin top edge, service line lower edge, and so on). If the court's
   paint is the other way, lines move by 5 cm, and the hand clicks may follow a different edge than the model.
4. **The search covers a phone facing the front of the court**: yaw within 48 degrees, pitch -36 to 12
   degrees, roll near level, lens 0.3 to 2.5 m high, from 5.5 to 11 m from the front wall. Other placements
   are refused, not solved.
5. **Distance from the front wall is the weakest number.** It trades against the focal length, so a sidecar
   (3% prior) matters; without one the error grows (A1n).
6. **Speed.** About 2 s a frame on one thread (row T), so `--synthetic` takes about ten minutes, over the
   four minutes COMMON.md asks for. It cannot be shorter without fewer views than the spec requires.
7. **Not built:** portrait clips are not tested; lens k2 and tangential distortion are not fitted; the
   back-wall lines are not in the model (a phone behind the court does not see them); nothing chooses the
   best frames of a clip beyond a median of seven spread over its first ten seconds.
