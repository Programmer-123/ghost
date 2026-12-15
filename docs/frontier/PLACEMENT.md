# placement: where to put the phone, so the next session can be mapped

## 1. What it is

placement plans the phone's spot before a session. For a placement (lens, tripod spot, height, aim) it says which
front wall marks and floor points will be in frame, whether mapclick's wall map and bounce's floor map can be
solved, whether the landing zone and the player are in view, and how wide the ball will be at the front wall. A
search over tripod spots ranks the placements that pass everything and writes them as plain instructions.

It sits before the loop: nothing is filmed yet. aryan's 11 Dec session (iPhone behind him, 1x, 1080p60) could never
be mapped: the front-left corner was just outside the frame, the out line above it, and the floor was seen only to
about 3.8 m. So none of its wall points, floor bounces or shot labels could count. placement is there so the next
session is framed right first time. **Report only: every number is a geometric model's output for a planned
placement (PREDICTED) from ASSUMED inputs.** Nothing imports placement.

Run, from `services/`:

```
python -m placement plan --out ../data/processed/frontier/placement
```
```
python -m placement check --lens 1x --from-forehand-wall 0.4 --behind-glass 2.75 --height 1.9 --yaw -28 --pitch -17
```

`plan` writes `index.html` (one self-contained page, inline SVG) and `placement.json` (the same numbers). `check`
prints every requirement for a placement you measured on court and exits 0 when it passes, 1 when it does not.
Options: `--hfov 1x=64` (a measured field of view), `--hand left`, `--player-height 1.75`, `--frame 3840x2160`,
`--max-behind 2.5` (the room behind the glass), `--lenses 1x,ipad`, `--quick` (a coarse grid). For a court with no
glass back wall (section 7): `--no-glass`, `--zone forehand-half`, `--wide-aim`, `--chosen 0.5x`,
`--compare-frame 1920x1080`; `check` also takes `--zone` and `--from-backhand-wall`. Without them the plan is the
same as before (pinned by tests/test_oncourt.py).

## 2. How it works

**The camera.** A pinhole lens, the same model as bounce and mapclick read clicks with: `Xc = R (X - C)`,
`(u, v) = f (Xc_x, Xc_y) / Xc_z + (cx, cy)`, square pixels, the principal point at `((W - 1) / 2, (H - 1) / 2)`,
no distortion. The focal length comes from the lens's horizontal field of view on a 16:9 landscape frame,
`f = (W / 2) / tan(hfov / 2)`. R is bounce's `aim(yaw, pitch, roll = 0)`: yaw right of square to the front wall,
pitch up. Court coordinates are bounce's: x from the left wall, y up, z from the front wall (more than 9.75 m is
behind the back wall glass).

**Lens presets (ASSUMED, `--hfov` overrides).** iPhone 1x 69 deg; iPhone 0.5x 106 deg with lens correction on;
iPad Pro 11 back camera 62 deg. The 8 m wall test on the page checks each.

**In frame.** A mark counts only when it sits at least 20 px inside every edge (ASSUMED): room for the loupe and for
aim error. A point's *inset* is its distance to the nearest edge.

**The requirements**, each with a margin (spare pixels beyond the 20):
- Front wall map: two of tin, service and out on EACH side (measure.pilot.wall_homography and
  mapclick.maps.wall_missing). Margin: the second best mark on the worse side.
- Floor map: 4 or more named floor points, and 7 or more constraints (bounce.floor.MIN_FLOOR_CLICKS and
  solve_clicks; mapclick.maps.floor_missing). Margin: the fourth best floor point.
- Landing zone: a 5 x 5 grid on the floor, 5 to 9 m from the front wall, from wall to wall (x = 0 to 6.40 m).
  Margin: the worst point.
- The player: the box a 1.80 m player 0.50 m wide fills over the contact spots, 1.0 to 1.5 m from the forehand wall
  and 5 to 7 m from the front wall (ASSUMED). Margin: the worst corner.

A placement passes when every margin is 0 or more. **Aim slack** is the smallest margin in degrees,
`atan(margin / f)`.

**The ball.** Its width in pixels at the front wall strike target (1 m from the forehand wall, 1.2 m up, ASSUMED) is
`f x 0.040 m / depth`, the narrow axis of its image. Good at 6 px or more (11 Dec: 7.4 px, 20 of 22 wall points
found), usable at 4 px or more (ASSUMED bars). The page also gives one frame's travel at 240 and 60 fps for a
25 m/s ball (ASSUMED), and the share of the strike area the player's body (a column at the middle contact spot)
hides from the lens.

**The search.** Tripod spots on court (8.5, 9.0, 9.5 m from the front wall) and behind the back wall glass (0.3 to
4.0 m behind), every 0.4 m across the court, at heights 0.5 to 2.2 m, for each lens. At each spot every aim on a
grid (yaw -40 to 40 deg by 2, pitch -35 to 10 deg by 1) is judged at once and the aim with the most margin is kept:
4950 spots, about 40 s on one thread. Ranking (ASSUMED weighting): a ball 4 px or wider first; then
`score = ball px x (1 - hidden share) + min(margin, 100 px) / 100`, so 100 px of spare margin (about 4 deg at 1x)
counts as 1 px of ball. The top list shows the best placement of each lens and place (on court, behind the glass)
first, then the next best that is not a near copy.

**What it does not import.** placement copies bounce.court's points and the minimum rules. `agreement.py` checks the
copies against the real code by running bounce, mapclick and measure.pilot in a **separate Python process** (the
probe is plain text in that file). So placement adds no importer to bounce's or mapclick's isolation tests, and no
existing file was edited.

## 3. The checks

`python -m placement.validate --synthetic` (40 s, one thread): 33 checks, 29 PASS, 0 FAIL, 4 REPORT (the table
shows the three lens rows S-1x, S-0.5x and S-ipad separately), exit 0.

| id | check | value | bar | result |
|---|---|---|---|---|
| G1 | a point on the axis lands on the frame's centre (px) | 0.0 | < 1e-9 | PASS |
| G2 | rays at the field of view's edges land on the outer pixel edges (px) | 0.0 | < 1e-6 | PASS |
| G3 | projection equals OpenCV's projectPoints, 20 random cameras (px) | 0.0 | < 1e-6 | PASS |
| G4 | aim() is a rotation; yaw 0, pitch 0 faces the front wall | 0.0 | < 1e-12 | PASS |
| G5 | a level phone sees the floor to `z_lens - h / tan(half vfov)` (m) | 0.0 | < 1e-9 | PASS |
| M1 | court points, lines and minimums equal bounce's and mapclick's | True | equal | PASS |
| M2 | front wall marks equal measure.pilot.KNOWN_WALL_POINTS | True | equal | PASS |
| M3 | rules.py agrees with mapclick and measure on 370 sets of marks | 0 disagreements | 0 | PASS |
| M4 | projection and aim equal bounce.camera's | 0.0 | < 1e-9 | PASS |
| M5 | bounce's fit and measure's wall map accept the top placements' marks; lens error (m) | 0.0005 | < 0.01 | PASS |
| M6 | bounce and measure refuse the 11 Dec fit's marks, as placement says | refused, refused | both refuse | PASS |
| R-69, R-64 | the 11 Dec check at 69 and 64 deg: O1 to O6, the fit, the verdict | section 4 | per check | 16 PASS |
| S1 | placements that pass every requirement | 1272 of 4950 | >= 1 | PASS |
| S2 | each top placement passes when judged again on its own | 4 of 4 | all | PASS |
| S3 | top placements still pass with yaw or pitch 1 deg off | 16 of 16 | report | REPORT |
| S-1x | 1x: spots passing; best ball px at the wall | 238 of 1650; 5.41 px | report | REPORT |
| S-0.5x | 0.5x: spots passing; best ball px at the wall | 968 of 1650; 3.57 px | report | REPORT |
| S-ipad | iPad: spots passing; best ball px at the wall | 66 of 1650; 5.48 px | report | REPORT |

G and M rows are MOCK (synthetic cameras and clicks). R and S rows are PREDICTED.

## 4. The 11 Dec check (a sanity check of the model, not proof)

What the 11 Dec frame showed (OBSERVED, relayed; the clip is no longer here): O1 the front-left floor corner about
17 px outside the left edge; O2 the out line above the top; O3 the floor seen only to about 3.8 m (3.79 m by
bounce's PREDICTED map); O4 the front-right corner's tin and service pixels, (1148.8, 722.8) and (1151.6, 479.6),
where fitted lines meet (wallpoint60_real_report.md, a line fit, not clicks); O5 the ball about 7.4 px across where
it stops at the wall. A 1x placement (position and aim, no roll) is fitted by least squares to O1, O3 and O4, with
O2 as a one-sided penalty. O5 and the left corner's pixels are left out: they are the check.

| hfov | forehand wall | front wall | height | yaw | pitch | rms | O1 | O2 out line v | O3 | O4 worst | O5 ball |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 69 deg | 0.76 m | 7.51 m | 1.40 m | -2.0 | 0.4 | 0.15 sd | -17.0 px | -22.6 px | 3.8 m | 1.53 px | 7.44 px |
| 64 deg | 0.73 m | 8.22 m | 1.70 m | -2.0 | -1.7 | 0.10 sd | -17.0 px | -35.1 px | 3.8 m | 0.96 px | 7.45 px |

So a plausible behind-the-player 1x placement (a tripod about 0.75 m from the right wall, 7.5 to 8.2 m from the
front wall, 1.4 to 1.7 m high, nearly level) reproduces every observation. On that placement the planner says: front
wall map no (left side has 0 of the 2 marks), floor map no (1 floor point, front_right), landing zone 0 of 25 points.
That is the failure 11 Dec had.

How much it proves, honestly:
- Both fields of view fit as well, at different distances and heights. The frame cannot fix the lens.
- O5 tests that the fitted wall scale (fixed by O1 and O4) agrees with the ball's own size. It does not test the
  field of view.
- O3 came from bounce's PREDICTED floor map, O4 from a line fit and O1 was relayed. None is a click.
- O6: the report's left-corner pixels (-48.0 and -45.2 px) came from a square-pixel extrapolation it states is
  good to about 5% (58 px). The model puts them at -16.5 and -15.2 px, inside that.
- I set the check bars (O1 -60 to 0 px, O3 within 0.2 m, O4 10 px, O5 1 px) after a first look at the fit.

**Pre-registered test for the next session (report only).** Hypothesis: a placement that passes `placement check`
gives a frame where mapclick accepts the wall map and the floor map. Metric: mapclick's verdict on the first clip of
the session, and the pixel error between `check`'s predicted mark pixels (in `--json`) and aryan's clicks. Pass:
both maps accepted, and the median predicted-to-clicked distance under 40 px once the measured `--hfov` is used.
Falsified by: a placement that passes `check` but leaves a required mark out of frame. Command, after measuring the
tripod spot:

```
python -m placement check --lens 1x --from-forehand-wall <m> --behind-glass <m> --height <m> --yaw <deg> \
  --pitch <deg> --json ../data/processed/frontier/placement/session_check.json
```

## 5. The top placements (1920 x 1080, PREDICTED)

1. iPad Pro 11 (1x): tripod 0.40 m from the right side wall (your forehand wall), 3.25 m behind the back wall glass,
   lens 2.20 m high, turned 26 deg left, tilted down 17 deg (aim at the floor about 6.5 m from the front wall). Ball
   5.45 px at the wall, 58 px spare (2.1 deg). Gives up: a second device, the out line (4 wall marks, no
   self-check), 3.2 m of room behind the glass, 10% of the strike area behind the body, little aim slack.
2. iPhone 1x: tripod 0.40 m from the right side wall, 2.75 m behind the back wall glass, lens 1.90 m high, turned
   28 deg left, tilted down 17 deg (aim at the floor about 7.0 m from the front wall). Ball 5.07 px, 102 px spare
   (4.2 deg). Gives up: the out line, 2.8 m of room behind the glass, 13% of the strike area behind the body.
3. iPhone 0.5x: 0.40 m from the right wall, 0.30 m behind the glass, lens 0.50 m high, turned 30 deg left, tilted
   down 6 deg. All 6 wall marks, 11 floor points, 82 px spare. Gives up: the ball is only 3.26 px (too small by the
   ASSUMED 4 px bar), and it needs 0.5x at 240 fps with lens correction.

On court, nothing passes: from 0.25 to 1.25 m in front of the back wall, the floor 9 m from the front wall is too
near the lens to see from wall to wall, even at 0.5x. Every passing placement is behind the glass, and every one
gives a smaller ball than 11 Dec's 7.4 px (best 5.5 px at 1080p): the full-width landing zone costs ball pixels.
If only the forehand half of the zone mattered, the best (context only, not ranked) would give a 5.16 px ball.

## 6. Limits and assumptions, most serious first

1. Every lens number is ASSUMED, and stabilisation crops a few degrees. The 8 m wall test (page, A1, A2, A4) and
   `--hfov` fix it. Until then a placement with little aim slack may lose a mark.
2. 0.5x at 240 fps in Slo-mo is ASSUMED (A3). If the Camera app will not allow it, use the 1x placement.
3. The ball bars (6 px good, 4 px usable) are ASSUMED from one session. The wall finder is unproven below 7.4 px.
   Light at 240 fps, motion blur and the HLG picture are not modelled.
4. Nothing in the way is modelled except the player's body as one column: not the glass's frame or door,
   reflections, the raised racket arm or a second player. Points at the glass's foot (back corners) may be hidden.
5. The room behind the glass (up to 4.0 m) is ASSUMED (A12). `--max-behind` sets the real value.
6. Lens distortion is ignored, as in mapclick and bounce. A 0.5x picture without lens correction bends near the edges.
7. The ranking's weighting (usable ball first, then 100 px of margin as 1 px of ball, capped at 100 px) is a choice,
   not a measurement. I changed the cap from 200 to 100 px, and put the usable ball first, after the first full run
   ranked a 3.9 px ball top.

Not built: a two-camera plan, portrait frames, roll, a search over resolution (give `--frame`), and a check of a
real first frame (mapclick does that).

## 7. A court with no glass back wall (aryan's court)

aryan's court has a solid back wall, so the published plan (every pass behind the glass) cannot be used. His chosen
setup for the next session is one iPhone at 0.5x in 4K, no second camera. Run, from `services/`:

```
python -m placement plan --no-glass --zone forehand-half --frame 3840x2160 --chosen 0.5x --compare-frame 1920x1080 \
  --out /mnt/project-files/ghost-placement/oncourt
```

What the options do (all off by default):
- `--no-glass`: only the on-court spots (8.5, 9.0, 9.5 m from the front wall). It turns on `--wide-aim`.
- `--wide-aim`: yaw -60 to 60 deg by 2 and pitch -55 to 10 deg by 1 (the default grid stops at 40 and -35).
- `--zone forehand-half`: the landing zone requirement is its forehand half (5 to 9 m from the front wall, from the
  middle line to the forehand wall: 15 of the 25 grid points), not the full width. That fits the scope, forehand
  straight drives. The page and the JSON say so (`zone.requirement`, `grid.zone`), and say how many spots would pass
  with the full width (none on court).
- `--chosen 0.5x`: the page leads with that lens's best placement as "your setup", with numbered on-court steps
  (tripod spot from the nearer side wall, height, camera settings, aim by a ball on the floor at the picture's
  middle, the first frame check naming the tightest mark, the `check` command with the numbers, then mapclick).
- `--compare-frame 1920x1080`: the same search at a second frame, as a context table.
- A 4K frame swaps the ASSUMED rows A3 and A14 and states the frame rate cost: 4K is 60 fps (120 on some iPhones,
  ASSUMED), not 240 fps Slo-mo. Wall point and bounce work at 60 fps (as on 11 Dec); the 240 fps contact timing
  does not. `--no-glass` swaps A12 and `--zone forehand-half` swaps A8.

What the search says (PREDICTED; 1350 on-court spots, 3 lenses):
- With the full width required, no on-court spot passes at 4K or at 1080p, even with the wide aim.
- With the forehand half, only 0.5x passes (139 of 450 0.5x spots at 4K, 132 at 1080p). No 1x or iPad spot on
  court passes: at their closest miss the front wall's left corner (0 of 2 marks) and part of the forehand half are
  out of frame (about 690 px short at 1x, 1055 px for the iPad, at 4K).
- The best at 3840 x 2160: tripod 1.20 m from the left side wall (the backhand wall), 1.25 m in front of the back
  wall, lens 2.20 m high, turned 38 deg right of square to the front wall, tilted down 36 deg (aim at the floor
  6.1 m from the front wall, 3.3 m from the right wall). Ball 7.15 px at the wall (11 Dec: 7.4 px), 99.3 px spare
  (3.9 deg of aim), 4 front wall marks (no out line, so no self-check), 10 floor points.
- The best at 1920 x 1080: 1.20 m from the left wall, 0.75 m in front of the back wall, 2.20 m high, 38 deg right,
  31 deg down. Ball 3.28 px, under the ASSUMED 4 px usable bar. So on court, 4K is what makes 0.5x usable.
- The steeper tilt matters a little: on the default grid the best aim at that spot is pitch -35 deg, the grid's
  edge (ball 7.08 px, 77.6 px spare). The wide grid finds -36 deg (7.15 px, 99.3 px spare). No best aim is at the
  wide grid's edge, but the best spot is at the search's ends: the spot furthest from the back wall searched and the
  tallest tripod (2.20 m). The page says so.

Left out on purpose: the two-camera mode (a wall camera and a floor camera ranked apart). aryan chose one iPhone. Note
for later: bounce and wall point today read one camera's clip per session, so a floor camera would need a further
build before its bounces count.

## 8. The `cover` command: which of another package's court points a spot sees (15 Dec)

Nothing may import placement, so target mode (`services/targetmode/coverage.py`) asks it by command, in its own
process:

```
python -m placement cover --points request.json      # or --points - to read standard input
```

The request names each placement (the `check` command's numbers, as JSON keys: `lens`, `from_forehand_wall_m`,
`from_front_wall_m` or `behind_glass_m`, `height_m`, `yaw_deg`, `pitch_deg`, `width`, `height`, `hand`, optionally
`hfov_deg`) and each point set, every point as [from the forehand side wall, up, from the front wall] in metres. The
answer gives, per placement, each set's in-view flags, counts and insets (a point is in view when it is at least
MARGIN_PX inside every edge, as every requirement here counts it) and the placement's own checks from `evaluate`
(wall map, floor map, floor seen to, whole body, ball width). It writes no file. Every number is PREDICTED, from
ASSUMED inputs. Report only.

What target mode found with it (PREDICTED, 3 x 3 grid per target part; details in docs/frontier/TARGETMODE.md):
- The centre back-wall spot aryan offered (0.5x at 4K, 3.20 m from either side wall, 9.60 m from the front wall,
  2.30 m high, square, tilted 35 deg down) sees both halves of the floor to 8.84 m and the front wall to about
  2.50 m. Each degree of extra tilt costs the top of the wall: seen to about 2.33 m at 36 deg, 2.00 m at 38 deg,
  1.66 m at 40 deg. So target mode's named spot takes the shallow end of the 35 to 40 deg range.
- The old backhand-corner spot (section 7's best) sees the front wall only to about 2.22 m, so the top row of
  shotq's standard box (2.28 m) is out of view there.
