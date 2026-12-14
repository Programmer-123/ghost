# bounce: the first floor bounce after the front wall (report only)

## 1. What it is

`services/bounce` finds where each drive first bounces on the floor after the front wall, from the same phone
video filmed from behind the player. For every hit in the hit table it gives `bounce_x_m` (from the forehand side
wall), `bounce_y_m` (from the front wall) and an uncertainty for each, or says plainly why it could not. It sits
after `measure.wall_point` in Ghost's loop as a label of each drive's outcome (length and width), and it is
report only: nothing in the coach, the measuring code, the model or the trial code imports it, and every output
says `"report_only": true`.

Labels: **MOCK** for synthetic or mock sessions, by the repo's own rule (`--mock`, `mock: true` in session.yaml, a
build `summary.json` labelled MOCK, or a mock recording in it; the summary is read from
data/processed/sessions/<name>/ and from beside `--hits`). **MEASURED** only for a real recording with a clicked
floor map from the session's own `pilot_eye.yaml`: 4 or more floor points, in a block whose `source` and
`clicked_by` name no machine (autocal, an agent, Claude, a suggestion, a mock). **PREDICTED** for everything else
(an autocal floor map, clicks from a file outside the session, machine-read clicks). The block's `source` and
`clicked_by` are copied into `floor_map.provenance` in bounces.json. (The summary.json and provenance rules were
added after review: before, a MOCK-built session or an agent's clicks could come out MEASURED.)

## 2. How it works

**The floor map** (`floor.py`). The phone's camera (rotation, lens position, focal length; square pixels, centred
principal point, no lens distortion) is the least-squares fit of clicked court points: each named point's
projection should land on its click (2 px click error, ASSUMED), and each click on a named line should sit on that
line. A weak focal prior (the iPhone main lens in 16:9 video, 66 deg, 8% sd, ASSUMED) only matters when the clicks
cannot fix the focal length (a flat wall seen face on). The floor homography is then

    [u, v, 1] ~ H [x, z, 1],   H = [p1, p3, p2 h + p4]   (pi = columns of P = K [R | -R C], h = plane height)

The map's covariance (scaled up when the clicks fit worse than 2 px) gives each pixel's floor error by sampling
cameras. `zone_report` says how many centimetres one pixel is in the bounce zone (5 to 9 m from the front wall),
how far the map itself may be off there, and how far down the court the floor is in view at all.

**The ball** (`track.py`). Candidates are `measure.wall_point`'s own detector, imported unchanged (median
background, row-by-row flicker matching, a dark blob of a ball's size away from anything bigger), run on the
court's lower box, in chunks of 96 frames at 240 fps, with the clip's own frame-rate settings
(`wall_point.rates(fps)`: at 60 and 120 fps a longer streak still counts as a ball and the long-streak rules
apply). Until the review it ran with wall_point's 240 fps settings at every rate; the change is post hoc and was
checked on fresh seeds (section 3). Tracks link frame to frame with a gate that grows with the
ball's image speed, so they survive the bounce's kink; broken pieces are joined. A glossy floor mirrors the ball:
the reflection meets the ball at the bounce and then carries on along the ball's old image path, so a constant
velocity guess prefers it to the ball. It is many times fainter, so inside the gate a candidate at least a quarter
as dark as the track's recent points (`DARK_KEEP`) wins over a fainter one, however near. This rule was added
after the first run on aryan's 11 Dec clip, where 7 of the 10 visible bounces were lost to reflections (section 4).

**The bounce** (`fit.py`). Around the bounce time t0 the ball's centre follows two ballistic arcs that meet on the
floor:

    X(t) = B + V1 tau + g tau^2 / 2   (tau = t - t0 < 0),   X(t) = B + V2 tau + g tau^2 / 2   (tau >= 0)
    B = (bx, 0.02 m, bz),  g = (0, -9.81, 0) m/s^2

For a given t0 the pixel equations are linear in (bx, bz, V1, V2) after multiplying out by the depth,
(M1 - u M3) . X + (m1 - u m3) = 0, so each t0 is one weighted least-squares solve (three passes reweighting by
depth turn the rows into pixel residuals). Gravity fixes the arcs' scale in metres and the floor fixes B's depth,
so the weak axis along the court is pinned twice. t0 is tried every half frame; a kink must be physical (falling
at 2.5 m/s or more before, rising after, not faster along the floor after, not losing more than 60% of that speed,
the floor point inside the court) and fit better than one arc by F = (SSR_one - SSR_two) / 3 / sigma^2 >= 20.
The earliest kink is the first bounce. Then t0 is searched every tenth of a frame on that kink's points.

A ball coming towards the lens has a speed along the line of sight that a few frames barely fix, so the
after-bounce velocity alone can look unphysical. The fit therefore carries a soft bounce law as three extra rows:
V2 is near (k V1x, -e V1y, k V1z) with `physics/ball.py`'s TANGENT_KEEP (k, 0.75) and FLOOR_COR (e, 0.4), one pixel
of misfit per 3 m/s off (`PRIOR_V_SD`). It is soft: a real bounce that keeps more or less speed still fits. It was
added after the first synthetic run failed V1 (see section 3).

**The floor sound** is a soft prior on t0 (sd one frame, at least 4 ms) once its travel from the found point to
the lens is taken off, used only when acoustic heard it 0.1 to 1.0 s after the wall and within 3 frames of the
video's kink. It never makes a bounce the video does not show.

**Uncertainty**, per axis: the fit's covariance, plus the bounce time's share, plus the floor map's error at that
pixel, in quadrature, times 2.5 (pre-registered, unchanged). The time share is the larger of how far B moves over
the t0 values the chi^2 profile allows (within 1 of the best) and a frame-interval floor, |dB/dt0| x dt / sqrt(12):
the bounce falls somewhere between two frames, uniformly as far as one frame can tell. The floor is post hoc,
added after review. Without it the time share was 0 on most bounces (91% of found 60 fps bounces in the
reviewer's probe, all 10 on the real clip): the profile's sigma^2 sits on its 0.5 px floor while the misfit is
systematic (no drag in the fit, blur centroids), so its chi^2 band was narrower than the 0.1-frame grid. bounces.json
gives every part (`parts_cm`: fit, time, map, and the time share's two candidates time_band and time_floor; columns
across, along) and which set the time share (`time_basis`).

**Honest failures**: frames unreadable; no ball track after the wall; ball left the bottom of the frame before a
bounce; ball lost before a bounce (hidden by the player or the racket, or too faint); no kink in the ball's track;
two ball-like tracks; bounce too uncertain. The why is read off the ball's track, the longest track that starts
within 0.15 s of the wall's return (else the longest, and the why says so); "left the bottom" needs that track to
end near the bottom moving down (changed after review: real hit 005 had a wrong "left the bottom").

## 3. The checks

`python -m bounce.validate --synthetic` (MOCK; 960 x 540 frames, half a 1080p frame's pixels; 40 clips at 60 fps,
20 at 120, 32 at 240; about 3 minutes on one thread). Clear bounces are decided from the simulation's truth only:
the bounce is in frame by two balls' margin, and the ball is seen in at least half the frames within 0.1 s on each
side. The bars were written into `validate.py` before the first run and have not changed:

| Bar | What | Pass |
|---|---|---|
| V1 | 60 fps: clear bounces found within 15 cm along the court and 8 cm across | >= 0.85 |
| V2 | 60 fps: the stated uncertainty covers the true error on both axes, of found clear bounces | >= 0.90 |
| V3 | 240 fps: clear bounces found within 5 cm along and 5 cm across | >= 0.85 |
| V4 | 240 fps: coverage as V2 | >= 0.90 |
| V5 | all rates: bounces outside the frame that are claimed | <= 0.10 |

Results of the final code (MOCK, report_only), on seeds never run before it (5 to 8), one run each. The final
code has three post-hoc changes since the bars were written: the bounce law and the reflection rule (before review),
then the rate-aware detector and the frame floor on the time share (after review):

| Seed | V1 (60 fps found) | V2 (60 cover) | V3 (240 fps found) | V4 (240 cover) | V5 (outside claimed) |
|---|---|---|---|---|---|
| 5 | PASS 0.963 (26/27) | PASS 1.0 | PASS 0.957 (22/23) | PASS 0.955 | PASS 0.077 (1/13) |
| 6 | PASS 0.923 (24/26) | PASS 1.0 | PASS 0.917 (22/24) | PASS 0.957 | PASS 0.059 (1/17) |
| 7 | PASS 0.964 (27/28) | PASS 1.0 | PASS 0.963 (26/27) | PASS 0.926 | PASS 0.0 (0/12) |
| 8 | PASS 0.966 (28/29) | PASS 1.0 | PASS 0.917 (22/24) | PASS 1.0 | **FAIL 0.143 (1/7)** |

A full run takes 198 s on one thread (seed 8 alone). When a bounce is found, its error is small at every rate.
Over seeds 5 to 8 the median is 0.9 to 1.6 cm along the court and 0.3 to 0.6 cm across, and the 90th percentile is
2.1 to 3.4 cm along and 0.9 to 2.2 cm across (REPORT rows R60b, R120b, R240b). 120 fps has no bar in the spec. It
is reported: found 0.94 to 1.0 of clear bounces, and coverage of the full stated uncertainty 1.0 on all four
seeds. Before review, R120c was 0.909 (seed 3) and 0.824 (seed 4), so the earlier line "covers the true error on
95 to 100%" applied only to 60 and 240 fps. With the frame floor, the median stated uncertainty along the court is
11 to 13 cm at 60 fps, 7 to 9 cm at 120 and 6 cm at 240 (it was 4.4 to 6.2 cm at every rate).

**What V2 and V4 do and do not show.** The stated uncertainty adds the MOCK floor map's error, which in the bounce
zone is about 1.7 to 1.8 cm sd along the court and 1.0 across (R_map). That term carries much of the coverage. So
the fit and time shares are also scored alone, refitting each found bounce's points with the scene's exact camera
(R{fps}e; a calibrated normal gives a median abs(error)/sd of 0.67):

| Rate | fit + time coverage at 2.5 sd, exact camera, seeds 5 to 8 | median abs(error)/sd along, across |
|---|---|---|
| 60 fps | 0.96 to 1.0 | 0.22 to 0.26, 0.32 to 0.48 |
| 120 fps | 0.75 to 1.0 | 0.38 to 0.40, 0.59 to 0.97 |
| 240 fps | 0.68 to 0.74 | 0.66 to 0.89, 1.28 to 1.62 |

The reviewer's probe on the code before the frame floor gave 0.86 at 60 fps and 0.39 at 120 fps, with median
abs(error)/sd along the court of 1.7 and 2.0. The frame floor fixed the along-court share; at 60 fps it now
errs on the cautious side. Across the court, fit + time are still too small at 240 fps (and on some seeds at
120): their error is not a bounce-time effect. Likely causes are the blur centroid and drag; neither is
modelled. V4 passes because of the map term, and with a better map it would not. The frame floor sets the time
share on every found bounce (R{fps}f: 1.00), and the chi^2 band alone would have given 0 on 79 to 96% at 60 fps,
56 to 75% at 120 and 43 to 74% at 240.

The failures, by clip. V5 fails on seed 8: 1 of only 7 out-of-frame bounces was claimed. That claim is a real
error: in clip 8611 (60 fps) the bounce was out of frame and a false kink was claimed 3.2 m from it along the
court. The earlier V5 failure (seed 1, before review) was a 240 fps bounce at the frame's edge, nearer to it
than the two balls' margin and so counted as outside, and measured to 0.4 cm along and 0.2 cm across. Both stay
failures of the bar as written. When the ball is hidden near the bounce (not a clear bounce, so outside the bars),
a bounce is still claimed in 20 of 41 such clips on seeds 5 to 8, and its uncertainty covers the error in 18 of
those 20 (R_hidden).

History, so nobody mistakes the table for a first try. No bar, threshold of a bar, COVER_K or synthetic setting was
ever changed. Each row is one run.

| Code | Seed | V1 | V2 | V3 | V4 | V5 |
|---|---|---|---|---|---|---|
| first version | 0 | **FAIL 0.714** (20/28) | PASS 1.0 | PASS 0.95 | PASS 1.0 | PASS 0.0 |
| first version | 1 | PASS 0.857 (24/28) | PASS 1.0 | PASS 0.962 | PASS 1.0 | **FAIL 0.125** |
| + bounce law | 0 (diagnosed) | PASS 0.893 | PASS 1.0 | PASS 0.95 | PASS 0.95 | PASS 0.0 |
| + bounce law | 2 (fresh) | **FAIL 0.80** (24/30) | PASS 1.0 | PASS 0.962 | PASS 0.962 | PASS 0.071 |
| + reflection rule | 0 | PASS 0.857 (24/28) | PASS 1.0 | PASS 0.95 | PASS 0.95 | PASS 0.0 |
| + reflection rule | 1 | PASS 0.964 (27/28) | PASS 1.0 | PASS 0.962 | PASS 1.0 | **FAIL 0.125** (1/8) |
| + reflection rule | 2 | **FAIL 0.80** (24/30) | PASS 1.0 | PASS 0.962 | PASS 0.962 | PASS 0.071 |
| + reflection rule | 3 (fresh) | PASS 0.897 (26/29) | PASS 0.962 | PASS 0.926 | PASS 0.962 | PASS 0.0 |
| + reflection rule (reviewer) | 4 (fresh) | PASS 0.929 (26/28) | PASS 0.962 | PASS 1.0 | PASS 1.0 | PASS 0.0 |
| + rate-aware detector and frame floor (final) | 5 to 8 (fresh) | see the table above | | | | |

Why each change came:
- **Bounce law.** The seed-0 misses were true bounces thrown out by the physics tests, because the after-bounce
  velocity along the line of sight was badly fixed. Seed 0 was the seed diagnosed, so its later rows are not a
  fair test.
- **Reflection rule.** It came after the real clip. It left seed 2 identical and cost seed 0 one 60 fps clip.
- **Rate-aware detector.** At 60 fps the faint long streak now counts as a ball. Its effect cannot be told apart
  from the frame floor's in these runs: both came together, on fresh seeds. V1 on seeds 5 to 8 (0.92 to 0.97) is
  higher than any earlier seed.

## 4. Pre-registered test on court data (report only)

Rewritten after review, before any court data was scored. The first version mapped the hand-marked point through
the same floor map and scored it against the full stated uncertainty: the map's error then cancels between the two
points while the map's term (18 to 28 cm sd along the court on the real clip) stays in the uncertainty, so the test
could hardly fail along the court. The two halves are now tested apart:

- Hypothesis A (image to floor): on a real session with a person-clicked floor map, the finder places each visible
  first bounce within its fit + time uncertainty of where a person marks it.
- Metric A: for hits a person marks on the contact sheets (the bounce frame and the ball's floor point clicked by
  hand, mapped through the same floor map), the share whose found point lies within 2.5 x sqrt(fit^2 + time^2)
  of the hand point on both axes (`parts_cm` fit and time; the map term is left out because it is common to
  both points), and the share of bounces the person can see that the finder finds.
- Hypothesis B (the floor map): the map's own stated error covers its real error away from the clicks.
- Metric B: one or more painted floor points clicked but left out of the fit (for example t_point or a service
  box corner), mapped through the map fitted without them: the share within 2.5 x the map's sd at that pixel.
- Pass bars: A coverage >= 0.90 (the spec's own coverage level, as V2 and V4) and found >= 0.70 of the visible
  ones; B coverage >= 0.90 over the held-out points of all sessions tried.
- Falsified by: A coverage below 0.90 (fit and time are overconfident on real footage), found below 0.70, or B
  below 0.90 (the map's error is understated).
- Command, once the session has `floor_px` in its pilot_eye.yaml:

      python -m bounce --session ../data/raw/sessions/<session> --sheet \
          --out ../data/processed/frontier/bounce/<session>

  This is report only. Nothing it writes feeds results.json, the coach or the trials.

### First look: aryan's 11 Dec clip (PREDICTED, report only, not the test above)

`2026-12-11-data1-back`, IMG_2557.MOV: 1920 x 1080 at 59.97 fps, HLG HDR, 22 hits in the hit table, a feed drill
in which the player mostly gathers the returning ball on the racket. The session has no `floor_px`, and autocal
found no court (its own `suggested.json` says 0 painted lines matched; a rerun with a 64 deg lens found lines in
only one direction). So the floor map here comes from points an agent read off one frame (the front-right floor
corner, the tin and service line on the right wall, and four lines), kept outside the repo and labelled
**PREDICTED**. It fits its clicks to 1.07 px, but it has no floor point beyond the front wall, so the distance
along the court rests on the focal prior: the stated uncertainty along the court is 0.45 to 0.69 m.

Judged by eye from frame strips (every second frame, the 36 frames after each hit's wall time) and the contact
sheets: a bounce is visible for 10 hits (002, 006, 007, 008, 017, 018, 019, 020, 021, 022), mostly near the
right wall in front of the player. For the other 12 the ball is gathered on the racket with no bounce seen (001,
005, 009, 011, 013, 015), it is unclear whether it bounced before the racket (003, 004, 014), it leaves the
bottom of the frame first (012), or the eye strip (36 frames after the wall) shows no returning ball (010, 016).
The run before review (run3) found exactly the 10 visible ones, each at the frame where the ball's fast falling
streak turns into a slow, sharp ball (within one or two frames of the eye's choice), and claimed none of the other
12. The first run, before the reflection rule, found 1, and with the bounce law alone 3.

The one rerun after review (run4: rate-aware detector, frame floor, new failure whys) still finds the same 10 at
the same frames, with x and y within 3 cm of run3 and uncertainties within 1 cm. It also claims **one false
bounce**: hit 016 at frame 5854, about 0.9 s after the wall and past the eye strip's end. Checked frame by frame,
the ball there drops onto the strings of the racket, which the player holds flat just above the floor, and leaps
off them: a kink that passes the floor bounce's physics but is not the floor. So on this clip: 10 of 10 visible
bounces found, and 1 false claim among the 12 others. All 11 misses now say "ball lost before a bounce (hidden by
the player or the racket, or too faint)". That is right for the gathered balls (001, 005 and others) but not for
012, which leaves the bottom of the frame: its track fades a few balls above the bottom edge, so the "left the
bottom" test (track ends near the bottom moving down) does not fire. The court position cannot be checked by eye
(no line is in view near the bounces), so only the image point is confirmed. With the frame floor the time share
on the 10 real bounces is 0 to 2.7 cm along the court and 0 to 0.3 cm across (0 on all 10 before): where the
profile says B barely moves with t0 (019, 0.04 cm), the floor is small too.

## 5. Limits and assumptions, most serious first

1. **One camera behind the player sees little of the bounce zone.** A phone at waist height near the back of the
   court sees the floor only from a few metres in front of its lens, and the frame is narrow close to the lens.
   On aryan's 11 Dec clip (phone about 8 m from the front wall, 1.6 m up, level, by the PREDICTED map) the floor
   is in view only up to 3.79 m from the front wall, so no point of the 5 to 9 m bounce zone is in view: a deep
   drive's bounce is below the frame. The bounces found there were short feeds 2.3 to 3.7 m from the front wall.
   To measure length the phone must be higher, further back and tilted down. This is the biggest limit and no
   software fixes it.
2. **Depth along the court is the weak axis**: one pixel is several times more centimetres along the court than
   across it, and the floor map's own error (focal length, lens position) grows with distance from the clicks.
   With no floor points clicked (only wall points and lines) the focal prior sets the scale along the court.
3. **The player hides the bounce** on many drives; those fail as "ball lost before a bounce". On the real clip
   the player also gathered most returns on the racket before or as they bounced; those give no kink.
4. **60 fps is marginal.** A fast ball is a faint streak at 60 fps and the fit has few frames each side; the
   physics tests that keep false kinks out (the player's moving edges make kink-like tracks) also throw out some
   true bounces whose after-bounce speed along the line of sight the image barely fixes, even with the soft
   bounce law. Before the rate-aware detector V1 failed on one seed of five (seed 2, 0.80); with it, it passed on
   the fresh seeds 5 to 8 (0.92 to 0.97), but four seeds are few (section 3).
5. **The floor map without floor clicks is weak along the court.** On the real clip the stated uncertainty along
   the court is 0.45 to 0.69 m, nearly all of it the map's. Clicking floor points (front_left, short_right,
   t_point, the service box corners) is what fixes it.
6. **A racket held flat near the floor makes a floor-like kink.** On the real clip (run4, hit 016) the ball
   dropped onto the strings of a racket held just above the floor and was claimed as a floor bounce. Nothing in
   the fit can tell a bounce a few centimetres above the floor from one on it.
7. **The fit and time shares are still too small across the court at 120 and 240 fps.** Scored with the scene's
   exact camera (R120e, R240e), their coverage at 2.5 sd is 0.75 to 1.0 at 120 fps and 0.68 to 0.74 at 240 fps,
   and the median |error|/sd across the court is 0.59 to 0.97 and 1.3 to 1.6 (calibrated: 0.67). V2 and V4 pass
   because the MOCK map's error term (about 1 cm across) carries them. With a better map, the across-court
   uncertainty would be too small. Along the court the frame floor fixed it (median |error|/sd 0.2 to 0.9).
8. **Glossy floors mirror the ball.** The reflection rule (section 2) handles the clip seen so far; a darker
   reflection (a darker ball, a shinier floor) could still be followed instead of the ball.
9. Side-wall-first is **not handled**: a side wall's kink fails the floor bounce's physics, so it is not taken for
   a floor bounce, but nothing reports that the ball touched the side wall. On the real clip several returns
   touched the right wall about 0.25 s before the floor (019: the ball's image stops moving sideways); the fit
   uses only 0.1 s each side of the floor bounce, so they were measured, but a side wall touch closer to the
   floor than that would spoil the incoming arc.
10. Drag, spin and the ball's squash at the floor are left out of the fit; the synthetic flights include drag.
11. Lens distortion is ignored; an autocal map's k1 is dropped.
12. The synthetic frames are 960 x 540 (coarser than 1080p), the ball and floor greys, the exposure, the player
    and every rate are ASSUMED; the synthetic floor sound is right in 90% of clips; the synthetic floor does not
    mirror the ball.
13. The real clip's floor sounds: acoustic matched none of the 22 hits to a floor sound, so the sound prior was
    never used on real footage.

## How to click floor_px

Open one frame of the clip at full size (pixels as the video plays). In the session's `pilot_eye.yaml` add, for
the phone spot (A or B), the pixel of every named court point you can see; four or more FLOOR points make a
clicked floor map. Where a line's end is out of view, click points anywhere along it under `lines:`. Say who
clicked: `clicked_by` and `source` are kept in bounces.json, and a block whose words name a machine (autocal, an
agent, Claude, a suggestion, a mock) is PREDICTED however many points it has.

    floor_px:
      A:
        clicked_by: aryan             # a person; "agent" or "autocal" here makes the map PREDICTED
        source: frame 1200 of IMG_2557.MOV
        front_right: [1148, 810]      # floor corner, front wall and right wall
        short_right: [1500, 1010]     # the short line's middle where it meets the right wall
        t_point: [960, 1000]          # where the half-court line meets the short line (line middles)
        box_right_corner: [1400, 1060]
        tin_right: [1149, 722]        # wall points help too (top edge of the tin, of the service line)
        lines:
          right_floor: [[1240, 940], [1341, 1078]]   # anywhere along the floor and right wall's join
          front_floor: [[120, 803]]

Floor point names: front_left, front_right, back_left, back_right, short_left, short_right, t_point, half_back,
box_left_wall, box_left_front, box_left_corner, box_right_wall, box_right_front, box_right_corner. Wall points:
tin_left, tin_right, service_left, service_right, out_left, out_right. Lines: front_floor, left_floor,
right_floor, back_floor, short, half, tin, service, front_left_corner, front_right_corner. Floor points are on line
middles; the short line's front edge is 5.44 m from the front wall (autocal's convention).

## Commands (from services/)

    python -m bounce --session <folder> [--hits <hits.parquet>] --out <new dir> [--sheet]
        [--spot A] [--fov <deg>] [--no-sound] [--mock]   # --out defaults to ../data/processed/frontier/bounce
    python -m bounce --session <folder> --hits <hits.parquet> --floor-file <clicks.yaml> --out <dir>   # PREDICTED
    python -m bounce --session <folder> --hits <hits.parquet> --autocal <suggested.json> --out <dir>   # PREDICTED
    python -m bounce.validate --synthetic [--seed 1] [--json <new file>]
    python -m bounce.validate --real <folder> --hits <hits.parquet> --out <dir> [--floor-file F | --autocal A]
    python -m pytest -q bounce/tests

Outputs (only in --out, never over an existing file): bounces.json, report.txt, bounce-sheet-NN.jpg.
