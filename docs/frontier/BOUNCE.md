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
The earliest kink is the first bounce (since the second round: the earliest that passes the wall rule below; since
the third round: and the one-ball rule). Then t0 is searched every tenth of a frame on that kink's points.

A ball coming towards the lens has a speed along the line of sight that a few frames barely fix, so the
after-bounce velocity alone can look unphysical. The fit therefore carries a soft bounce law as three extra rows:
V2 is near (k V1x, -e V1y, k V1z) with `physics/ball.py`'s TANGENT_KEEP (k, 0.75) and FLOOR_COR (e, 0.4), one pixel
of misfit per 3 m/s off (`PRIOR_V_SD`). It is soft: a real bounce that keeps more or less speed still fits. It was
added after the first synthetic run failed V1 (see section 3).

**The incoming arc must come off the front wall** (added in the second review round, post hoc, after V5's seed-8
false claim; `fit.from_the_wall`). The first bounce after the front wall ends a free flight that began at the front
wall at the wall moment. So the bounce's incoming arc, traced back with its velocity at the bounce: (1) must move
away from the front wall; (2) must not still be beyond the front wall plane at the wall moment (drag and a side wall
only slow the ball along the court, so the real ball reached the wall plane earlier than the traced arc, never
later); (3) must be above the floor at the wall moment (the ball is in the air between the wall and its first
bounce). Each test allows 2.5 sds of the fit's own uncertainty (COVER_K, the stated coverage level), plus the wall
moment's own error: its sound travel is taken from the session's target, but the ball can strike anywhere on the
front wall, so by the triangle inequality the moment is off by at most the wall's diagonal (6.4 m by 4.57 m) over
the speed of sound, 23 ms. Every kink, earliest first, goes through the fine fit and this rule, and the first that
passes is the bounce; when the earliest passes, the code is exactly the code before. A ball that strikes the back
wall on the full before the floor fails test 1 and is not measured. **Gain and cost** (MOCK, section 3): it drops the
seed 8 false claim it was designed on (8611) and, on the fresh seeds 9 to 13, one more false claim (15401, which
turns V5 on seed 13 from FAIL to PASS), but it also **loses one true bounce** on seeds 9 to 13 (11603, 60 fps,
measured right to 1.3 cm; V1 on seed 11 falls from 0.92 to 0.88, still a pass). It is kept: a claimed bounce metres
from the truth is worse for a report-only measure than a missing one, but the cost is real and is counted (R{fps}w).
Since the third round (post hoc, `fit.AWAY_SHOWN`) test 1 asks that the arc be **shown** to move away from the front
wall: its speed along the court must be above 2.5 sds of the fit's own uncertainty, not only "not shown to move
towards it". A ball off the front wall moves away from it until it bounces (drag and a side wall slow it along the
court but never turn it round), so the stricter test refuses a true bounce only when the fit cannot tell the arc's
direction, which is the case on the short, faint, nearly still false tracks the third round found, and also on some
60 fps arcs of four or five points (its cost, section 3).

**One ball, and the frame's edge** (added in the third review round, bounce240, post hoc; section 3 has the
diagnosis). Two more refusals, each a physical reason, neither a threshold set on a clip:
- *One ball* (`finder.ONE_BALL`). There is one ball. The ball's own track is the one already used for a failure's why:
  the longest track that starts within 0.15 s of the wall's return. While that track has points among a kink's own
  times both before and after its bounce time, and the kink's track is fainter than the ball's own (the median
  darkness of its points; the linker already keeps the darker of two candidates), the kink is not the ball's and is
  dropped (`not_ball` in bounces.json). With no track at the wall's return, nothing is dropped.
- *The frame's edge* (`finder.EDGE_RULE`). The fit needs at least three frames on each side of the bounce
  (`fit.MIN_SIDE`). If the fitted ball's image (its centre, by its own radius) leaves the frame within those three
  frames, the frame's edge cuts the fit's least window and the bounce is refused: "bounce at the frame's edge".

**The floor sound** is a soft prior on t0 (sd one frame, at least 4 ms) once its travel from the found point to
the lens is taken off, used only when acoustic heard it 0.1 to 1.0 s after the wall and within 3 frames of the
video's kink. It never makes a bounce the video does not show.

**Uncertainty**, per axis: the fit's covariance, plus the bounce time's share, plus the pixel registration (below),
plus the floor map's error at that pixel, in quadrature, times 2.5 (pre-registered, unchanged). The time share is
the larger of how far B moves over the t0 values the chi^2 profile allows (within 1 of the best) and a
frame-interval floor, |dB/dt0| x dt / sqrt(12): the bounce falls somewhere between two frames, uniformly as far as
one frame can tell. The floor is post hoc, added after review. Without it the time share was 0 on most bounces (91%
of found 60 fps bounces in the reviewer's probe, all 10 on the real clip): the profile's sigma^2 sits on its 0.5 px
floor while the misfit is systematic, so its chi^2 band was narrower than the 0.1-frame grid.

**Pixel registration**, a fourth part (added in the second review round, post hoc; section 3 has the diagnosis).
Plainly: the coverage shortfall that led to it was the MOCK renderer's half-pixel offset, a flaw of the simulation and
not of the finder, and this part does not fix that flaw (with the renderer fixed in a probe copy, fit + time alone
already cover, section 3). It is an ASSUMED allowance for a real detector or click-tool bias whose size is unknown:
it has not been measured on any real clip. Its cost: the stated unc across the court is wider by a median of 2.0%,
2.7% and 3.3% at 60, 120 and 240 fps (the map term dominates it; along the court 0.8%, 1.2% and 2.1%), and the
exact-camera sd across (fit + time + registration against fit + time) by a median of 23% at 120 fps and 64% at 240
(on the fixed-renderer probe's clips; not run at 60 fps).
The ball's centroid and the floor map's pixels agree only to the pixel grid: whether a pixel's centre sits at j or
at j + 1/2 is a convention the click tool and the detector need not share, and a thresholded blob's centroid can
carry a sub-pixel bias. Such an offset moves the whole track at once, so it does not average away over the
track's points; and the fit absorbs a common shift, so the residuals (and a chi^2 scaling) cannot show it. The
whole track is taken as known to one pixel, uniformly: 1/sqrt(12) px per image axis (ASSUMED), carried to the floor
point by the fit itself (refits at the same t0 with the track moved half a pixel either way in u, then in v). It
never moves a bounce: a test checks the positions on clips at 60, 120 and 240 fps against the output of the code
before it, digit for digit. bounces.json gives every part (`parts_cm`: fit, time, registration, map, and the time
share's two candidates time_band and time_floor; columns across, along), which set the time share (`time_basis`),
any kinks the wall rule dropped (`off_wall`) and any the one-ball rule dropped (`not_ball`, third round).

**Honest failures**: frames unreadable; no ball track after the wall; ball left the bottom of the frame before a
bounce; ball lost before a bounce (hidden by the player or the racket, or too faint); no kink in the ball's track;
two ball-like tracks; bounce too uncertain; no kink comes off the front wall (every kink failed the wall rule: a
racket, a second bounce or a false track; second review round); bounce at the frame's edge (third round); and "no
kink in the ball's track" also when the only kinks were dropped by the one-ball rule (third round, the why says so).
The why is read off the ball's track, the longest
track that starts within 0.15 s of the wall's return (else the longest, and the why says so); "left the bottom"
needs that track to end moving down near the bottom (changed after review: real hit 005 had a wrong "left the
bottom"). Near means within three balls plus the distance the ball moves down in the three frames the linker waits
before it ends a track (second review round, for real hit 012: at 60 fps a long streak that touches the frame's edge
is dropped by the detector, so a fast ball's track ends a few balls above the edge).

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

Results of the final code (MOCK, report_only), on seeds never run before it (14 to 18), one run each, beside the
rows of the code before the third round on the same seeds (one run each too). The final code has nine post-hoc
changes since the bars were written: the bounce law and the reflection rule (before review), the rate-aware detector
and the frame floor on the time share (after review), the pixel registration part and the wall rule (second review
round; the round also changed the "left the bottom" reading, which touches only the why of a hit with no kink), and
the away-shown test, the one-ball rule and the edge rule (third review round, below):

| Seed | Code | V1 (60 fps found) | V2 (60 cover) | V3 (240 fps found) | V4 (240 cover) | V5 (outside claimed) |
|---|---|---|---|---|---|---|
| 14 | final | PASS 0.963 (26/27) | PASS 1.0 | PASS 1.0 (24/24) | PASS 1.0 | PASS 0.1 (1/10) |
| 14 | before | PASS 0.963 (26/27) | PASS 1.0 | PASS 1.0 (24/24) | PASS 1.0 | **FAIL 0.2 (2/10)** |
| 15 | final | PASS 0.906 (29/32) | PASS 1.0 | PASS 0.957 (22/23) | PASS 1.0 | PASS 0.083 (1/12) |
| 15 | before | PASS 0.938 (30/32) | PASS 1.0 | PASS 0.913 (21/23) | PASS 0.955 | **FAIL 0.25 (3/12)** |
| 16 | final | PASS 0.962 (25/26) | PASS 1.0 | PASS 1.0 (22/22) | PASS 1.0 | PASS 0.0 (0/12) |
| 16 | before | PASS 0.962 (25/26) | PASS 1.0 | PASS 1.0 (22/22) | PASS 1.0 | **FAIL 0.167 (2/12)** |
| 17 | final | PASS 0.964 (27/28) | PASS 1.0 | PASS 0.966 (28/29) | PASS 0.966 | PASS 0.0 (0/12) |
| 17 | before | PASS 0.964 (27/28) | PASS 1.0 | PASS 0.931 (27/29) | PASS 0.931 | PASS 0.0 (0/12) |
| 18 | final | PASS 0.903 (28/31) | PASS 1.0 | PASS 1.0 (29/29) | PASS 1.0 | PASS 0.0 (0/6) |
| 18 | before | PASS 0.903 (28/31) | PASS 1.0 | PASS 1.0 (29/29) | PASS 1.0 | PASS 0.0 (0/6) |

So on the fresh seeds the final code passes every bar on all five, and the code before fails V5 on three of them
(14, 15 and 16). V5 on seed 14 sits exactly on its bar (0.1). The final code costs one clear 60 fps bounce (seed 15,
V1 0.938 to 0.906, still a pass). All ten runs took about 3 minutes each, four at once. When a bounce is found its
error is small: over seeds 14 to 18 the median is 0.6 to 1.6 cm along the court and 0.26 to 0.85 cm across, the 90th
percentile 1.5 to 3.5 cm along and 1.0 to 2.1 cm across (R60b, R120b, R240b); at 120 fps found 0.87 to 1.0 of clear
bounces (R120a) and full coverage 1.0 on all five (R120c; the code before: 0.923 and 0.941 on seeds 14 and 15).

The rows after the second review round follow (seeds 9 to 13, the second round's code, which was then the final
code). The paragraphs after them, down to the third round, describe that code on those seeds; the third round
leaves the uncertainty parts and the positions of the bounces it keeps unchanged (below).

| Seed | V1 (60 fps found) | V2 (60 cover) | V3 (240 fps found) | V4 (240 cover) | V5 (outside claimed) |
|---|---|---|---|---|---|
| 9 | PASS 0.97 (32/33) | PASS 1.0 | PASS 0.913 (21/23) | PASS 1.0 | PASS 0.083 (1/12) |
| 10 | PASS 0.933 (28/30) | PASS 1.0 | PASS 0.955 (21/22) | PASS 1.0 | PASS 0.091 (1/11) |
| 11 | PASS 0.88 (22/25) | PASS 0.957 | PASS 1.0 (26/26) | PASS 1.0 | PASS 0.0 (0/5) |
| 12 | PASS 0.967 (29/30) | PASS 1.0 | PASS 0.958 (23/24) | PASS 0.958 | **FAIL 0.133 (2/15)** |
| 13 | PASS 0.971 (33/34) | PASS 1.0 | PASS 0.913 (21/23) | PASS 0.955 | PASS 0.0 (0/9) |

Each seed took 392 to 405 s, five seeds at once on a shared, loaded machine (one seed alone took 198 s before).
When a bounce is found, its error is small at every rate. Over seeds 9 to 13 the median is 0.7 to 1.9 cm along
the court and 0.3 to 1.0 cm across, and the 90th percentile is 2.2 to 3.9 cm along and 1.1 to 2.6 cm across (REPORT
rows R60b, R120b, R240b). 120 fps has no bar in the spec. It is reported: found 0.93 to 1.0 of clear bounces, and
coverage of the full stated uncertainty 0.94 to 1.0 (R120a, R120c). The median stated uncertainty along the court is
8.7 to 12.2 cm at 60 fps, 7.4 to 8.6 at 120 and 5.3 to 6.05 at 240. Seed 12's V5 failure is two 240 fps bounces at
the frame's right edge (6 and 10 px from its last column, nearer than the two balls' margin of 18 and 20 px, so counted
as outside), both measured to 1.7 cm or better: the same kind as seed 1's failure. It stays a failure of the bar as
written (the third round's edge rule refuses both, in its replay of seed 12; it was not rerun through the validator).
The positions are those of the code before the second round on every clip but the two the wall rule
changed (checked clip by clip against the old code's run on the same seeds; section "Second review round").

**What V2 and V4 do and do not show.** The stated uncertainty adds the MOCK floor map's error, which in the bounce
zone is about 1.6 to 1.9 cm sd along the court and 0.95 to 1.12 across (R_map). That term carries much of the
coverage. So the fit, time and registration parts are also scored alone, refitting each found bounce's points with
the scene's exact camera (R{fps}e; a calibrated normal gives a median abs(error)/sd of 0.67). R{fps}g scores fit +
time alone on the same refits, which is exactly what R{fps}e was before the second round (the positions and those
two parts are unchanged; the old code's R{fps}e and the new R{fps}g agree to the digit on every seed and rate but
60 fps on seed 11, where the wall rule dropped one bounce):

| Rate | cover at 2.5 sd: fit + time (before) | + registration (after) | median abs(err)/sd across, before / after |
|---|---|---|---|
| 60 fps | 0.957 to 1.0 | 0.957 to 1.0 (unchanged) | 0.42 to 0.86 / 0.41 to 0.83 |
| 120 fps | 0.786, 0.882, 0.947, 0.846, 0.833 | 1.0, 0.941, 1.0, 1.0, 1.0 | 0.55 to 1.12 / 0.49 to 0.93 |
| 240 fps | 0.857, 0.545, 0.538, 0.750, 0.682 | 1.0, 1.0, 1.0, 0.958, 0.955 | 1.16 to 2.24 / 0.89 to 1.61 |

Along the court the median abs(error)/sd is 0.21 to 0.42 at 60 and 120 fps and 0.65 to 0.87 at 240 (0.72 to 1.00
before). So with an exact map the stated uncertainty now covers the error at 2.5 sd on 94 to 100% of found bounces at
every rate, but across the court at 240 fps it is still too small in the sense of a calibrated normal (median 0.89 to
1.61 against 0.67): the MOCK's offset (below) sits at the edge of the assumed one-pixel uniform, so every clip carries
the worst case. That shortfall is the MOCK's own (its renderer's half pixel): with the renderer fixed in a probe copy
it is gone ("With the renderer fixed", below). The frame floor sets the time share on every found bounce (R{fps}f:
1.00), and the chi^2 band alone would have given 0 on 64 to 97% at 60 fps, 67 to 82% at 120 and 36 to 71% at 240.

The earlier rows (after the first review, seeds 5 to 8; fit + time only):

| Rate | fit + time coverage at 2.5 sd, exact camera, seeds 5 to 8 | median abs(error)/sd along, across |
|---|---|---|
| 60 fps | 0.96 to 1.0 | 0.22 to 0.26, 0.32 to 0.48 |
| 120 fps | 0.75 to 1.0 | 0.38 to 0.40, 0.59 to 0.97 |
| 240 fps | 0.68 to 0.74 | 0.66 to 0.89, 1.28 to 1.62 |

The reviewer's probe on the code before the frame floor gave 0.86 at 60 fps and 0.39 at 120 fps, with median
abs(error)/sd along the court of 1.7 and 2.0. The frame floor fixed the along-court share.

### Second review round (bounce2): diagnosis, change, results

**Diagnosis** (MOCK probe, `reviews/probes/bounce2/probe_unc.py`, seeds 5 to 8, exact camera). Each found clear
bounce's own kink points were refitted after replacing the detected centroids by tracks that isolate one error each,
scored against the code's own fit + time sd. With the ball's true centre at mid-exposure (the fit's own model
misfit: drag left out, the soft bounce law) the error is 0.05 to 0.09 sd at every rate, and with the true blur
centroid (the renderer's sub-exposure discs) 0.05 to 0.10 sd. So **neither drag nor the blur centroid matters** (the
frame clock's offset of half an exposure is common to all points and moves only t0, by 0.3 frames). Nearly all of
the error is the detector's centroid: it sits **up and to the left of the true blur centroid in every clip**, by 0.3
to 0.8 px per axis (median -0.50, -0.50 px at 60, 120 and 240 fps; within a clip it scatters by about 0.05 px). The
cause is the MOCK: its renderer puts a pixel's centre at j + 1/2 while its camera (and so its clicks) put it at j.
The fit absorbs a common shift, so the residuals do not show it (sigma sits on its 0.5 px floor), and it does not
average away with more frames, which is why 240 fps was worst. The validator's renderer was not changed: that would
change every synthetic scene, and so every position, and would be tuning the simulation. A probe copy with it fixed
is below.

**The change** (post hoc, declared): the pixel registration part (section 2), one pixel uniform, sd 1/sqrt(12) px per
image axis, ASSUMED. It does not fix the MOCK's offset, which is the renderer's flaw: it is an allowance for a real
detector bias of unknown size, not measured on any real clip. Its rise in R{fps}e above is the allowance absorbing the
MOCK's offset, and should not be read as the finder being calibrated. A blur term (image travel over the exposure /
sqrt(12)) was considered and not used: the probe shows the blur's bias is negligible, and a common time offset is
absorbed by t0. A sqrt(reduced chi^2) scaling was not added either: the code already scales by it (sigma = max(0.5 px,
rms)), and a common shift leaves no misfit.

**With the renderer fixed** (MOCK probe, a copy only: `reviews/probes/bounce2/probe_renderer_fix.py`, patch
`renderer_fix.diff`; the validator's renderer is unchanged). The copy draws pixel j centred at j, in the court image
and in the ball's coverage, and changes nothing else (same scenes, random draws, clicks and measuring code). On the
validator's own 120 and 240 fps clips of seeds 9 to 13, exact camera, coverage at 2.5 sd and median abs(err)/sd
across the court, without the registration part (R{fps}g) and with it (R{fps}e):

| Rate, seeds 9 to 13 | renderer as in the validator: g / e | renderer fixed: g | renderer fixed: e |
|---|---|---|---|
| 120 fps cover | 0.786 to 0.947 / 0.941 to 1.0 | 1.0, 0.941, 1.0, 1.0, 1.0 | the same as g |
| 120 fps median abs(err)/sd across | 0.55 to 1.12 / 0.49 to 0.93 | 0.06 to 0.14 | 0.05 to 0.11 |
| 240 fps cover | 0.538 to 0.857 / 0.955 to 1.0 | 1.0, 0.955, 1.0, 0.958, 0.909 | the same as g |
| 240 fps median abs(err)/sd across | 1.16 to 2.24 / 0.89 to 1.61 | 0.06 to 0.13 | 0.04 to 0.08 |

So once the MOCK's offset is gone, fit + time alone cover the error and are cautious (median 0.04 to 0.14 sd against a
calibrated 0.67, along the court too: 0.05 to 0.14), and the registration part changes no coverage at all. Every
remaining miss (1 or 2 a seed) is a gross false track, 0.4 to 3.8 m off, which no sd should cover: 11201 (120 fps),
12425, 14428, 15402 and 15412 (240 fps). Three of them are misses with the validator's renderer too; 12425 and 15412
were measured to 3.3 cm or better with it, so half a pixel of rendering is enough to send the tracker onto a wrong
track in a few clips. The found clear clips are the same in number but for one (240 fps seed 11: 25 against 26).

**The wall rule** (post hoc, declared; section 2). The V5 failure on seed 8 (clip 8611, 60 fps): the ball's track
ran onto a still dark spot, and the kink between the falling ball and the still spot was claimed 3.2 m from the true
bounce. Traced back, its incoming arc would still be 7.3 m beyond the front wall at the wall moment (3.4 sd): the
rule drops it, and 8611 now says "no kink comes off the front wall". On the fresh seeds 9 to 13 (R{fps}w) the rule
dropped two kinks: one false claim in a clip whose bounce was outside the frame (240 fps, clip 15401: its arc moved
towards the front wall), and **one true bounce** (60 fps, clip 11603, seed 11), whose floor point was right to 1.3
cm but whose incoming speed along the court the fit put at 18.8 +- 1.75 m/s against a true 10.0: a 60 fps arc of
four points fixes the speed along the line of sight badly, and the fit's own sd understates it. So at 60 fps the
second test (the arc reaching the wall plane in time) can drop a true bounce; on these seeds it cost V1 one clip on
seed 11 (0.88, still a pass). The two 240 fps false claims on clear clips found in the probe (clips 8416 and 9422,
seeds 6 and 7, with only 3 and 6 points after the kink) are not dropped: their velocities are too poorly fixed for
any of the three tests (the third round's away-shown test drops them, below).

**The old code on the same fresh seeds** (the code before the second round, one run each of seeds 9 to 13,
through a wrapper that only records each clip's result, `reviews/probes/bounce2/run_validate_dump.py`): the positions
are identical on 458 of the 460 clips (found or not, time, frame and floor point), and the 2 that differ are exactly
the wall rule's two drops. Its rows differ from the table above only there: V1 on seed 11 was 0.92 (23/25), and V5
on seed 13 was **FAIL 0.111 (1/9)**, the false claim 15401 that the rule now drops. So on the fresh seeds the old code
failed V5 on seeds 12 and 13, and the second round's code fails it on seed 12 only.

The failures after the first review (seeds 5 to 8), by clip. V5 failed on seed 8: 1 of only 7 out-of-frame
bounces was claimed. That claim was a real error: in clip 8611 (60 fps) the bounce was out of frame and a false
kink was claimed 3.2 m from it along the court (dropped by the wall rule since). The earlier V5 failure (seed 1,
before review) was a 240 fps bounce at the frame's edge, nearer to it than the two balls' margin and so counted as
outside, and measured to 0.4 cm along and 0.2 cm across. Both stay failures of the bar as written. When the ball is
hidden near the bounce (not a clear bounce, so outside the bars), a bounce was still claimed in 20 of 41 such clips
on seeds 5 to 8 and its uncertainty covered the error in 18 of those 20; on seeds 9 to 13, 25 of 54 and 24 of 25
(R_hidden).

The rows after the first review (seeds 5 to 8, one run each, code before the second round):

| Seed | V1 (60 fps found) | V2 (60 cover) | V3 (240 fps found) | V4 (240 cover) | V5 (outside claimed) |
|---|---|---|---|---|---|
| 5 | PASS 0.963 (26/27) | PASS 1.0 | PASS 0.957 (22/23) | PASS 0.955 | PASS 0.077 (1/13) |
| 6 | PASS 0.923 (24/26) | PASS 1.0 | PASS 0.917 (22/24) | PASS 0.957 | PASS 0.059 (1/17) |
| 7 | PASS 0.964 (27/28) | PASS 1.0 | PASS 0.963 (26/27) | PASS 0.926 | PASS 0.0 (0/12) |
| 8 | PASS 0.966 (28/29) | PASS 1.0 | PASS 0.917 (22/24) | PASS 1.0 | **FAIL 0.143 (1/7)** |

Over seeds 5 to 8 the median error was 0.9 to 1.6 cm along the court and 0.3 to 0.6 cm across, the 90th
percentile 2.1 to 3.4 cm along and 0.9 to 2.2 cm across; at 120 fps found 0.94 to 1.0 and full coverage 1.0 on all
four. Before review, R120c was 0.909 (seed 3) and 0.824 (seed 4), so the earlier line "covers the true error on
95 to 100%" applied only to 60 and 240 fps. With the frame floor the median stated uncertainty along the court went
to 11 to 13 cm at 60 fps, 7 to 9 cm at 120 and 6 cm at 240 (it was 4.4 to 6.2 cm at every rate).

History, so nobody mistakes the table for a first try. No bar, threshold of a bar, COVER_K or synthetic setting was
ever changed. Each row is one run (the third round's design seeds 5 to 13 were replayed, not rerun through the
validator; their counts are in the third round's section).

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
| + rate-aware detector and frame floor | 5 to 8 (fresh) | see the rows after the first review | | | | |
| + registration part, wall rule, left-the-bottom reading | 9 to 13 (fresh) | see the second round's rows | | | | |
| + away-shown test, one-ball rule, edge rule (final) | 14 to 18 (fresh) | see the first table | | | | |

Why each change came:
- **Bounce law.** The seed-0 misses were true bounces thrown out by the physics tests, because the after-bounce
  velocity along the line of sight was badly fixed. Seed 0 was the seed diagnosed, so its later rows are not a
  fair test.
- **Reflection rule.** It came after the real clip. It left seed 2 identical and cost seed 0 one 60 fps clip.
- **Rate-aware detector.** At 60 fps the faint long streak now counts as a ball. Its effect cannot be told apart
  from the frame floor's in these runs: both came together, on fresh seeds. V1 on seeds 5 to 8 (0.92 to 0.97) is
  higher than any earlier seed.
- **Registration part** (second round). The probe on seeds 5 to 8 found the fit + time error to be the MOCK
  renderer's half-pixel offset, not drag or blur; with the renderer fixed (probe copy) the part is not needed on the
  MOCK. It is an ASSUMED allowance for real bias, never moves a bounce, and so can only raise V2, V4 and R{fps}c.
- **Wall rule** (second round). Designed on seed 8's clip 8611 and on the probe's two 240 fps false claims (seeds 6
  and 7, which it does not drop). Seeds 9 to 13 were never run before it. Gain there: one false claim dropped;
  cost: one true bounce lost (11603).
- **Left the bottom** (second round). For real hit 012; it changes only the why of a hit with no kink. Not checked
  on the real clip (not available in the second round's container).
- **Away-shown test, one-ball rule, edge rule** (third round). Designed on seeds 5 to 13 (every seed the second round
  had run, through a replay of the finder on their cached detector candidates), for the 240 fps false tracks of seeds
  6 and 7, the gross misses of the fixed-renderer probe and seed 12's edge claims. Seeds 14 to 18 were never run
  before it. Gains and costs are side by side in the third round's section.

### Third review round (bounce240): diagnosis, change, results

**Diagnosis** (MOCK probe, `reviews/probes/bounce240/`: `cache_build.py` renders the validator's clips of seeds 5 to
13 once, with the validator's renderer and with the fixed-renderer copy, and caches the detector's candidates and
the truth; `replay.py` runs the real finder on them; `diagnose.py` lists every track and kink). The replay is
faithful: with the second round's code it gives the second round's recorded result on 460 of 460 clips of seeds 9
to 13. The cases: the 240 fps false claims on clear clips 8416 and 9422 (seeds 6 and 7), the fixed-renderer probe's
gross misses 11201 (120 fps), 12425, 14428, 15402 and 15412 (240 fps), and seed 12's V5 failure (14408, 14421).
Every gross claim on a clear clip on seeds 5 to 13 (10 clips, 0.4 to 4.9 m off: 6 with the validator's renderer,
all among the fixed renderer's 10) was the same kind:
- **The kink taken was not on the ball.** The finder took the earliest kink, and it lay on a short (10 to 28 points),
  faint (median darkness 28 to 60) track, most of them nearly still (7 of the 10 moved under 45 px): a mark or an
  edge at the detector's threshold. In 8 of the 10 the ball's own track, from the wall's return, ran on through it:
  53 to 223 points, median darkness 110 to 142, with a strong kink at the true bounce (F 2600 to 24000, against 36
  to 2300 for the false one). In 12425 the ball's track ran onto a still spot and its bounce lay on a later track
  (43 points, darkness 112); in 10623 (60 fps, fixed renderer only) the ball itself was barely seen (11 points,
  darkness 48).
- **The wall rule could not refuse them.** In 8 of the 10 the false arc was not shown to move away from the wall
  (its speed along the court within 2.5 sds of zero, or towards the wall by less than that; 8416: -18.2 +- 7.4
  m/s; 9422: -5.1 +- 6.0; 12425: 2.2 +- 7.6), and the second round's test 1 refused only an arc *shown* to move
  towards the wall. The other two (11201 at 120 fps, 11624 at 60) moved away from the wall clearly enough (5.0 +-
  0.7 and 24.5 +- 1.8 m/s) and passed every test.
- **Not the linker or the detector.** The ball's own track was whole in 8 of the 10, so neither the linker's gate nor
  the detector's settings made these claims; nothing about either was changed.
- **Seed 12's V5 failure and its like** (8430, 11415, 12406, 14408, 14421, all 240 fps, all counted as outside the
  frame by V5's two-ball margin): true bounces whose ball left the frame 0 to 8 ms after the bounce, so the fit had 3
  or 4 points after it. Four of the five were measured to 2.2 cm or better; 12406 was a false still-spot kink before
  the true one. Every clear bounce found within the bar on these seeds keeps its ball in frame for 58 ms or more
  after the bounce (67 ms or more at 60 fps).

**The change** (post hoc, declared; section 2): the away-shown test (`fit.AWAY_SHOWN`), the one-ball rule
(`finder.ONE_BALL`) and the edge rule (`finder.EDGE_RULE`). None has a number set on a clip: the away-shown test uses
COVER_K, the one-ball rule the wall-return track already used for a failure's why and the darkness comparison the
linker already makes, and the edge rule the fit's own least window (`fit.MIN_SIDE`, 3 frames). Variants tried on the
design seeds and not kept: exempting the ball's own track from the away-shown test (it let back 11617, a hidden-ball
clip whose own track gave a claim 3.4 m off); an edge rule reaching over the fit's whole half window (0.1 s), which
cost 27 found clear bounces at 60 fps (249 to 222); and a first one-ball rule that dropped any kink overlapping the
ball's track in time, which lost true bounces (5634, 7636, 11217, 12425) and was narrowed to the form above. No bar,
COVER_K or synthetic setting changed. The positions of the bounces the rules keep are those of the code before:
when the earliest kink passes all three, the code path is the old one (a test pins positions at 60, 120 and 240 fps
digit for digit against the code before, `tests/test_tracks240.py`).

**Gains and costs on the design seeds 5 to 13** (MOCK, replay, 828 clips per renderer; "found" is within V1's bar at
60 and 120 fps and V3's at 240; gross is more than 0.3 m off; these seeds were used to design the rules, so this is
not a fair test):

| Renderer, rate | clear | found, before / after | gross on clear | claimed outside the frame | claimed hidden (gross) |
|---|---|---|---|---|---|
| validator's, 60 fps | 262 | 249 / 248 | 1 / 0 | 0 / 0 (of 44) | 22 (2) / 16 (0) |
| validator's, 120 fps | 154 | 149 / 151 | 1 / 0 | 0 / 0 (of 18) | 1 (0) / 1 (0) |
| validator's, 240 fps | 216 | 204 / 207 | 4 / 0 | 6 / 0 (of 39) | 21 (0) / 20 (0) |
| fixed, 60 fps | 262 | 245 / 246 | 3 / 0 | 0 / 0 (of 44) | 23 (2) / 17 (0) |
| fixed, 120 fps | 154 | 149 / 151 | 1 / 0 | 0 / 0 (of 18) | 1 (0) / 1 (0) |
| fixed, 240 fps | 216 | 202 / 208 | 6 / 0 | 6 / 0 (of 39) | 21 (0) / 20 (0) |

Gains and costs side by side (validator's renderer):

| Clips | Gains | Costs |
|---|---|---|
| clear | 6 gross claims now measured (5 in the bar, 8416 at 5.2 cm); 1 newly found | 2 true bounces lost (60 fps) |
| bounce outside the frame | 6 claims refused (V5): 2 false, 4 at the edge | the 4 at the edge were right |
| ball hidden near the bounce | 2 gross claims refused (5604, 11617: 1.3 and 3.4 m off) | 5 accurate claims refused |

In detail: the 2 false claims outside the frame were 7400 and 12406; 8416's V3 bar is 5 cm; the 2 true bounces lost
are 5610 (4.1 cm off) and 9611 (0.8 cm), both 60 fps, both by the away-shown test; the newly found one is 13215 (120
fps). The 4 edge claims (8430, 11415, 14408, 14421) were right to 2.2 cm: the edge rule refuses them because the
frame's edge cuts the fit's least window, not because they were wrong, so V5's gain there is a gain on the bar as
written, not in accuracy. The 5 accurate hidden-ball claims refused are 6607 and 13421 (away-shown test) and 7619,
10606 and 12628 (edge rule, 60 fps: the ball leaves the frame within 50 ms, which is three frames). Outside the
validator, the smoke test's 60 fps clip seed 3 (1 cm off before) is now refused by the away-shown test (2.8 +- 1.5
m/s along the court).

With the fixed renderer the same, plus 10623 (60 fps, gross) refused, 11605, 12425 and 15412 now measured, and 13635
(60 fps) newly found. The outcome is identical on 806 of 828 clips (validator's renderer; 801 with the fixed one);
of the clips found both before and after, 6 moved (9 with the fixed renderer), every one from a gross claim to near
the truth.

**The hold-out** (seeds 14 to 18, never run before, one validator run each, with the old code run once on the same
seeds through `reviews/probes/bounce240/run_validate_dump.py`): the table at the top of this section.

Clip by clip (`reviews/probes/bounce240/compare_holdout.py`, output `compare_holdout.txt`): the outcome (found,
time, frame, floor point, stated unc) is identical on 449 of the 460 clips. The 11 that differ, gains and costs side
by side:

| Clips | Gains | Costs |
|---|---|---|
| clear | 4 gross claims now measured (one-ball rule) | 1 true bounce lost (60 fps, away-shown test) |
| bounce outside the frame | 3 false claims refused (away-shown test) | 2 accurate edge claims refused (edge rule) |
| ball hidden near the bounce | | 1 accurate claim refused (60 fps, edge rule) |

In detail: the 4 gross claims were 15214 (120 fps, 48 cm off, now 0.5 cm), 16213 (120 fps, 92 cm, now 3.2 cm), 17422
(240 fps, 3.2 m, now 2.4 cm) and 19429 (240 fps, 1.3 m, now 0.9 cm). The true bounce lost is 15632 (60 fps, 0.8 cm
off before; its arc's speed along the court 2.8 +- 1.4 m/s). The 3 false claims refused were 3.5 to 4.4 m off
(17408, 18408, 18423); the 2 edge claims refused (16413, 17428, 240 fps) were right to 2.3 and 1.1 cm, and the
hidden-ball claim refused (16614) to 2.3 cm. No kink the one-ball rule dropped on these seeds was a true bounce
(R{fps}n: 1, 2 and 3 kinks dropped in clear clips at 60, 120 and 240 fps, 0 of them true).

What stays: V5 still counts 2 claims on the fresh seeds. 17406 (240 fps) is a bounce within V5's two-ball margin of
the frame's edge whose ball stays in frame for the fit's three frames, measured to 0.7 cm. **14606 (60 fps) is a
false claim** 1.8 m across and 0.9 m along from a bounce outside the frame, with a stated unc of 3.6 cm across and
5.4 cm along, that no rule drops; the code before claimed it too, identically. It was not diagnosed: these seeds are
the hold-out.

## 4. Pre-registered test on court data (report only)

Rewritten after review, before any court data was scored. The first version mapped the hand-marked point through
the same floor map and scored it against the full stated uncertainty: the map's error then cancels between the two
points while the map's term (18 to 28 cm sd along the court on the real clip) stays in the uncertainty, so the test
could hardly fail along the court. The two halves are now tested apart:

- Hypothesis A (image to floor): on a real session with a person-clicked floor map, the finder places each visible
  first bounce within its fit + time uncertainty of where a person marks it.
- Metric A: for hits a person marks on the contact sheets (the bounce frame and the ball's floor point clicked by
  hand, mapped through the same floor map), the share whose found point lies within
  2.5 x sqrt(fit^2 + time^2 + registration^2) of the hand point on both axes (`parts_cm` fit, time and
  registration; the map term is left out because it is common to both points), and the share of bounces the
  person can see that the finder finds. The registration part was added in the second review round, before any
  court data was scored: a person's click on the ball and the detector's centroid need not share a pixel
  convention, so that part is not common to both points.
- Hypothesis B (the floor map): the map's own stated error covers its real error away from the clicks.
- Metric B: one or more painted floor points clicked but left out of the fit (for example t_point or a service
  box corner), mapped through the map fitted without them: the share within 2.5 x the map's sd at that pixel.
- Pass bars: A coverage >= 0.90 (the spec's own coverage level, as V2 and V4) and found >= 0.70 of the visible
  ones; B coverage >= 0.90 over the held-out points of all sessions tried.
- Falsified by: A coverage below 0.90 (fit and time are overconfident on real footage), found below 0.70, or B
  below 0.90 (the map's error is understated).
- Commands (from `services/`, added 14 Dec 2026 on feat/bounce-courttest; no court session has been scored yet):

  1. A person clicks the floor map, if the session has none (mapclick, MAPCLICK.md sections 2 and 3):

         python -m mapclick <session> --spot A --video <clip> --by <name> --apply

  2. bounce finds the bounces:

         python -m bounce --session ../data/raw/sessions/<session> --sheet \
             --out ../data/processed/frontier/bounce/<session>

  3. A person marks each hit's first floor contact, and clicks one or more painted floor points to hold out for
     Metric B (mapclick's bounce marks, MAPCLICK.md section 9). The page opens on the frames after the wall time;
     it shows bounce's found frame only as a window of 7 frames, never bounce's pixel or floor point:

         python -m mapclick <session> --spot A --video <clip> --by <name> --marks bounce \
             --bounces ../data/processed/frontier/bounce/<session>/bounces.json

     It saves `data/processed/mapclick/<session>/bounce_marks.yaml` (`source: hand-clicked`, `clicked_by`, the
     date, the clip, and per hit its frame, u, v and status: visible, not_visible, gathered_on_racket or unclear).

  4. The court test scores Metric A and B against the bars above:

         python -m bounce.courttest --session ../data/raw/sessions/<session> \
             --bounces ../data/processed/frontier/bounce/<session>/bounces.json \
             --out ../data/processed/frontier/bounce/courttest-<session>

     `--marks` defaults to the file step 3 saves. It rebuilds the floor map with bounce's own code and refuses
     unless it is the map bounces.json was made with (pass the same `--spot`, `--floor-file`, `--autocal` and
     `--fov`). A hand click is mapped through that map onto the plane one ball radius up, as bounce maps its own
     fit. Metric B refits the map without the held-out points (a point also in `floor_px` is left out of the fit).
     It writes `courttest.md`, `courttest.json` and, when at least one hit was scored, `calibration.json` in the
     bounce-calibration-v1 format that shotq reads: per axis, scale = max(1.0, median(|err| / sd) / 0.6745), so
     calibration only widens bounce's uncertainty (image_scale from A, map_scale from B, null without held-out
     points). A verdict is NOT RUN when nothing was marked visible or no floor point was held out. Labels: MOCK
     for a mock session; MEASURED only when the marks are a person's (`source: hand-clicked`, no machine word in
     `source` or `clicked_by`) and bounces.json's floor map is a person's clicked map from the session; otherwise
     PREDICTED. It never writes over an existing file, inside the session folder or under a raw or trials folder.
     Since 15 Dec 2026 calibration.json may also carry `map_hash` (optional and additive: the schema stays
     bounce-calibration-v1, and a reader must accept a file without it), the map-hash-v1 of the session's
     pilot_eye.yaml `floor_px` block the floor map was fitted from (frontier-specs/wall-calibration-v1.md). It is
     written only for the session's own `floor_px`, not for a `--floor-file` or `--autocal` map. shotq refuses a
     calibration whose `map_hash` differs from the session's `floor_px` now (the floor map changed since the test).

  This is report only. Nothing it writes feeds results.json, the coach or the trials. One session gives few hits:
  its scales are a first look, and B's bar is over the held-out points of all sessions tried.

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

Second review round: the wall rule, the registration part and the new "left the bottom" reading were **not run on
this clip**. The recording is not in the container the second round was built in, so whether hit 016's racket
claim is now dropped and whether hit 012 now says "left the bottom" is open. What can be said from the code: the
wall rule drops 016 only if its incoming arc fails one of the three tests (for example, if the ball had already
bounced out of sight, so the arc traced back passes under the floor); a ball that comes straight off the front wall
onto strings held at floor height passes all three, as a floor bounce would.

Third review round: the away-shown test, the one-ball rule and the edge rule were **not run on this clip** either (it
is not in the third round's container). At 60 fps they can refuse true bounces (section 3: 2 of 262 clear MOCK
bounces lost to the away-shown test on the design seeds; limit 18 for the edge), so whether the ten visible bounces
are all still found is open, and should be checked before any claim is made from this clip.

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
   the fresh seeds 5 to 8 (0.92 to 0.97), but four seeds are few (section 3). The third round's away-shown test asks
   the 60 fps arc to show its direction along the court, which four or five points do not always do: it lost 2 true
   clear 60 fps bounces on the design seeds (5610, 9611) and 1 on the fresh seeds 14 to 18 (15632), and refused 2
   accurate hidden-ball claims on the design seeds (6607 at 60 fps, 13421 at 240; section 3).
5. **The floor map without floor clicks is weak along the court.** On the real clip the stated uncertainty along
   the court is 0.45 to 0.69 m, nearly all of it the map's. Clicking floor points (front_left, short_right,
   t_point, the service box corners) is what fixes it.
6. **A racket held flat near the floor makes a floor-like kink.** On the real clip (run4, hit 016) the ball
   dropped onto the strings of a racket held just above the floor and was claimed as a floor bounce. Nothing in
   the fit can tell a bounce a few centimetres above the floor from one on it. The wall rule (second round) drops
   such a kink only when its incoming arc cannot have come off the front wall at the wall moment: for example
   when the ball had already bounced out of sight, so the arc traced back passes under the floor (a unit test
   builds that case). A ball straight off the front wall onto strings held at the floor still passes. It was not
   rerun on the real clip, which is not in the second round's container, so whether 016 is now dropped is open. The
   third round's rules do not change this: a ball off the wall onto strings moves away from the wall, on the ball's
   own track, inside the frame.
7. **The MOCK's coverage shortfall was its renderer's half-pixel offset; the registration part is an assumption, not a
   measurement.** The second round's probe found the fit + time error with an exact map to be an offset of the MOCK
   detector's ball centroid, -0.3 to -0.8 px (median -0.50) in both image axes in every clip, from the renderer's pixel
   convention (a pixel's centre at j + 1/2 against the camera's j); drag and the blur centroid are negligible (0.05 to
   0.10 sd). With the renderer fixed in a probe copy, fit + time alone cover the error at 2.5 sd on 0.91 to 1.0 of found
   clear bounces at 120 and 240 fps (seeds 9 to 13), with a median abs(err)/sd across of 0.06 to 0.14 (calibrated 0.67):
   cautious, not short, and the misses left are gross false tracks. The registration part (one pixel uniform, ASSUMED)
   is kept as an allowance for a real detector or click-tool bias of unknown size; it has not been measured on any real
   clip. It changes no position and no coverage on the fixed MOCK, widens the stated unc across the court by a median of
   2.0%, 2.7% and 3.3% at 60, 120 and 240 fps, and the exact-camera sd across by 23% (120 fps) and 64% (240 fps, both on
   the fixed-renderer probe). With the validator's renderer it lifts the exact-camera coverage (120 fps: 0.79 to 0.95
   without it, 0.94 to 1.0 with it; 240 fps: 0.54 to 0.86 without, 0.955 to 1.0 with) only by absorbing the MOCK's own
   offset. On real footage, if the click tool and the detector share a pixel convention the part is cautious; if a real
   bias is larger than half a pixel it is short; nothing here measures it.
8. **Glossy floors mirror the ball.** The reflection rule (section 2) handles the clip seen so far; a darker
   reflection (a darker ball, a shinier floor) could still be followed instead of the ball.
9. Side-wall-first is **not handled**: a side wall's kink fails the floor bounce's physics, so it is not taken for
   a floor bounce, but nothing reports that the ball touched the side wall. On the real clip several returns
   touched the right wall about 0.25 s before the floor (019: the ball's image stops moving sideways); the fit
   uses only 0.1 s each side of the floor bounce, so they were measured, but a side wall touch closer to the
   floor than that would spoil the incoming arc.
10. Drag, spin and the ball's squash at the floor are left out of the fit; the synthetic flights include drag.
    The second round's probe shows drag's misfit moves the found bounce by under 0.1 sd at every rate.
    Spin and squash are not in the synthetic flights, so their effect is not measured.
11. Lens distortion is ignored; an autocal map's k1 is dropped.
12. The synthetic frames are 960 x 540 (coarser than 1080p), the ball and floor greys, the exposure, the player
    and every rate are ASSUMED; the synthetic floor sound is right in 90% of clips; the synthetic floor does not
    mirror the ball. The renderer and its camera disagree by half a pixel on where a pixel's centre is (limit 7),
    so the MOCK clicks and the MOCK ball centroids are half a pixel apart in both axes. It was left as it is:
    changing it would change every scene and so every number above.
13. The real clip's floor sounds: acoustic matched none of the 22 hits to a floor sound, so the sound prior was
    never used on real footage.
14. **The wall rule leans on the fit's velocity, which a short arc fixes badly.** At 60 fps an arc of four
    points fixes the incoming speed along the line of sight poorly and the fit's sd understates it: on fresh seed 11
    the rule dropped a true bounce (clip 11603, floor point right to 1.3 cm, incoming speed 18.8 +- 1.75 m/s against
    a true 10.0). And at 240 fps two false claims on clear clips (probe, seeds 6 and 7, 3 and 6 points after the
    kink) have velocities so loose that none of the three tests could exclude them. On seeds 9 to 13 the rule
    dropped 2 kinks in 460 clips: 1 false claim (clip 15401) and that 1 true bounce. On seed 8 it dropped the
    diagnosed false claim (8611). The third round's away-shown test refuses those two loose 240 fps arcs (8416,
    9422) by the same reasoning turned round: an arc whose direction the fit cannot tell is not shown to have come
    off the wall. Its cost is the other side of the same weakness: a true 60 fps arc whose speed along the court is
    loose is refused too (limit 4).
15. A ball that strikes the back wall on the full before its first floor bounce moves towards the front wall, fails
    the wall rule and is not measured. The synthetic flights have no back wall, so this is not tested.
16. "Left the bottom" (second round) now allows for the frames the linker waits; it changes only the why of a hit
    with no kink, and it was not checked on real hit 012, the case it was made for (the clip is not available).
17. **The one-ball rule trusts the wall-return track and the darkness.** It takes the longest track that starts at
    the wall's return as the ball's, and drops a kink on another track only while that one runs through the kink's
    time and is darker. If the ball's own track is broken at the return (the player in front, a missed frame) a
    false track can be taken as the ball's and the true bounce dropped as "not the ball's"; on a real floor a dark
    mark could be darker than a fast ball's faint streak, and then the rule keeps the mark's kink. In every MOCK case
    diagnosed the ball was far darker than the false track (110 to 142 against 28 to 60), so the MOCK does not test
    this.
    It was not run on real footage.
18. **The edge rule refuses bounces that may be right.** A bounce whose ball leaves the frame within three frames
    (12.5 ms at 240 fps, 50 ms at 60 fps) is refused, however well it fits: on the design seeds 4 such 240 fps claims
    were right to 2.2 cm and 3 accurate 60 fps claims on hidden-ball clips were refused; on the fresh seeds 14 to 18,
    2 at 240 fps (right to 2.3 cm) and 1 hidden-ball claim at 60 fps (2.3 cm). It is the fit's least
    window, not a measured limit on accuracy; it brings the finder in line with V5's "outside the frame", not with
    the truth. On aryan's 11 Dec clip the ten bounces lie 2.3 to 3.7 m from the front wall and the floor is in view
    only to 3.79 m, so some may be near the frame's bottom edge and be refused: not checked (the clip is not in the
    third round's container).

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
    python -m bounce.courttest --session <folder> --bounces <bounces.json> [--marks <bounce_marks.yaml>]
        --out <new dir> [--spot A] [--floor-file F | --autocal A] [--fov <deg>] [--mock]   # section 4
    python -m pytest -q bounce/tests

Outputs (only in --out, never over an existing file): bounces.json, report.txt, bounce-sheet-NN.jpg; the court
test's courttest.md, courttest.json and calibration.json.
