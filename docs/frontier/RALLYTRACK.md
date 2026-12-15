# rallytrack: tennis rally ball tracking from one phone (report only)

Status at this commit: the package is being built. No rallytrack run on validate seeds has happened yet. This
file holds the registered bars from the design step, copied before the first run on validate seeds. The result,
how it works and the rest are written after the registered run.

## Appendix: the registered bars (the design's BARS.md, verbatim; headings moved down two levels)

### rallytrack: the bars

Registered Tue 15 Dec 2026 by the design step, before any rallytrack code, render or result exists.
The design is SPEC.md, beside this file. If the two ever differ on a bar, this file wins.

Sections 1 to 7 are never moved after the first run on validate seeds. A later change is a new dated section at
the end. It keeps the old text, says what had been seen when it was made, and is listed in the package's doc.

Labels: a simulated value is MOCK. A planted size is ASSUMED. A real value is MEASURED or PREDICTED (SPEC.md 3.4).
"Added by the design" marks a bar that is not in the plan's list B1 to B7. The plan's own numbers are unchanged.

#### 1. Words every bar uses

- First bounce: the first time the ball touches the court after a hit. Only first bounces are rows and bars.
- Touch-down: the first instant of that contact, and the court point (x, y) under the ball's centre at that
  instant. `t_bounce_s`, `landing_x_m` and `landing_y_m` estimate these, and truth means these.
- Video clock: the clip's own frame time stamps, with no audio offset and no row time added.
  `t_bounce_video_s` is the touch-down instant on that clock. B5 is read there, because hand clicks on frames
  can give truth on no other clock.
- In view (MOCK): the true touch-down point projects inside the frame, at least 2 ball widths from every edge,
  whether or not a player, the net tape or a post hides the ball there.
- Seen (MOCK, a part of "in view"): the ball's own candidate is in the list on at least 3 of the tracker's
  frames on each side of the touch-down, within 0.10 s. Bars use "in view". Each bar is also printed on "seen"
  and on "not seen" (REPORT).
- Matched: reported and true first bounces are paired one to one, nearest in time first, when their instants on
  the video clock differ by at most 0.050 s. Found: a true bounce that got a match. False bounce: a reported
  first bounce with no match among all true first bounces, in view or not.
- Landing error: the straight distance in the court plane between the reported and the true touch-down point.
- Target area: for a serve, the service box it must land in. For any other shot, the half of the singles court
  beyond the net from the hitter. Lines are in: the area runs to the outer edge of its lines (SPEC.md 3.2).
- Near-line: a found bounce whose true touch-down point is within 0.10 m of the nearest painted edge of its
  true target area, inside or outside. The net edge is not a painted edge.
- Call: `in_out` is in, out or unsure (SPEC.md 4.7). Called: in or out. Wrong: called, and not what the true
  point is in its true target area.
- Settings: all on (sound and watch used), sound off, watch off, both off. Same clips and same candidates; only
  the switches differ (SPEC.md 4.8).
- Miss-inclusive error e: for every in-view true first bounce, its landing error, at most 1.00 m; 1.00 m when
  it was not found.
- Session bootstrap: sessions resampled with replacement 2000 times, seed 20261215. A 95% interval runs from the
  2.5th to the 97.5th percentile. Every percentile and median is numpy.percentile with its default rule.

#### 2. The MOCK bars

Read by `python -m rallytrack validate --synthetic` on the verdict world (section 5), validate seed set 0, the
setting "all on", the tracker seeing every 4th frame of the 240 fps render (phase 0). Every value is MOCK.

| id | read on found, in-view first bounces unless it says otherwise | bar |
|---|---|---|
| B1 | found / in view | at least 90% |
| B1f | false bounces / reported first bounces (added by the design) | at most 5% |
| B2a | median landing error | at most 5.0 cm |
| B2b | 90th percentile of the landing error | at most 12.0 cm |
| B3 | share with the true point inside the row's own 2 SD ellipse | at least 90% |
| B4a | near-line: wrong / called | at most 3% |
| B4b | near-line: unsure / near-line found | at most 25% |
| B5 | share with the touch-down instant within 4.0 ms of truth, on the video clock | at least 90% |
| B6 | with sound and watch off, B2 is worse (reading below) | holds |
| B6m | mismatch world: fusion does no harm (added by the design; reading below) | at most +1.0 cm |
| G1 | hitter right / hits named wearer or other (added by the design) | at least 95% |
| G2 | the list world is not kinder than pixels (added by the design; reading below) | both parts hold |

- B1f exists so that B1 cannot be bought with guesses.
- B3: inside means e' C^-1 e <= 4, with e = reported minus true point and C = the row's `landing_cov`.
- B4a needs at least 100 called near-line bounces (see "too few" below).
- G1 is read in sessions with a watch, on hits inside the watch's valid window. Hits named unknown there must
  also be at most 10% of those hits.

B6 reading. P50(s) and P90(s) are the median and the 90th percentile of the miss-inclusive error e under
setting s. D50 = P50(both off) - P50(all on). D90 = P90(both off) - P90(all on). Each gets its session bootstrap
interval. B6 holds when at least one of D50 and D90 has its whole 95% interval above 0 and neither has its whole
interval below 0. In words: with sound and watch off, at least one of B2's two numbers is worse beyond
resampling noise, and neither is better. Printed beside it as REPORT: both intervals, the mean of the paired
difference in e, the found share per setting, and the same numbers for sound off alone and watch off alone.

B6m reading. On the mismatch world: the mean over in-view first bounces of (e with all on - e with both off).
The bar is at most +1.0 cm: when the sound and the watch are worse than the estimator expects, using them must
not cost more than that.

G2 reading. For at least 60 seen bounces of the verdict world (20 near, 20 middle, 20 far, by distance from the
lens) the tracker's frames within 0.20 s are also rendered as pixels in a fixed window, and the package's own
detector runs on them (SPEC.md 6.3). (a) The list world's mean planted chance of finding the ball on those frames
is at most the detector's measured find rate plus 5 points. (b) In each distance group the list world's planted
centroid SD is at least 0.8 times the detector's measured centroid error SD (1.4826 x the median absolute
deviation, each axis).

Too few to read. The verdict world must give at least 600 in-view first bounces and at least 200 near-line
found ones. It plants them (40% of landing targets are near a line), so a shortfall is a builder error and the
bars they feed FAIL. If fewer than 100 near-line bounces are called, B4a is NOT RUN and the run is not a pass
(B4b has then failed by a wide margin).

A PASS close to its bar says MARGINAL, by the rule balltrack prints: for an "at least" bar, above it by less
than the smaller of 10% of the bar and half the room left to 100%; for an "at most" bar, within 10% of it.

#### 3. What is fixed with the bars

- Where. The bar numbers, readings and counts are constants in `core.py`. The two worlds are constants in
  `synth.py`. They are committed, with no result in that commit, before the first run on validate seeds.
  A test pins them to this file.
- Seeds. Three families that never meet: development, validate, tests. The registered run is
  `python -m rallytrack validate --synthetic` on validate seed set 0, run once. `--seed-set K` (K at least 1)
  gives fresh seeds for a hold-out after any change.
- Sizes. Verdict world: at least 60 sessions of 2 rallies. Mismatch world: at least 20 sessions of 2 rallies.
  Pixel windows: at least 60 bounces. If time is short the REPORT worlds shrink first, never these.
- Tuned on development seeds only, then frozen in that same commit and printed by validate: the linking gates;
  the six list-world constants (from development pixel windows, SPEC.md 6.2); and two inflation constants set by
  rule, not by taste. COVER_K is the smallest value on a grid of 0.05 from 1.00 that puts at least 93% of the
  development "cusp" rows inside their 2 SD ellipse. EXTRAP_K is the same for the other rows, COVER_K held.
- The planted ranges in section 5 are not tuned at all. If one cannot be rendered (not: makes a bar hard), the
  builder stops and asks; the change is dated and listed.
- Truth never reaches the estimator. A test removes it and the estimator's output must not change.
- Every run on validate seeds is listed in the doc, in order, with what changed before it. A bar that fails is
  printed as FAIL. No number, reading, world or seed moves to rescue it.

#### 4. Favoured by construction (MOCK)

A MOCK pass means the mechanism works on the planted world. It is not evidence about a court. Bar by bar:

- B1, B1f: the chance of finding the ball, the clutter and the player boxes are planted laws (the list world).
  The linking and event logic is tested. The detector is tested only on the package's own rendered windows (G2).
- B2: the estimator's flight family (drag, constant lift) nearly holds the truth's (drag, decaying spin lift, no
  wind); the noise is Gaussian; the camera is a perfect pinhole; the click noise has the size the solver expects.
- B3: every error source the covariance counts is one the world plants, and the two inflation constants are set
  on development seeds of this same world.
- B4: the share of near-line balls (40%) and their even spread within 10 cm are planted. B4b then follows almost
  directly from the ellipse size across the line: unsure at most 25% needs a reported SD of about 1.25 cm there
  (PREDICTED, SPEC.md 2).
- B5: truth and estimate share the form of the contact (a touch-down, then a contact time).
- B6: how many bounces the picture misses follows from planted player boxes, net tape and camera; how often a
  bounce is heard is planted. B6 on MOCK tests the direction and the mechanism of the edge. Its size is ASSUMED.
- G1: the planted watch knock has the shape the watch code was built for.
- G2: both sides of the comparison are the package's own renders.

Not favoured: the court map error (it comes from click noise through the real solve); the bounce law and the
contact time (the truth uses slide-or-grip and a drawn contact time, the estimator a simple law and one fixed
time); the unknown video to audio offset; false onsets; missed sounds; hidden bounces; all of the mismatch world.

#### 5. The two worlds the MOCK bars are read on

The verdict world carries the bars of section 2. The mismatch world is settings the estimator is not tuned on;
B6m is read there and every other reading on it is REPORT (rows M1 to M5), as balltrack does. Both are fixed
here, before any result. SPEC.md 6 says how each planted size is used.

| planted size (all ASSUMED) | verdict world | mismatch world |
|---|---|---|
| frame; render rate; frames the tracker sees | 1920 x 1080; 240 fps; every 4th, phase 0 | same |
| exposure; rolling shutter, first row to last | 0.5 to 3.0 ms; 2.0 to 4.0 ms | 2.5 to 4.0 ms; 3.0 to 4.0 ms |
| video minus audio offset, one draw per clip | -20 to +20 ms | -40 to +40 ms |
| lens: horizontal field of view | 69.4 deg, true value within 1.5 deg | true value within 3 deg |
| lens distortion: shift at the frame corner | none | 0.5 to 1.5 px, one radial term |
| camera height above the court | 2.6 to 3.2 m | 1.9 to 2.4 m |
| camera behind the near baseline | 5.0 to 6.4 m | 4.0 to 5.0 m |
| camera off the centre line | up to 1.5 m | up to 3.0 m |
| court clicks | named points in frame and 12 line clicks | named points only |
| click SD, one draw per session | 1.0 to 2.0 px | 2.0 to 3.0 px |
| ball over court; pixel noise SD (grey levels, ball channel) | 60 to 120; 3 to 5 | 30 to 60; 5 to 8 |
| contrast times: through the net mesh; over a painted line | 0.8; 0.6 | 0.6; 0.4 |
| common centroid shift per clip, SD each axis | 0.15 px | 0.30 px |
| clutter per frame (Poisson mean); other courts with a ball in play | 0.3; 0 to 2 | 1.0; 2 to 3 |
| ball in front of a player's image: not found | 85% of frames | 95% of frames |
| players (boxes) | 0.5 m wide, 1.8 m tall | 0.6 m wide, 1.9 m tall |
| drag coefficient, one draw per rally; wind | 0.45 to 0.57; none | same; steady 0 to 5 m/s, any direction |
| spin, rally shots | topspin 500 to 3500 rpm; 1 in 5 a slice, 500 to 2500 rpm | same |
| spin, serves; spin axis tilt | 1000 to 4000 rpm; up to 25 deg (serves 60 deg) | same |
| lift (S = radius x spin / speed) | CL = 0.6 S, at most 0.35; spin decay 6 s | CL = 0.75 S, at most 0.45; 2 s |
| bounce: restitution; friction | 0.70 to 0.80; 0.50 to 0.75 | 0.78 to 0.88; 0.75 to 0.95 |
| bounce: contact time | 3.5 to 5.5 ms | 3.0 to 7.0 ms |
| launch speed; rally length | 18 to 32 m/s, serves 35 to 55 m/s; a serve and 3 to 9 more shots | same |
| landing targets within 0.10 m of a line | 40% of shots | same |
| air temperature; what the estimator is told | 8 to 32 C; the truth within 3 C | 8 to 32 C; nothing (uses 20 C) |
| wind's pull on the speed of sound | none | up to 1.5% |
| onset timing SD: hits; bounces | 0.3 ms; 0.5 ms | 1.0 ms; 1.5 ms |
| hits heard: near end; far end | 98%; 90% | 90%; 60% |
| bounces heard: within 12 m; at 30 m (line between) | 80%; 40% | 40%; 10% |
| false onsets | 0.4 per second | 2.0 per second |
| wearer | near player in half the sessions, far in the rest | same |
| watch: contacts missed; swings with no ball | 3%; 0.5 per rally | 15%; 1.5 per rally |
| watch clock | offset 41.3 s, drift 25 ppm, tied by 2 groups of 5 claps | same, 5 ms more SD on the tie |

Draw rules. One draw per session unless the row says otherwise; every range is uniform. A session is 2 rallies
with one camera, one set of clicks, one clock setup and one wearer. The camera is aimed at a point on the centre
line 11 to 16 m up the court, rolled by at most 1 deg, and redrawn until both ends of the far baseline (doubles)
and both ends of the near service line are at least 40 px inside the frame. A near-line landing target is a point
drawn evenly along the painted edges of the shot's target area (never its net edge), then moved evenly up to
0.10 m to either side of that edge.

Not in this table: the list world's laws for finding the ball and for centroid noise. The builder sets their six
constants from pixel windows on development seeds (SPEC.md 6.2), and G2 checks them on validate seeds.

#### 6. The real bars (`python -m rallytrack validate --real`): NOT RUN until hand clicks exist

Clips: recorded at 240 fps. The tracker sees frames 0, 4, 8 and so on (phase 0) with their own time stamps. The
sound and the watch are untouched. The other three phases are printed as REPORT.

Truth: a person's clicks in `rally_marks.yaml` (SPEC.md 8.3). For each marked first bounce the ball's centre is
clicked on at least 6 frames each side, within 0.06 s, at 240 fps. A quadratic in time is fitted to each side's
clicks (u and v). tx is the instant at which the two curves are closest in the picture. By the contact model of
SPEC.md 4.5 the touch-down is e tc / (1 + e) before tx (sport table: 1.93 ms for tennis on a hard court), and the
truth pixel is the incoming curve at that instant. The session's own court map puts it on the court at
ball-centre height. The population is the bounces the person marked as seen.

Truth shares the court map and the contact model with the estimate. So a real pass says the tracker agrees with
a person's 240 fps clicks. It says nothing about the map or the contact model. SPEC.md 8.3 names two cheap extra
recordings that test those; their rows are REPORT.

| id | reading | bar | needs |
|---|---|---|---|
| R1 | found / marked seen | at least 90% | 40 marked seen |
| R1f | false bounces / reported, inside the fully marked time spans | at most 5% | 40 marked seen |
| R2a | median landing error against truth | at most 5.0 cm | 40 found |
| R2b | 90th percentile of the same | at most 12.0 cm | 40 found |
| R3 | truth inside the 2 SD ellipse (covariance below) | at least 90% | 40 found |
| R4a | near-line: wrong / called | at most 3% | 100 called |
| R4b | near-line: unsure / near-line found | at most 25% | 60 near-line found |
| R5 | touch-down instant within 4.0 ms of truth, video clock | at least 90% | 40 found |
| R6 | B6's reading on the same clips, bootstrap over clips | holds | 40 marked seen |
| B7 | head to head with SwingVision (below) | holds | 100 near-line with marks |

- Below its count a row is NOT RUN.
- R3's covariance is the row's `landing_cov_track` (no court map part, because truth shares the map) plus the
  truth's own covariance, taken from the scatter of the clicks about their fitted quadratics.
- R4's true call comes from a court mark (`mark_call`: a damp ball's print or a clay mark read against the line)
  where the file has one, else from the truth point.
- R1f only judges reported bounces inside time spans the person marked completely (`spans` in the file).

B7, registered now, built later. It needs one session filmed at the same time by Ghost's phone and by a phone
running SwingVision, SwingVision's exported bounce list, and true calls from neither system (court marks). Both
systems are forced to call every near-line ball: Ghost by `in_out_point`, SwingVision by its own call. B7 holds
when Ghost's wrong share on those balls is lower and a two-sided sign test on the balls where exactly one system
is wrong gives p below 0.05. Ghost's own B4 numbers on that session are printed beside it. NOT RUN until such a
session exists. It counts towards exit code 3 only when `--versus` is given.

#### 7. Exit codes

- `--synthetic`: 1 when any bar of section 2 FAILs or is NOT RUN, else 0.
- `--real`: 1 when any bar that ran FAILs; else 3 when any of R1 to R6 is NOT RUN, so it never exits 0 after
  comparing too little; else 0.
- 2: bad arguments, or an input that cannot be read or must not be opened. An error, never a verdict.

#### 8. Decisions before registration (coordinator, 15 Dec 2026, before any run)

- B4b stays as written (at most 25% unsure among near-line found), although the design's geometry predicts it
  will probably FAIL because of the far half at 1080p. A predicted fail is not a reason to move a bar. If it
  fails, the doc says plainly that one phone at 1080p behind the baseline cannot call the far half's lines
  that tightly.
- Added as REPORT rows only, with no bar: B2a, B2b and B4b split by court half (the half nearer the lens and
  the far half), so a failure shows where it comes from.
- B1f, B6m, G1 and G2 (the design's additions) are kept.
- A bounce placed by a sound instant or by the flight model stays PREDICTED (SPEC 3.4's strict rule) until
  aryan rules otherwise.
