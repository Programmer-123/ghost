# rallytrack: tennis rally ball tracking from one phone (report only)

**On its own simulated world, 5 of the 12 registered MOCK bars PASS and 7 FAIL.** The registered run
(`python -m rallytrack validate --synthetic`, validate seed set 0, run once) exits 1. Two of the passes are
MARGINAL.

- PASS: B1 found 94.7% of in-view first bounces (717 of 757; MARGINAL, bar at least 90%); B1f 2.7% false
  (20 of 743; at most 5%); B2a median landing error 3.18 cm (at most 5.0 cm); B5 touch-down instant within
  4.0 ms on 94.0% (MARGINAL, at least 90%); G2 the list world is not kinder than pixels (both parts hold).
- FAIL: B2b 90th percentile 16.93 cm (at most 12.0 cm); B3 89.3% inside their own 2 SD ellipse (at least 90%);
  B4a near-line wrong 7.7% (13 of 169 called; at most 3%); B4b near-line unsure 45.5% (141 of 310; at most 25%);
  B6 sound and watch off do not make B2 worse (D50 +0.01 cm [-0.25, +0.14], D90 -0.90 cm [-21.48, +4.45]);
  B6m on the mismatch world, using sound and watch costs 1.98 cm (at most +1.0 cm); G1 hitter right 95.2%
  (597 of 627) but unknown 10.2% of 698 (at most 10%).

In plain words: the near half comes close and the far half does not. In the near half the median landing error is
1.87 cm and the 90th percentile 5.29 cm; in the far half they are 6.27 cm and 23.46 cm, and 60.8% of the far
half's near-line balls come out unsure. As the coordinator asked before registration (BARS.md 8): one phone at
1080p behind the baseline cannot call the far half's lines that tightly, on this MOCK. The near half's own unsure
share, 29.6%, is over the bar too. Of the causes the run isolates, the clicked court map is the largest: on the
first 20 sessions, with the true camera put in place of the clicked one, B2b falls from 14.99 cm to 8.38 cm and B3
rises from 90.0% to 97.9%. Sound and the watch fix the clock and the hit instants (d_clip error median 0.53 ms
all on, 10.24 ms both off; hit instants within 5 ms 87.4% against 25.5%). Bounces placed with a matched sound have
median errors of 5.36 cm (one side seen) and 5.15 cm (neither side seen), against 10.20 cm and 14.05 cm for those
placed without one (different bounces, not pairs, and few: 52, 29, 53 and 32). But on these numbers sound and the
watch do not move the landing errors as a whole, and on the mismatch world they cost more than the bar allows.

Every value above and below is MOCK: a planted world, no footage. Sizes planted in it, which nobody measured, are
ASSUMED. Every number is copied from the printed output of that one run at commit 88106aa, except the test count
and time, which pytest printed, and the run's wall time, which the shell's `time` printed. No real session with
hand clicks exists, so `validate --real` prints NOT RUN and exits 3. Report only: nothing in Ghost imports this
package and every file it writes says `"report_only": true`. Since the run, the tools for filming a real session
and the real scorer have been added (section 9; the checklist for a filming day is section 10). The real scorer has
only scored MOCK sessions.

## 1. What it is

`services/rallytrack` tracks the ball through a tennis rally from one phone on a fixed mount behind one baseline.
For every shot it gives one row: the hit's instant, who hit it, the first bounce's instant and court point
(`landing_x_m`, `landing_y_m`) with a 2 x 2 covariance, an in / out / unsure call against the shot's target area,
how the bounce was placed (`bounce_method`) and a label. Sound from the same file and, when there, the Ghost
player's Apple Watch are used to time the bounce and to say whose hit it was.

Report only. Nothing in Ghost's coach, measuring code, model, trial runner or web app imports this package (a test
checks), and every JSON file it writes carries `"report_only": true`. It imports only numpy, scipy, cv2, yaml and,
from the repo, measure.frames, measure.session, measure.watch, wrist.load, sync, acoustic.onsets, acoustic.audio
(see "Changes from the design") and nothing else. It never opens or lists data/processed/trials (a test checks with
a spy on every open and every listing).

Labels. Every simulated value is MOCK. A planted size is ASSUMED. On a real recording a row is MEASURED only when
the court clicks are a person's (at least 6 named points, no machine word in `source` or `clicked_by`), made on
this session's own file, the camera has not moved since, and the picture shows both sides of the touch-down
(`cusp`). Every other real row is PREDICTED with the reason in `why_predicted`. A bounce placed by a sound instant
or by the flight model is PREDICTED (SPEC 3.4's strict rule, BARS.md 8). No real session exists yet, so no row has
ever been MEASURED.

## 2. How it works

**The court** (`court.py`). serve/court.py's sizes and names, typed again (a test reads serve's file as text and
checks every size). x across, y along from the outer edge of the near baseline, z up. Areas run to the outer line
edges, so a ball on a line is in. A serve's target area is its box beyond the net, any other shot's the singles
half beyond the net from the hitter.

**The camera** (`camera.py`). A pinhole with square pixels, the principal point at the frame centre and no
distortion: 7 numbers (a small rotation, the lens position, the log focal length). It is solved from a person's
court clicks (named points, 2 residuals each, and clicks anywhere along named lines, 1 residual each) by least
squares with a weak field-of-view prior (69.4 deg, SD 8%). Its 7 x 7 covariance is the click SD squared times the
inverse normal matrix. One pixel convention everywhere (integer coordinates are pixel centres) for the renderer,
the detector and the camera. The D rows recompute the design's section 2 table from the code.

**Candidates** (`detect.py`). Ball channel (R + G) / 2 - B, a per-pixel median background over about 0.5 s,
blobs above 5 noise SDs sized against the ball the camera expects at that row; larger blobs are player boxes. A
candidate within one ball width of a box, the net tape's image or a post is dropped and counted. Each candidate's
centroid SD comes from its blob (width and streak length) by the same law the list world plants, never below
0.3 px.

**Pieces and the rally chain** (`link.py`, `run.py`). Seeds of three candidates whose second difference fits a
ball grow both ways with a quadratic prediction; a break of more than 4 SDs (or a split where one quadratic misses
far more than two) ends a piece. Pieces join into chains by a dynamic programme when their extensions meet in the
picture within 0.35 s. A piece whose own one-flight fit puts it far off this court (another court's ball) is
dropped first. The best chain whose lowest point maps inside the court's hull is a rally's ball.

**Junctions and events** (`events.py`). Each junction between pieces is one flight seen through a gap (one flight
through the samples on both sides), else a bounce when a touch-down fit obeys the bounce rules (falling at least
2 m/s, not sped up along the court, turned at most 30 deg sideways, under 50 m/s), else a hit. A hit junction with
a long gap may hold a touch-down seen on one side only. Two hits closer than 0.40 s cannot both be hits. Then the
repair: a bounce between two hits, a hit between two bounces that reverse, else a second bounce ends the rally.

**Sound, the clock and the watch** (`events.py`). The phone's audio clock is the master. A sample at row v of
frame k happened at stamp + d_clip + T_ro (v / H - 1/2); a sound made at X is heard |X - lens| / c later. The three
clock numbers are fitted per clip by robust least squares from dual events (a seen event with a matched sound or
watch contact), with priors. Sound has no classifier: an onset means something only by its timing against the
picture, and an onset the chain does not need never makes a bounce. Each event's own sound enters its solve
through the clock fitted without it. Who hit: a watch contact within 30 ms (or 3 SDs) is the wearer's, none within
60 ms inside the watch's valid window is "other", else "unknown" with the reason; a clash of ends within a rally
makes the disagreeing hits unknown.

**The joint solve** (`fit.py`, `flight.py`). Start values at each bounce come from two short arcs leaving the
touch-down (bx, by, r) with the contact time tc between them, solved linearly at trial instants. Then
Levenberg-Marquardt over every bounce, hit and floating flight of the rally, with every residual of SPEC 4.5:
pixels (Huber, corner 2.5 SDs), joins at hits, the bounce law, lift priors, sound and watch priors. The flight is
dv/dt = g - kD |v| v + kL |v|^2 (c1 n1 + c2 n2), integrated by RK4 away from its anchor, the touch-down at height r
and the lift-off tc later. Samples over 4 SDs are dropped and the rally solved once more. A solve that does not
converge, or ends with a ball rising into the court, over the top speed or outside the hull, falls back to its
start values and is flagged `solve_failed`.

**Uncertainty and the call** (`uncert.py`). P = (J' W J)^-1 at the solution, plus the considered part: the
camera's 7 numbers, a common pixel shift, kD (12%), tc (1 ms), the clock and the watch tie, through
S = -(J' W J)^-1 J' W Jc. `landing_cov_track` leaves the camera out. `landing_cov` is COVER_K^2 times the total for
"cusp" rows and (COVER_K EXTRAP_K)^2 times it for the others. The call per axis: out when a margin is at most
-2 SD, in when both are at least +2 SD, else unsure.

**Settings** (SPEC 4.8). All on, sound off, watch off, both off: one set of candidates, pieces and chains for all
four; only the priors differ.

**The MOCK** (`synth.py`). A truth flight with drag, spin and lift, a slide-or-grip bounce with a contact of length
tc (on purpose not the estimator's law), players as boxes, the net's tape, mesh and posts, other courts' balls,
clutter, a rolling shutter and an exposure; sounds of hits and bounces heard with planted shares and delays, false
onsets and claps; a watch recording with knocks at the wearer's hits and claps, missed contacts and no-ball swings.
The tracker sees every 4th frame of a 240 fps render. Two levels: the list world (each frame's candidates drawn by
a find law and a centroid SD law, both set from the package's own detector on rendered pixel windows of
development seeds) carries the bars; pixel windows round 60 bounces check the list world against the detector
(G2). `Inputs` holds no truth (a test walks it), and the estimator is given `Inputs` only.

## 3. The bars, both worlds and the registered result

The bars, their readings, the "too few" counts and both worlds are in the appendix (the design's BARS.md,
verbatim), committed in 062c825 before any run. The bar numbers are constants in `core.py`, the worlds constants
in `synth.py`, and a test pins both to the appendix. The verdict world carries the bars; the mismatch world (a
fainter ball, a lower and more off-centre camera with lens distortion, no line clicks, more clutter and other
courts, wind, worse sound and a worse watch) is not tuned on, carries B6m, and everything else on it is REPORT.

Tuned on development seeds only, then frozen in 88106aa before the run and printed at its top: the list law
(a0 0.0096, a1 0.159, a2 0.0022, b0 -1.725, b1 0.701, b2 0.979), the detector's SD law (the same a0 to a2, floor
0.3 px), the link gates, the foreign-piece gate, the junction rules, and the inflation constants COVER_K 1.0 and
EXTRAP_K 1.6, set by BARS.md 3's rule.

The registered run: verdict world 60 sessions of 2 rallies (sound off, watch off and the true camera on the first
20), mismatch world 20 sessions, 60 pixel windows, REPORT worlds 4 sessions each. As printed:

| id | reading | result | bar | status |
|---|---|---|---|---|
| B1 | found / in view (first bounces) | 94.7% (717 of 757 in view) | at least 90% | PASS MARGINAL |
| B1f | false bounces / reported first bounces | 2.7% (20 of 743) | at most 5% | PASS |
| B2a | median landing error, found in-view | 3.18 cm | at most 5.0 cm | PASS |
| B2b | 90th percentile of the landing error | 16.93 cm | at most 12.0 cm | FAIL |
| B3 | true point inside the row's own 2 SD ellipse | 89.3% | at least 90% | FAIL |
| B4a | near-line: wrong / called | 7.7% (13 of 169) | at most 3% | FAIL |
| B4b | near-line: unsure / near-line found | 45.5% (141 of 310) | at most 25% | FAIL |
| B5 | touch-down instant within 4.0 ms, video clock | 94.0% | at least 90% | PASS MARGINAL |
| B6 | with sound and watch off, B2 is worse | D50 +0.01 cm [-0.25, +0.14], D90 -0.90 cm [-21.48, +4.45] | one interval wholly above 0 and neither wholly below | FAIL |
| B6m | mismatch world: mean(e all on - e both off), in-view | 1.98 cm (248 in view) | at most +1.0 cm | FAIL |
| G1 | hitter right / hits named wearer or other (watch window) | 95.2% (597 of 627); unknown 10.2% of 698 | at least 95%, unknown at most 10% | FAIL |
| G2 | the list world is not kinder than pixels | (a) planted find 84.3% vs detector 92.0% + 5: holds; (b) planted SD / detector SD (u, v): near 0.032/(0.026, 0.026), middle 0.044/(0.035, 0.038), far 0.055/(0.051, 0.055): holds; 60 bounces, 1050 frames | (a) at most +5 points; (b) at least 0.8 x, each group and axis | PASS |

Both "too few" counts were met (757 in-view first bounces, 310 near-line found; 169 near-line called, so B4a ran).
B6's intervals are 95% session bootstrap intervals, 2000 resamples. Exit code 1.

### REPORT rows (no bar), as printed

Where the errors come from:

- By half (BARS.md 8): near half B2a 1.87 cm, B2b 5.29 cm, B4b 29.6% (45 of 152), found 354; far half B2a 6.27 cm,
  B2b 23.46 cm, B4b 60.8% (96 of 158), found 363.
- By zone: near half B2a 1.87 cm, B2b 5.29 cm, B3 88.1% (n 354); far service boxes 4.92 cm, 16.78 cm, 93.4%
  (n 121); far back court 7.06 cm, 28.17 cm, 88.8% (n 242). By axis: along the court median 2.98 cm, 90th
  16.77 cm, within 2 SD 96.4%; across median 0.77 cm, 90th 2.70 cm, within 2 SD 96.1%.
- By line: sidelines B4a 4.8% (6 of 126 called), B4b 37.9% (77 of 203); near depth lines B4a 12.9% (4 of 31),
  B4b 38.0% (19 of 50); far depth lines B4a 25.0% (3 of 12), B4b 78.9% (45 of 57).
- The court map (X, first 20 sessions): clicked camera B1 93.4%, B2a 3.16 cm, B2b 14.99 cm, B3 90.0%, B5 96.7%;
  true camera B1 93.4%, B2a 1.76 cm, B2b 8.38 cm, B3 97.9%, B5 96.2% (in view 256, found 239).
- By how the bounce was placed (K): cusp n 551, median 2.71 cm, within 2 SD 88.4%; one_side+sound n 52, 5.36 cm,
  98.1%; one_side n 53, 10.20 cm, 86.8%; sound+arc n 29, 5.15 cm, 96.6%; arc n 32, 14.05 cm, 87.5%.
- Seen and not seen (S): seen B1 96.7%, B2a 2.96 cm, B2b 13.43 cm, B3 89.2%, B5 96.6% (in view 662, found 640);
  not seen B1 81.1%, B2a 7.27 cm, B2b 85.51 cm, B3 89.6%, B5 72.7% (in view 95, found 77).

Sound and the watch:

- Settings on the first 20 sessions (A): all on B2a 3.16 cm, B2b 14.99 cm, mean e 13.17 cm; sound off 3.27 cm,
  16.65 cm, 12.98 cm; watch off 3.08 cm, 16.74 cm, 13.18 cm; both off 3.17 cm, 16.66 cm, 12.89 cm. Found share
  93.4% all on and 93.8% in the other three. B6 beside-rows: sound off alone D50 +0.44 cm [-0.14, +0.72], D90
  -0.64 cm [-51.70, +7.15]; watch off alone D50 -0.01 cm [-0.28, +0.28], D90 +0.80 cm [-32.07, +11.35]; the paired
  mean of (e both off - e all on) over all 60 sessions -0.49 cm; found share 94.7% all on, 95.1% both off.
- The clock (C): d_clip error median 0.53 ms (90th 1.23) all on, 3.99 ms sound off, 0.40 ms watch off, 10.24 ms
  (90th 17.87) both off; T_ro error medians 0.39 to 0.63 ms; 1/c error medians 0.24% to 0.74%.
- Hit instants within 5 ms (H): 87.4% of 698 matched hits all on, 60.6% sound off, 81.9% watch off, 25.5% of 689
  both off.

The mismatch world (M, all on, 248 in view): found 63.7%, false 18.4%, median landing error 5.15 cm, 90th
55.46 cm, inside 2 SD 88.6%, near-line wrong 16.7%, near-line unsure 51.6%, touch-down within 4 ms 81.0%.

Other worlds (W, 4 sessions each): native 60 fps B1 95.7%, B2a 3.45 cm, B2b 24.71 cm, B3 93.2%, B5 86.4%;
3840 x 2160 B1 93.8%, B2a 2.78 cm, B2b 10.92 cm, B3 82.2%, B5 91.1%; all 240 fps frames seen B1 74.6%, B2a
4.61 cm, B2b 15.06 cm, B3 95.5%, B5 88.6%.

Pixels against the list world (P): the detector found 97.9% (near), 88.3% (middle) and 92.5% (far) of window
frames, where the list world planted 95.9%, 82.0% and 81.4%. Centroid error SD by ball size: 0 to 4 px u 0.052,
v 0.055 against 0.056 planted; 9 px and up u 0.023, v 0.021 against 0.028. P3, 31 bounces solved again from pixel
candidates: median 2.84 cm (list) against 2.85 cm (pixels), median change +0.39 cm, none lost.

The D rows recompute the design's section 2 table from the code; every row matches it to its rounding, except
that "1 cm of height reads" prints 7.0 cm at y = 14 m where the design's table says 7.1 cm (test_camera allows
0.05 plus 1% of each entry).

### Run time (T rows) and tests

| stage | target (SPEC 11) | printed |
|---|---|---|
| truth and list world, every world | 60 s | 41.1 s |
| verdict world, all on and both off | 180 s | 287.2 s |
| subset again: sound off, watch off, the true camera | 90 s | 126.9 s |
| mismatch world, two settings | 60 s | 130.1 s |
| three REPORT worlds | 70 s | 70.8 s (after shrinking them to 4 sessions) |
| pixel windows (render, detect, P3) | 50 s with scoring | 23.1 s |
| scoring and bars; REPORT rows and bootstrap | | 0.4 s; 0.6 s |
| total | under 10 minutes | 680.3 s (wall 11 min 20.8 s) |

Over the 10 minute target by about 80 s: the joint solve is slower than the design's 0.7 s a rally (the verdict
and mismatch stages are the ones over). The REPORT worlds were shrunk first, as BARS.md 3 and SPEC 11 say; the
registered sizes were not. `python -m pytest -q rallytrack`: 69 tests pass in about 20 s on one thread (19.72 s,
20.28 s and 21.79 s in three runs), inside the 25 s target.

## 4. What the MOCK skips (printed at the top of every run)

- a real picture: colour, compression, shadows, glare, a ball part-hidden or over a line in real pixels; the list
  world's laws come from the package's own detector on its own rendered windows
- a waveform: echoes, wind noise, two sounds on top of each other, the onset finder itself
- a real impact on the wrist: the planted knock has the shape the watch code was built for
- players are boxes and play on after an out ball; rackets, a second ball and other people are not there
- the verdict world's camera is a perfect pinhole and never moves within a session
- the estimator's flight family holds the truth's except for spin decay and wind; its bounce law does not

BARS.md 4 (in the appendix) says bar by bar what the MOCK favours. A MOCK pass shows the mechanism works on the
planted world, not on a court.

## 5. Limits and assumptions, most serious first

1. **No real frame, sound or watch recording was ever used.** Every bar is MOCK. The design's riskiest assumption
   stands untested: that a bounce the picture misses is heard and timed to about a millisecond. The MOCK plants it
   (80% heard within 12 m, 40% at 30 m). The design notes that the repo's only real evidence is 0 of 22 floor
   sounds matched on a squash clip. Next riskiest: that a simple detector finds a 3 to 4 px ball through the net
   mesh in real, compressed footage. No MOCK row tests it.
2. **The far half cannot be called that tightly from one 1080p phone behind the baseline.** Far half B2b 23.46 cm
   and B4b 60.8%; far depth lines B4a 25.0% (3 of 12 called) and B4b 78.9%. The design's later steps (a higher
   mount, 3840 x 2160, filming from behind the opponent so the wearer's shots land in the near half) are where
   this would change; the UHD REPORT world's B2b, 10.92 cm on 4 sessions, is a hint, not a test.
3. **The clicked court map dominates the tail.** With the true camera, B2b is 8.38 cm instead of 14.99 cm on the
   same 20 sessions. The real run cannot see this error at all, because its truth shares the map (BARS.md 6).
4. **Sound and the watch do not improve the landings here, and hurt on the mismatch world** (B6, B6m FAIL). They do
   fix the clock and the hit instants (C, H rows). On this MOCK most bounces are seen on both sides (551 of 717
   found are cusps), where the design's arithmetic (PREDICTED) says the picture times the touch-down better than
   sound can, so the bounces sound can help are few.
5. **The ellipses are slightly too small.** B3 is 89.3%; the cusp rows, whose inflation COVER_K is 1.0, are 88.4%
   inside their 2 SD ellipse. COVER_K was set by rule on development seeds and is not moved after seeing this.
6. **Seeing every 240 fps frame finds fewer bounces.** The all-240 REPORT world finds 74.6% (4 sessions), against
   94.7% on the verdict world, which sees every 4th frame. The linking gates were tuned on the 60 fps seen rate;
   anyone who changes the rate should expect to tune them again.
7. **Design limits.** One court, singles, a fixed phone. The ball's footprint is not in the call. tc, e and k are
   ASSUMED per surface. Lift is constant over a flight and the estimator has no wind. The far half is seen through
   the net. Hit positions are weak in depth.
8. **A clip with a single dual event.** The clock is fitted from dual events; with only one in a clip, d_clip is
   fitted to that event's own picture instant, so its sound cannot sharpen that bounce's instant (found while
   writing test_fit, which pins the clock to test the sound's pull). The C rows' "60 of 60 clips fitted" counts a
   clip fitted from one dual event too; how many clips had only one is not printed.
9. **Diverging trial steps.** The registered run printed numpy overflow warnings from the flight integration and the
   solve on a few trial steps (stderr, not traced to rows). A solve that ends badly falls back and is flagged
   `solve_failed`, but which rows those were is not printed.
10. **No volleys.** The MOCK plants no volley, so the floating flight (hit to hit) is solved but untested.
11. **The planted sizes are guesses.** Every ASSUMED number (camera, speeds, spin, lift, bounce, contrast, noise,
    sound shares and delays, the watch) was chosen, not measured.
12. **Run time** is about 80 s over the target (section 3).

### What was not built

- The real scorer (truth from `rally_marks.yaml`, BARS.md 6) is built since (section 9) but has never scored real
  footage: no real session with hand clicks exists, so every R row is still NOT RUN.
- B7 (head to head with SwingVision) is built since (section 9) and has only met fabricated rows in a test.
- Line polish, a second view, a tennis sound classifier, shadows, doubles, cricket (the sport table refuses it),
  live use.

## 6. Runs on validate seeds, in order

1. 15 Dec 2026, about 18:58 UTC, at 88106aa: a first attempt did not start (the shell had no `/usr/bin/time`, exit
   127; Python never ran, no file was written).
2. 15 Dec 2026, 18:58:20 UTC, at 88106aa: `python -m rallytrack validate --synthetic --json <scratch>`, the
   registered run. Exit 1. Every number in this file comes from it. Nothing changed between 1 and 2.

No other run on validate seeds was made, before or after. Development used DEV_BASE 31337 and the tests TEST_BASE
4242; validate seeds start at 20261215.

### What git shows, kept apart from what is claimed

What git shows: 062c825 holds the bar constants (`core.py`), both worlds (`synth.py`) and this file with only the
appendix, and no result. 8d4042e, 23cb508 and 389f770 build the estimator, the list law, the gates, io and
validate; 389f770's message says no validate seed had been run. 88106aa adds the tests, freezes the tuned
constants and says no validate run had happened. The appendix is byte for byte the same as in 062c825. This file's
body is the commit after the run.

What is claimed and git cannot show: that no run on validate seeds happened before 88106aa; that all tuning was on
development seeds; that the registered run above is the only one.

## 7. Changes from the design

Each is the smallest change that kept the design's intent, made while building on development seeds (or before any
run, for the plumbing ones). None moves a bar, a reading, a world, a seed or a label rule.

Junctions and events (`events.py`):

- The one-flight test at a junction (SPEC 4.3 step 3) is a linear fit with gravity held, run first; only a junction
  that fails it is tried as a bounce, then a hit. A touch-down seen on one side only (a hit junction with a long
  gap) is placed at the edge of the gap on its seen side, and the events then alternate hit, bounce, hit with at
  least MIN_EVENT_GAP_S (0.15 s) between a placed touch-down and either hit.
- Bounce rules added to the design's "a touch-down that fits": falling at least 2 m/s, the speed along the court
  at most 1.05 times what came in (friction only slows it), turned at most 30 deg sideways, under 50 m/s. Without
  the last two a hit near the floor was read as a bounce and cut its rally short by the second-bounce rule.
- Two hits closer than 0.40 s: the junction nearer to one flight is merged (MIN_HIT_GAP_S).
- A gate drops pieces whose own one-flight fit lands them more than 12 m beyond the far baseline, 12 m behind the
  near one or 12 m to a side (other courts' balls); only pieces of at least 0.15 s fitted to within 5 SDs are judged.
- The clash rule (a wearer's hits from both ends of one rally) keeps the majority end and makes the rest unknown;
  with a tie, all of them.
- An event's own sound prior is placed with the clock fitted without it, as a shift of the onset (the design says
  "fitted without it"; moving the onset keeps one clock per solve).

The joint solve (`fit.py`):

- Stage A before the joint solve: each flight's velocity and lift with its anchor held, on samples within 0.35 s,
  then 0.7 s, then all of the flight; then the hits where their flights meet. Long flights no longer run away from
  bad far-end samples.
- Only samples whose model point projects in front of the lens are used (the projectable mask); a residual that
  cannot be computed counts as 1000 SDs.
- Huber by transforming the residuals (each one scaled so its square is the Huber loss), so the LM stays a plain
  least squares; a trust region limits one step (at first 0.3 m, 20 ms, 3 m/s and 0.1 of a lift number, scaled
  between 1/8 and 16 times as steps succeed or fail).
- Convergence: two steps in a row that lower the cost by less than 0.1%, or two steps in a row that move no
  touch-down by more than 1 mm or 0.1 ms (what the rows report). The second was added after long crawls in flat
  valleys (a floating flight's lift); the failed rows' errors on development seeds were like the solved ones'.
- Warm start: the second setting of a rally starts from the first setting's numbers moved onto its own clock, and
  skips stage A. Same candidates, same events, same solve.
- The rally's first hit gets a weak time prior at its first sample (SD 0.10 s), since nothing before it pins it.

The MOCK (`synth.py`):

- The list world draws its candidates before the drop rule, and the estimator applies the rule (so the rule is
  tested, not assumed).
- A rally's last shot can go out of frame, into the net or be not returned (shares 0.2, 0.3, 0.5, ASSUMED).
- The MOCK plants no volleys, so the floating flight (hit to hit) is in the solve but no MOCK row tests it.
- A pixel window's background is one median over the window's frames, not a sliding one.
- The list law's six constants were set from development windows with `render_window(..., contrast_scale)` probes
  (a fainter ball, to see where the detector starts to miss): least squares for the find law, a robust fit for the
  SD law. The fit was a one-off script outside the package; the constants and how they were set are in synth.py.

Plumbing:

- io.py also imports acoustic.audio (load_audio), which acoustic.onsets needs as its input; the design's list
  named acoustic.onsets only.
- `validate --real` with marks files now runs the real scorer (section 9); each R row is NOT RUN below its count.
  With no session or no marks files it is the registered NOT RUN, unchanged, and exits 3.
- REPORT worlds shrunk to 4 sessions each, and P3 to 4 sessions, to keep the run near its time (BARS.md 3 and
  SPEC 11: the REPORT worlds shrink first). The verdict and mismatch worlds and the 60 pixel windows are at their
  registered sizes.
- The run time is over the 10 minute target (T rows in section 3).

## 8. Commands (from services/)

```
python -m rallytrack validate --synthetic                 # the MOCK bars; validate seed set 0 is the registered run
python -m rallytrack validate --synthetic --seed-set 1    # a hold-out on fresh validate seeds
python -m rallytrack validate --real --session <name>     # the R rows (section 9); NOT RUN below their counts
python -m rallytrack validate --real --session <name> --versus <bounces.csv>   # and B7 against SwingVision
python -m rallytrack run --mock                           # one rendered session, rows labelled MOCK
python -m rallytrack run <session>                        # a real session (needs court_clicks.yaml)
python -m rallytrack place --height-m 2.8 --behind-m 5.5  # where to put the phone (PREDICTED); --grid searches
python -m rallytrack click <clip> --by <your name>        # the court click page (court_clicks.yaml)
python -m rallytrack marks <clip> --by <your name>        # the ball truth page (rally_marks.yaml)
python -m pytest -q rallytrack                            # the package's own tests
```

Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` for the times above; `import rallytrack` sets
them to 1 when they are unset. Every write is JSON, by exclusive create, under data/processed/frontier/rallytrack/
or a `--json` path outside data/raw, data/processed/trials and docs/showcase. `run <session>` reads
`court_clicks.yaml` (SPEC 4.1) and `validate --real` reads `rally_marks.yaml` (SPEC 8.3) from the session folder.

## 9. Filming tools and the real scorer (added after the registered run)

Built on the branch `feat/rallytrack-tools`, after the registered run and apart from it: no registered bar, world,
constant or `validate --synthetic` code path changed (core.py, synth.py, validate.py, run.py and the estimator are
as they were; `__main__.py` gained the three commands and three `--real` options, which `--synthetic` refuses).
`validate --synthetic` was not run again for this, as nothing it runs changed. Every page and command is local and
report only. New files: place.py, pageserve.py, clickpage.py, markspage.py, handfiles.py, realscore.py, mockreal.py
and their tests. `python -m pytest -q rallytrack` now runs 119 tests (the 69 of section 3 and 50 new) in 37.81 s on
one thread, as pytest printed on the branch.

### place: where to put the phone

`python -m rallytrack place --height-m H --behind-m D [--side-m S] [--lens 1x|0.5x] [--frame 1920x1080|3840x2160]
[--hfov-deg X] [--aim-y Y]`. Everything it prints is PREDICTED: pinhole arithmetic on camera.py's model, nothing
measured. It prints each named point's pixel and its margin to the frame edge, whether both ends of the far baseline
and of the near service line are at least 40 px inside (BARS.md 5's draw rule), the ball's size in pixels and the
court centimetres per pixel at the near service line, the net and the far baseline, and the clicked map's SD at
SPEC 2's 7 places (camera.map_table, with SPEC 2's click assumptions: every named point in frame plus the 12 design
line clicks, 1.5 px each, a field of view prior SD of 8%, all ASSUMED). With `--hfov-deg 69.4` and SPEC 2's
placement (2.8 m up, 5.5 m behind, 1.0 m right, aimed 15 m up) it gives SPEC 2's table exactly (a test checks it).
The lens fields of view are services/placement's table, read and not imported: 1x 69.0 deg and 0.5x 106.0 deg
across, ASSUMED. It says plainly that 240 fps slo-mo on aryan's iPhone 17 is 1080p only, so truth sessions are
1920 x 1080, and that 4K is 60 fps at most.

`--grid` tries heights 1.5 to 4.0 m (0.25 m steps) and 0 to 6 m behind the near baseline (0.5 m steps), both
lenses and both frame sizes, 1.0 m right of the centre line by default, keeps the placements that pass the 40 px
rule for the far baseline and the near service line, and ranks them by the far half's map SD (the mean along-court
SD at y = 14 m, the far service line, y = 21 m and the far baseline). Its first rows at 1080p, as printed
(PREDICTED; rows 3 to 5 and the 4K block left out here):

```
  best at 1920x1080 (240 fps slo-mo: the size for truth sessions):
  rank height behind  lens frame       far half far baseline ball there  1 px along  pts
  1    4.00 m  1.0 m  1x   1920x1080     3.2 cm      4.6 cm     3.7 px     11.3 cm  11
  2    4.00 m  1.5 m  1x   1920x1080     3.4 cm      4.8 cm     3.7 px     11.7 cm  11
  #64  4.00 m  0.0 m  0.5x 1920x1080     5.6 cm      8.2 cm     2.0 px     20.1 cm  11   (best with 0.5x)
```

Height wins: the best rows sit at the grid's top, 4 m, so the highest mount that is safe is the one to use. The
0.5x lens roughly halves the ball's pixels at the far baseline and nearly doubles the map SD there. These rows
assume the clicks are as good as SPEC 2 assumes; the click page shows the real number for the real frame.

### click: the court click page

`python -m rallytrack click <clip> --by <your name> [--frame N] [--hfov-deg X] [--port P] [--no-open]` serves one
page on 127.0.0.1 (python's http.server and one HTML page, nothing from the network; services/mapclick's pattern
and guards, written again, not imported). On one still frame of the session's own clip the person clicks every
named point in view (x marks one not in view), then at least 12 points along the far-half lines (2 on the far
baseline, 2 on the far service line, 2 on each sideline beyond the net), then, if they like, the net tape (both
ends and the centre strap). After every click the page solves the camera with camera.solve (the solve `run` and
`validate --real` use) and shows each click's residual, the field of view and lens position, the map's SD at the 7
places with the far baseline's in bold (PREDICTED from the click SD), the fitted court in cyan over the clicks in
orange, and SPEC 4.1's warnings: fewer than 6 named points (the click SD is then ASSUMED 1.5 px), fewer than 12
far-half line clicks or fewer than 2 on a line, a residual over 3 px, residuals growing with distance from the
frame centre, a far line hidden by the net tape, and tape clicks over 3 px from the predicted tape (REPORT).

`clicked_by` is the person named by `--by`; a name with a machine's word in it (core.MACHINE_WORDS) is refused,
and the page never suggests a click. Every click goes on one frame; another frame needs every click undone first.
Keys: arrows move the loupe (Shift for 5 px), Enter clicks, `,` and `.` step a frame, `[` and `]` jump 60 frames,
1, 2 and 3 choose the list, x, n, Backspace (undo), l (the fitted court), + and - (zoom). Every control has a visible
focus ring.

### marks: the ball truth page

`python -m rallytrack marks <clip> --by <your name> [--frame N] [--surface hard] [--port P] [--no-open]`. The person
steps through the 240 fps frames (`,` and `.` one frame, `[` and `]` 0.25 s), presses b on the frame where the
ball lands to start a bounce, and clicks the ball's centre on each frame around it (Enter clicks at the loupe and
steps on a frame). For each bounce the page shows the clicks before and after the turn within 0.06 s (6 each side
needed, BARS.md 6), the turn and the touch-down instant from the person's own clicks (realscore.truth_of, the
scorer's own function, with no court map), the click scatter and how far apart the two sides' curves pass, and a
strip of the frames in the window with a dot for each one clicked. s marks seen or not seen, i, o and u set
`mark_call` (in, out, none: from a court mark, never from the video), `{` and `}` start and end a span in which
every first bounce is marked (R1f reads only those), n and p move between bounces. Save is refused while a bounce
marked seen has too few clicks. The page never shows, and markspage.py never imports, the tracker's track or rows:
the person marks first (SPEC 8.3).

Frame numbers on both pages are the order in which cv2 decodes the clip, as io.iter_frames reads it for the
tracker; a page finds a frame by its time stamp (ffprobe's list) and never trusts cv2's frame count after a seek;
without ffprobe it reads from the start. Times on the marks page are the clip's frame clock, read as `run` reads it.

### The two files: where they go and how they are written

Both pages write beside the clip, where `run` and `validate --real` look (the session folder or its phone/
folder): `court_clicks.yaml` (SPEC 4.1) and `rally_marks.yaml` (SPEC 8.3). If `rally_marks.yaml` there is another
clip's, a second clip's marks go to `rally_marks-<clip stem>.yaml`; the scorer reads both names. A write is an
exclusive create. An existing file is never overwritten silently: Save says it exists, "Back up and replace" first
copies it to `<name>.bak-<UTC time>` (exclusive create), refuses if the file changed on disk since the page read
it, puts the new text in through a temporary file and one rename, and reads it back through rallytrack's own reader
(io.read_clicks; for marks also io.read_marks), putting the old file back if that fails. A page resumes from an
existing file only when the same person made it and it names no machine; otherwise it starts empty. Never under
data/processed/trials or docs/showcase, never through a link.

`rally_marks.yaml` gains one optional key per bounce, `frame`: the frame on which the person pressed b. It is the
only instant a bounce marked not seen has, so R1f does not call a reported bounce there false. io.read_marks
ignores it.

### The real scorer: `validate --real --session <folder> [--versus <bounces.csv>] [--phases 0,1,2,3]`

realscore.py. With no session, or a session with no marks file, it is validate.real's registered NOT RUN,
unchanged. Otherwise, for each marks file: truth for each bounce marked seen exactly as BARS.md 6 says (the clicks
split where two quadratics in time fit best; a quadratic in u and v each side within 0.06 s; tx where the curves
pass closest; the touch-down e tc / (1 + e) before it, 1.93 ms for tennis on hard; the incoming curve's pixel
there, put on the court at ball-centre height by the session's clicked map). A bounce with fewer than 6 clicks each
side of tx within 0.06 s gets no truth and is counted apart with the reason (RC). The truth's own covariance comes
from a parametric bootstrap of the clicks' scatter about their quadratics (never below 0.3 px, ASSUMED from SPEC
8.3's "good to 0.3 px"). The tracker runs the registered real path (run.real_inputs on frames 0, 4, 8 and so on),
all on and both off for R6; phases 1 to 3 are REPORT rows (RP1 to RP3). Reported and marked bounces pair as the
MOCK bars pair them (0.050 s on the video clock). Each R row is NOT RUN below its count; exit codes are BARS.md 7's
(1 a bar that ran failed, else 3 when any R row, or B7 with `--versus`, is NOT RUN, else 0; 2 bad input). REPORT
rows: RC (counts), RT (the truth's own SD), RH (by half), RK (by bounce method), R6r, RD (the clicked map, its far
baseline map SD PREDICTED and its warnings).

B7 reads svimport's bounces.csv as a file (svimport is not imported; columns as docs/frontier/SVIMPORT.md). It has
no bounce time, so shots are matched instead: each clip gets one offset, rallytrack's hit times minus SwingVision's
`t_shot_s` (Video Time), fitted as the densest 0.2 s window of all pairwise differences; shots then pair one to one
within 0.10 s (ASSUMED). A clip where fewer than 5 shots line up at the best offset is not used. The offset and
the counts print as B7o. Each near-line ball with a court mark is called by both systems, Ghost by `in_out_point`
and SwingVision by `sv_call`; no call (not found, not matched, or `unknown`) counts as wrong for that system, and
the sign test is exact.

A session whose clicks or marks say MOCK, or whose clip's name starts with MOCK, is scored the same way, but every
line is labelled MOCK and the exit code is 3 whatever the rows say (the JSON keeps what BARS.md 7 would give).

Tested end to end on MOCK only. mockreal.py renders a short 240 fps clip of one planted rally of the verdict world
(a blue court, white lines, a yellow ball with a rolling shutter and a 1 ms exposure, no players, no net, no sound;
lossless FFV1 in a .mov), writes MOCK court clicks (exact clicks plus 1 px noise), MOCK marks (the planted ball on
every frame within 0.055 s of each first bounce plus 0.4 px noise) and a MOCK SwingVision table, and the test runs
`validate --real` on it and reads the JSON back. On a 3 s, 960 x 540 MOCK session it found all 3 marked bounces,
landing errors 1.5 to 2.5 cm and touch-down instants 0.9 to 1.5 ms early, every R row NOT RUN below its
count, exit 3 (printed by one run of that session, then read from its JSON). MOCK: this is plumbing, not a result.

### Found while building, and not yet checked on footage

- **Compressed frames can fool the detector's noise floor.** On a Motion JPEG version of the MOCK clip the
  detector's row noise (a median absolute deviation) came out near 0.001 grey levels, so its threshold fell to its
  floor of 4 and the compression's 8 x 8 block edges became candidates (about 12 a frame, against about 1 on the
  lossless clip, whose JSON counts 180 candidates on 180 tracker frames; the scorer ran about five times slower).
  iPhone HEVC is compressed too. On the first real clip, look at RC and the candidate count in the JSON's
  provenance before trusting any row.
- **Frame numbering on iPhone HEVC is untested.** The pages find frames by time stamp so that frame k is the
  tracker's frame k; that was checked on lossless test clips, never on a real iPhone clip. One frame off is 4.2 ms,
  as much as R5's bar.
- **B7 has only met fabricated rows.** Its offset fit and pairing are tested on made-up times; no SwingVision
  export has been read with it.
- The marks page's check of each bounce uses no court map, so it cannot show the court point; that needs Save and
  `validate --real`.

## 10. Before you film tennis

1. **Place.** Run `python -m rallytrack place --height-m H --behind-m D` for the spot you can use, or `--grid` to
   see what height buys. Use the 1x lens. Mount the phone as high as is safe, behind the near baseline, a little
   right of the centre line.
2. **Check the frame on the phone.** Both far baseline corners and both ends of the near service line well inside
   the picture (at least 40 px; `place` prints the margins it predicts). Lock focus and exposure. The phone
   must not move for the whole session.
3. **Click the court on a still frame.** Film a few seconds of the empty court, then `python -m rallytrack click
   <clip> --by <your name>`: every named point in view, 12 far-half line points, the net tape. Read the residuals,
   the warnings and the far baseline map SD before Save. Fix any warning you can by clicking again.
4. **Film.** Slo-mo, 240 fps, 1080p (the only size 240 fps offers), with sound. The Apple Watch on the racket wrist
   records too. Keep rallies whole: R1f needs stretches where every bounce is marked.
5. **Then marks.** Before looking at anything rallytrack says about the clip, `python -m rallytrack marks <clip> --by
   <your name>`: each first bounce, 6 or more ball clicks each side within 0.06 s, seen or not seen, spans, and a
   court-mark call where there is a mark to read.
6. **Score.** `python -m rallytrack validate --real --session <folder>` (add `--versus <bounces.csv>` for B7). Each
   row stays NOT RUN until its count (40 marked seen for most).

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
