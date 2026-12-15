# deliverytrack: cricket deliveries from one phone behind the bowler (report only)

Owner: aryan.

**On its own simulated world, 4 of the 12 registered MOCK bars PASS and 8 FAIL.** The registered run
(`python -m deliverytrack validate --synthetic`, validate seed set 0, run once at commit 9587386) exits 1. Two of
the passes are MARGINAL. The printout splits C4 into its two parts (C4w wrong, C4u too close to call), so it counts
5 of 13 lines PASS; C4 as one bar fails because C4u fails.

- PASS: C1f 3.5% of reported pitching points are false (9 of 259; MARGINAL, bar at most 5%); C2a median pitching
  point error 2.95 cm (at most 8 cm); C2b 90th percentile 19.07 cm (MARGINAL, interval [10.46, 33.10], at most
  20 cm); C3 96.9% of truths inside their row's 2 SD ellipse (at least 90%).
- FAIL: C1 found 88.9% of deliveries that pitch in view (255 of 287; at least 90%); C4 none of the 12 called near
  an edge was wrong (C4w passes) but 88.7% near an edge were too close to call (94 of 106; C4u at most 25%); C5
  pitch instant within 4 ms on 87.5% (at least 90%); C6 release speed within 2 km/h on 54.2% (at least 90%); C6s
  79.6% inside their own 2 SD speed interval (at least 90%); C7 switching sound and watch off makes the 90th
  percentile speed error 0.64 km/h worse, but its 95% interval [-0.07, 1.28] does not exclude 0; C7m on the
  mismatch world, using sound and watch costs 0.72 km/h at the 90th percentile (at most 0.5 km/h); G2 the list
  world's centroid SD, 0.040 px, lies outside the detector's interval [0.032, 0.038] px.

**C7 fails, so plainly: on this MOCK the watch and the phone's sound give the bowler no speed edge that this run can
tell from zero over a frames-only tracker, which is Ghost's whole case against Fulltrack.** The watch does pin the
release instant (median error 3.0 ms with it, 9.7 ms without; 90th percentile 7.1 ms against 21.5 ms), but the
release speed hardly moves (90th percentile error 4.56 km/h all on, 5.23 km/h with the watch off, 5.27 km/h with
both off). At 120 fps (a REPORT row, not the bar) the same difference is 0.68 km/h [0.02, 1.13], an interval just
above 0. One phone behind the bowler sees the ball going away from it, and the speed along the pitch is the weakest
thing it measures. With the release instant known, the speed rests on the ASSUMED release prior (the flight passes
the bowler's popping crease, 18.9 m, SD 0.35 m). By arithmetic, not from the run, 0.35 m in a 12 m flight is 2.9%,
about 3.8 km/h at 130 km/h, whatever the clock does. That looked like the limit on development seeds; this run does
not isolate it.

Where the ball pitched is the strong part: median 2.95 cm, and the good length's one-SD length uncertainty is 5.3 cm
(median, n 90) against bowltarget's hand-click PREDICTED 0.12 m. With tape marks clicked at 4, 6, 8 and 10 m the
90th percentile error is 7.0 cm (n 147); without them it is 43.2 cm (n 108). The zone call is honest (none wrong)
but, with an SD of about 5 cm, a ball within 10 cm of an edge is mostly "unsure".

Every value in this document is MOCK: a planted world, no footage. Sizes planted in it, which nobody measured, are
ASSUMED. Every number is copied from the printed output of that one run, except the test counts and times, which
pytest printed, and the run's wall time, which the shell printed. No real cricket recording or hand-clicked truth
exists: `validate --real` is NOT RUN (exit 3) and the real `run <session>` path is untested.

## 1. What it is

deliverytrack is a report-only Python package (`services/deliverytrack/`) that turns one phone video of a cricket
net session, filmed from behind the bowler's stumps, into one row per delivery: where the ball pitched (with an
honest 2 x 2 covariance), when it pitched, when it left the hand, how fast it left the hand (with an SD), whether it
met the bat, and a good length call (in, out or unsure, at 2 SD). The phone's own sound and, when worn, the bowler's
Apple Watch add the pitch, bat and release instants. It is the cricket sibling of rallytrack and the bowler's side
of the Fulltrack question: can one phone plus a watch tell a bowler their length and pace as well as a frames-only
tracker, or better?

Nothing in Ghost imports it (a test scans every Python file in `services/`, and another checks that coach, measure,
model, the trial scripts and the web app never name it). Every JSON file it writes carries `"report_only": true`,
is written by exclusive create (never overwritten) and goes under `data/processed/frontier/deliverytrack/` or a
`--json` path that passes the same guard. It never opens or lists `data/processed/trials/`.

Every number in this document is MOCK: a planted world, no footage. No real cricket recording or hand-clicked
truth exists, so `validate --real` is NOT RUN, and the real `run <session>` path is untested.

## 2. How it works

One session is one clip from a phone on a fixed mount about 4 m behind the bowler's stumps and 3 m up, looking down
the pitch. Once per session a person clicks the named crease points (bowltarget's names: the batter's and bowler's
crease corners, popping crease ends, middle stumps, and optionally tape marks at 4, 6, 8 and 10 m) into
`pitch_clicks.yaml`. The pieces, in order:

1. **The pitch map** (camera.py): the camera from the clicks (a homography start, then a least-squares solve of the
   7 camera numbers with a field-of-view prior), with its 7 x 7 covariance from the click SD. The pitch frame is
   left-handed (x to the right as seen from the bowler, y from the batter's stumps, z up). Without tape marks the
   bowler's-end creases are often out of frame, and the map's SD at 6 m is about half a metre along the pitch.
2. **Candidates** (detect.py, link.py): the tracker sees every 4th frame of 240 fps (60 fps). Blobs in the
   difference from a background median are linked into pieces and pieces into chains (rallytrack's linker, copied;
   only the shortest piece differs: 4 samples at 60 fps). Candidates inside a player's image box are dropped.
3. **The pitch** (run.py): a chain whose lowest point maps on or near this pitch is one delivery. The pitching point
   is the earliest junction between pieces whose bounce start (rallytrack's linear trick: a trial touch-down
   instant scanned, two arcs fitted) obeys the bounce rules (falling then rising, slower along the pitch, a plausible
   restitution and turn); else one scan over the whole chain; else a pitch seen on one side only. Each chain is
   first extended with every candidate within 0.45 s, the dropped ones too, so that a full ball lost in front of the
   batter's box can still be found.
4. **Bat contact from the picture**: the track kinks again in the bat zone (bat), or the same flight carries on past
   the stumps (none), or neither can be told (unknown).
5. **The joint solve** (fit.py): Levenberg-Marquardt over 14 numbers per delivery (pitching point and instant, the
   velocity and two lift numbers either side of the pitch, the release instant), flights integrated with drag and
   lift (RK4, 1/30 s steps, checked against 1/240 s), Huber pixel residuals, soft turf law and lift priors, and
   ASSUMED release priors (the flight passes near the bowler's popping crease, 18.9 m, SD 0.35 m, at a bowler's
   height, 2.1 m, SD 0.4 m). The release speed is the flight's speed at the release instant.
6. **The four settings** share one set of candidates, tracks and picture-only solves: all on, sound off, watch off,
   both off. Per setting only the clock and the priors change:
   - **Sound**: the audio is the master clock; video = audio minus d_clip. A Gaussian vote over pitch and bat
     events picks the coarse offset (at least 2 events, one a pitch, within 2 SD); onsets are then matched, the
     clock (d_clip, rolling shutter, 1/c) fitted with 4 SD rejection, and a matched pitch sound becomes a prior on
     the pitch instant (dropped when it lies more than 4 SD from the picture's own pitch instant).
   - **Watch**: the watch's arm-whip peaks (found by the repo's `sync.watch` code, clock fitted from claps by
     `sync.clocks`) are matched one to one to each delivery's picture release, and a matched peak, minus the ASSUMED
     whip offset (12 ms, SD 4 ms), becomes a prior on the release instant. With sound off the watch reaches the video
     clock only through d_clip's prior (0, SD 30 ms), so it can do little.
7. **Error bars** (uncert.py): the fit covariance plus the considered part (camera, a common pixel shift, drag,
   contact time, the clock, the watch tie), then inflated by constants set once on development seeds and frozen:
   COVER_K 1.20 (cusp rows), EXTRAP_K 2.65 more for a pitch not seen on both sides, SPEED_K 1.15 on the speed SD.
   The good length call is "in" when the length is inside 6.00 to 8.00 m by at least 2 SD, "out" when outside by
   at least 2 SD, else "unsure".
8. **Rows** (table.py): the brief's columns (delivery_id, t_s, pitch_x_m, pitch_y_m, length_m, off_m, sd_x_m,
   sd_y_m, batter, pace_kph, pitch_cov, t_release_s, t_release_sd_s, pace_sd_kph, t_pitch_sd_s,
   speed_at_pitch_kph, contact, pitch_method, zone_call, label, why_predicted, flags) plus t_contact_s,
   release_anchor, sound_used and watch_used (the setting's switches), pitch_cov_track, t_video_s and missing (a
   reason for every empty cell). Simulated rows are labelled MOCK; on a real session a row is MEASURED only when the
   pitch was seen on both sides, on a map of at least 6 points clicked by a person on this clip, with the camera
   unmoved and the solve converged; else PREDICTED, with the reason in why_predicted.

**The MOCK world** (synth.py): 1080p at 240 fps, the phone's sound as a list of onsets (no 48 kHz waveform is made,
so the onset finder itself is not tested) and a bowler's watch recording at 100 Hz. Seam 100 to 145 km/h and spin 70
to 95 km/h (70% and 30% of sessions), both arms, over and round the wicket, both batter hands, nets sessions (side
netting, other nets' balls, mesh glints) and open pitches alternating. The truth has drag, a vertical lift, a late
swing that ramps up over 0.25 s (seam) or a steady drift (spin), and a turf bounce law whose restitution falls with
impact speed, with a friction loss and the seam or the turn turning the ball (the estimator assumes none of these
shapes). The bowler, the bowling arm at the release, the batter and the keeper are image boxes that hide the ball;
the bat meets about half the balls; rolling shutter, exposure streaks and a centroid shift per clip are planted.
Pitch sounds are heard on 35% of deliveries, bat sounds on 98%, keeper and front-foot sounds and random false onsets
add noise. The watch's whip peak comes 12 ms (SD 4 ms) after the release, 5% of peaks are missed and no-ball run-ups
add whips with no ball. Each seen frame's candidates are drawn by a find law and a centroid SD law (the list world);
pixel windows rendered round 60 pitches check that law against the package's own detector (G2). `Inputs` holds no
truth, and a test walks it to check.

## 3. The registered result, every bar as run

Validate seed set 0, run once, at commit 9587386 (the printout's first line names it, with no uncommitted changes),
from `services/` with one thread. The verdict world: 50 sessions, 300 deliveries (210 seam, 90 spin), 287 pitch in
view, 150 in the nets, 120 to left-hand batters. Settings all on unless named. The lines as printed:

| Bar | Result | Value [95% interval] | Bar value |
|---|---|---|---|
| C1 found among deliveries that pitch in view | FAIL | 88.9% [85.4, 92.3] (255 of 287) | at least 90% |
| C1f reported points not within 0.5 m of a true touch-down | PASS MARGINAL | 3.5% [1.5, 5.8] (9 of 259) | at most 5% |
| C2a pitching point error, median | PASS | 2.95 cm [2.47, 3.61] (255 found) | at most 8 cm |
| C2b pitching point error, 90th percentile | PASS MARGINAL | 19.07 cm [10.46, 33.10] | at most 20 cm |
| C3 truth inside the row's own 2 SD ellipse | PASS | 96.9% [94.5, 98.8] | at least 90% |
| C4w within 10 cm of a good-length edge: wrong among those called | PASS | 0.0% [0.0, 0.0] (0 of 12) | at most 3% |
| C4u ... too close to call | FAIL | 88.7% [82.1, 94.3] (94 of 106) | at most 25% |
| C5 pitch instant within 4 ms | FAIL | 87.5% [82.7, 91.4] | at least 90% |
| C6 release speed within 2 km/h (release seen or anchored; no row is a miss) | FAIL | 54.2% [48.2, 59.9] (299 deliveries) | at least 90% |
| C6s truth inside the row's 2 SD speed interval | FAIL | 79.6% [74.9, 84.3] | at least 90% |
| C7 sound and watch off: 90th percentile speed error worse (off minus on) | FAIL | 0.64 km/h [-0.07, 1.28] (on 4.56, off 5.19 km/h, 257 paired) | the 95% interval excludes 0 (above it) |
| C7m mismatch world: 90th percentile speed error all on minus both off | FAIL | 0.72 km/h [-2.75, 3.91] (all on 9.35, both off 8.63 km/h, 104 paired) | at most 0.5 km/h |
| G2 pixel windows: the list world's find rate and centroid SD inside the detector's 95% intervals | FAIL | find: detector 100.0% [100.0, 100.0], list world 100.0% (planted p 100.0%); centroid SD: detector 0.035 px [0.032, 0.038], list world 0.040 px; 60 pitches, 669 frames; the list world's SD is larger (the detector better) | both inside, both directions |

C7's line also printed: "the watch and sound give no speed edge here, Ghost's whole case against Fulltrack".

**How G2 was read.** BARS.md's title for G2 says the list world must not be kinder than pixels; its text says the
detector's find rate and centroid SD must not be better than the list world's by more than the detector's own 95%
interval. Before any validate run, validate.py's docstring fixed the reading used here: the list world's two numbers
must each lie inside the detector's interval, both directions, and the line says which side fails. On this run the
list world is harsher, not kinder: its centroid SD (0.040 px) is larger than the detector's (0.035 px, interval
[0.032, 0.038]). That fails the reading used and the bar's text as written; the title alone (not kinder) would pass.
It is reported as FAIL. The detector's SD is the root mean square of its centroid errors about zero, both axes,
which is what the list law was fitted to on development windows; on this world the ball is always bright enough
that both find every scored frame.

**C7m.** The mismatch world is 20 sessions. Its both-off 90th percentile (8.63 km/h) is far from the verdict
world's (5.27 km/h) although both off uses neither sound nor watch, so much of the interval's width
([-2.75, 3.91] km/h) is session-to-session spread at this size. The bar is read on the point value, as registered:
0.72 km/h is over 0.5 km/h.

### REPORT rows (no bar), as printed

- **R1** length and line error by band, median / 90th percentile (all on): yorker (below 2 m) n 4: length 3.0 /
  6.1 cm, line 1.1 / 1.4 cm; full (2 to 6 m) n 85: length 3.6 / 27.0 cm, line 0.5 / 3.1 cm; good (6 to 8 m) n 90:
  length 2.6 / 7.0 cm, line 0.3 / 1.1 cm; short (above 8 m) n 76: length 2.7 / 20.2 cm, line 0.4 / 5.1 cm.
- **R2** median one-SD length uncertainty at a good length (PREDICTED by the row's own covariance), beside
  bowltarget's hand-click PREDICTED 0.12 m: **0.053 m** (n 90); sessions with tape marks 0.046 m (n 57), without
  0.075 m (n 33).
- **R3** every bar again at 120 fps (the same truth, sound and watch; the tracker sees every 2nd frame), with the
  bar's verdict at 120 fps:

  | Bar | 120 fps | Value [95% interval] |
  |---|---|---|
  | C1 | FAIL | 88.4% [84.4, 91.8] (260 of 294) |
  | C1f | PASS | 3.8% [1.5, 6.1] (10 of 263) |
  | C2a | PASS | 2.97 cm [2.63, 3.64] (260 found) |
  | C2b | PASS | 19.86 cm [10.57, 33.49] |
  | C3 | PASS | 96.5% [94.2, 98.5] |
  | C4w | PASS | 0.0% [0.0, 0.0] (0 of 13) |
  | C4u | FAIL | 87.9% [81.3, 93.5] (94 of 107) |
  | C5 | FAIL | 87.3% [83.1, 91.5] |
  | C6 | FAIL | 52.7% [47.0, 58.3] (300 deliveries) |
  | C6s | FAIL | 76.3% [71.7, 81.0] |
  | C7 (both off minus all on, 90th percentile speed error) | (REPORT) | 0.68 km/h [0.02, 1.13] (on 4.65, off 5.33) |

  Twice the frame rate changes almost nothing on this MOCK.
- **R4** pitching point error with sound and watch off (median / 90th percentile): 3.0 / 17.0 cm (n 256); all on
  2.9 / 19.1 cm. Sound and the watch do not help "where".
- **R5** release instant error, with and without the watch: all on median 3.0 ms, 90th 7.1 ms, anchored by the watch
  247 of 257; sound off 3.1 ms, 7.5 ms, 247 of 257; watch off 9.7 ms, 21.5 ms, 0 of 258; both off 12.5 ms, 28.8 ms,
  0 of 258.
- **R6** pitch instant error with and without sound (audio clock): all on within 4 ms 87.5%, median 0.75 ms; sound
  off 27.1%, 9.93 ms; watch off 88.3%, 0.75 ms; both off 27.0%, 10.07 ms. Without sound the video's offset from the
  audio clock is known only to its prior (0, SD 30 ms).
- **R7** bat contact (truth bat or none; a row's contact bat, none or unknown): all on: bat contacts found within
  10 ms 96 of 130, false bat calls 11 of 127, unknown 54 of 257; sound off: found 44 of 130, false 0 of 127,
  unknown 75 of 257.
- **R8** seam and spin apart (all on): seam 210 deliveries, 201 in view, found 92.0%, error median 2.9 cm, 90th
  21.2 cm, ellipse 98.9%, instant within 4 ms 90.3%, speed within 2 km/h 47.4% (90th percentile 5.15 km/h); spin 90
  deliveries, 86 in view, found 81.4%, error median 3.0 cm, 90th 10.9 cm, ellipse 91.4%, instant within 4 ms 80.0%,
  speed within 2 km/h 70.0% (90th percentile 1.98 km/h).
- **R9** release speed error, 90th percentile by setting (median in brackets), km/h: all on 4.56 (1.24); sound off
  4.86 (1.48); watch off 5.23 (1.39); both off 5.27 (1.35).
- **R10** pitching point by the pitch map (all on): with tape marks clicked n 147, error median 2.4 cm, 90th 7.0 cm,
  ellipse 100.0%; without n 108, median 4.1 cm, 90th 43.2 cm, ellipse 92.6%.

The JSON of the run was written by exclusive create to
`data/processed/frontier/deliverytrack/validate-set0-20261215T215129288861Z.json` (git-ignored, not committed).

### Run time (T rows) and tests

| Part | Seconds |
|---|---|
| verdict: the MOCK world (truth, list world, sound, watch), 50 sessions | 70.8 |
| verdict: the estimator, 4 settings | 76.8 |
| mismatch: the MOCK world, 20 sessions | 29.1 |
| mismatch: the estimator, 2 settings | 21.8 |
| G2: 60 pixel windows rendered and detected | 7.6 |
| 120 fps: the MOCK world, 50 sessions | 78.2 |
| 120 fps: the estimator, 4 settings | 106.4 |
| the whole run | 391.8 |

The shell timed the whole command at 392.2 s wall, under the brief's 10 minutes; no size was cut below BARS.md 4.
Tests, with one thread, after this document was added (its text rules are tested too; the code is the registered
run's): `python -m pytest -q deliverytrack` printed 52 passed in 18.67 s, and `python -m pytest -q rallytrack
deliverytrack` printed 171 passed in 53.23 s.

## 4. What the MOCK skips (printed at the top of every run)

- a real picture: colour, compression, shadows, a red ball, a ball over a crease; the list world's laws come from
  the package's own detector on its own rendered windows
- a waveform: echoes, wind, two sounds on top of each other, the onset finder itself
- a real arm: the planted whip is the knock shape the watch code was built for
- players are boxes; no bat, pads, arms or clothes make blobs, so the drop rule's cost is tested, not its benefit
- the camera is a perfect pinhole and never moves within a session
- the flight family holds the truth's except the swing law (a ramp the estimator does not assume) and the bounce
  law (the restitution falls with speed; the estimator's does not)

## 5. Limits, most serious first

1. **Nothing here has seen a real ball.** The MOCK's centroids are as good as a clean render allows: the detector's
   own error on the pixel windows is 0.035 px RMS. Real 240 fps phone video, compressed, with motion blur, a red or
   white ball over worn turf and crease paint, will be far worse, and every "where" number above will grow. The
   list world's laws were fitted to this same detector on development windows, so G2 tests the list world against
   pixels the package drew itself.
2. **Speed is weak and its error bars are too narrow.** C6 54.2% and C6s 79.6%: the speed SDs, inflated by SPEED_K
   1.15 set on development seeds to cover 90%, cover 79.6% on validate seeds. Seam is worse than spin (within
   2 km/h 47.4% against 70.0%). A camera behind the bowler looks along the flight; the ASSUMED release prior
   (18.9 m, SD 0.35 m; height 2.1 m, SD 0.4 m) is doing work no real bowler's run-up has been checked against.
3. **The watch's case is not made (C7).** It fixes the release instant but not the speed, on this MOCK. Its offset
   from the release to the whip peak (12 ms, SD 4 ms) is ASSUMED; the mismatch world, with it 2 SD off, makes the
   speed's 90th percentile worse than with sound and watch off (C7m). Nobody has measured it on a real arm.
4. **Without tape marks the pitch map is the largest error.** The camera behind the bowler often cannot see the
   bowler's own creases; with only the batter's end clicked, the 90th percentile error is 43.2 cm. Tape marks laid
   at 4, 6, 8 and 10 m (clicked once) bring it to 7.0 cm. Half the MOCK sessions have marks (ASSUMED share).
5. **Near the good length's edges the call is mostly "unsure"** (C4u 88.7%). With a one-SD length uncertainty of
   about 5 cm, a 2 SD call cannot be made within 10 cm of 6.00 or 8.00 m; the calls it does make were all right.
6. **Without sound the clock is unknown** to about 30 ms (ASSUMED prior), so the pitch and release instants on the
   audio clock fail without it, and the watch reaches the video only through that prior.
7. **Some balls are lost.** C1 88.9%: a ball in front of a player's image box is lost on 85% of frames (ASSUMED),
   which hides many full balls round the batter; spin is found less often (81.4% against 92.0%; not diagnosed on
   validate seeds); and the tracker sees every 4th frame.
8. **Bat contact from the picture alone is good to about 8 ms** (development seeds); with sound, 96 of 130 contacts
   are found within 10 ms, with 11 false bat calls of 127.
9. **The code shared with rallytrack is copied, not imported**, because rallytrack's own isolation test fails any
   import of it from outside. A test reads rallytrack's files as text and fails when a copied function differs, so
   a change there must be copied here by hand.
10. **The real path is untested.** `run <session>` reads `pitch_clicks.yaml`, the clips, the sidecar, the onsets and
    the watch through the repo's own readers (measure.session, measure.frames, acoustic, wrist.load, sync), finds
    candidates with the brightness channel and checks the camera has not moved since the clicks; none of it has run
    on a real clip. The batter's hand and the bowler's arm come from the command line (default right).

### What was not built

- No real recording, no hand-marked truth format and no real scorer: `validate --real` prints NOT RUN and exits 3.
- No click page: `pitch_clicks.yaml` is written by hand (pixel coordinates of bowltarget's named points read off one
  frame). bowltarget's label page clicks the same points but writes its own click log, which this package does not
  read.
- No web page, no Ghost route and no coach tool; nothing in Ghost reads the rows.
- No 48 kHz waveform in the MOCK and no test of the onset finder; sound is a list of onsets.
- No model of the swing ramp, the seam or the turn off the pitch in the estimator (the MOCK plants them on purpose).
- One bowler wearing the watch per session; no bowler identification, no no-ball call (no-ball run-ups only add
  stray whips), no wide call, no line zone.
- The hold-out seed set 1 was not run.

## 6. Decisions made on development seeds, before the registered run

All set on development seeds (base 51515) or before any run, and frozen; validate seeds were run once, above.

- link.py's shortest piece is 4 samples at 60 fps (rallytrack's 5): a 4-sample piece after the pitch, one of whose
  candidates the incoming piece took, was being dropped.
- The coarse sound offset is a Gaussian vote (events.vote_offset, new): a delivery gives one pitch sound at best,
  heard on a low share, and the picture's bat instant is good to about 8 ms, so rallytrack's histogram matched false
  onsets. It needs 2 events, one a pitch, within 2 SD; a matched pitch sound is dropped when it lies over 4 SD from
  the picture's pitch instant.
- Chains are extended with every candidate within 0.45 s (the dropped ones too), and a pitch seen on one side only
  (5 samples over 0.25 s, rallytrack's) is accepted, for full balls lost in front of the batter.
- The picture's bat contact instant has an SD of 8 ms (CONTACT_T_SD_S).
- The joint solve integrates in 1/30 s RK4 steps (checked against 1/240 s: under 0.001 mm over 1 s).
- Inflation: COVER_K 1.20, EXTRAP_K 2.65, SPEED_K 1.15, by rallytrack's rule on 40 development sessions.
- The list world's laws (a0 0.0148, a1 0.1464, a2 0; b0, b1 rallytrack's, b2 1.0) were fitted from the package's
  own detector on 1480 scored frames of 24 development window sessions; the detector's own SD law is the same.
- The MOCK's watch whips were first planted 6.3 ms early (a knock-rise correction the clap-fitted clock already
  removes); found and fixed on development seeds before any validate run (residual +1.06 ms, SD 1.86 ms).
- G2's detector SD is the RMS of the centroid errors about zero, the statistic the list law was fitted to.
- C4 is printed as two lines, C4w (wrong among those called) and C4u (too close to call); the bar is both.

### Runs on validate seeds

One: the registered run above. An earlier launch of the same command failed before Python started (the shell had
no `/usr/bin/time`, exit 127); nothing was built, scored or printed by it.

## 7. Commands (from services/, one thread)

```
python -m deliverytrack validate --synthetic [--seed-set N] [--json PATH]
python -m deliverytrack validate --real
python -m deliverytrack run --mock [--seed N] [--no-sound] [--no-watch] [--json PATH]
python -m deliverytrack run <session> [--clip NAME] [--batter right|left] [--arm right|left]
                           [--air-temp-c C] [--hfov-deg D] [--no-sound] [--no-watch] [--json PATH]
python -m pytest -q deliverytrack
```

Exit codes: 0 pass (or rows made), 1 a bar failed, 2 bad arguments or an input that cannot be read or must not be
opened, 3 NOT RUN. `run <session>` is UNTESTED on real footage. It takes a session name under `data/raw/sessions/`
or a folder, and needs `pitch_clicks.yaml` there (or under `phone/`):

```
source: hand
clicked_by: <a person's name>
size: [1920, 1080]
clip: IMG_0001.MOV      # optional
frame: 12               # optional
points:
  bat_middle_stump: [u, v]
  bat_crease_left: [u, v]
  ...                   # bowltarget's names; tape marks as mark_6m_left and so on
```

At least 4 named points with no 3 on a line; 6 or more for a row to be MEASURED. A clicker named like a machine
(autocal, claude, mock, script and so on) makes every row PREDICTED.

---

## Appendix: the registered bars (services/deliverytrack/BARS.md, verbatim)

# deliverytrack: the bars (registered before any run, coordinator 15 Dec 2026)

These bars are fixed before the first validate run and never moved. A bar that fails is reported as FAIL, with its
number. "MARGINAL" means a pass whose 95% bootstrap interval (resampling deliveries) crosses the bar.

## 1. Words

- A delivery "pitches in view" when the truth's pitching point is on the pitch (|x| <= 1.525 m, 0 <= y <= 20.12 m)
  and the ball is unoccluded in at least 3 tracker frames on each side of the touch-down within 0.10 s.
- Pitching point error: the Euclidean distance on the pitch plane between the row's (pitch_x_m, pitch_y_m) and the
  truth's touch-down point. Length error and line error are reported separately as REPORT rows.
- Release speed: the ball's speed in km/h at the instant it leaves the hand (what a radar gun behind the bowler
  reads as peak, ASSUMED to be the release speed).
- Edge test intervals: 95% bootstrap over deliveries, 2000 resamples, the seed fixed in the bars commit.
- The tracker sees every 4th frame of a 240 fps render (60 fps). Truth is the render's own ball state.

## 2. The MOCK bars (validate seed set 0 is the registered run)

| Bar | What passes |
|---|---|
| C1 Found | A pitching point for at least 90% of deliveries that pitch in view |
| C1f False pitches | At most 5% of reported pitching points are not within 0.5 m of a true touch-down |
| C2a Where, median | Median pitching point error at most 8 cm |
| C2b Where, 90th percentile | 90th percentile pitching point error at most 20 cm |
| C3 Honest error bars | Truth inside the row's own 2 SD ellipse (from its pitch_cov) on at least 90% of found deliveries |
| C4 Zone calls | For deliveries whose truth pitching point is within 10 cm of a length edge of the good length zone (6.00 to 8.00 m, ASSUMED, bowltarget's preset): at most 3% wrong among the ones called, and "too close to call" on at most 25% |
| C5 When | Pitch instant within 4 ms of truth on at least 90% of found deliveries |
| C6 Speed | Release speed within 2 km/h of truth on at least 90% of deliveries with a release seen or anchored |
| C6s Honest speed bars | Truth inside the row's own 2 SD speed interval on at least 90% |
| C7 The edge is real | With sound and watch switched off (same candidates), the 90th percentile release speed error gets worse: the difference (off minus on) is positive and its 95% interval excludes 0 |
| C7m Fusion does no harm | In the mismatch world (the watch's release-to-peak offset and the pitch-sound delay planted 2 SD away from the estimator's priors), the 90th percentile release speed error with sound and watch on is at most 0.5 km/h worse than with them off |
| G2 List world not kinder | On pixel windows round at least 60 pitches, the detector's find rate and centroid SD are not better than the list world's by more than its own 95% interval |

C7 is the cricket form of tennis B6. If C7 fails on MOCK, say so plainly: the watch then gives the bowler no speed
edge over a frames-only tracker, which is Ghost's whole case against Fulltrack.

## 3. REPORT rows (no bar, printed every run)

- Length error and line error (median, 90th percentile), by length band: yorker (< 2.0 m), full (2.0 to 6.0 m),
  good (6.0 to 8.0 m), short (> 8.0 m).
- Median one-SD length uncertainty at a good length, beside bowltarget's hand-click PREDICTED 0.12 m.
- Every bar again at 120 fps (every 2nd frame), Fulltrack's frame rate.
- Pitching point error with sound and watch off (the C7 sibling for "where").
- Release instant error with and without the watch; pitch instant error with and without sound.
- Bat contact found (truth contact within 10 ms), false contacts, and contact unknown.
- Seam and spin deliveries split out (the MOCK plants both; the estimator models neither unless it says so).

## 4. Fixed with the bars

- Seeds: development seeds and validate seeds are disjoint; validate seed set 0 is named in the bars commit before
  any validate run. Hold-out seed set 1 may be run once after.
- Sizes: at least 300 validate deliveries (seam 70%, spin 30%), both arms, over and round, right- and left-hand
  batters, a nets session world (side netting, other nets' balls) and an open pitch world.
- ASSUMED numbers come from docs/frontier/CRICKET.md, services/bowltarget/pitch.py and the strike cricket packs;
  each is named and labelled ASSUMED in the doc.
- The MOCK's physics differs from the estimator's on purpose (as in rallytrack: a different bounce law and a
  planted swing and seam the estimator does not assume), so the bars are not passed by construction.
- Labels: every simulated row is MOCK. A pitching point placed by sound or by the flight model alone is PREDICTED.
- Validate seed set 0 (named here, in the bars commit, before any validate run): session i of world w is
  `numpy.random.SeedSequence([20261216, 0, w, i])` (VALIDATE_BASE 20261216, set 0); development seeds use base
  51515 and the tests' seeds base 6262, so the three families never meet. Hold-out seed set 1 is the same with 1.
- Bootstrap seed: 20261216 (`numpy.random.default_rng(20261216)`, 2000 resamples of deliveries).
