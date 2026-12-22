# SERVE: the hand-marked tennis serve table

Report only. Nothing in the coach, the trial runner, the measuring code or the trial model imports `services/serve`.
Every number below was printed by `python -m serve.validate --synthetic` and carries its label: MOCK (made-up
session), PREDICTED (worked out from the geometry or a simulation), MEASURED (only on a real session).

## 1. What it is

One table with a row per serve joins the swing (pose from a phone on the back fence, an Apple Watch on the hitting
wrist) to its ball (the first bounce, clicked by hand and mapped onto the court). Three reports read the table: an
aim map per target, an effort ladder by serve type, and a miss finder whose pass rule is written in code before any
session. It is Ghost's first tennis build and the first step of the loop "find what differs in your own best serves,
test one change, re-measure a week later"; serves come first because there is no partner and no incoming ball.

## 2. How to film the session (30 minutes, 80 serves)

- Phone on the back fence behind the server, landscape, 4K at 60 fps (3840 x 2160), high enough to see both far
  service boxes and as many court corners as possible (the plan below assumes about 2.8 m up and 5.5 m behind the
  baseline). Lock focus and exposure. Do not move it during the session.
- Apple Watch on the hitting wrist, logging motion at about 100 Hz (Sensor Logger or GhostCapture's watch export).
- Optional: an iPad behind the returner. serve does not read it yet.
- At the start and the end: two sharp claps with the watch hand, in view of the camera (for `python -m sync.run`).
- From the deuce side: 60 first serves (30 wide, 30 T, say the target out loud before each), then 10 second serves,
  then 10 flat out. Use a damp ball for 20 of the first serves and tape-measure each damp mark straight away, to
  the centre of the damp mark: from the middle of the centre service line towards the sideline (`from_centre_m`),
  and from the far (outer) edge of the service line, the edge away from the net, towards the net
  (`from_service_line_m`, negative if long). The 6.40 m to the service line is to that outer edge, so measuring from
  the near edge is up to 5 cm off in depth, a quarter of the 20 cm tolerance. Write each mark once, with the serve's
  number (`check` refuses a serve measured twice and any value that is not a number).

## 3. The click workflow

```
python -m serve label --clip ../data/raw/serve/<day>/back_fence.mov --session <day>
```

A page opens at http://127.0.0.1:8774 (this computer only, offline; it answers only requests to 127.0.0.1 or
localhost on its port, and only JSON POSTs from its own page). Click the big frame to choose where to look; every
point is placed by clicking in the zoom on the right (key z changes the zoom).

1. Court mode (key m switches modes). Click each named court corner in the order shown: the OUTER corner of the
   painted intersection (for the T, the middle of the centre line on the service line's outer edge). x = can't see
   it, Backspace = undo. Eight or more, spread over the near and the far end, lets the code measure its own error.
2. Serve mode, for each serve. Arrows step 1 frame (Shift: 10, `[` and `]`: 60, g: go to a frame). Step to the
   first bounce and click the point where the ball meets the court. Press v to see the frames either side faintly
   and click where the ball's path comes down to the court between them. Never click the ball on a frame where it
   is in the air, and never its centre: the court mapping puts a ball in the air LONG, by about 7 x its height,
   which is 20 to 40 cm at 4K60 half a frame either side of the bounce (L4 below: +14 cm on average). Step forwards
   onto the bounce where you can: forward steps read the clip in order and are exact, while a backward step seeks,
   which on iPhone HEVC can be slow or land a frame off. A click is recorded on the frame shown; while a new frame
   is still loading, zoom clicks and c wait. Optional: c marks the current frame as contact; a then a zoom click
   marks the top of the toss. Tag it: w, t or y (target: wide, T or body), 1, 2 or 3 (first, second, flat out), i,
   o or n (in, out, net), d (damp ball). Enter saves; target and type stay for the next serve. Click a saved serve
   in the list to edit it.
3. Every action is saved at once to `data/processed/frontier/serve/labels/<day>.jsonl`; closing the tab loses
   nothing. Key s also saves a snapshot (`<day>_labels.json`, a new file each time). The session name is 1 to 64
   letters, digits, `.`, `_` or `-`, and the log always stays inside `--out`. The log is never written through a
   symlink, and an existing log is used only if it is a click log of the same clip.

Try the page without a clip: `python -m serve label --mock`.

## 4. The commands

Run from `services/`. Outputs go only to `--out` (default `data/processed/frontier/serve/`), as new files; a taken
name becomes `_2`, `_3`, and nothing is overwritten. Exit codes: 0 ok, 2 bad input (including a file of the wrong
shape), 3 not enough data. An output is MOCK when any input is MOCK: the labels, the calibration file, the pose
file, the watch or the sync file. A pose or calibration file for another frame size or frame rate is refused.

- `python -m serve calibrate --labels LOG`: the court homography from your corner clicks, its errors, and what one
  pixel costs.
- `python -m serve table --labels LOG --clip CLIP --pose-model MODEL --watch EXPORT [--sync SYNC]`: the serve table.
  It also writes `pose.json`; next time give `--pose pose.json` instead of the clip and model.
- `python -m serve report --table TABLE [--table DAY2_TABLE]`: aim map, effort ladder, miss finder (two tables: the
  pass rule); with target zones also Target practice, and the page `target_practice.html` (section 10).
- `python -m serve table ... --targets session.yaml`: the table with a target zone per block (section 10).
- `python -m serve targets session.yaml [--labels LOG]`: each block's zone in plain words, checked.
- `python -m serve check --table TABLE --tape TAPE.csv`: the damp-ball landing check.
- `python -m serve mock [--run]`: a MOCK session (labels, pose, watch export, tape); `--run` runs the chain on it.
  `--targets`: the MOCK target session instead (three blocks, a zone each, in `session.yaml`).
- `python -m serve.validate --synthetic`: every check with a known answer.
- `python -m serve.validate --real --labels LOG`: the calibration checks on your real clicks.

`--sync` takes the `sync.json` that `python -m sync.run <clip> <watch export> --json sync.json` writes (claps and
impact sounds). Without it the watch clock is fitted from your contact clicks (at least 3) against the watch's knocks.

## 5. How it works

**Court.** ITF dimensions to the lines' outer edges: 23.77 m long, 10.97 m doubles, 8.23 m singles, net at 11.885 m,
service lines 6.40 m from the net, a 5 cm centre service line shared by both boxes. Court x is across (+ right as the
camera sees it), y along from the near baseline, z up. A bounce on a line is in.

**Homography.** H maps court (x, y, 1) to pixels. It starts from the normalised direct linear transform and is
refined to minimise the pixel reprojection error. The click error is sigma = sqrt(sum r^2 / (2n - 8)) with 6 or more
corners (else ASSUMED 1.5 px), and the leave-one-out error maps each corner through a fit that never saw it.

**Landing and its uncertainty.** landing = H^-1 (clicked pixel). Its covariance adds three parts:

    cov = cov_H (the clicks jittered by sigma, 300 seeded refits)
        + s_click^2 J J^T             (J: metres per pixel at the bounce; s_click ASSUMED 2 px)
        + (v / (fps sqrt 12))^2 d d^T (frame timing along the flight d; v ASSUMED 25 m/s)

The frame-timing part assumes the click is on the ground, where the ball meets the court, within half a frame of
travel. It does not cover a click on the ball in the air or on its centre: H is the ground's mapping, so a ball at
height z maps beyond its true spot by about z x (distance to the camera) / (camera height), about 7 z for the
planned phone. That error is one-way (long), not zero-mean.

**The camera and the body.** With square pixels and the principal point at the centre (ASSUMED), H gives the camera
(Zhang 2000): K^-1 H = s [r1 r2 t], and r1 . r2 = 0, |r1| = |r2| are linear in 1/f^2. A body or ball pixel is placed
where its ray crosses the vertical plane through the server's feet (MediaPipe heels and toes through H).

**The six swing measures (named before any session).** toss_side_m (toss apex sideways from the middle of the feet,
+ towards the hitting arm), toss_height_m, contact_height_m (the hitting wrist at the contact frame), peak_arm_speed_dps
(the watch's fastest turn from 150 ms before to 100 ms after the knock), toss_to_impact_s (tossing hand's highest
point to the impact), shock_g (the watch's peak |a| within 30 ms of the knock).

**Miss finder.** d = (mean in - mean missed) / pooled SD, with a seeded bootstrap 95% interval (2000 resamples). Net
and out both count as missed. Detectable d = (z_0.975 + z_0.8) sqrt(1/n_in + 1/n_missed). The pass rule reads the
unrounded d (the table shows it to 3 decimals, so 0.4996 shows as 0.5 and still fails).

## 6. What each number in the table means

| column | meaning | label |
|---|---|---|
| landing_x_m, landing_y_m | the bounce in court metres | MEASURED |
| landing_side_m, landing_depth_m | the same in the box: from the centre line (+ wide), beyond the net | MEASURED |
| landing_sd_x_m, landing_sd_y_m | one-sigma uncertainty along x and y (with ASSUMED parts) | MEASURED |
| landing_unc_m | their root sum of squares | MEASURED |
| in_out | in or out from the landing; net from your call | MEASURED |
| call_agrees, close_call | agrees with your call; within 2 sigma of a line | MEASURED |
| dist_to_target_m | landing to the called target's spot (the spot is ASSUMED, see below) | MEASURED |
| the six measures | section 5 | MEASURED |
| ball_speed_proxy_mps | feet to bounce over contact to bounce: a flight average; needs pose | MEASURED |
| sync_unc_ms | how far the watch-to-video clock could be off at that serve | MEASURED |

On a mock session every MEASURED above reads MOCK. Target spots (ASSUMED): wide is 0.5 m inside the singles line, T
0.5 m from the centre line, body the middle of the box across, all 1.0 m inside the service line (change with
`--target-wide`, `--target-t`, or give each target a zone with `--targets`: its middle becomes the spot).
An empty cell always has its reason in the row's `missing`. Targets, types and calls are as you called them.
ball_speed_proxy_mps is a flight average, not the speed off the racket, and is left empty without pose (the
server's feet are then unknown; it never uses the ASSUMED server spot).

## 7. The checks (`python -m serve.validate --synthetic`, 36 checks, 0 failed, about 30 s on one thread)

Two MOCK bounce clickers appear below. "Model" clicks are drawn from exactly the error model the table states (a
2 px click, the ground point within half a frame of travel at 25 m/s): the world in which landing_unc_m should be
honest. "Nearest" clicks are the bottom of the ball on the frame nearest the bounce, in the air, which is what a
hurried 60 fps click does; they land long.

| id | check | value | bar | verdict |
|---|---|---|---|---|
| H1 | exact clicks: worst court error over 400 points in view | 0.0 m | < 0.01 m | PASS (MOCK) |
| H2 | camera from the homography: focal length error | 0.0 | < 1% | PASS (MOCK) |
| H3 | camera from the homography: lens position error | 0.0 m | < 0.05 m | PASS (MOCK) |
| H4 | far deuce box, planned setup: depth per pixel | 0.0559 m | none (doc: 4 to 6 cm) | REPORT (PREDICTED) |
| H5 | the same: side per pixel | 0.0111 m | none | REPORT (PREDICTED) |
| H6 | landing depth SD, 4K60 / 4K120 / 1080p240 | 0.164 / 0.127 / 0.116 m | none | REPORT (PREDICTED) |
| W1 | watch clock from contact frames: worst error at the middle, seeds 0 to 7 | 0.74 ms | < 5 ms | PASS (MOCK) |
| W1s | the same per seed | 0.50, 0.59, 0.00, 0.23, 0.23, 0.74, 0.39, 0.33 ms | none | REPORT (MOCK) |
| W2 | racket knocks found on the watch | 80 of 80 | all | PASS (MOCK) |
| L1 | true landing inside the 95% ellipse, model clicks (622 landings, seeds 0 to 7) | 0.955 | >= 0.90 | PASS (MOCK) |
| L1b | the same: mean Mahalanobis^2 (honest: 2) | 1.989 | 1.5 to 2.67 | PASS (MOCK) |
| L1n | nearest clicks: share in the 95% ellipse / mean Mahalanobis^2 | 0.913 / 2.355 | none | REPORT (MOCK) |
| L2, L2n | median landing error, 4K60: model / nearest clicks | 0.134 / 0.155 m | none | REPORT (PREDICTED) |
| L4 | mean depth error, 4K60, nearest clicks (+ = long) | +0.14 m | none | REPORT (PREDICTED) |
| S | median error: toss side, toss height, contact height | -0.013, -0.023, 0.018 m | under 0.05 m | PASS (MOCK) |
| S | peak arm speed (relative), toss to impact | -0.0021, 0.0018 s | 3%, 0.02 s | PASS (MOCK) |
| S | shock (100 Hz sampling) | -1.96 g | none | REPORT (MOCK) |
| L3, L3n | sessions with 18 of 20 within 20 cm, 4K60: model / nearest clicks | 0.0 / 0.0 | none | REPORT (PREDICTED) |
| L3-120, L3n-120 | the same at 4K120 | 0.2 / 0.25 | none | REPORT (PREDICTED) |
| M1 | 1500 MOCK first serves: planted measure's d | -0.6 | d < -0.3, upper end < 0 | PASS (MOCK) |
| M2 | the same: largest unrelated abs(d) | 0.072 | < 0.2 | PASS (MOCK) |
| M3 | pass rule on fixed inputs | PASS, FAIL, FAIL, REPORT | the same | PASS |
| M4 | detectable d, 80 serves at 60% in | 0.639 | none (doc estimate about 0.65) | REPORT (PREDICTED) |
| M5 | two MOCK days of 80 first serves: planted link passes | 0.3 | none | REPORT (PREDICTED) |
| M6 | the same: an unrelated measure passes | 0.002 | none | REPORT (PREDICTED) |
| P1, P2 | label page round trip with request guards (MOCK frames); static checks | 9 of 9; 0 | all; 0 | PASS (MOCK) |
| G1 | writes refused: data/raw, data/processed/trials, an existing file | 3 of 3 | all | PASS |

W1 tests the clock fit, not the MOCK's own definitions: the MOCK impact is where the knock's rising edge crosses
half its height, which is how `sync.watch` times a knock. (Before that fix most of W1's 4.45 ms was the MOCK starting
its knock half a rise early, and seed 0 failed at 5.10 ms.) L1b is the upper side L1 lacked: a landing_unc_m 1.3 x
too large gives a mean Mahalanobis^2 of about 1.2 and fails it.

Three things matter most before court day.

- L3: at 4K60 no MOCK session meets the 18-of-20 bar, even with clicks exactly as good as the table assumes (the
  ball moves about 40 cm between frames, so the 20 cm tolerance is about one landing SD, H6). At 4K120 about a
  fifth of sessions meet it. The bar is unchanged and stays pre-registered; if the phone can, film at 4K 120 fps,
  and click where the ball meets the court between frames, which may beat the table's half-frame assumption.
- L4: clicking the ball on the nearest frame puts the landing 14 cm long on average (20 to 40 cm half a frame
  either side of the bounce). On the MOCK session that `python -m serve mock --run` makes (nearest clicks), the
  landing check reads 10 of 20 within 20 cm, mean depth error +0.195 m: FAIL, and its reading names the cause.
- M5: on 80-serve days the planted link's per-day d averages about -0.52 (M1's -0.6 is on 1500 serves); it passes
  the two-day rule only 30% of the time; false alarms are rare (0.2%). A FAIL on court is weak evidence of no link.

## 8. The pre-registered test on court data (report only)

- Hypothesis: among the six swing measures, at least one differs between serves that go in and serves that miss,
  the same way on two days a week apart.
- Metric: d (section 5), per measure, per day, all serves with an outcome.
- Pass bar (in code, `serve/reports.py`, D_BAR = 0.5): a measure separates only if abs(d) >= 0.5 on both days with the
  same sign, judged on the unrounded d. One session gives REPORT only.
- Falsified (for that measure) if abs(d) < 0.5 on either day or the signs differ. A day with no d (fewer than 3
  serves in, or fewer than 3 missed, with that measure) counts as FAIL.
- Landing check bar (LANDING_BAR): at least 18 of 20 damp-ball landings within 20 cm of the tape. Beside it,
  REPORT only: the tape marks inside the 95% ellipse and the mean Mahalanobis^2 (about 2 when landing_unc_m is
  honest).
- Commands, after both days are labelled (LOG is the label page's `.jsonl`, SYNC the `sync.json` from
  `python -m sync.run`, TABLE the `table.json` each table run writes):

```
python -m serve table --labels LOG1 --clip CLIP1 --pose-model MODEL --watch WATCH1 --sync SYNC1
```
```
python -m serve table --labels LOG2 --clip CLIP2 --pose-model MODEL --watch WATCH2 --sync SYNC2
```
```
python -m serve report --table TABLE1 --table TABLE2
```
```
python -m serve check --table TABLE1 --tape TAPE1.csv
```

Beside the rule, REPORT only: the same d with each measure centred within its serve type, because the flat-out block
changes both the swing and the miss rate (on the MOCK session the pooled arm-speed d is about -0.9 from that alone).
I recommend pre-registering one of the two before day 1; the code applies the rule to the pooled d, as specified.

## 9. Limits, most serious first

1. Nothing is tested on a court yet. Every number above is MOCK or PREDICTED.
2. Frame timing at 60 fps. On any frame but the bounce frame the ball is in the air, and the ground homography maps
   a ball in the air LONG, by about 7 x its height: 20 to 40 cm half a frame either side of the bounce, 14 cm on
   average (L4), and about 26 cm for the ball's centre at the bounce. This error is one-way, not zero-mean, and
   landing_unc_m does not cover it: it assumes a click where the ball meets the court. So a steady POSITIVE depth
   error in the landing check points first at airborne or centre clicks, not at the calibration. Even clicks as
   good as the table assumes miss the 18-of-20 bar at 4K60 (L3); 4K120 helps (L3-120).
3. Power: 80 serves see d of about 0.64 at best; the two-day rule misses a real link most of the time (M5).
4. One camera behind the server sees side-to-side and height well, but not depth: the toss and the wrist are taken
   to lie in the plane through the feet (a few cm of error, S checks). No toss in front of or behind that plane.
5. Spin is never an rpm figure: one camera and a watch cannot measure it.
6. Shock from a Series 4 at about 100 Hz is coarse: a short knock falls between samples, so it reads low (MOCK -1.4 g
   median) and is flat at the sensor's range when it saturates (flagged). Peak arm speed is a lower bound too.
7. The camera recovery assumes square pixels and the principal point at the centre; check the recovered height
   against a tape measure.
8. The watch clock needs claps (`sync.run`) or 3 or more contact clicks; video and sound are taken to start together.
9. Not built: the iPad view, automatic bounce detection, the ad side's session plan, a spin estimate, and any link
   from this table into the coach (by design).

## 10. Target mode: a zone per block (report only)

A block is the serves you call one target for, as the label page tags them: w wide, t T, y body. Before the block
you pick a zone in the service box on `/ghost/target/serve` (Wide, Body and T presets for either box, or tap
anywhere; a full-screen "Aim here" view keeps the screen on while you serve) and paste its snippet into the
session's `session.yaml`:

    targets:
      wide:
        side: deuce          # the box you serve into; one side a session, the label page's side
        from_centre_m: 3.60  # the zone's middle, from the centre line towards the sideline
        from_net_m: 5.40     # the zone's middle, beyond the net (the service line is at 6.40)
        half_width_m: 0.50   # optional, default 0.50 (Ghost's standard zone, ASSUMED)
        half_depth_m: 0.75   # optional, default 0.75

`python -m serve targets session.yaml --labels LOG` says each zone in words, how many serves you called for it, and
refuses a zone in the wrong box. `python -m serve table ... --targets session.yaml` writes the zones into the
table (`assumed.target_zones`); a zone is cut off at the box's lines, so a serve in the zone is always in.
Every zone number is ASSUMED: set by you, not measured.

**Judging (serve/zone.py).** Along each axis of the zone the margin is the distance inside its nearer edge. A serve
is in the zone when both margins are at least 2 of the landing's own SDs along that axis (the table's close-call
width); it misses when either is at least 2 SDs outside, and says which way: long, short, wide, too far in, into
the wrong box (past the centre line), or into the net (a serve called net is a miss). Anything else is too close to
call and is never counted in. A serve with no bounce marked is not judged.

**The report.** For each block: a small map of the box (cyan zone, an orange dot per bounce, hollow when too close
to call), "N of M in the zone", where the misses went, and what the in-zone serves did differently from the misses
on the six swing measures, with target mode's statistics (`targetmode.stats`: Cohen's d, a permutation p,
Bonferroni, a held-out check) and at least 8 in the zone and 8 misses; below that it says there aren't enough serves
and gives the minimum. Then the most reliable target, with Fisher's exact test saying whether the gap to the next is
bigger than chance. The sentences that read the numbers are tagged Ghost's coaching text; every number on the page is
checked against the report's ledger before it is written.

**Limits.** The depth SD is the landing's widest (frame timing at 60 fps), so a zone needs to be deep for many
serves to be clearly in: near the zone's front and back edges most serves are too close to call, and a 1.5 m deep
zone has a much smaller part where a serve counts as in. An airborne click lands long, which no SD covers: a run of
long misses wants a damp-ball check first. The MOCK target session (`python -m serve mock --targets --run`) is made
up, and so is everything it reports.

---

# Part 2: which body numbers one phone can read in a serve (22 December 2026)

A separate question from the table above, about the body check (`app/swing`), not `services/serve`. **This section was
written and committed before any body number was worked out.** What had been seen by then: how the clips were filmed (two
people), the literature below, and in the lab data only the marker ranges, the lengths between markers and the racket
markers' speeds.

## B1. Footage, and its limits

- **THETIS**: 55 people, flat, kick and slice, three of each, 640x480 at 17 to 19 pictures a second, from the front, no
  ball. Research only: nothing from it may set a shipped limit. One picture is about 56 ms.
- **Bath lab markers** (CC BY 4.0, DOI 10.15125/BATH-01454): 42 files (not 22), 75 markers, 301 pictures each. The lengths
  between markers are the same to a few mm in all 42, so it is **one player**. Two files (86, 95) end before the
  hit and are left out: 40 serves. No ball in it, so contact means the racket head's own sudden slowing near its top speed.
- **Held out:** THETIS people with even numbers (27 of 55) are not looked at until every method is frozen. Method choices use
  odd people only. The verdict comes from the held-out people. With one lab player nobody can be held out there.

## B2. What is read

The playing hand is the one that goes fastest high up. The front leg is the other side's leg (true of nearly every
serve), so nothing depends on which way the ball went.

| Id | Number | When |
|---|---|---|
| knee | Front knee bend, as the camera sees it, only where thigh and shin lie within 30° of the picture's plane | trophy |
| lean | Hips-to-shoulders line from upright, signed | trophy |
| toss | Tossing arm: shoulder to wrist, degrees above level | trophy |
| tossFor | How long the tossing wrist stays above the shoulder before contact, ms | up to contact |
| elbow | Hitting elbow bend, both parts within 30° of the plane | trophy |
| height | Hitting wrist above the feet's standing line, over nose-to-ankle height standing | contact |
| stretch | Straight line front ankle to hitting wrist, over the summed lengths of the parts between | contact |
| time | Trophy to contact, ms | both |
| feet | How much nearer together the ankles are at trophy than at the start, over leg length | start, trophy |
| across (extra) | Hitting wrist sideways from the front ankle, over nose-to-ankle height | contact |
| leanHit (extra) | lean, at contact | contact |

The two extras were added because the literature says flat and kick differ there.

## B3. The bars

A number **passes only if every row holds from one and the same phone position**. A number that passes on geometry alone,
from a position no video here was filmed from, is "not proven", never a pass.

| Gate | Bar |
|---|---|
| 1. Trophy found | Lab: middle error 50 ms or less, 9 in 10 within 100 ms. My eye on stills: 8 in 10 within 2 pictures |
| 2. Contact found | Lab: middle error 20 ms or less, 9 in 10 within 40 ms, at 30 pictures a second. My eye: 8 in 10 within 1 picture, 95% within 2 |
| 3. Read | On at least 70% of held-out serves, and 60% of the beginners' and of the experts' |
| 4. Two trackers (heavy, full), same serve | 9 in 10 within the floor below, middle case within a third of it |
| 5. The person shows | Share of the spread that is the person rather than the serve (ICC) 0.5 or more |
| 6. Geometry (lab, perfect tracker) at the position, aimed up to 10° off | Picture number against the true one, once the steady offset is taken off: 9 in 10 within half the floor. A true change moves it by 0.7 to 1.3 times as much |
| 7. False changes | The product's whole rule calls one in 1% of same-player pairs or fewer for the number, and in 2% or fewer for all shipped numbers together, at 6, 8 and 12 a side |
| 8. True changes | A made change of 1.5 floors, put into the bodies' joints, called in 80% of pairs with 12 a side |

Floors, set here from physics and the product's own rule and not from THETIS: angles 10° (the product's); height, across,
stretch and feet 0.05 (about 8 cm on an adult); time and tossFor 100 ms (three pictures at 30 a second). A floor that fails
gate 4 or 7 isn't raised until it passes: the number fails.

## B4. Expected flat against kick, before looking

From Reid, Elliott and Alderson 2007 ([PMC2658985](https://pmc.ncbi.nlm.nih.gov/articles/PMC2658985), 12 high-performance men),
Connolly and others 2021 ([PMC7801574](https://pmc.ncbi.nlm.nih.gov/articles/PMC7801574)) and Mourtzios's figures in the
2024 review ([PMC11260724](https://pmc.ncbi.nlm.nih.gov/articles/PMC11260724/)). In a kick:

- **height** lower (racket contact 1.52 against 1.56 of body height).
- **across** further to the tossing-arm side (44 cm against 25 cm left of the front toe, males).
- **leanHit** less tilted to the tossing-arm side (33° against 42°).
- **knee** more bent (66° against 59°).
- **lean** at trophy: no difference expected (31° both). Nothing is expected of the rest.

A number shows the difference if the held-out people go the expected way more often than a coin would (sign test under
0.05) and at least two in three of them do. Nobody hit a ball in THETIS, so a miss here is weak evidence against a number,
and this is reported, not a gate.

## B5. Results (22 December 2026; held-out people run once, with every method frozen)

**No number passes every bar, so none goes into the product.** Gate 2, the moment of contact checked by eye, fails for all
of them on this footage. It has only 17 to 18 pictures a second and nobody hits a ball.

| Gate | Result |
|---|---|
| 1. Trophy | Lab: passes from all sides (lowest hips: 6 to 17 ms off in the middle, 9 in 10 within 33). By eye: 3 of 7 within 2 pictures. **Fails.** |
| 2. Contact (the hitting hand's highest point) | Lab at 30 a second: middle error 17 ms on hits with a sharp racket slowing and 23 ms on the rest (bar 20), 9 in 10 within 35. By eye: 8 of 16 within 1 picture, 13 of 16 within 2. **Fails.** The hand's fastest moment is far worse (68 to 79 ms). |

The other gates, on 27 held-out people (162 serves), filmed from the front. Bold = misses its bar.

| Number | Read (beginners, experts) | Two trackers, middle / 9 in 10 | Person shows (ICC) | Lab geometry, front and behind | False changes at 6, 8, 12 a side | Change of 1.5 floors caught |
|---|---|---|---|---|---|---|
| height | 96% (100, 92) | 0.016 / 0.050 | 0.92 | passes both | 0.6, 0.4, 0.05% | 93% |
| leanHit | 99% (100, 99) | 0.7 / 2.0° | 0.86 | **front 6°, behind just over 5°** (bar 5); passes at 45°, 225°, 270° | 0% | 100% |
| stretch | 86% (97, 74) | 0.004 / 0.013 | 0.69 | passes both, no change made | 0% | not made |
| across | 87% (97, 75) | 0.010 / 0.043 | 0.79 | **fails** | **1.9, 2.2**, 0.45% | **77%** |
| lean | **46%** (23, 75) | 0.8 / 1.8° | 1.00 | passes from everywhere | 0% | 100% |
| knee | **19%** (7, 35) | 2.3 / 7.7° | 0.94 | passes both, nearly nowhere else | 0.7, 0.6, 0.4% | 94% |
| time | **51%** (24, 85) | **50 / 117 ms** | 0.74 | passes | 0.8, 0.6, 0.35% | 85% |
| toss | **40%** (18, 68) | 2.9 / **10.5°** | 0.67 | **fails** front and behind | **3.7, 3.4, 2.3%** | **25%** |
| tossFor | **47%** (23, 76) | 13 / **423 ms** | **0.47** | passes | **4.3, 5.6, 3.8%** | **not made** (a plain shift: 37%) |
| feet | **13%** | 0.025 / **0.111** | 0.84 | **fails** front and behind | too few | 95% of 15 |
| elbow | **0%** | none | none | **unreadable** | none | none |

**Moving the phone** (the lab player's serves, nothing changed): 10° round, 0.3 m higher or 1 m nearer calls no false change
in any number but `across` (12 to 45%). At 20° round `leanHit` gives 2% from the front and `feet` 14% from behind.

**Flat against kick** (weak evidence, no ball): `leanHit` goes the expected way in 20 of 27 people (p = 0.02), `across` in 18
of 21 (p = 0.001), `height` the wrong way in 19 of 27 (p = 0.05), `knee` can't be told (3 people). `across` did not show it in the
other half of the people (15 of 23), nor did `leanHit` clearly (16 of 24).

### What this means

- **Closest to usable: how high the hitting hand gets (`height`).** It passes gates 3 to 8 from the front, two of them right at the bar,
  and it reads the hand's highest point, so a small timing error matters little. By the rule above it is still not a pass.
  `leanHit` is next, once the camera's place is settled.
- **Everything at the trophy fails mostly because the trophy isn't found** in half the serves. Often there was no leg drive to
  find: these people swung without a ball, and beginners were read in 23% against 75% for experts. Real serves may do better.
- **Filming:** straight in front or straight behind is the only place where the front knee can be read at all. Behind is the place
  a player can stand a phone. The same spot must be used both times.

### Not checked

A real ball, a phone clip at 60 or more pictures a second, a serve filmed from behind (the lab geometry covers it, no
video does), the sound of a serve, hands and rackets hiding the body in the lab data, and more than one lab player.

**What would settle it:** 20 or more real serves by each of two or more people, phone on a tripod behind them at 60 or
more pictures a second, whole body and raised racket in the picture. `height` and `leanHit` are then run once against
these same bars.

## B6. Serves that went in against serves that missed (one look, no plan written first)

One lab player, 33 labelled serves from one session: 16 in, 8 net, 9 out, measured from the exact 3D body, not from video. **None
of the eleven numbers separates in from missed** (smallest p = 0.025 before allowing for eleven looks, for a front knee 1.7°
more bent on serves that went in), nor net from out. That knee also drifted through the session (rank correlation -0.60) and most
serves that went in came early, so tiredness or a changed set-up explains it as well. With 16 against 17 only large
differences can be seen. Differences of a degree or two are far below what a phone can tell in any case.
