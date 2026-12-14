# shotq: each drive judged by where the ball went (report only)

## 1. What it is

`services/shotq` treats each player as their own data set. It labels every straight forehand drive good, bad,
uncertain or unlabelled by its ball outcome alone (the front-wall point and the first floor bounce), cuts the
player's 5 best and 5 worst labelled drives from the clip into a captioned reel, and compares the player's good
shots with their bad ones on a short list of body measures. It sits after `measure.build` (the hit table, with
`measure.wall_point`'s wall points) and the bounce package (`bounces.json`, read as data, never imported), and it
is the first step towards a ghost that is "your own best shots". It is report only: nothing in the coach, the
measuring code, the model or the trial code imports it, and every output says `"report_only": true`.

## 2. How it works

### The rule (pre-registered, `shotq/rule.py`, rule id `shotq-straight-drive-v1`)

The constants were written on 13 Dec 2026 from squash court geometry and coaching, before any real outcome was
scored. Disclosure: while choosing which of two cloud-built hit tables had wall points, the builder saw the real
clip's `wall_y_m` column (0.54 to 0.80 m) before writing the constants; no constant was set from or changed after
that, and the target comes from session.yaml, not from the data. One change was made after the first MOCK run and
before any real scoring: the tightness margin first also required `bounce_x_m >= 0` as a margin, which wrongly made a
ball hugging the side wall "unsure"; it is now `TIGHT_X_M - max(bounce_x_m, 0)`. No other constant has changed.
After the independent review (13 Dec, before any further real scoring) one declared variant was added for wall points
labelled PREDICTED: its map error is an ASSUMED 0.10 m instead of 0.03 m, under its own rule id
`shotq-straight-drive-v1+predicted-wall-map-0.10` (on every such shot, and as `v1+predicted-wall-map-0.10` on its
caption).

| Component | Margin m (metres, positive = inside the good region) | Uncertainty u |
|---|---|---|
| height | min(0.50 - abs(wall_y - target_y), wall_y - (0.48 + 0.15)) | sqrt(wall_unc_m^2 + 0.03^2); 0.10 for a PREDICTED wall |
| aim | 0.40 - abs(wall_x - target_x) | the same |
| tight (full rule) | 0.70 - max(bounce_x, 0) | unc_x_m from bounces.json |
| length (full rule) | min(bounce_y - (5.44 + 0.60), 9.75 - bounce_y) | unc_y_m from bounces.json |

The target is session.yaml's `target` (default the service line, 1.78 m high, 0.80 m from the forehand side wall,
then labelled ASSUMED). 0.48 m is the top of the tin, 5.44 m the short line and 9.75 m the court's length
(`physics/ball.py`). 0.03 m is an ASSUMED wall-map error, added because `wall_unc_m` leaves the map's own error out;
a map that is not a person's clicks is worse (the 11 Dec stand-in's own error was 1 to 9 cm across), so a PREDICTED
wall point uses 0.10 m (ASSUMED). `bounce_x_m` and `wall_x_m` are measured from the forehand side wall,
`bounce_y_m` from the front wall.

Each component is **pass** when m >= u, **fail** when m <= -u, and **unsure** in between. A shot is **good** when
every component passes, **bad** when any fails, **uncertain** otherwise, and **unlabelled** (with the reason) when
an input the rule needs is missing. An uncertainty that is not usable counts as missing: a wall point whose
`wall_unc_m` is negative or not a number, or a bounce whose `unc_x_m` or `unc_y_m` is zero, negative or not a number,
is unlabelled with that reason (before the review such a bounce could pass). A missing input never gives a label,
good or bad: under the full rule a hit with a certain wall failure but no bounce is unlabelled, so that hits whose
bounce was out of view are not judged by a different rule from the rest.

Two forms, chosen by the inputs and never by the results: `full` (height, aim, tight, length) when `--bounces` is
given, `wall` (height, aim) otherwise. The score that ranks shots for the reel is the worst component's margin over
its tolerance (0.50, 0.40, 0.70, and 1.0 m for length): 1 is dead on target, 0 on an edge, negative outside.

Pace (`speed_launch_mps`, `flight_time_s`) is reported beside each label with its own label and never scored: on a
stock phone clip the speed leans on the taped hitting spot and the target, so a row whose flags say "taped hitting
spot" or "assumes" gives PREDICTED pace (every real row today). Spin is not used.

### Labels

A shot's label is the worst of its inputs' labels (MOCK, then PREDICTED, then MEASURED).

- Session match: the hit table's `session` values must be exactly the session folder's (session.yaml's
  `session`, else the folder's name), or shotq exits 2. The session name must be a plain folder name.
- Mock: every label is MOCK when session.yaml says `mock: true`, a MOCK summary.json sits beside the hit table, any
  drive row's `flags` contain "MOCK", or bounces.json is labelled MOCK.
- Wall point: **PREDICTED by default.** shotq cannot verify that a person clicked pilot_eye.yaml's wall points, so
  MEASURED needs all of: `src_wall_point` `auto` or `hand`; the user's statement `--wall-hand-clicked` (a person
  clicked this session's `wall_px`); a `wall_px` block in the session's own pilot_eye.yaml that maps the wall for the
  hit's phone spot (`measure.fixes.wall_map`); and no machine named in that block's (or `wall_px`'s) `source`,
  `clicked_by` or `note`, nor in any comment line of the file. The machine words are bounce's (autocal, agent,
  Claude, suggest, mock, synthetic, auto, predicted, script, machine) plus fit, code, scratch, stand-in, estimate
  and "not hand"; the check is deliberately broad, since a false match only costs a PREDICTED label with its reason
  in `labels_how`. `--wall-predicted` forces PREDICTED whatever else is given. Before the review a stand-in map
  fitted by code (its header says "NOT hand clicks") gave 20 MEASURED wall points; it now gives PREDICTED, with and
  without `--wall-hand-clicked`.
- Bounce: the worst of the hit's label in bounces.json, the file's label, and the floor map's. The floor map counts
  as MEASURED only when `floor_map.source` is "clicks", `floor_map.label` is "clicked floor map" (bounce's
  `floor.MEASURED_OK`) and `floor_map.provenance`'s `source` and `clicked_by` name no machine; a missing floor_map is
  PREDICTED. Unknown extra keys are ignored. `labels_how` records bounce's uncertainty convention (`what`, "unc =
  2.5 sd per axis") and whether it was found.
- Body measures: MEASURED as the hit table's measuring code wrote them (MOCK for a mock session). The contrast
  carries the outcome labels' worst label.
- Under `--rule wall` bounces.json's times and pixels are not used, so a reel never draws a bounce whose label is not
  in the shot's label.

### The reel (`shotq/reel.py`)

Best = the good shots with the highest score, worst = the bad shots with the lowest; uncertain and unlabelled shots
never appear. Each cut runs from 0.40 s before contact to 0.35 s after the later of the wall sound and the bounce
(at most 2.0 s), from frames decoded in order from the start of the clip (as `measure.wall_point` does) on the
clip's own frame clock (`measure.pilot.default_frame_clock`), slowed to at most 4 times at 30 frames a second, at
960 pixels wide. A panel under every frame gives the verdict, score, front-wall and bounce numbers and the pace in
orange (#FF8A3D, what the player did), the label and "report only"; the found bounce is ringed in orange around its
frame. The wall line prints the uncertainty the rule used (map error included), marks an ASSUMED target, and the last
line names the rule (v1 or v1+predicted-wall-map-0.10). Files: one mp4 per cut, `reel.mp4` (a title card, the best
cuts, a title card, the worst cuts) and `reel.json`, which counts the frames written and dropped per cut and in the
reel (`frames_dropped_total`: a frame the decoder could not give, or one of another size, is dropped and counted).
opencv writes mp4v here (avc1 and H264 are not available to its writer in this environment).

### The contrast (`shotq/contrast.py`)

Pre-registered measures: `elbow_deg`, `shoulder_turn_deg`, `stance_deg`, `contact_height_m`,
`hand_vs_front_foot_m`, `peak_rot_dps`, `forearm_roll_deg`. For each with at least 8 values in each group:

    d = (mean_good - mean_bad) / s_p,   s_p^2 = ((n_g - 1) s_g^2 + (n_b - 1) s_b^2) / (n_g + n_b - 2)

A measure **separates** only when (after the review) its within-block permutation p is at most 0.05 / m
(Bonferroni over the m measures tested) and the held-out stability check passes. The permutation test shuffles the
good/bad labels within each block (2000 shuffles, seeded), two-sided on |d|, with p = (1 + #{|d_perm| >= |d_obs|}) /
(2000 + 1); a difference carried only by blocks (all good shots in one block) gives p = 1. The percentile bootstrap
interval at 1 - 0.05 / m (2000 resamples, each group resampled within itself) is still printed, for reading only:
the review found it ran at about twice its nominal false rate. Held-out stability check: the session's blocks when at
least 3 hold both groups, else 3 runs of hits in time order; each is held out in turn, d is worked out on the rest
and on it, and at least 2/3 of at least two counted folds must give the held-out d the training d's sign. It is a
stability check on the same data, not out-of-sample confirmation. The smallest detectable effect is

    d_detect = (z_(1 - 0.05 / 2m) + z_0.8) * sqrt(1 / n_good + 1 / n_bad)

which is the "about 16 / d^2 shots per group" rule at one measure (d = 1.0 needs 16 per group, d = 0.5 needs 63).
Confounders are shown and never adjusted away: place in the session, minutes since warm-up, the session's ball
temperature (one value per session, so it cannot split good from bad within one), the good and bad counts per
block, and d after removing each block's mean. A gap of d >= 0.5 in time order or minutes raises a warning.

## 3. The checks

`python -m shotq.validate --synthetic` (MOCK, about 35 s on one thread). Bars written into `validate.py` before the
first run and not changed; one bar (C2b) was added after the review and is labelled so. MOCK sessions: 150 shots
in 5 blocks; outcomes and noise as in `shotq/mock.py` (noise at the stated uncertainty: sd = wall_unc_m / 2, bounce
unc / 2.5, plus one shared wall-map error per session); planted link d = 1.0 between the truly good and truly bad
shots (truth = the rule with no uncertainty) on `shoulder_turn_deg`. Seeds 0, 1 and 2 use disjoint sessions. Seeds 1
and 2 were run before the review fixes; after
them seed 0 was run once. Its label, reel and V1 rows came out the same as before, so the seed 1 and 2 values of
those rows stand; the contrast rows (C1, C2, C2b, C3) are seed 0 with the permutation test, and the bootstrap values
before the review are kept beside them.

| Check | What | Bar | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|
| L1 | good/bad labels the noise-free truth calls the other way | <= 0.05 | PASS 0.0004 | PASS 0.0004 | PASS 0.0002 |
| L2 | one truth measured twice, certain both times, opposite labels | <= 0.02 | PASS 0.0 | PASS 0.0 | PASS 0.0 |
| L3 | share called uncertain rises with the real noise (x0.5, x1, x2) | strictly rising | **FAIL** 0.150, 0.154, 0.149 | **FAIL** 0.154, 0.153, 0.151 | **FAIL** 0.152, 0.153, 0.152 |
| L4 | every label from a MOCK session is MOCK | True | PASS | PASS | PASS |
| C1 | planted d = 1.0: "separates" with the right sign, share of 200 sessions | >= 0.80 | PASS 0.87 (bootstrap: 0.905) | (bootstrap: 0.905) | (bootstrap: 0.895) |
| C2 | no link: false "separates", worst measure, share of 200 sessions | <= 0.05 | PASS 0.01 (bootstrap: 0.025) | (bootstrap: 0.03) | (bootstrap: 0.025) |
| C2b | no link: any of the 7 measures falsely "separates" (family-wise); bar added after review, not pre-registered | <= 0.05 | PASS 0.025 (bootstrap: 0.095) | (bootstrap: 0.105) | (bootstrap: 0.10) |
| R1 | reel's 5 best all truly good and 5 worst all truly bad, share of 100 sessions | >= 0.95 | PASS 1.0 | PASS 1.0 | PASS 1.0 |
| R2a | reel's best 5 shared with the true best 5, mean | >= 3.0 | PASS 4.37 | PASS 4.22 | PASS 4.37 |
| R2b | reel's worst 5 shared with the true worst 5, mean | >= 3.0 | PASS 4.64 | PASS 4.6 | PASS 4.51 |
| V1 | MOCK clip whose frames carry their number: every cut starts and ends on its planned frame; reel = title cards + cuts | exact | PASS 10 of 10 | PASS | PASS |

REPORT rows (no bar), seed 0 (seeds 1 and 2 in brackets):

- L3b: wrong good/bad share when the real noise is twice the stated uncertainty: 0.0114.
- L5: opposite certain labels on re-measurement at twice the stated noise: 0.0059.
- L3c: share called uncertain when the stated uncertainty, and the noise with it, is x0.5, x1, x2: 0.094, 0.154,
  0.264 (0.094, 0.153, 0.273; 0.096, 0.153, 0.266). Added after the first run as a PASS/FAIL row, now REPORT: it
  scales the stated uncertainty itself, so a rise is all but guaranteed (near-tautological) and is not evidence.
- C1b: median good and bad shots labelled out of 150: 20 and 81; median detectable d at Bonferroni and 80% power:
  0.907 (0.901, 0.905). Most shots are bad because a good shot must pass four components.
- C3: a warming ball (length rises with minutes) and a tiring body (every measure drifts 0.6 sd over the session),
  no direct link: share of sessions with any "separates" 0.05 with the permutation test (bootstrap before the review:
  0.13, seeds 1 and 2: 0.06, 0.13); share with a confounder warning 0.11 (0.07, 0.13).

What failed and why. **L3 fails on every seed.** It asked the uncertain share to rise with the real noise while the
stated uncertainty stays fixed, but the rule only ever sees the stated uncertainty, and the outcomes' spread (tens of
centimetres) dwarfs the noise (a few centimetres), so the share barely moves. The check was mis-specified; it stays
as written and FAILs (seed 0 again after the review: 0.150, 0.154, 0.149). L3c and L5 were added after the first run
to show what L3 meant; they are not pre-registered, and L3c is near-tautological (above). The honest reading of L3
and L3b together: when the stated uncertainty is too small, the rule cannot know, and wrong labels rise (0.0004 to
0.0114 at twice the noise). The upstream evidence says the stated uncertainties are too small (limit 6), so L3b's
1% is the realistic figure, not L1's 0.04%.

The contrast before and after the review. With the bootstrap interval deciding, a measure falsely separated in
0.095 to 0.105 of null sessions (C2b, family-wise), about twice the nominal 0.05, and the held-out check added almost
nothing. With the within-block permutation test deciding, seed 0 gives 0.025 family-wise and 0.01 for the worst
measure, at a cost in power (C1 0.905 to 0.87, still above its pre-registered 0.80).

Unit tests: 74 in `services/shotq/tests` (about 10 s on one thread), including fast versions of L1 to L4, C1,
C2, C2b, R1, R2 and V1, the guards and the exit codes, and `test_review_fixes.py`: one or more regression tests for
each finding of the review that was reproduced.

## 4. Pre-registered test on court data (report only)

- Hypothesis: within one player, at least one pre-registered body measure separates their good drives from their
  bad drives, and the difference is the same sign in a second session.
- Data: two sessions of at least 150 straight forehand drives each, filmed with a hand-clicked wall map (and a
  clicked floor map with the camera placed to see the 5 to 9 m bounce zone), body measures in the hit table, and a
  fresh `--out` for each.
- Metric: in session 1, the measures whose verdict is "separates"; in session 2, the sign of d for those measures.
- Pass bar: at least one measure separates in session 1, and every measure that separated has d of the same sign in
  session 2 with its within-block permutation p at most 0.05 / m or, failing that, at least 2/3 held-out agreement.
  (Changed with the review, before any court data: it read "interval at 1 - 0.05 / m excluding 0".)
- Falsified by: no measure separating in either session at the detectable d the report prints (then the player's
  own good and bad shots are not told apart by these measures at this sample size), or a sign flip in session 2.
- Commands (from `services/`), once per session, with `--wall-hand-clicked` added only when a person clicked the
  session's wall points:

      python -m shotq label    --session ../data/raw/sessions/<s> --hits ../data/processed/sessions/<s>/hits.parquet \
          --bounces <bounce out>/bounces.json --out ../data/processed/frontier/shotq/<s>
      python -m shotq contrast --session ../data/raw/sessions/<s> --hits ../data/processed/sessions/<s>/hits.parquet \
          --bounces <bounce out>/bounces.json --out ../data/processed/frontier/shotq/<s>
      python -m shotq reel     --session ../data/raw/sessions/<s> --hits ../data/processed/sessions/<s>/hits.parquet \
          --bounces <bounce out>/bounces.json --out ../data/processed/frontier/shotq/<s>

  This is report only. A "separates" is a lead for a court test of a change, never a cause and never a coaching
  instruction. Nothing it writes feeds results.json, the coach, the model or the trials.

### First look: aryan's 11 Dec clip (PREDICTED, report only, not the test above)

`2026-12-11-data1-back` (IMG_2557.MOV, 60 fps, 22 hits, distances in session.yaml are estimates) with the
cloud-built hit table whose wall points come from a stand-in wall map fitted by code (the session has no
pilot_eye.yaml, so the wall points are PREDICTED by default) and bounce's fixed run on the clip (run4: 10 of 22
bounces found; file label PREDICTED; floor_map source "clicks" but label PREDICTED, provenance an agent's reading
by eye). Rerun after the review fixes, outputs under /tmp only; the good/bad counts did not change with the 0.10 m
map error.

- Full rule: 10 bad, 12 unlabelled (11 "ball lost before a bounce", one of them with no wall point as well, and 1
  with no wall point only). Every labelled shot fails height (front wall 0.54 to 0.80 m against a 1.78 m target) and
  length (bounces 2.29 to 3.66 m from the front wall).
- Wall rule: 20 bad (all "height: low"; 10 also not passing aim, 4 failing and 6 unsure, against 8 with the 3 cm
  map error before the review), 2 unlabelled (no wall point).
- Contrast: not enough data (no good shot; the table has no body measures), exit 3.
- Reel: 0 best ("No best drives to show"), 5 worst (hits 018, 002, 006, 022, 019), 66 to 73 frames each at 2 times
  slow, no frame dropped (350 written). Frames checked by eye in the first run: each cut starts in the backswing,
  contact is about 0.4 s in, the orange ring sits on the ball at the bounce frame, and the captions match
  labels.json. The captions now read "+/-0.102 m with map error" and "rule v1+predicted-wall-map-0.10".
- Every shot and the pace are PREDICTED. `validate --real` gives the same counts (exit 0).

This clip is a feed drill hit from about 3 m from the front wall, low on the wall, with the returns gathered short;
it is not a session of length drives, so "all bad" is what the rule should say. It also shows the camera problem
(limit 1): the only bounces this camera can see are short ones, so under the full rule a shot with a visible bounce
can hardly be good.

## 5. Limits and assumptions, most serious first

1. **Selection by visibility.** A camera behind the player at waist height cannot see the 5 to 9 m bounce zone
   (bounce's own limit 1). Under the full rule only shots with a visible bounce get a label, and those are the
   short ones, so the good group is starved. Use the wall rule (no `--bounces`) for such footage, or film the
   bounce zone, before reading anything into a contrast.
2. **Small samples.** On MOCK sessions of 150 shots only about 20 come out good (a good shot must pass every
   component), so the detectable d is about 0.9: only large differences can be found in one session, as the
   16 / d^2 rule warns. Pooling sessions of the same player is the next step, with the block structure kept.
3. **Family-wise false positives: fixed in MOCK, not yet seen on court.** With the bootstrap interval deciding they
   ran at about twice nominal (C2b 0.095 to 0.105 against 0.05). The within-block permutation test now decides
   (C2b 0.025 at seed 0, a bar added after the review), at a cost in power (C1 0.87). The MOCK blocks are
   exchangeable within themselves; a real session whose good shots cluster in time within a block would need more.
4. **Confounding is shown, not removed.** With a warming ball and a tiring body and no direct link, a measure
   "separated" in 5% of MOCK sessions at seed 0 with the permutation test (6 to 13% with the bootstrap), and the
   warning fired in about 11% (C3); the two do not always coincide. Block-centred d is reported to help judge it.
5. **The rule is one coach's choice.** The tolerances (0.50 m in height, 0.40 m in aim, 0.70 m tight, 0.60 m past the
   short line) are set from coaching sense, not fitted, and are for a straight forehand drive only. A different
   drill needs a different rule with a new id.
6. **Stated uncertainties are trusted, and the evidence says they are too small.** The rule calls a shot only when
   its margin clears the stated uncertainty; if the uncertainty is understated, wrong labels rise (L3b: 1.1% at
   twice the noise, the realistic reading, against L1's 0.04% at exactly the stated noise). `wall_unc_m` leaves the
   wall map's error out; shotq adds an ASSUMED 3 cm for a hand-clicked map and an ASSUMED 10 cm for a PREDICTED one
   (the 11 Dec stand-in's own error was 1 to 9 cm across). Bounce's unc is 2.5 sd. Bounce's review (MUST
   FIX 3) found it overconfident (median abs(error) / sd 1.7 to 2.0 along the court with the map term at 0); the
   along-court part was fixed with a frame-interval floor, and the later across-court shortfall at 120 and 240 fps
   turned out to be a half-pixel offset in bounce's MOCK renderer, not the fit (docs/frontier/BOUNCE.md, limit 7,
   14 Dec). Neither is measured on a real clip. shotq records bounce's stated convention but cannot correct for it.
7. **shotq cannot verify clicks.** MEASURED wall points rest on the user's `--wall-hand-clicked` statement and on
   the words in pilot_eye.yaml; a file made by a machine that names no machine would pass with that statement.
8. Pace is not scored and spin is not used. Ball temperature is recorded but one session has one value.
9. The MOCK outcomes are independent across components and the body link is planted on the true label directly;
   real swings link body to outcome through the ball's flight, which this package does not model.
10. Not built: pooling sessions, a per-player rule fitted from the player's own spread, the ghost built from the
   best shots, and a hand-labelled check of the rule's labels.

## Commands (from services/)

    python -m shotq label|contrast|reel --session <raw session folder> --hits <hits.parquet> \
        [--bounces <bounces.json>] [--rule wall|full] [--wall-hand-clicked] [--wall-predicted] [--seed 0] \
        --out <new dir>
    python -m shotq.validate --synthetic [--seed 0] [--json <new file>]
    python -m shotq.validate --real --session <folder> --hits <hits.parquet> [--bounces <bounces.json>] \
        [--wall-hand-clicked] [--wall-predicted] [--json <new file>]
    python -m pytest -q shotq/tests

Exit codes: 0 done, 2 bad input (an unreadable or mismatched file, a hit table from another session, a session
name that is not a plain folder name, a place shotq will not write), 3 not enough data (`validate --real` too).
`--wall-hand-clicked` is the user's statement that a person clicked the session's wall points; without it every
wall point is PREDICTED. Outputs: `labels.json` and `labels.md`, `contrast.json` and `contrast.md`, `reel.json`,
`reel.mp4` and one mp4 per cut; `reel.json` counts dropped frames.
Outputs go only into `--out` (default `../data/processed/frontier/shotq/<session>/<command>`, which must stay inside
that folder), never over an existing
file (a planted link in place of a file is refused), never into data/raw, the session folder, any raw or trials
folder or docs/showcase (checked again with every link followed), and the --out folder may not itself be a link.
data/processed/trials is never opened.
