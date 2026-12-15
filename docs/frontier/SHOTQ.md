# shotq: each drive judged by where the ball went (report only)

## 1. What it is

`services/shotq` treats each player as their own data set. It labels every straight forehand drive good, bad,
uncertain or unlabelled by its ball outcome alone (the front-wall point and the first floor bounce), cuts the
player's 5 best and 5 worst labelled drives from the clip into a captioned reel, and compares the player's good
shots with their bad ones on a short list of body measures. It sits after `measure.build` (the hit table, with
`measure.wall_point`'s wall points) and the bounce package (`bounces.json`, read as data, never imported), and it
is the first step towards a ghost that is "your own best shots". It is report only: nothing in the coach, the
measuring code, the model or the trial code imports it, and every output says `"report_only": true`.
Since 14 Dec it can take a bounce calibration measured on court (`--bounce-calibration`, the `calibration.json` that
`python -m bounce.courttest` writes): it widens bounce's stated uncertainties by the measured scales and never narrows
them. Since 15 Dec it can take the same for the front-wall point (`--wall-calibration`, the `wall-calibration.json`
that `python -m mapclick.walltest` writes), and either calibration is refused once the session's map it was measured
with has changed (`map_hash`). shotq cannot make a calibration; it only reads one.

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
  2.5 sd per axis") and whether it was found. With `--bounce-calibration` the calibration's label joins this
  worst-of (below).
- Body measures: MEASURED as the hit table's measuring code wrote them (MOCK for a mock session). The contrast
  carries the outcome labels' worst label.
- Under `--rule wall` bounces.json's times and pixels are not used, so a reel never draws a bounce whose label is not
  in the shot's label.

### Bounce calibration (`--bounce-calibration`, `shotq/calibration.py`, added 14 Dec 2026)

Why. The rule trusts bounce's stated uncertainty, and it cannot know when the real noise is larger (L3, below).
Residuals cannot reveal a bias that every bounce shares: bounce's MOCK renderer had a half-pixel offset that the fit
never showed (docs/frontier/BOUNCE.md, 14 Dec). So the only honest fix is a calibration measured on court,
independently of the fit. `python -m bounce.courttest` makes it: Metric A compares found bounces with a person's marks
(the image parts), Metric B compares held-out floor points with the floor map (the map part). It writes
`calibration.json` in the fixed contract `bounce-calibration-v1` (frontier-specs/bounce-calibration-v1.md). shotq reads
that file as data and never imports bounce.

The check (any failure: a plain message and exit 2, nothing written). `schema` must be `bounce-calibration-v1`, every
contract key must be there, `made_by` `bounce.courttest`, `report_only` true, `session` this session's name
(session.yaml's `session` or the folder's name), `label` MEASURED, PREDICTED or MOCK, `image_scale` an object with
finite `along` and `across` of at least 1.0, `map_scale` the same or null, the counts whole numbers with n_scored <=
n_found <= n_visible and n_scored at least 1, `verdict.A` and `verdict.B` PASS, FAIL or NOT RUN, and `verdict.A` not
NOT RUN (a calibration that scored no marked bounce measured nothing). `--bounce-calibration` needs `--bounces`.

The maths, per found bounce and per axis (across = `unc_x_m`, along = `unc_y_m`), with bounce's `parts_cm` (sd parts in
cm, [across, along]):

    unc = 2.5 x sqrt((s_img x fit)^2 + (s_img x time)^2 + (s_img x registration)^2 + (s_map x map)^2)

s_img is `image_scale` for that axis, s_map is `map_scale` (1 when null: no held-out floor point was clicked, so the map
part stays as stated). The parts must first give back bounce's stated unc at scale 1 (within 2 mm + 2%); if they do not,
or `parts_cm` is missing, the stated unc is multiplied by the largest scale that applies to that axis (an upper bound),
and the shot's record says so. The result is never below the stated unc (every scale is at least 1, and the result is
the larger of the two), so a calibration never shrinks an uncertainty; at scales of 1 it can exceed the stated unc by
bounce's own rounding (under 1 mm). A bounce's position never moves. A stated unc that is not usable is left alone, so
the rule still leaves that shot unlabelled.

Labels. The calibration's label joins the bounce's worst-of: a PREDICTED calibration makes every bounce label that uses
it at most PREDICTED, a MOCK one makes it MOCK. The wall label is not touched, and under the wall rule no label uses the
calibration (the output says so).

Recorded in every output: `inputs.bounce_calibration` (the file), `labels_how.bounce_calibration` (its label, scales,
n_scored, every contract field, how many bounces were widened from `parts_cm` and how many by the largest scale, with
a warning when any were), and per shot `bounce_unc_calibration` (stated and used unc, and how). `labels.md` says in one
line which calibration was used, or that none was. The reel's captions print the uncertainty the rule used.

Optional `map_hash` (added 15 Dec 2026, additive: the schema stays `bounce-calibration-v1`, a file without it reads as
before). `bounce.courttest` now writes the map-hash-v1 of the session's pilot_eye.yaml `floor_px` block its floor map
was fitted from (not for a `--floor-file` or `--autocal` map). When a file carries one, shotq works out the same hash
from the session's pilot_eye.yaml now and refuses the file (exit 2) when they differ: "it was made with a different
floor_px spot A than the session's pilot_eye.yaml holds now ... rerun the court test". A broken `map_hash` is refused
too; an absent one is not checked (the output says so).

### Wall calibration (`--wall-calibration`, `shotq/wallcal.py`, `shotq/maphash.py`, added 15 Dec 2026)

Why. The rule trusts the wall point's `wall_unc_m` (plus an ASSUMED map error, 3 cm or 10 cm), and nothing in the
data it labels can say when that is too small. `python -m mapclick.walltest` measures it on court: a person clicks the
ball at each front-wall impact (`python -m mapclick ... --marks wall`), the click goes through the session's wall map
exactly as measure maps a hand wall click, and the found points are scored against it (docs/frontier/MAPCLICK.md,
section 10). It writes `wall-calibration.json` in the fixed contract `wall-calibration-v1`
(frontier-specs/wall-calibration-v1.md), the same shape as bounce's. shotq reads it as data and never imports mapclick.

The check (any failure: a plain message and exit 2, nothing written): every contract key, `schema`
`wall-calibration-v1`, `made_by` `mapclick.walltest`, `report_only` true, this session, `label` MEASURED, PREDICTED or
MOCK, `cover_k` 2.5, `image_scale` `{across, up}` finite and at least 1.0, counts that add up with n_scored at least 1,
`verdict.A` PASS or FAIL (not NOT RUN), and `map_hash` `{of: wall_px, spot, sha256}`, which must equal the hash of the
session's pilot_eye.yaml `wall_px` block for that spot now. A map that changed or is gone is refused with why.

The maths, for each wall point filmed from the calibration's spot with a usable `wall_unc_m`: the aim's uncertainty is
`sqrt((image_scale.across x wall_unc_m)^2 + map^2)` and the height's `sqrt((image_scale.up x wall_unc_m)^2 + map^2)`,
with the rule's ASSUMED map part as before (3 cm, or 10 cm for a PREDICTED wall point). Never narrower than without the
calibration (a scale is at least 1, and the rule takes the larger). Without `--wall-calibration` both components use
`wall_unc_m` exactly as before, so no existing number moves. Wall points of another spot are left as stated, with a
warning. Labels: the calibration's label caps every wall label it is applied to (a PREDICTED one gives PREDICTED, a
MOCK one MOCK; a MEASURED one changes nothing). Recorded: `inputs.wall_calibration`, `labels_how.wall_calibration`
(label, spot, scales, n_scored, map_hash, every contract field, how many wall points were widened), per shot
`wall_unc_calibration` (stated and used wall_unc_m per axis), and one line in `labels.md`.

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

`python -m shotq.validate --synthetic` (MOCK, about 40 s on one thread). Bars written into `validate.py` before the
first run and not changed; one bar (C2b) was added after the review and L6's two bars after L3 failed, and each is
labelled so. MOCK sessions: 150 shots
in 5 blocks; outcomes and noise as in `shotq/mock.py` (noise at the stated uncertainty: sd = wall_unc_m / 2, bounce
unc / 2.5, plus one shared wall-map error per session); planted link d = 1.0 between the truly good and truly bad
shots (truth = the rule with no uncertainty) on `shoulder_turn_deg`. Seeds 0, 1 and 2 use disjoint sessions. Seeds 1
and 2 were run before the review fixes; after
them seed 0 was run once. Its label, reel and V1 rows came out the same as before, so the seed 1 and 2 values of
those rows stand; the contrast rows (C1, C2, C2b, C3) were seed 0 with the permutation test, and the bootstrap values
before the review are kept beside them. On 14 Dec, with the calibration and L6 added, seeds 1 and 2 were run once
each and seed 0 twice (before and after L6a's row gained its event counts; the same values both times). Every row
that existed before came out exactly as recorded here (the MOCK sessions' random draws did not change; `mock.py` only
gained bounce-only noise and `parts_cm`, neither of which the older rows use), and the contrast rows of seeds 1 and 2
ran with the permutation test for the first time (in the table below).

| Check | What | Bar | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|
| L1 | good/bad labels the noise-free truth calls the other way | <= 0.05 | PASS 0.0004 | PASS 0.0004 | PASS 0.0002 |
| L2 | one truth measured twice, certain both times, opposite labels | <= 0.02 | PASS 0.0 | PASS 0.0 | PASS 0.0 |
| L3 | share called uncertain rises with the real noise (x0.5, x1, x2) | strictly rising | **FAIL** 0.150, 0.154, 0.149 | **FAIL** 0.154, 0.153, 0.151 | **FAIL** 0.152, 0.153, 0.152 |
| L4 | every label from a MOCK session is MOCK | True | PASS | PASS | PASS |
| L6a | real bounce noise x2 the stated, calibrated from a held-out simulated court test: share of the excess wrong good/bad share removed; added 14 Dec after L3 failed, not pre-registered | >= 0.75 | PASS 0.84 | PASS 1.153 | PASS 0.907 |
| L6b | share called uncertain, calibrated, rises with the real bounce noise (x1, x2, x3); added 14 Dec after L3 failed, not pre-registered | strictly rising | PASS 0.180, 0.257, 0.325 | PASS 0.178, 0.262, 0.335 | PASS 0.165, 0.246, 0.320 |
| L7a | wall noise x2: excess wrong share removed, wall-calibrated | >= 0.75 | PASS 1.077 | PASS 0.963 | PASS 1.014 |
| L7b | uncertain share, wall-calibrated, rises x1 to x3 (values under L7) | rising | PASS | PASS | PASS |
| L7f | components narrower with a wall calibration than without; 15 Dec | 0 | PASS 0 | PASS 0 | PASS 0 |
| C1 | planted d = 1.0: "separates" with the right sign, share of 200 sessions | >= 0.80 | PASS 0.87 (bootstrap: 0.905) | PASS 0.88 (bootstrap: 0.905) | PASS 0.885 (bootstrap: 0.895) |
| C2 | no link: false "separates", worst measure, share of 200 sessions | <= 0.05 | PASS 0.01 (bootstrap: 0.025) | PASS 0.02 (bootstrap: 0.03) | PASS 0.015 (bootstrap: 0.025) |
| C2b | no link: any of the 7 measures falsely "separates" (family-wise); bar added after review, not pre-registered | <= 0.05 | PASS 0.025 (bootstrap: 0.095) | PASS 0.045 (bootstrap: 0.105) | PASS 0.03 (bootstrap: 0.10) |
| R1 | reel's 5 best all truly good and 5 worst all truly bad, share of 100 sessions | >= 0.95 | PASS 1.0 | PASS 1.0 | PASS 1.0 |
| R2a | reel's best 5 shared with the true best 5, mean | >= 3.0 | PASS 4.37 | PASS 4.22 | PASS 4.37 |
| R2b | reel's worst 5 shared with the true worst 5, mean | >= 3.0 | PASS 4.64 | PASS 4.6 | PASS 4.51 |
| V1 | MOCK clip whose frames carry their number: every cut starts and ends on its planned frame; reel = title cards + cuts | exact | PASS 10 of 10 | PASS | PASS |

REPORT rows (no bar), seed 0 (seeds 1 and 2 in brackets):

- L3b: wrong good/bad share when the real noise is twice the stated uncertainty: 0.0114 (0.0086, 0.01).
- L5: opposite certain labels on re-measurement at twice the stated noise: 0.0059 (0.0034, 0.0049).
- L3c: share called uncertain when the stated uncertainty, and the noise with it, is x0.5, x1, x2: 0.094, 0.154,
  0.264 (0.094, 0.153, 0.273; 0.096, 0.153, 0.266). Added after the first run as a PASS/FAIL row, now REPORT: it
  scales the stated uncertainty itself, so a rise is all but guaranteed (near-tautological) and is not evidence.
- C1b: median good and bad shots labelled out of 150: 20 and 81 (20 and 81; 20 and 82.5); median detectable d at
  Bonferroni and 80% power: 0.907 (0.901, 0.905). Most shots are bad because a good shot must pass four components.
- C3: a warming ball (length rises with minutes) and a tiring body (every measure drifts 0.6 sd over the session),
  no direct link: share of sessions with any "separates" 0.05 with the permutation test (0.05, 0.03; bootstrap
  before the review: 0.13, 0.06, 0.13); share with a confounder warning 0.11 (0.07, 0.13).
- L6c to L6e are under "L6" below; L7c to L7e under "L7".

What failed and why. **L3 fails on every seed.** It asked the uncertain share to rise with the real noise while the
stated uncertainty stays fixed, but the rule only ever sees the stated uncertainty, and the outcomes' spread (tens of
centimetres) dwarfs the noise (a few centimetres), so the share barely moves. The check was mis-specified; it stays
as written and FAILs (seed 0 again after the review: 0.150, 0.154, 0.149). L3c and L5 were added after the first run
to show what L3 meant; they are not pre-registered, and L3c is near-tautological (above). The honest reading of L3
and L3b together: when the stated uncertainty is too small, the rule cannot know, and wrong labels rise (0.0004 to
0.0114 at twice the noise). The upstream evidence says the stated uncertainties are too small (limit 6), so L3b's
1% is the realistic figure, not L1's 0.04%. That is what L6 (next) addresses: the rule cannot learn the real noise
from the data it labels, so it has to be told, by a calibration measured on court.

### L6: a measured calibration (added 14 Dec 2026 after L3 failed; not pre-registered)

History. L3 failed on every seed, and the reason is structural, not a tuning problem: the rule sees only the stated
uncertainty, and residuals cannot reveal a bias every bounce shares (bounce's 14 Dec finding). So no change to the rule
can make L3 pass, and L3 stays exactly as written and FAILs. The fix is an independent calibration measured on court
(`--bounce-calibration`, above). L6 checks shotq's side of it on MOCK data with a known answer. L6 is new, added after
L3 failed, and is not pre-registered with the rule; its two bars, its noise levels and every setting of the simulated
court test were written into `validate.py` and `mock.py` and committed (commit 2427875) before L6 was ever run, and
were not changed after.

How. The same 50 MOCK sessions per seed (sessions 50 000 + seed x 1000 onwards, used by no other check) are measured
with the real bounce noise at x0.5, x1, x2 and x3 the stated (the wall noise stays as stated). For each session a
separate simulated court test at the same noise (`mock.courttest`, seeds 60 000 onwards, held out from the session it
calibrates) gives the scales the way `bounce.courttest` does by its contract: 20 bounces a person marks (Metric A:
found minus marked, both through the same floor map, so the map's error cancels; scored against sqrt(fit^2 + time^2
+ registration^2)) and 4 held-out floor points (Metric B, against the map part), each mark or click off by 1 cm per axis
(ASSUMED), scale = max(1, median(abs(err) / sd) / 0.6745) per axis. The MOCK bounce's stated variance is split fit 50%,
time 20%, registration 10%, map 20% (MOCK constants, `mock.PART_SHARES`). Each session is labelled without and with its
calibration.

Bars, and why these. L6a: at x2, the calibration removes at least 0.75 of the excess wrong good/bad share, measured from
L1's level (the same sessions at x1, uncalibrated): (wrong x2 uncalibrated - wrong x2 calibrated) / (wrong x2
uncalibrated - wrong x1). A ratio, not "equal to L1", because even a perfect calibration cannot reach L1's level: with
twice the noise the band of shots that can be called wrongly is twice as wide. L6b: the share called uncertain, with
the calibration, strictly rises over x1, x2, x3. Below x1 no rise is claimed: the contract floors every scale at 1 (a
calibration only widens), so x0.5 is reported only.

Results (MOCK):

| Seed | L6a: wrong share x1 uncal (L1's level), x2 uncal, x2 cal; wrong / called | removed | L6b: uncertain share, cal, x1, x2, x3 |
|---|---|---|---|
| 0 | 0.00039, 0.0049, 0.00111; 2 / 5089, 25 / 5100, 5 / 4486 | PASS 0.84 | PASS 0.180, 0.257, 0.325 |
| 1 | 0.00059, 0.00296, 0.00023; 3 / 5087, 15 / 5065, 1 / 4426 | PASS 1.153 | PASS 0.178, 0.262, 0.335 |
| 2 | 0.00039, 0.00335, 0.00067; 2 / 5085, 17 / 5074, 3 / 4490 | PASS 0.907 | PASS 0.165, 0.246, 0.320 |

REPORT rows, seed 0 (seeds 1 and 2 in brackets):

- L6c, share called uncertain at x0.5, x1, x2, x3. Uncalibrated: 0.157, 0.157, 0.155, 0.153 (0.153, 0.152, 0.155,
  0.156; 0.143, 0.146, 0.148, 0.147): flat, L3's problem again with the bounce noise alone. Calibrated: 0.161, 0.180,
  0.257, 0.325 (0.158, 0.178, 0.262, 0.335; 0.147, 0.165, 0.246, 0.320).
- L6d, wrong good/bad share at x0.5, x1, x2, x3. Uncalibrated: 0.00039, 0.00039, 0.0049, 0.01428 (0.00039, 0.00059,
  0.00296, 0.01206; 0.00039, 0.00039, 0.00335, 0.01181). Calibrated: 0.00039, 0.0004, 0.00111, 0.00147 (0.0004,
  0.00041, 0.00023, 0.0005; 0.00039, 0.0004, 0.00067, 0.00074).
- L6e, median derived scales [image across, image along, map across, map along] at x0.5: 1.0, 1.0, 1.12, 1.0; x1:
  1.13, 1.04, 1.54, 1.06; x2: 2.1, 1.95, 2.51, 2.05; x3: 3.04, 2.85, 3.32, 3.14 (seed 1 at x2: 1.92, 2.36, 2.23, 2.13;
  seed 2 at x2: 2.0, 1.96, 2.43, 2.13).

How to read it. Both bars pass on all three seeds. Read the numbers with care:

- The counts are small. L6a rests on 15 to 25 wrong labels uncalibrated and 1 to 5 calibrated per seed. Pooled over the
  three seeds: 7 / 15 261 at x1, 57 / 15 239 at x2 uncalibrated, 9 / 13 402 at x2 calibrated, so 0.94 of the excess
  removed; with a 95% Poisson range on the 9 alone (4.1 to 17.1), 0.75 to 1.05. One seed alone could fall below 0.75 by
  chance (seed 1's 1.153 says the calibrated share there fell below L1's level, on 1 wrong label).
- Calibration costs labels. At x2 it called 4486 shots good or bad against 5100 without it (seed 0), and the uncertain
  share rose from 0.155 to 0.257. At x1, where the stated uncertainty was right, it still raised the uncertain share
  from 0.157 to 0.180 and removed no wrong labels (0.00039 to 0.0004): 20 marks give a noisy scale (median scales 1.04
  to 1.54 at x1), the 1 cm mark error inflates the across scales, and the floor at 1 means an over-estimate is never
  balanced by an under-estimate. On court this would shrink the good group the contrast needs (limit 2).
- It is circular by design. The court test is simulated from the same noise model as the session it calibrates, so L6
  shows that shotq applies a calibration correctly and that 20 marks are enough to find a 2x shortfall in this MOCK.
  It is not evidence that a real court calibration is right. The MOCK map error is independent per shot, while a real
  floor map's error is smooth across the floor and can be one shared bias.

### L7: a measured wall calibration (added 15 Dec 2026 with `--wall-calibration`; not pre-registered)

L6 for the front-wall point, on the wall rule. Its bars and settings (`WALL_CAL_*`, `BAR_L7A_RECOVERED` in
`validate.py`, `wall_noise_scale`, `wall_courttest`, `WALL_MARK_SD_M` in `mock.py`) were committed (commit 5fcc32c)
before L7 was ever run, and were not changed after; only L7e's REPORT wording was corrected after the first run (it
said "about 1.25 at x1", but each click's own 1 cm error makes it higher, as the numbers show). How: 50 MOCK sessions
per seed (70 000 + seed x 1000 onwards, used by no other check) with the real per-shot wall noise at x0.5, x1, x2 and
x3 make's (sd = wall_unc_m / 2; the bounce and the shared map error unchanged). For each, a separate simulated wall
court test at the same level (`mock.wall_courttest`, seeds 80 000 onwards): 20 clicked impacts, found minus clicked
(the map cancels), each click off by 1 cm per axis (ASSUMED), wall_unc_m read as 2.5 sd as the contract says, scale =
max(1, median(abs(err) / sd) / 0.6745) per axis. Each session is labelled by the wall rule without and with it.

Bars. L7a: at x2 the calibration removes at least 0.75 of the excess wrong good/bad share over x1 uncalibrated (the
same ratio as L6a). L7b: the share called uncertain, calibrated, strictly rises over x1, x2, x3. L7f: no component's
uncertainty is narrower with the calibration than without, over every shot of every level.

| Seed | L7a: wrong share x1 uncal, x2 uncal, x2 cal; wrong / called | removed | L7b: uncertain share, cal, x1, x2, x3 |
|---|---|---|---|
| 0 | 0.00062, 0.00624, 0.00019; 4 / 6440, 40 / 6412, 1 / 5350 | PASS 1.077 | PASS 0.182, 0.287, 0.396 |
| 1 | 0.00093, 0.00638, 0.00114 | PASS 0.963 | PASS 0.192, 0.295, 0.392 |
| 2 | 0.00062, 0.00496, 0.00056 | PASS 1.014 | PASS 0.177, 0.285, 0.390 |

Seed 0 was run once by itself (`check_wall_calibration(0, 50)`) and then within the full `--synthetic` run, with the
same values; seeds 1 and 2 were run once each through `check_wall_calibration(1000, 50)` and `(2000, 50)`. The full
seed 0 run gave every older row exactly as recorded above (`mock.make`'s draws are unchanged at
`wall_noise_scale=1`).

REPORT rows, seed 0:

- L7c, share called uncertain at x0.5, x1, x2, x3. Uncalibrated: 0.139, 0.141, 0.145, 0.146 (flat: L3's problem
  again, for the wall). Calibrated: 0.148, 0.182, 0.287, 0.396.
- L7d, wrong good/bad share at x0.5, x1, x2, x3. Uncalibrated: 0.00015, 0.00062, 0.00624, 0.01843. Calibrated:
  0.00016, 0.00016, 0.00019, 0.0011.
- L7e, median derived scales [across, up]: x0.5 1.0, 1.03; x1 1.45, 1.56; x2 2.57, 2.75; x3 3.7, 4.06 (seed 1 at x1:
  1.56, 1.5; seed 2 at x1: 1.35, 1.47).

How to read it. The bars pass on all three seeds, on small counts (40 wrong labels uncalibrated at x2, 1 calibrated,
seed 0). Three findings:

- The MOCK's own wall noise is not what the contract reads. `mock.make` draws the wall noise at wall_unc_m / 2, while
  the contract (and shotq's use of it, like bounce's unc) reads wall_unc_m as 2.5 sd, so at x1 a court test finds a
  shortfall of 1.25 from the k alone, and the 1 cm click error lifts it to about 1.5 (L7e). That is why the calibrated
  wrong share at x2 (0.00019) is below the uncalibrated one at x1 (0.00062), and L7a's ratio is above 1. Real
  wall_point states no k; the court test, not shotq, has to say what it is.
- Calibration costs labels: at x1 the uncertain share rises from 0.141 to 0.182. The click's own error counts as
  wall_point's, so with wall_unc_m of 1.5 to 5 cm and a 1 cm click the scale is high even when wall_unc_m is right.
- It is circular by design, as L6: the court test is simulated from the same noise model. It shows that shotq applies
  a wall calibration correctly, never narrows, and that 20 clicks find a 2x shortfall in this MOCK; it is not evidence
  that a real wall calibration is right. The map's own error is not tested (it cancels).

The contrast before and after the review. With the bootstrap interval deciding, a measure falsely separated in
0.095 to 0.105 of null sessions (C2b, family-wise), about twice the nominal 0.05, and the held-out check added almost
nothing. With the within-block permutation test deciding, seed 0 gives 0.025 family-wise and 0.01 for the worst
measure, at a cost in power (C1 0.905 to 0.87, still above its pre-registered 0.80). Seeds 1 and 2, first run with
the permutation test on 14 Dec: 0.045 and 0.03 family-wise (seed 1 close to its 0.05 bar), 0.02 and 0.015 for the
worst measure, C1 0.88 and 0.885.

Unit tests: 162 in `services/shotq/tests` (about 10 s on one thread), including fast versions of L1 to L4, L6, L7, C1,
C2, C2b, R1, R2 and V1, the guards and the exit codes, `test_review_fixes.py` (one or more regression tests for each
finding of the review that was reproduced) and `test_calibration.py` (44 tests, added 14 Dec: the contract check on a
good file and on every way a file can break it, including wrong schema, wrong session, a scale below 1 and NaN; the
scaling maths with and without `parts_cm`; label caps; never-shrink on 400 random cases; and the command line) and
`test_wallcal.py` (40 tests, added 15 Dec: the map-hash-v1 test vectors, the wall contract on a good file and on
every way it can break, the per-axis widening and never-narrower, label caps and other spots, the bounce file's
optional map_hash, refusals when either map changed, the reel caption, the command line, `validate --real`'s Q5,
and L7 small).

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

- Bounce calibration (added 14 Dec 2026, before any court data was scored; it does not change the test above):
  when `python -m bounce.courttest` has written a `calibration.json` for the session, run each command a second time
  with `--bounce-calibration <courttest out>/calibration.json` into its own `--out`, and report both runs side by side.
  The pass bar is read from the run without it, as registered; the calibrated run shows how much of the result
  survives bounce's uncertainty as measured on court.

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
   (C2b 0.025, 0.045 and 0.03 at seeds 0, 1 and 2, a bar added after the review), at a cost in power (C1 0.87 to
   0.885). The MOCK blocks are exchangeable within themselves; a real session whose good shots cluster in time
   within a block would need more.
4. **Confounding is shown, not removed.** With a warming ball and a tiring body and no direct link, a measure
   "separated" in 5% of MOCK sessions at seed 0 with the permutation test (6 to 13% with the bootstrap), and the
   warning fired in about 11% (C3); the two do not always coincide. Block-centred d is reported to help judge it.
5. **The rule is one coach's choice.** The tolerances (0.50 m in height, 0.40 m in aim, 0.70 m tight, 0.60 m past the
   short line) are set from coaching sense, not fitted, and are for a straight forehand drive only. A different
   drill needs a different rule with a new id.
6. **Stated uncertainties: shotq now takes a measured calibration, but it cannot make one.** The rule calls a shot
   only when its margin clears the stated uncertainty, and it cannot tell from the data it labels when the real noise
   is larger (L3 fails on every seed and stays FAIL); wrong labels then rise (L3b: 1.1% at twice the noise, against
   L1's 0.04% at exactly the stated noise). `wall_unc_m` leaves the
   wall map's error out; shotq adds an ASSUMED 3 cm for a hand-clicked map and an ASSUMED 10 cm for a PREDICTED one
   (the 11 Dec stand-in's own error was 1 to 9 cm across). Bounce's unc is 2.5 sd. Bounce's review (MUST
   FIX 3) found it overconfident (median abs(error) / sd 1.7 to 2.0 along the court with the map term at 0); the
   along-court part was fixed with a frame-interval floor, and the later across-court shortfall at 120 and 240 fps
   turned out to be a half-pixel offset in bounce's MOCK renderer, not the fit (docs/frontier/BOUNCE.md, limit 7,
   14 Dec). Neither is measured on a real clip. Since 14 Dec `--bounce-calibration` takes the scales that
   `python -m bounce.courttest` measures on court and widens bounce's uncertainty by them (never narrows it); in MOCK
   (L6) a calibration from 20 marked bounces and 4 floor points removed 0.84 to 1.15 of the excess wrong share at
   twice the noise (pooled 0.94, on small counts). What it does not fix:
   - shotq cannot make a calibration, and no real session has one yet. Until `bounce.courttest` has run on court
     with a person's marks, bounce's stated uncertainty is all there is, and L3b's 1% is the realistic figure.
   - A calibration from about 20 hits is itself noisy (L6e: median scales 1.04 to 1.54 at the stated noise), it is
     floored at 1, and it costs labels even when the stated uncertainty was right (L6c: 0.157 to 0.180 uncertain at
     x1, seed 0). On court that shrinks the good group the contrast needs (limit 2).
   - The scales are one number per axis for the session. An error that grows with distance, or differs across the
     floor (a floor map's error is smooth, not independent per shot as in the MOCK), is averaged over the marks.
   - shotq checks the contract and the session name and trusts the file's label (MEASURED only for a person's marks
     and a clicked floor map, by the contract). It cannot check that the bounces.json it widens used the floor map
     the court test scored.
   - Since 15 Dec the wall point's image part can be calibrated too (`--wall-calibration`, L7), with the same limits
     and three more: the map's own error (the ASSUMED 3 or 10 cm) is still not measured, because the wall test's
     click and found point share the map; no real session has wall marks yet; and the wall test cannot check that
     the hit table was built with the wall_px it hashed (rebuild after any change to wall_px). shotq now refuses
     either calibration once the map it was made with has changed (`map_hash`); a bounce file made before 15 Dec,
     or from a floor file or autocal map, carries no hash and cannot be checked that way.
7. **shotq cannot verify clicks.** MEASURED wall points rest on the user's `--wall-hand-clicked` statement and on
   the words in pilot_eye.yaml; a file made by a machine that names no machine would pass with that statement.
8. Pace is not scored and spin is not used. Ball temperature is recorded but one session has one value.
9. The MOCK outcomes are independent across components and the body link is planted on the true label directly;
   real swings link body to outcome through the ball's flight, which this package does not model.
10. Not built: pooling sessions, a per-player rule fitted from the player's own spread, the ghost built from the
   best shots, and a hand-labelled check of the rule's labels.

## Commands (from services/)

    python -m shotq label|contrast|reel --session <raw session folder> --hits <hits.parquet> \
        [--bounces <bounces.json>] [--bounce-calibration <calibration.json>] \
        [--wall-calibration <wall-calibration.json>] [--rule wall|full] \
        [--wall-hand-clicked] [--wall-predicted] [--seed 0] --out <new dir>
    python -m shotq.validate --synthetic [--seed 0] [--json <new file>]
    python -m shotq.validate --real --session <folder> --hits <hits.parquet> [--bounces <bounces.json>] \
        [--bounce-calibration <calibration.json>] [--wall-calibration <wall-calibration.json>] \
        [--wall-hand-clicked] [--wall-predicted] [--json <new file>]
    python -m pytest -q shotq/tests

Exit codes: 0 done, 2 bad input (an unreadable or mismatched file, a hit table from another session, a session
name that is not a plain folder name, a place shotq will not write, a bounce calibration that breaks the
bounce-calibration-v1 contract or is for another session, `--bounce-calibration` without `--bounces`, a wall
calibration that breaks wall-calibration-v1, and either calibration whose map_hash is not the session's map now), 3
not enough data (`validate --real` too; it also prints Q4 and Q5, the calibrations used).
`--wall-hand-clicked` is the user's statement that a person clicked the session's wall points; without it every
wall point is PREDICTED. Outputs: `labels.json` and `labels.md`, `contrast.json` and `contrast.md`, `reel.json`,
`reel.mp4` and one mp4 per cut; `reel.json` counts dropped frames.
Outputs go only into `--out` (default `../data/processed/frontier/shotq/<session>/<command>`, which must stay inside
that folder), never over an existing
file (a planted link in place of a file is refused), never into data/raw, the session folder, any raw or trials
folder or docs/showcase (checked again with every link followed), and the --out folder may not itself be a link.
data/processed/trials is never opened.
