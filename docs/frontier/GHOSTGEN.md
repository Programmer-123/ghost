# ghostgen: a ghost generated from the player's own way of moving

Report only. Nothing in Ghost's coach, trial runner, measuring code or trial model imports this package, and the
web app does not show it. Every number below was printed by `python -m ghostgen.validate`. The simulation numbers
are MOCK (made-up swings, and everything a model works out from them). The real-data numbers come from pro clips:
they are REFERENCE data (other players, filmed by other people), and what this package works out from them is
PREDICTED. Nothing here is MEASURED, and no court session of the player has been scored.

## 1. What it is

Today's ghost (`coach/own_swing.py`) is the average of the player's 8 nearest real swings. It cannot show a swing
the player has never made. ghostgen learns how one player's whole body moves together from swing to swing, and
answers: "if the hand met the ball 5 cm further forward, what is the most likely whole swing THIS player would make,
and how far outside their habit is it?" It sits where the coach builds its ghost, but only as a side report: it
writes a swing file in the repo's format, labelled PREDICTED and `"report_only": true`, that nothing reads yet.

## 2. How it works

**One swing becomes a list of numbers** (`basis.py`, `body.py`). Time is measured from contact, tau from -0.40 s
to +0.25 s (the averaged ghost's window). The model sees 16 points: nose, shoulders, elbows, wrists, half the hip
line, knees, ankles, heels and toes, hip-centred and divided by the swing's torso length. The two hips are one point
because the file is hip-centred (the left hip is always minus the right). Each coordinate is written as

    q(tau) = sum over k of w_k phi_k(tau),   K = 16 Gaussian bumps, mixed to be orthonormal over the window,

and the weights are fitted by ridge regression on the swing's own frames at their own times:

    w = argmin  sum over frames (y_t - phi(tau_t) . w)^2 + lam * integral of q''(tau)^2 + 1e-9 |w|^2.

The roughness penalty lam is set from the swing's own frame rate (it halves a wiggle at half that rate), so a
240 fps swing is fitted almost exactly and a 25 fps broadcast clip gets a smooth curve. Uneven frames and missing
joints need nothing special: each point is fitted on the frames that have it. One swing is 16 x 3 x 16 = 768
weights.

**How the swings vary together** (`factor.py`). Across one player's swings

    w = mu + B z + e,   z ~ N(0, I_q),   e ~ N(0, D),   D diagonal,   so   Sigma = B B^T + D.

B has q columns (the rank): each is one way the whole body changes together. It is fitted by EM (Rubin and Thayer
1982). The rank is chosen by 5-fold held-out likelihood, from 1 to a cap of 8. Rank 1 is the floor of the search:
rank 0 (D alone, no shared direction) is not a candidate, so a chosen rank of 1 does not show that the data
supports any shared direction (section 5, point 2). Nothing builds the full 768 x 768 Sigma: every product goes
through B and D (the Woodbury identity).

**The edit** (`edit.py`). For a base swing w0 and wanted contact features f*:

    minimise (w - w0)^T Sigma^-1 (w - w0)   subject to   f(w) = f*.

For features linear in w (the hand's position at contact) the answer is closed form,
w = w0 + Sigma A^T (A Sigma A^T)^-1 (f* - f(w0)). For angles, the hand speed and the rest, Gauss-Newton repeats
the same step with the features straightened at the current w:
w <- w0 + Sigma J^T (J Sigma J^T)^-1 (f* - f(w) + J (w - w0)). The features are the hit table's own: the formulas
of `measure.body.body_numbers` are written out once more with slopes (`features.py`), a test checks them against
`body_numbers`, and the last word on a written ghost is always `body_numbers` itself. So "5 cm forward" means what
the hit table means. The shoulder turn is not offered: it needs the top of the backswing, which often lies before
the window opens.

**The gate.** Two rules, both of which shrink the change instead of refusing it, and say so in the file:
the player's own range (a changed feature may not leave their 10th to 90th percentile, the repo's
`coach.hits.OWN_RANGE_PCT` rule, or, if the base already sits outside, go no further out than the base), and the
habit contour. The own range is measured on each swing's own frames on the player's bones, the same ruler the
ghost is reported on, and a test runs `measure.body` on a written ghost file to check that the rule holds there
(within the solver's tolerance). On real data the habit contour is inert (P3: almost no held-out swing falls
outside it), so there the own range is the only limit that works, and the habit share `make` prints is marked
not calibrated. A swing's latent place is z(w) = M^-1 B^T D^-1 (w - mu)
with M = I + B^T D^-1 B; its squared distance d2 = z^T G^-1 z, with G = I - M^-1, is compared with the 90%
prediction region for a new swing when mu and the spread are estimated from n swings:

    contour = q (n + 1)(n - 1) / (n (n - q)) * F^-1_{q, n-q}(0.90).

If the edited swing lies outside, the change is cut back along the straight path to the last point inside (or, if
the base swing is itself outside, to no further out than the base).

**Bones and the file.** Every frame is put onto the player's exact bone lengths (the median of each bone over
their swings, `coach.own_swing.rescale`, from the hips outwards), and the solve is repeated so the targets still
hold after that projection. Joints the model does not cover (face, fingers, racket) move with the joint they hang
from. The output is the base swing's own frames with the ghost's points in them, in the swing file format. Each
frame is marked `"generated": true` and keeps the base's frame number only as `baseClipFrame`; it carries no
visibility, because no camera saw it.

**Scoring** (`evaluate.py`). The spec's task: given ONLY a held-out swing's contact features (elbow angle, stance,
hand against the front foot, hand speed, contact height, each measured on the swing's own fitted curve), rebuild
its whole trajectory. The model's answer is the edit started from the mean swing. The error is the mean distance
between rebuilt and real positions of joints 11 to 16 and 23 to 28, time-weighted over the swing's own frames in
the window, in cm, and the same within 0.03 s of tau = -0.2 s, far from where the features pin the swing down.
Baselines: the mean swing; the averaged ghost (the mean fitted curve of the 8 nearest training swings by the
current method's feature distance, `coach.own_swing.distance`); and, for the edit task, the base swing with the
hitting arm shifted rigidly. Whenever a model is scored on a swing, its rank is chosen without that swing: the
swings are split into 5 outer folds and each fold's rank is chosen on the other four (P2: on the other clips).

## 3. The checks

Run from `services/`:

    python -m ghostgen.validate --synthetic                 # seed set 0 (the first run's seeds), 64 s here
    python -m ghostgen.validate --synthetic --seed-set 1    # fresh seeds, 63 s here
    python -m ghostgen.validate --real                      # the pro clips, 150 s here

Each line prints the check's id, its status, its label, the value and the bar. Row S1 prints every setting quoted in
section 2 (window, 16 bumps, 16 points, 768 weights, rank cap, folds, gate level, minimums); row S0 the planted MOCK
player. A PASS within 10% of its bar is printed MARGINAL. Exit codes: 1 if anything FAILs; `--real` and `--court` exit 3
when a verdict row is NOT RUN (no data, too few swings), so they never exit 0 after comparing nothing; 2 for a usage or
file error, which includes `--court` with a session that is missing or cannot be read. Both synthetic runs exit 1 (G2
and G7 FAIL); `--real` exits 1 (P1, P2 and P3 FAIL).

### Simulation (MOCK; the planted settings are ASSUMED, row S0)

The planted player: rank 3 (reach 5 cm forward with 3 deg more open shoulders; knees 5 cm deeper with 2 deg more
lean; tempo 8% quicker with the back foot 5 deg further round; each one standard deviation), pose noise 5 mm a
coordinate a frame, 240 frames a second thinned as `measure.build` thins a hit. All chosen by hand.

| Bar | What | Bar value | Set 0 | Set 1 | Result |
|---|---|---|---|---|---|
| G1 | subspace angle at 60 swings, worst of 8 sets | < 10 deg | 6.39 deg | 6.18 deg | PASS |
| G1r | rank chosen by held-out likelihood (planted 3) | REPORT | 3 in 8 of 8 | 3 in 8 of 8 | REPORT |
| G2 | rebuild error, model over oracle, 1200 swings | <= 1.3 | 1.466 | 1.471 | **FAIL** |
| G2n | the same with 200 training swings | REPORT | 1.204 | 1.230 | REPORT |
| G2o | the oracle's noise term over the fits' real noise (1 = exact) | REPORT | 1.046 | 1.049 | REPORT |
| G2b | model / averaged ghost / mean swing, cm | REPORT | 0.208 / 1.132 / 2.660 | 0.206 / 1.180 / 2.712 | REPORT |
| G2b | the same 0.2 s before contact, cm | REPORT | 0.226 / 1.206 / 2.788 | 0.227 / 1.270 / 2.870 | REPORT |
| G3 | held-out swings outside the 90% contour, pooled | 5% to 15% | 11.7% | 10.6% | PASS |
| G3r | the same in single training sets | REPORT | 3.3% to 18.7% | 5.3% to 17.3% | REPORT |
| G4a | closed form against the full matrix (by construction) | <= 1e-8 | 2.89e-15 | 4.44e-15 | PASS |
| G4b | Gauss-Newton against the closed form (by construction) | <= 1e-8 | 2.89e-15 | 4.44e-15 | PASS |
| G5 | bones m; target miss cm; deg | 1e-6; 0.5; 0.5 | 1.5e-09; 0.007; 0.005 | 1.4e-09; 0.007; 0.006 | PASS |
| G5r | hand-speed miss; ghosts the gate cut | REPORT | 0.0012 m/s; 17 of 36 | 0.0018 m/s; 18 of 36 | REPORT |
| G6 | fit 200 swings; one ghost (p95); one run each | 5 s; 50 ms | 1.78 s; 24.3 ms | 1.72 s; 29.3 ms | PASS |
| G7 | thinning: largest change, worst of 40 swings | < 2% | 2.97% | 2.02% | **FAIL** |
| G7r | the same with no pose noise (by construction) | REPORT | 0.037% | 0.048% | REPORT |
| G8 | the repo's swing readers that read a ghost | all | 8 of 8 | 8 of 8 | PASS |

How to read them:

- **G2 FAILs.** The model is far better than the averaged ghost and the mean swing on these MOCK swings (G2b),
  but it is 1.466 (set 0) and 1.471 (set 1) times the oracle, which knows the true mean swing and loadings. The
  gap is estimation from 60 noisy swings: with 200 swings it falls to 1.204 and 1.230 (G2n). The oracle itself
  is fair: its noise term matches the noise the held-out fits really carry (G2o: 1.046 and 1.049, where 1 is
  exact). The bar was not changed.
- **G7 FAILs, read strictly** (the largest change anywhere in the trajectory, the worst of 40 swings, with pose
  noise): 2.97% on seed set 0, and 2.02% on seed set 1, a narrow miss. The worst change sits at an end of the
  window: tau = +0.25 s on set 0 and -0.40 s on set 1. With no pose noise the change is 0.037% (G7r), but that is
  true by construction: the MOCK curves lie inside the basis, so curves the basis cannot draw are not tested. With
  noise, where three frames in four are dropped, the thinned fit carries about twice the noise.
- **G3 passes pooled**, but single training sets of 60 swings stray from 3.3% to 18.7% (G3r).
- **G6's times come from one run of each seed set.** The 95th percentile of 36 ghosts was 24.3 ms on set 0 and
  29.3 ms on set 1, with the slowest at 29.6 ms and 30.0 ms (G6r). The machine is shared with other builds, so the
  times vary from run to run.
- **G4a and G4b pass by construction**: both sides are the same formula, so they check the code, not the model.
  The printed rows say so.
- Every simulation number is MOCK, including the model's outputs on MOCK swings.

### Real data: pro clips (REFERENCE data; this package's numbers are PREDICTED)

The subset rule (`prodata.py`; its history, and what git can and cannot show of it, is in section 5, point 8):
proshape called the swing a
forehand with p_forehand at least 0.8 and did not flag it as not a real shot; it has a contact mark; every reason
proshape gave is about who or which shot (the racket-hand vote, "shot played", "hit from in front of the short
line"), never about tracking; the window from 0.40 s before contact to 0.25 s after has 12 or more real frames and
no modelled joint missing for more than 0.1 s; and its contact features can be measured. The spec's example rule
(ok and p_forehand 0.8) was not used as it stands, because `ok` is false for every swing of a clip whose racket
hand is unclear, which removes all of fh-drive-slowmo-a and fh-drive-slowmo-b. Left-handers are mirrored by
proshape. A "player" is a one-track clip, or a clip and tracker slot.

Swings per clip (R1, usable of candidates): fh-drive-slowmo-a 18 of 24, fh-drive-slowmo-b 10 of 22,
topspin-fh-drive 3 of 40, pro-fh-slow-secret 4 of 36, fh-aerial-slowmo 0 of 53, rob-slowmo-swing 3 of 23,
elshorbagy-farag-slowmo 4 of 18, asal-farag-slowmo 4 of 23, coll-hesham-slowmo 9 of 50, elwelily-elsherbini-slowmo
6 of 7, sobhy-elsherbini-slowmo 2 of 23, binns-fh-session 1 of 7, oncins-fh-drive 5 of 34, fh-follow-through-lesson
3 of 33, fh-drive-secret 7 of 19, fh-drive-crosscourt 10 of 26, fh-elbow-training 9 of 24, elshorbagy-strength 6 of
36, farag-options-swings 12 of 72, farag-momen-worlds-2021 71 of 738, farag-coll-bo-2019 77 of 624,
elias-coll-qatar-2021 86 of 1063, elshorbagy-elias-toc-2019 48 of 346, asal-gaultier-toc-2020 59 of 578,
elsherbini-gohar-bo-2021 34 of 498, massaro-elsherbini-worlds-2013 17 of 176, elsherbini-elhammamy-2020 49 of 540,
sobhy-elhammamy 52 of 510, elhammamy-aitken 96 of 902. In all: 705 usable of 6641 candidates (R0). 18 players have
15 or more usable swings, with 577 swings between them (R2). Of the three single-player slow-motion clips the spec
names, only fh-drive-slowmo-a reaches 15.

These are broadcast and coaching clips at 25 to 30 frames a second with small players, so absolute errors are
large (19.81 to 20.79 cm in P1). The comparisons are what count.

| Bar | What | Bar value | Value | Result |
|---|---|---|---|---|
| P1 | model / averaged ghost / mean swing, cm (577) | p < 0.05; < mean | 20.79 / 19.81 / 20.25; p = 1 | **FAIL** |
| P1a | the same 0.2 s before contact, cm | REPORT | 20.99 / 20.19 / 20.33 | REPORT |
| P1b | players where the model wins; p(averaged ghost below model) | REPORT | 0 of 18; 4.2e-19 | REPORT |
| P1c | model / the live code path, same frames, cm | REPORT | 20.79 / 20.53 | REPORT |
| P1d | rank chosen in fold (1 is the floor); solves met (loosely) | REPORT | rank 1 100%; 44.4% (53.6%) | REPORT |
| P1e | P1 on the solves that met their targets only, cm (256) | REPORT | 19.98 / 19.17 / 19.30; p = 1 | REPORT |
| P1f | held-out likelihood: players where rank 0 beats rank 1 | REPORT | 17 of 18 | REPORT |
| E1 | edit / rigid arm shift / base as is, cm | REPORT | 27.44 / 29.02 / 27.77 | REPORT |
| E1 | p: edit below shift; edit below base; base below shift | REPORT | 4.6e-40; 3.4e-11; 5.7e-35 | REPORT |
| P2 | other-player model / their mean swing, cm (705 swings) | < mean; p < 0.05 | 20.74 / 20.60; p = 0.9 | **FAIL** |
| P2g | personal model's value: other-player minus own error | REPORT | +0.07 cm (p = 0.36) | REPORT |
| P2r | held-out likelihood past the cap of 8 (no scoring) | REPORT | still rising at 24 | REPORT |
| P3 | held-out own swings outside the 90% contour | 5% to 20% | 0.2% (0% to 4%) | **FAIL** |
| P3r | mean squared distance: held out / training / contour | REPORT | 0.16 / 1.08 / 2.98 | REPORT |
| R3 | within-player sd of the five features | REPORT | 29.6 deg, 26 deg, 0.221 m, 2.66 m/s, 0.243 m | REPORT |

P1e is a subset picked after the solve, so it is a look and not a test. P1f was added after review; nothing is
scored with rank 0, and P1 to P3 keep the pre-registered floor of rank 1.

The measured value of a personal model on this data (P2g) is +0.07 cm, which is nothing. Section 5 says what the
FAILs mean.

## 4. The pre-registered court test (report only)

This is written before any court session of the player exists. It is report only: a pass makes the generated
ghost a candidate to replace the averaged ghost AFTER the showcase, never before, and nothing in the coach or the
trials changes either way.

- **Hypothesis.** On the player's own court swings, a model fitted on Saturday's clean drives rebuilds each of
  Sunday's clean drives from its contact features with a smaller whole-swing error than the averaged ghost built
  from Saturday's drives.
- **Data.** Saturday's session trains (rank chosen by held-out likelihood on Saturday's swings only). Sunday's
  session tests. Swings are the hit table's clean drives with a skeleton file (`coach.baseline.is_training_drive`),
  read by `coach.hits.load_table` and `coach.own_swing.load_swing`.
- **Metric.** Per Sunday swing: the error defined in section 2 (joints 11 to 16 and 23 to 28, tau from -0.40 s to
  +0.25 s, time-weighted, cm, in Saturday's median torso length), for the model and for the mean fitted curve of
  the 8 Saturday swings nearest in the five contact features.
- **Pass bar.** The model's mean error is below the averaged ghost's AND a one-sided paired Wilcoxon signed-rank
  test over Sunday's swings (model below averaged ghost) gives p below 0.05.
- **Minimum for a verdict.** 12 usable Saturday swings and 10 usable Sunday swings. With fewer, the row says NOT
  RUN, prints no effect size or p value, and the command exits 3.
- **What falsifies it.** With at least 10 usable Sunday swings: the model's mean error at or above the averaged
  ghost's, or p of 0.05 or more.
- **Command**, from `services/` once both sessions exist (names as in `data/processed/sessions/`):

      python -m ghostgen.validate --court --train <saturday-session> --test <sunday-session> --json

  The JSON goes to `data/processed/frontier/ghostgen/validate_court.json`. Exit 0 means a PASS, 1 a FAIL, 3 NOT
  RUN, and 2 a session that is missing or cannot be read. The row is labelled PREDICTED (MOCK if either session is
  made up).

## 5. Limits and assumptions, most serious first

1. **The model does not beat the averaged ghost on real swings.** On the pro clips (REFERENCE data, PREDICTED numbers),
   P1, P2 and P3 all FAIL. Within one player the model's rebuild error (20.79 cm) is worse than the averaged ghost's
   (19.81 cm) and the mean swing's (20.25 cm), and in none of the 18 players is its mean error below the averaged
   ghost's (P1b: 0 of 18). Across players it is no better than the other players' mean swing (P2). A personal model is
   worth +0.07 cm over another player's model, which is nothing (P2g, p = 0.36). In the edit task (turning the previous
   swing into this one) the model's edit (27.44 cm) is below leaving the base swing alone (27.77 cm, p = 3.4e-11); the
   rigid shift of the arm (29.02 cm) is worse than doing nothing (p(base below shift) = 5.7e-35), so beating it (p =
   4.6e-40) says little. So nothing here supports using the generated ghost in place of the averaged one. The court test
   (section 4) is the real question; this data says to expect a FAIL there unless the player's own 240 fps swings carry
   far more structure than broadcast skeletons do.
2. **Why it fails on this data is read from report lines, not tested.** Within a player the held-out likelihood picks
   rank 1 in every fold (P1d), but rank 1 is the floor of the search, so the data may support no shared direction at
   all: on P1's folds, held-out likelihood prefers rank 0 for 17 of 18 players (P1f). Rank 1 stays the scored model, as
   pre-registered. The solves that met their targets lose too (P1e: 19.98 cm against 19.17 cm for the averaged ghost and
   19.30 cm for the mean swing, 256 swings), so failed solves do not explain P1. The contact features spread very widely
   within one player (R3: elbow 29.6 deg, stance 26 deg, hand against the front foot 0.221 m, contact height 0.243 m).
   That may be tracking noise in small broadcast players, but on this data hand_vs_front_foot_m is measured in the
   pelvis-facing frame (hips along x at contact) with the front foot picked by z in that frame, so how the pelvis turns
   at contact moves it too, and could explain its spread as well as tracking noise could (neither is tested). The solve
   tries to meet these features exactly, and fully meets them in only 44.4% of rebuilds (53.6% within 0.5 deg, 0.5 cm
   and 0.05 m/s; P1d). The gate's contour is far too wide for new swings (P3: 0.2% outside): held-out swings sit at a
   mean squared distance of 0.16 against the training swings' 1.08 (P3r), the sign of a fitted direction that has taken
   in noise a new swing does not share.
3. **The simulation is built the way the model assumes.** The MOCK swings are exactly linear-Gaussian in the weights
   with a planted rank of 3 (S0), so G1 to G3 test the fitting code and the frames, not whether real swings are shaped
   like a factor model (point 1 says they barely are, at these sizes). Every planted setting was chosen by hand
   (ASSUMED): the knob sizes, and the 5 mm pose noise from the spec, which is likely optimistic for a phone pose model
   (not measured here).
4. **Two simulation bars FAIL.** G2 (rebuild error within 1.3 x the oracle's at 60 swings) FAILs at 1.466 on seed set 0
   and 1.471 on seed set 1: the mean swing and the loadings are estimated from 60 noisy swings; with 200 swings the
   ratio is 1.204 (G2n). G7 (thinning changes the trajectory by under 2% of its range) FAILs read strictly (the largest
   change anywhere, worst swing, with pose noise): 2.97% on set 0 and 2.02% on set 1, the worst at an end of the window.
   With no pose noise the change is 0.037% (G7r), but only by construction: the MOCK curves lie inside the basis, and
   curves the basis cannot draw are not tested.
5. **The gate's habit contour is not reliable with few swings.** On MOCK data the pooled share outside is 11.7% (G3),
   but single training sets of 60 swings range from 3.3% to 18.7% (G3r). The gate also cuts the change along the
   straight path to the last point inside, which is not exactly the nearest point inside the contour. 17 of 36 MOCK
   ghosts were cut (G5r, set 0) for the hand-picked test changes. On real data the contour is inert: almost no held-out
   swing falls outside it (P3, P3r), so the own-range rule is the only limit that works there, and the habit share
   `make` prints is marked not calibrated.
6. **The pro data's "player" is a tracker slot.** On a two-player match clip a slot follows whoever its tracker holds.
   Swings flagged "tracking jumped between people" are left out, but a swap the flag missed would mix two players into
   one unit. Heading is set per swing (hips along x at contact), because a broadcast skeleton has no court. MediaPipe's
   world landmarks are metric only up to its own assumed body size, and no heights are known, so lengths use
   measure.body's assumed 0.5 m torso.
7. **The rank cap bound across players.** P2's rank stopped at the cap of 8 in all 28 held-out clips. A look past the
   cap, added after P2 was first seen and not used for any score, finds the held-out likelihood still rising at rank 24
   (P2r). The cap was not raised for the verdict, so P2 is the cap-8 model's result.
8. **The subset rule's history.** What git can show: the rule first appeared in an unreviewed snapshot (commit ad41c28)
   and is unchanged since; that snapshot already held the scoring code, so git cannot show whether anyone had run a
   score on the pro data by then; the verdict minimums were added after it, in commit 1fb08ee. What the builder states,
   which git cannot check: this build read the rule against swing counts only, kept it unchanged, and added the minimums
   and the in-fold rank rule before running any score on the pro data.
9. **Smaller points.** The shoulder turn can't be edited (its top of backswing often falls before the window). The
   averaged ghost baseline in P1 is the mean fitted curve of the 8 nearest swings, with no radius cut; the live code
   path itself is reported separately (P1c: 20.53 cm). The speed tolerance of 0.05 m/s in P1d was chosen by hand. G6's
   times are wall-clock on a shared machine, from one run of each seed set, and vary from run to run.

**Not built.** No web view, and nothing in the coach, the trials or the measuring code reads this package (by
design). No court session of the player has been scored. No noise-aware (soft) conditioning on the contact
features, which point 2 suggests might be the first thing to try after the showcase.

# ghostgen v2: a motion prior shared across players, with soft conditioning

Everything above this line is v1, unchanged: its rows still print exactly as before. v2 is added beside it.

## v2 pre-registration (written before any v2 score on real data)

v2 was designed after v1's results on all 705 usable pro swings had been seen. Those swings cannot give v2 a
fully clean test, so this section fixes, before v2 scores anything real, how v2 will be judged.

**The split** (`ghostgen/split.py`, committed on its own). The 28 clips with usable swings are sorted by
sha256("ghostgen-v2-split|" + clip name); the first 14 are TUNE, the other 14 SCORE. Both tracker slots of a
match clip are one clip, so they stay together. `python -m ghostgen.split` prints both lists with their swing
counts (counts only, no score):

- TUNE: 14 clips, 314 usable swings, 8 players with 15 or more (265 swings): asal-farag-slowmo,
  elshorbagy-farag-slowmo, coll-hesham-slowmo, farag-momen-worlds-2021, fh-drive-slowmo-a,
  fh-follow-through-lesson, elsherbini-gohar-bo-2021, topspin-fh-drive, elwelily-elsherbini-slowmo,
  asal-gaultier-toc-2020, binns-fh-session, sobhy-elsherbini-slowmo, elhammamy-aitken, pro-fh-slow-secret.
- SCORE: 14 clips, 391 usable swings, 10 players with 15 or more (312 swings): rob-slowmo-swing,
  fh-drive-slowmo-b, fh-drive-secret, elias-coll-qatar-2021, fh-drive-crosscourt, farag-options-swings,
  oncins-fh-drive, elsherbini-elhammamy-2020, elshorbagy-elias-toc-2019, sobhy-elhammamy,
  massaro-elsherbini-worlds-2013, fh-elbow-training, elshorbagy-strength, farag-coll-bo-2019.

Every design choice and setting is made on TUNE only. SCORE is run once, at the end, and reported whatever it
says. The bars and the protocol are also written in `ghostgen/prereg.py`, which the checks read.

**Bars on the SCORE half** (PREDICTED on REFERENCE pro clips):

- **V1** (headline, the ghost's real job). On the edit task (turn the player's previous swing into this one from
  this one's five contact features), v2's edit error is below v1's model edit and below the base left unchanged,
  each with a one-sided paired Wilcoxon p below 0.05.
- **V2.** On P1's rebuild task, v2 (blend included) is below the averaged ghost, Wilcoxon p below 0.05.
- **V3** (safety). v2 is never worse than the mean swing: the median per-swing error ratio is at most 1.00 on
  SCORE, and at most 1.05 within every player.
- **V4.** The 80% band covers between 70% and 90% of held-out joint positions.

**Bars on MOCK swings**, each with `--seed-set 0` and `--seed-set 1`:

- **VS1.** With planted shared and personal structure, v2 beats v1 and the averaged ghost on rebuild (each
  one-sided Wilcoxon p below 0.05).
- **VS2.** With no structure at all (true rank 0), v2 ties the mean swing: median ratio at most 1.02.
- **VS3.** The band covers 75% to 85% at its nominal 80%.
- **VS4.** The empirical Bayes pooling goes to zero when players share nothing (pooled share at most 0.10) and to
  near-full pooling when they are identical (at least 0.90).

**Protocol.** A scored player is a unit with 15 or more usable swings in the half. Everything learnt at the
population level (the basis, the prior's ranks, the between- and within-player spread, how strongly a player's
own directions are pooled, the feature noise, how much of the base swing carries over, the blend weight) is
fitted on the half's other clips: the held-out player's whole clip (both slots) is left out. The player's own
other swings then update their own mean and directions. The blend weight is chosen by nested cross-validation
inside the training clips. Features, the error, the averaged ghost, the mean swing and the base swing are v1's.
A verdict needs 30 held-out swings and 3 players, else NOT RUN (exit 3).

Also printed: the TUNE half (marked "tuned on") and all 705 swings (marked "a look, not a test", because the
design saw them). If a bar fails, the row says so with its cause backed by a printed row. No bar is loosened and
the split is not changed after SCORE is seen. The first fully clean test is new data: the player's own forehand
session (`--court`), which is NOT run in this build.

## v2.0 The result

On the SCORE half, all four pre-registered bars pass (PREDICTED on REFERENCE pro clips; section v2.3). SCORE was
run once after every design choice was fixed on TUNE, and run again after review only to print REPORT rows; V1
to V4 came out identical. What the bars show:

- **V2**: v2 beats the averaged ghost that v1 lost to: 19.40 against 19.95 cm, with 10 of 10 players favouring
  v2 (sign-flip p = 0.00098) and 5 of 5 clips (p = 0.031). The lead holds with both written on the player's
  bones, as the ghost would be shown: 20.16 against 20.67 cm, again 10 of 10 and 5 of 5 (Vbx). The "10 players"
  are 10 tracker slots in 5 match clips, and the same professionals appear in several clips and in TUNE.
  Refitting each fold without the clips that show the same named player still gives 19.45 cm and 10 of 10 (V2p).
  About half of the 0.55 cm gain comes from the averaged ghost inside the blend: v2's posterior alone is 19.67 cm
  and wins for 7 of 10 players.
- **V3**: every player's median ratio to their own mean swing is at most 0.988 (the row is MARGINAL because the
  median over all swings, 0.949, is within 10% of 1.00). It is a median, not a guarantee for every swing: 13.5%
  of swings are more than 5% worse than the mean swing, and 27.9% are worse at all.
- **V4**: the 80% band covers 78.0% overall, but under 77% for six of 10 players, and it is centred on v2's
  posterior, not on the blended ghost.
- **V1 passes but does not test editing.** With rho about 0.01, v2's edit is its rebuild from the player's pooled
  mean (19.70 against 19.67 cm), and the player's plain mean swing passes the same bar (20.43 against 28.23 cm,
  p = 3.9e-50). Do not read V1 as "v2 edits a swing better".

On MOCK swings VS1 to VS3 pass on both seed sets (VS1 is favoured by construction); VS4 fails on seed set 0. The
gains are real but small, the ghost is the player's typical swing rather than their last one, and the cleanest
test, the player's own court sessions, has not been run (section v2.6).

## v2.1 Why v1 lost, in one paragraph

v1 learnt one player's way of moving from that player's swings alone: 15 or more swings, 768 numbers each. That
is too few swings to learn which directions of change are real, so v1's rebuilt swing was noisier than simply
averaging the player's swings that had similar contact features (the averaged ghost). v1 also forced the
rebuilt swing to meet five contact features exactly, although those features are themselves noisy. v2 fixes
both: it learns the directions of change from many players at once and lets each player depart from them only
as far as their own swings justify, and it treats the features as noisy observations.

## v2.2 How v2 works

Every swing is v1's weight vector w (16 points x 3 axes x 16 orthonormal bumps = 768 numbers, contact-aligned,
in torso units), so v2 reuses v1's features, error, averaged ghost, mean swing and base swing unchanged.
Everything below is fitted inside the training folds only (`prior.py`, `condition.py`, `v2.py`).

1. **Population basis** (`prior.pick_rank`, `prior.fit`). PCA of the training players' swings,
   w = m + U c + r, with U the first L principal directions. L is chosen from 1 to 48 by the held-out
   likelihood of probabilistic PCA (Tipping and Bishop), five inner folds that keep each clip whole. PPCA's
   loadings are the principal directions, so this is also the population factor model. The s rows print the
   chosen ranks and whether the cap of 48 was hit.
2. **Between and within players**, in basis coordinates: c_ij = b + a_i + e_ij, a_i ~ N(0, T),
   e_ij ~ N(0, W_i).
   - W, the pooled within-player spread, comes from every training player's swings about their own mean, its
     off-diagonal part shrunk towards zero (Schafer-Strimmer intensity).
   - T and b are fitted by empirical Bayes with W fixed: for each direction l the players' means are
     N(b_l, t_l + W_ll / n_i), and t_l maximises that marginal likelihood over a grid that includes 0 (full
     pooling). T is diagonal: a full T from about 16 players has rank 15 at most.
   - The held-out player's own mean (from their other swings, never the held-out one) joins this fit as one
     more player (`personal(join=True)`), so a player who is unusual along a direction where the training players
     happen not to differ widens T there. This departs from prereg.py's protocol text (v2.4).
3. **Partial pooling of the player's mean and directions** (`prior.personal`).
   - Mean: mean_i = b + K_i (cbar_i - b), K_i = T (T + W_i / n_i)^-1. T is scaled up by s = max(1, d2 / L)
     for a player whose mean lies further out than T expects. This is a scale-up heuristic, not a fitted
     heavy-tailed prior: d2 is spread over all L directions, so a large gap along one direction moves s little.
     T can reach 0, which pools the mean fully.
   - Directions: W_i = (nu W + S_i) / (nu + n_i - 1), an inverse-Wishart prior with mean W (S_i: the player's
     scatter). nu is chosen by empirical Bayes from the closed-form marginal likelihood of every training
     player's scatter, each scored against the other players' W, on 29 values from 0.25 to 4096 and infinity.
     nu = infinity is zero personal departure (rank 0 personal structure); a small nu shares almost nothing.
4. **Outside the basis.** The player's mean leftover is shrunk towards zero weight by weight, with between and
   within variances estimated by moments (the held-out player joins this estimate too). The player may also
   have up to 4 own directions there: a factor model of their leftovers whose noise has the population's shape
   at the player's own level, spikes debiased (Baik-Silverstein), rank 0 to 4 by five-fold held-out
   likelihood over their own swings. A player's swings are then w = origin + D x, D = [U, own directions].
5. **Soft conditioning** (`condition.posterior`). The five contact features are noisy observations,
   f_obs = f(w) + eps, eps ~ N(0, R), with f the hit table's own formulas (v1's `features.py`). R is
   estimated in-fold: the mean square of each feature's change between a training swing's own curve and the
   same swing drawn in its player's frame (frame from their other swings), on 150 training swings, floored at
   v1's loose tolerance. The posterior mode is found by the iterated extended Kalman filter (Gauss-Newton on
   the MAP objective) with a backtracking line search. It always returns an answer: if the features cannot be
   measured at the prior mean, it returns the prior mean, marked unsettled. A stop because no step of the line
   search improved the objective is counted as settled but reported apart as stalled (s rows). The hand's
   position at contact is linear in w, so for it one step is the exact closed form (the `hand` column, a REPORT:
   a different input, and the hitting wrist at contact is one of the scored joints, so it hands the model part of
   the answer that the averaged ghost never gets).
6. **Edit.** The player's previous swing is moved towards this one by conditioning on this one's five features,
   under the player's prior moved towards the previous swing by rho, the carry-over of a swing's departure into
   the next swing (lag-one correlation, learnt in-fold).
7. **Band.** The posterior covariance, plus the variance left outside the frame and each frame's own noise,
   gives each joint a 3-D covariance at each frame; the band is its 80% ellipsoid (chi-square, 3 degrees of
   freedom), times a scale calibrated by split conformal on the nested inner rebuilds. It is centred on v2's
   posterior, not on the blended ghost that the rebuild row scores.
8. **Stacking.** The ghost is alpha x (v2 posterior) + (1 - alpha) x (averaged ghost), alpha on 0, 0.1, ..., 1
   chosen by four-fold nested cross-validation over clips inside the training clips (6 swings of each inner
   player with 8 or more). The s rows print alpha for every fold.
9. **Writing a ghost** (`v2.ghost_frames`). The model's curve at the player's median torso, then every bone
   set to the player's own length (v1's `body.project_bones`). The s rows print the largest bone error left.
   Every error row scores each method's curve before bone projection, as v1 does; the b row scores the
   bone-fixed blend the same way, as a REPORT.

**What is learnt where.** A held-out player's swings and features never touch the population basis, W, nu, the
within-player leftover spread, R, rho, alpha or the band scale: all of those are fitted on the other clips (both
tracker slots of the held-out clip are left out). The player's own other swings (leave one out; never the
held-out swing) set their own posterior: their pooled mean, their directions, their own directions outside the
basis, and, through the join, their place in the fit of b, T and the between-player leftover spread. A test
perturbs a held-out swing's weights and frames and checks that none of its predictions move. Folds and halves
split clips, not people: the same professional can appear in a training clip (V2p refits without them).

## v2.3 The checks

Run from `services/` (the times are wall-clock on a shared machine, several runs at once):

    python -m ghostgen.validate2 --synthetic --seed-set 0   # MOCK, 190 s here
    python -m ghostgen.validate2 --synthetic --seed-set 1   # MOCK, 195 s here
    python -m ghostgen.validate2 --real --half score        # the verdicts, 229 s here
    python -m ghostgen.validate2 --real --half tune         # "tuned on", 265 s here (at 6584336)
    python -m ghostgen.validate2 --real --half all          # "a look, not a test", 466 s here (at 6584336)

`--real` with no `--half` runs all three in one go. Row S2 prints every setting chosen by hand (ASSUMED), S3 the
MOCK players, R5 the split's counts. Exit codes follow v1: 1 for any FAIL; 3 when a verdict row is NOT RUN or
when nothing was compared, which is why `--half tune` and `--half all` (REPORT rows only) exit 3; 2 for a usage
error. A PASS within 10% of its bar is printed MARGINAL.

The x, b, m and p rows were added after the independent review (ghostgen_v2_review.md, kept outside the repo),
and the bx row after the lead's review, as REPORT rows only. The TUNE and ALL numbers below are from the runs at
6584336, before those rows existed; no model value changed since (checked on SCORE and both MOCK seed sets,
below).

### SCORE half: the pre-registered test (PREDICTED on REFERENCE pro clips)

Run once for the verdicts, at commit 6584336, after every design choice had been made on TUNE (see v2.4):
`9 lines: 4 PASS (1 MARGINAL: V3), 0 FAIL, 5 REPORT, 0 NOT RUN; 301 s; exit 0`. Re-run after review at 977d096
only to print the new REPORT rows: `16 lines: 4 PASS (1 MARGINAL: V3), 0 FAIL, 12 REPORT, 0 NOT RUN; 229 s;
exit 0`. Re-run once more at 11c4d73 only to print the bx row asked for in the lead's review: `17 lines: 4 PASS
(1 MARGINAL: V3), 0 FAIL, 13 REPORT, 0 NOT RUN; 165 s; exit 0`. V1 to V4 (their values, numbers and verdicts in
the JSON), Vd and Vc are identical in all three runs.

312 of 391 usable swings, 10 players (10 tracker slots in 5 match clips):

| Bar | What | Bar value | Value | Result |
|---|---|---|---|---|
| V1 | edit: v2 / v1's model edit / base, cm | p < 0.05 each | 19.70 / 27.94 / 28.23; p 1.3e-50, 1.4e-50 | **PASS** |
| V2 | rebuild: v2 (blend) / averaged ghost, cm | p < 0.05 | 19.40 / 19.95; p 9.4e-18 | **PASS** |
| V3 | v2 over mean swing: median; worst player | 1.00; 1.05 | 0.949; farag-coll-bo-2019-p2 0.988 | **PASS** (MARG.) |
| V4 | held-out joint positions in the 80% band | 70% to 90% | 78.0% (by player 65% to 86%) | **PASS** |

REPORT rows of the same run:

| Row | What | Value |
|---|---|---|
| Vd | prior, post., blend, hand, av. ghost, mean, v1 (cm) | 20.32 / 19.67 / 19.40 / 18.73 / 19.95 / 20.43 / 21.07 |
| Vd | p(posterior below averaged ghost); p(hand below averaged ghost) | 0.0028; 3.9e-15 |
| Vs | prior rank (cap hit in 0 of 5 folds); nu; rho; blend weight | 30 to 37; 45.3; 0.008 to 0.019; 0.4 to 0.5 |
| Vs | own directions at the cap of 4; bone error | 306 of 312 swings; 2.2e-13 mm |
| Vs | posterior settled; of all swings, stalled; stopped by the tolerance | 71.8%; 55.1%; 16.7% |
| Vc | v2's baselines against v1's own, largest difference | 0 cm |
| V1x | v2 edit minus v2 posterior (correlation) | +0.03 cm (0.994) |
| V1x | mean swing; p(below base); p(below v1 edit) | 20.43 cm; 3.9e-50; 1e-49 |
| V2x | blend below averaged ghost: players; clips | 10 of 10, p = 0.00098; 5 of 5, p = 0.031 |
| V2x | posterior alone below averaged ghost: players; clips | 7 of 10, p = 0.04; 4 of 5, p = 0.062 |
| V2x | blend below posterior (what the averaged ghost adds): players | 9 of 10, p = 0.0049 |
| V2m | model-free mix 0.3 x mean swing + 0.7 x averaged ghost (weight from TUNE) | 19.83 cm; p 0.00013 |
| V2m | v2's blend below that mix: players | 10 of 10, p = 0.00098 |
| V2p | without same-name clips (9 drops): blend / posterior / averaged ghost | 19.45 / 19.66 / 19.95 cm |
| V2p | blend below averaged ghost: players; swing-level p | 10 of 10, p = 0.00098; 2.9e-22 |
| V3x | worst player's median ratio; swings over 1.05; swings over 1.00 | 0.988; 13.5%; 27.9% |
| V4x | coverage of each player, lowest first | 65, 71, 73, 75, 75, 76, 81, 82, 83, 86% |
| Vb | blend on the player's bones / before bone projection, cm | 20.16 / 19.40 |
| Vbx | on the player's bones: blend / averaged ghost / mean swing, cm | 20.16 / 20.67 / 21.27 |
| Vbx | blend below averaged ghost on bones: players; clips | 10 of 10, p = 0.00098; 5 of 5, p = 0.031 |

Every p in the x, m and p rows marked "players" or "clips" is a sign-flip test counting each player or clip once.
The p values in V1, V2 and Vd are swing-level Wilcoxon tests that treat the 312 swings as independent; they are
secondary. V3 is MARGINAL because its median (0.949) is within 10% of 1.00. V4's bar is on all swings together;
the band covers under 77% for six of 10 players. The bone-fixed ghost scores 0.76 cm worse than the curve every
other row scores (Vb), so the numbers above are of the curve before bone projection. The bx row, added after the
lead's review, puts the averaged ghost and the mean swing on the same bones: the blend still leads, 20.16 against
20.67 cm, for 10 of 10 players and 5 of 5 clips, so the ghost that would be shown beats the averaged ghost too.

### TUNE half ("tuned on": every design choice was made here)

Summary line: `9 lines: 0 PASS, 0 FAIL, 9 REPORT, 0 NOT RUN; 265 s; exit 3`. 265 of 314 usable swings, 8 players.

| Row | What | Value |
|---|---|---|
| T1 | edit: v2 / v1's model edit / base, cm; p against each | 19.48 / 26.85 / 27.22; 1.6e-42, 1.1e-42 |
| T2 | rebuild: v2 (blend) / averaged ghost, cm; p | 19.14 / 19.65; 4.3e-18 |
| T3 | v2 over the mean swing: median; worst player | 0.959; fh-drive-slowmo-a 0.977 (0 of 8 over 1.05) |
| T4 | band coverage | 84.1% (by player 76% to 95%) |
| Td | prior, post., blend, hand, av. ghost, mean, v1 (cm) | 20.02 / 19.48 / 19.14 / 18.93 / 19.65 / 20.03 / 20.46 |
| Ts | prior rank (cap hit in 0 of 5); nu; blend weight; settled | 11 to 35; 32 to 128; 0.4 to 0.6; 79.6% |

### All 705 usable swings ("a look, not a test": v2's design saw v1's results on them)

Summary line: `9 lines: 0 PASS, 0 FAIL, 9 REPORT, 0 NOT RUN; 466 s; exit 3`. 577 of 705 usable swings, 18 players.

| Row | What | Value |
|---|---|---|
| A1 | edit: v2 / v1's model edit / base, cm; p against each | 19.45 / 27.44 / 27.77; 3.2e-91, 2.1e-91 |
| A2 | rebuild: v2 (blend) / averaged ghost, cm; p | 19.19 / 19.81; 6.1e-29 |
| A3 | v2 over the mean swing: median; worst player | 0.949; asal-gaultier-toc-2020-p1 0.975 (0 of 18 over 1.05) |
| A4 | band coverage | 79.3% (by player 71% to 94%) |
| Ad | prior, post., blend, hand, av. ghost, mean, v1 (cm) | 20.16 / 19.45 / 19.19 / 18.62 / 19.81 / 20.25 / 20.79 |
| As | prior rank (cap hit in 10 of 10); nu; blend weight; settled | 48; 45.3 to 64; 0.5 to 0.7; 67.2% |

The averaged ghost, the mean swing and v1 on all swings (19.81, 20.25, 20.79 cm) are the same numbers v1's P1
prints above, and the c rows print 0 cm between v2's baselines and v1's own, so the comparison is like for like.

### MOCK checks (every number MOCK; the generator's settings are ASSUMED, row S3)

| Bar | Bar value | Seed set 0 | Seed set 1 |
|---|---|---|---|
| VS1 | p < 0.05 each | 3.590 / 4.226 / 4.280: **PASS** | 3.749 / 4.339 / 4.346: **PASS** |
| VS1 p | below v1; below averaged ghost | 7.9e-09; 7.5e-19 | 5.5e-09; 2.5e-17 |
| VS2 | at most 1.02 | 0.982: **PASS** (MARGINAL) | 0.980: **PASS** (MARGINAL) |
| VS3 | 75% to 85% | 78.6%: **PASS** (MARGINAL) | 80.2%: **PASS** (MARGINAL) |
| VS4 | 0.10; 0.90 | 0.001, 0.130; 0.797, 1.000: **FAIL** | 0.001, 0.095; 1.000, 1.000: **PASS** (MARGINAL) |

VS1: rebuild error of v2 (blend) / v1 / averaged ghost, cm, 200 held-out swings of 10 players. VS2: no shared
direction (the pre-registration's "true rank 0"; the generator's per-weight variances are unequal, so PCA may
keep a few directions), median of v2 over the mean swing. VS3: band coverage on VS1's swings. VS4: pooled share
of the mean and of the directions when players share nothing (at most 0.10), then when they are identical (at
least 0.90).

**VS1 is favoured by construction**: the "structured" generator plants exactly v2's own model (a shared basis
plus personal directions with Gaussian noise; `v2synth.py`), and the row says so. MOCK errors are about 4 cm,
against about 20 cm on real swings. **The MARGINAL marks on VS2 and VS3 carry no information**: every passing
VS3 value is within 10% of one end of its 75% to 85% range, and VS2's tie sits near its 1.02 bar by design.

Summary lines (the runs after review, at 977d096; every VS value, number and verdict is identical to the runs at
6584336): seed set 0 `8 lines: 3 PASS (2 MARGINAL: VS3, VS2), 1 FAIL (VS4), 4 REPORT, 0 NOT RUN; 190 s; exit 1`;
seed set 1 `8 lines: 4 PASS (3 MARGINAL: VS3, VS2, VS4), 0 FAIL, 4 REPORT, 0 NOT RUN; 195 s; exit 0`.

**Why VS4 fails on seed set 0, from the printed VS4d row.** Identical players: empirical Bayes put the
between-player spread above zero in 2 of the 3 basis directions (VS4d: "2 of 3"; seed set 1: "0 of 3"), so the
mean is pooled 0.797, and 0.825 with the scale-up heuristic off: the heuristic is not the cause. With 10
players, a point estimate of the between-player spread lands above zero by chance often. Players sharing nothing:
the empirical Bayes pick nu = 2.83 (its marginal likelihood is 11.0 above infinity's), and with 20 swings a player
the directions' pooled share is 2.83 / (2.83 + 19) = 0.130, over the 0.10 bar. The bar is kept as written.

VS1d prints the parts on seed set 0: posterior 3.569 cm, pooled prior alone 5.264, mean swing 5.256; edit v2
3.586, v1 5.516, base 7.178. Both seed sets were seen during development (v2.4), so the MOCK bars are checks of
the code against a known answer, not clean tests.

## v2.4 What git shows, and what changed after seeing results

**What git shows** (`git log --format='%h %ci %s'` on this branch, oldest first):

- f2f6cd8, main with v1 merged: no v2 file.
- 6ed8127, 2026-12-07 23:58:22 +0000: `split.py`, `prereg.py`, `tests/test_split.py` and the pre-registration
  section of this doc. No v2 model code is in this commit or any earlier one.
- e7590db, 2026-12-08 00:37:25 +0000: the v2 model code (`prior.py`, `condition.py`, `v2.py`, `v2synth.py`,
  `checks2.py`, `validate2.py`, `tests/test_v2.py`). Its message says the SCORE half had not been run.
- 6584336, 2026-12-08 00:47:50 +0000: the last design change (below) and the bone-fixed writer.
- a2cfb27, 2026-12-08 00:59:36 +0000: this doc only.
- After the independent review: 97310e4 (stalled posteriors counted apart, the bone-fixed ghost scored,
  prediction split from scoring), 977d096 (REPORT rows, a missing court session made NOT RUN, tests), 7c61124
  (a faster test only), then this doc; then 11c4d73 (the bx row: the averaged ghost and the mean swing on bones,
  after the lead's review) and a doc update. The code commits say no V or VS value changes; the runs above show
  it.
- `git diff 6ed8127 HEAD -- services/ghostgen/prereg.py services/ghostgen/split.py` is empty.

**What I claim and git cannot show.** v2's code existed uncommitted in the worktree between 6ed8127 and e7590db,
and was run on TUNE and on MOCK during that time. The first v2 run on any real swing was after 6ed8127 (the
earliest saved dev output is from 00:03 UTC). The SCORE half was run once for its verdicts, at 6584336, at about
00:48 UTC, and its rows above are what it printed. After review it was run once more, at 977d096, only to print
the new REPORT rows; V1 to V4 came out identical (values, numbers and verdicts in the two JSON files). Neither the
TUNE runs nor the SCORE runs are recorded in git.

**Changes made after seeing results**, in order (all on TUNE or on MOCK seed sets 0 and 1; none after SCORE):

1. A full between-player spread T, fitted from fewer players than directions, pooled every player's mean fully
   along most directions, and the pooled mean alone was worse than the player's raw mean on TUNE. T became
   diagonal.
2. The player's mean outside the basis (the offset) and the scale-up heuristic on T were added after
   fh-drive-slowmo-a (a single-player coaching clip) was hurt by pooling on TUNE.
3. On MOCK seed set 0 with planted personal directions, v2 lost to the averaged ghost and the blend weight went
   to 0: the population basis cannot hold a player's own directions. The player's own directions outside the
   basis were added, with conditioning in the player's frame.
4. The band was too wide on MOCK (it counted the player's own directions twice): it now uses only what the
   player's frame leaves out.
5. The within-player spread was shrunk towards a scaled identity, which distorted the PCA coordinates; it is now
   shrunk towards its own diagonal.
6. VS3 failed (the band covered under 75% on MOCK, on both seed sets in dev runs): the band scale is now
   calibrated by split conformal on the nested inner rebuilds.
7. EM for T crawled towards zero and stopped short; the identical-players unit test failed. T is now fitted by
   an exact grid search of its marginal likelihood. This did not fix VS4 on seed set 0.
8. On TUNE, validate2 at e7590db printed T3's worst player fh-drive-slowmo-a at 1.066, over the 1.05 bar.
   The held-out player's own mean now joins the empirical Bayes fit of the between-player spread (in the basis
   and outside it). At 6584336 T3 prints 0.977 for that player.
9. VS4d gained two columns (directions with a between-player spread above zero; swings per player) after VS4
   failed on seed set 0, to print the cause. A reporting change only.

10. After SCORE, following the independent review: REPORT rows only (the x, b, m and p rows, the stalled count,
    clearer row wording), and `--court` with a missing session now gives NOT RUN and exit 3 instead of exit 2. No
    model value changed.

The bars, the split and the minimums did not change after 6ed8127 (prereg.py and split.py are byte-identical).
**Two changes depart from prereg.py's protocol text**, both made on TUNE or MOCK before SCORE: (a) change 8: the
held-out player's other swings, never the held-out swing, join the fit of b, T and the leftover between-player
spread, although prereg.py says the held-out player's swings never touch those; (b) change 6: the band is
multiplied by a scale calibrated in the inner folds (0.92 to 1.08 on SCORE), although prereg.py defines it as the
posterior predictive at the chi-square(3) 80% point. Neither uses the held-out swing.

## v2.5 The court test (the first fully clean test; NOT run in this build)

    python -m ghostgen.validate2 --court --train <session> --test <session>

The pro clips are REFERENCE data that v2's design has seen in part (TUNE, and v1's results on all of them). The
first fully clean test is the player's own court sessions, recorded after this build: `--court` fits the
population level on all usable pro swings, turns the court swings about the vertical so the hip line at contact
matches the pros' heading, takes the player's personal prior from the `--train` session and rebuilds every
`--test` drive (row C2: PASS when v2's mean error is below the averaged ghost's with a Wilcoxon p below 0.05,
"N of M drives" printed). Left-handed sessions, missing or unreadable sessions (since 977d096; before, exit 2)
and too few drives give NOT RUN and exit 3. The unit tests run it end to end on MOCK sessions only. It reads only
`data/processed/sessions`; it never opens blind-trial output.

## v2.6 Limits, most serious first

1. **V1 passes but does not test editing, and the ghost is the typical swing, not the last swing.** The
   carry-over rho is 0.008 to 0.019 on SCORE (Vs), so v2's edit is its rebuild from the player's pooled mean
   (edit minus posterior +0.03 cm, correlation 0.994; V1x), and the player's plain mean swing passes the same bar
   (20.43 against 28.23 cm, p = 3.9e-50). Do not read V1 as "v2 edits a swing better". For a coach the ghost
   shows "your usual swing, adjusted to these contact features", not "this swing, changed".
2. **The evidence for V2 is 10 of 10 players (5 of 5 clips), not the swing-level p.** The 10 players are 10
   tracker slots in 5 match clips, so 5 of 5 clips (p = 0.031) is the smallest p five clusters can give. The same
   professionals appear in several clips and in TUNE; refitting without them changes little (V2p). About half of
   the 0.55 cm gain is the averaged ghost inside the blend: the posterior alone wins for 7 of 10 players (p =
   0.04) and 4 of 5 clips (p = 0.062).
3. **The rebuild bar is low.** A model-free mix, 0.3 x the mean swing + 0.7 x the averaged ghost with its weight
   chosen on TUNE, also beats the averaged ghost (19.83 cm, swing-level p = 0.00013; V2m). v2's blend beats that
   mix too, for 10 of 10 players.
4. **Small absolute gains, and V3 is a median.** 0.55 cm on errors near 20 cm from broadcast clips at 25 to 30
   frames a second. Every player's median ratio to their mean swing is at most 0.988, but 13.5% of swings are
   more than 5% worse than the mean swing and 27.9% are worse at all (V3x).
5. **The band** covers 78.0% overall but under 77% for six of 10 players (V4x), and it is centred on v2's
   posterior, not on the blended ghost.
6. **The hand row hands the model part of the answer.** The hand-only posterior (18.73 cm, Vd) conditions on the
   hitting wrist's position at contact, and that wrist is one of the scored joints; the averaged ghost never gets
   that input. So it does not show the five features to be poor predictors, though they are noisy (v1's R3
   prints the within-player standard deviation of the two angles as 29.6 and 26 degrees).
7. **The posterior rarely settles properly.** 71.8% of SCORE posteriors stop before the step limit, but 55.1% of
   all swings stop because no step of the line search helped (stalled), and only 16.7% by the tolerance (Vs). The
   answer is still the best point found (the objective never rises), but it is not a proven mode.
8. **Search ceilings hit, and the own-direction criterion is not discriminating.** The player's own directions
   sit at the cap of 4 for 306 of 312 SCORE swings (Vs), and the population rank at the cap of 48 in every fold
   on all swings (As; not on TUNE or SCORE). The review's probe (probe_owncap.py, not printed by validate2) found
   that with a cap of 12 the criterion picks 5 to 9 directions, and that on pure noise whose per-weight shape is
   off the population's it picks 2 to 4. So "own directions at the cap" may be partly a noise-shape mismatch,
   not personal style; the effect on error is unknown. Higher caps were not tried, because the design was frozen.
9. **The scored curve is not the written ghost.** Every error row scores the curve before bone projection, as v1
   does. Written on the player's bones, the blend scores 20.16 cm against 19.40 (Vb). Bone projection costs every
   method about as much: on the same bones the averaged ghost scores 20.67 cm and the mean swing 21.27, and the
   blend still leads the averaged ghost for 10 of 10 players and 5 of 5 clips (Vbx).
10. **VS4 fails on seed set 0** (v2.3), VS1 is favoured by construction, and the MARGINAL marks on VS2 and VS3
    carry no information.
11. **Report only.** Nothing in the coach, the trials, the measuring code or the web app imports ghostgen (a test
    enforces it). No web view shows a v2 ghost yet. If ghost_frames' output is ever saved, it must carry PREDICTED
    and report_only.
