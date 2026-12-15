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
