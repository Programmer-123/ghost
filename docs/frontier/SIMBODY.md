# simbody: can a simulated body tell which swing change helps which player?

Report only. Nothing in Ghost or Regroove imports this package, and nothing it says may reach a player as advice.
Simulated numbers are SIMULATED. Real numbers are lab measurements from other people's players, in baseball.

## 1. The question

If a coach's fix could be tried on a simulated copy of a player first, bad fixes could be dropped before anyone
swings. That needs two things to be true. The simulated body must predict what a change does to a real swing, and
it must know that the same change does different things to different players. The second is the hard one.

A review of these simulations in sport (McErlain-Naylor, King and Felton, Applied Sciences 2021) calls them
"indicative rather than prescriptive". We found no study in it where a real athlete made the simulated change and
the gain was checked.

## 2. The real players

OpenBiomechanics batting data (Driveline Baseball): 98 hitters, 677 swings, 4 to 9 each, marker motion capture,
measured bat speed. Research use only (CC BY-NC-SA 4.0, commercial use excluded), so no data is in this repo and
nothing tuned on it may go into a paid product.

There is no squash or tennis set with several measured swings per person and a measured racket speed that we could
find in the open, so the test is in batting. A pass would still need a squash repeat.

Split fixed by seed: 33 players to build on, 65 locked.

## 3. The simulated body

Hips, torso, arms, hand reach and bat. The arms and bat move in the player's own swing plane. Five muscle groups
weaken as they shorten faster and take 40 ms to switch on. Body and bat inertia come from height, weight and the
bat; shares of body mass are ASSUMED. The equations are checked against MuJoCo in the tests.

Each body is fitted to one player's average swing: path, time to contact and speed. The fit never sees how that
player's speed changes from swing to swing, so that is a fair thing to test. Muscles are cued by how far the
shoulders have turned.

Then each real swing's starting position and speeds go into that player's body, and it predicts the bat speed.

## 4. The plan, committed before the 65 locked players were read

Everything is within a player: each swing against that player's own average. The simple rule it must beat is one
set of slopes for everyone (ridge, on the same nine starting measurements plus where the ball was), learned from
other players. Bars are in `simbody/evaluate.py`.

- G0, the body fits: speed error at most 1.5 mph, median path error at most 10 degrees.
- T1, it predicts swing-to-swing change: correlation at least 0.20 with its 95% range above zero, and adding it to
  the simple rule cuts error by at least 2% with its range above zero.
- T2, it knows who (the main test): the part of the prediction that differs between bodies has the right sign, beats
  1,000 shuffles where players get each other's bodies (p below 0.05), and cuts error by at least 1%.
- T3, it gets the direction of six named changes right: at least 3 are clear in the real swings, and at most 1 of
  those has the wrong sign.
- Power: planted worlds where the personal part is real at the simulator's own size. Below 80% found, a failed T2
  reads "cannot tell", not "no".

**Useful means G0, T1 and T2 all pass.** T1 with relearned muscle timing is reported but cannot rescue a fail. The
group's typical muscles come from the 33 build players. The locked players are run once.

On the 33 build players (seen while building, so not evidence): G0 passed (0.6 mph, 7.0 degrees), T1 failed
(correlation -0.04), T2 failed (p 0.14), power 82%. Three versions of the muscle cueing were tried; none did better.

## 5. Limits known before the run

- Swing-to-swing differences are not coached changes. A harder swing changes many things at once.
- Hitters swing in one plane here, the feet and the forward move are left out, and the hips' muscles stand in for
  the legs.
- Marker noise makes real slopes look smaller than they are.

## 6. Result (one run on the 65 locked players, 438 swings, 22 Dec 2026)

Plan committed in e2f825a, run after it. **Not useful: T1 and T2 both fail. Do not use it to pick or rank fixes.**

| check | bar | result | verdict |
|---|---|---|---|
| G0 body fits | 1.5 mph, 10 deg | 0.7 mph, 6.9 deg | pass |
| T1 swing-to-swing correlation | 0.20 | 0.01 (-0.12 to 0.12) | fail |
| T1 error cut on top of the simple rule | 2% | -0.5% (-1.2 to 0.2) | fail |
| T1 with relearned timing (cannot rescue) | same | 0.09; 1.1% (-1.0 to 3.1) | fail |
| T2 right body beats swapped bodies | p below 0.05 | p 0.027, coefficient 0.48 | pass |
| T2 error cut | 1% | 0.2% (-1.4 to 1.7) | fail |
| T3 direction of named changes | 3 clear, 1 wrong | 3 clear, 1 wrong | pass, at the limit |
| power for T2 | 80% | 60 of 60 planted worlds found | the no is a real no |

A body can copy a player's average swing closely and still say nothing about what happens when the swing changes.

The one wrong direction is the one coaches talk about most. In the real swings, 5 degrees more hip-shoulder gap at
the start went with 1.0 mph more bat speed (0.5 to 1.5). The simulated bodies said about zero.

The simple rule, one set of slopes for everyone, predicts unseen hitters' swing-to-swing changes with a correlation
of 0.56 and 17% less error. Most of that is where the ball was (14% alone); the starting position alone gives 3%.

### Looked at afterwards (not evidence, ideas only)

- T2's right sign is fragile: leaving out one player takes its t value from 2.5 to 1.1.
- Players do seem to differ in what helps them (p 0.003 on the 65, 0.22 on the 33). So "which fix for whom" looks like
  a real question. Neither body size nor usual bat speed answers it: rules using them did worse than one rule for all.

## 7. What it means

- No simulated fixes for players or coaches, and no simulated swings as training data for the coach model.
- Trying a change for a set of real swings and measuring stays the way to find out whom it helps.
- Reopen only with data where people were asked to make a change and the result was measured. The 65 players are used
  up: a new version needs new people.

To repeat the run: `python -m simbody --help`. It needs numba, scipy and pandas (numba is not in requirements.txt;
the tests skip without it), and `hitting_landmarks.zip` from the OpenBiomechanics release `dataset-v1`.
