# Model report: does the swing predict the ball?

**TEMPLATE. The data day is Sat 5 Dec 2026 and the held-out day is Sun 6 Dec. Nothing below is a result yet.**

A small model learns how my own forehand straight drives send the ball: ball speed, wall height and wall sideways position, from about ten numbers measured at contact. It is tested on drives it never saw. If it does not beat predicting my average, this report says so first, and the coach's fix finder stays on the hand-written rules, marked "RULES, not learned". This report holds claim C4 and the with/without-watch part of C3 (`docs/showcase/CLAIMS.md`).

## How this file is filled in

1. Build Saturday's hit table (Prompt 8), so `data/processed/sessions/2026-12-05-data1/hits.parquet` exists.
2. From inside `services/`, with the Python environment active, test on held-out blocks (leave one block out, rotating through all ten):

   ```
   python ../scripts/model_report.py 2026-12-05-data1
   ```

3. On Sunday, after Sunday's hit table is built, train on Saturday and test on Sunday (claim C4):

   ```
   python ../scripts/model_report.py 2026-12-05-data1 --test 2026-12-06-data2
   ```

Each run fills every number block below, writes four plots to `docs/showcase/img/`, stores the model in `data/processed/models/<player>.json` (git-ignored), and writes `c4` and the with/without-watch part of `c3` in `docs/showcase/results.json`.

Rules for this file:

- Text between `<!-- numbers:... -->` and `<!-- /numbers:... -->` is written by the script. Don't edit it by hand: run the script again. Everything outside those blocks is written by hand and the script leaves it alone.
- Every number comes from `services/model` on the hit table. Only clean drives are used, and the report says how many that leaves.
- Every score is on held-out drives: a block the model never trained on, or a day it never trained on. The shuffle test refits the model on 1,000 shuffles of the outcomes, so a score that only luck could reach is not counted.
- Made-up input (MOCK) and dry runs on old recordings are never written into this file, `results.json` or the real stored model. The script refuses unless they go to other paths.
- Ball values are PREDICTED; the measured ones come from the hit table (claim C2).

## The verdict

<!-- numbers:verdict -->
_Not filled yet: run step 2._
<!-- /numbers:verdict -->

## The data

The fixed feature list (`services/model/data.py`): from the watch, forearm roll, roll rate and heading change; from video, elbow angle, shoulder turn, stance, hand position against the front foot, hand speed and contact height. The outcomes: ball speed, wall height and wall sideways position. The groups held out are the ten blocks (normal, slow, hard, early, late, open face, closed face, big shoulder turn, arm only, normal again).

<!-- numbers:data -->
_Not filled yet: run step 2._
<!-- /numbers:data -->

## Held-out error

Mean absolute error and R squared of each model on held-out drives. The models, simplest first:

- predict the average: the training rows' mean;
- the hackathon's assumed physics: `services/physics/compare.py` on the hit's own skeleton, with no fix applied, from the hit's contact point (it needs each hit's skeleton file);
- ridge regression, its penalty chosen by leave-one-out on the training rows;
- a Gaussian process, which gives each prediction a range. It was chosen over gradient boosting with quantiles because there are only about 190 drives, and its range widens away from the drives it learned from, which the smallest fix needs. This is the model the coach uses;
- grey box: ridge predicts launch speed and angles, then `services/physics/ball.py` carries the ball to the front wall.

<!-- numbers:table -->
_Not filled yet: run step 2._
<!-- /numbers:table -->

## 80% ranges

<!-- numbers:coverage -->
_Not filled yet: run step 2._
<!-- /numbers:coverage -->

## Shuffle test

<!-- numbers:shuffle -->
_Not filled yet: run step 2._
<!-- /numbers:shuffle -->

## Camera only, watch only, both (claim C3)

<!-- numbers:ablation -->
_Not filled yet: run step 2._
<!-- /numbers:ablation -->

## One day on another (claim C4)

Train on Saturday's drives, test on Sunday's. When this has run, the verdict and every table above are about Sunday, and the leave-one-block-out table moves here.

<!-- numbers:cross -->
_Not filled yet: run step 3._
<!-- /numbers:cross -->

<!-- numbers:lobo -->
_Not filled yet: run step 2._
<!-- /numbers:lobo -->

### Re-centred on the day's first ten hits

A separate row, never mixed into the tables above.

<!-- numbers:recentre -->
_Not filled yet: run step 3._
<!-- /numbers:recentre -->

## Plots

Predicted against measured for each outcome (Gaussian process, held-out drives, with 80% ranges), and the ablation.

<!-- numbers:plots -->
_Not filled yet: run step 2._
<!-- /numbers:plots -->

## The smallest fix and the coach

For each edit in `services/physics/ghost.py`, the smallest fix tries sizes that keep the changed number between my own 10th and 90th percentile. It applies the edit to each hit's skeleton, re-measures the edited skeleton with the same code that measures real swings, and asks the Gaussian process for the change in the ball. Forearm roll has no joint in the skeleton, so the watch number is shifted directly. Single changes are ranked by the low end of the PREDICTED gain in miss distance, and nothing is returned when no low end is above zero. The coach's own rules still apply on top: a 5-ball retest must be able to see the gain, and the changed swing must be near ones I have played.

The coach's `find_smallest_fix` uses this model only when it passes the gate fixed on 3 Dec 2026 (`docs/showcase/TRIAL_RULES.md`). Wall height and wall sideways are tested separately: each must beat predict-the-average on held-out drives with shuffle p below 0.025, and both must pass. Only unseen real swings count, so only step 3 can open the gate: after step 2 the stored model has been refitted on every block it held out. This is decided again from the stored numbers every time the coach asks, never written down as a yes or no. Otherwise the coach stays on RULES and says so.

<!-- numbers:model -->
_Not filled yet: run step 2._
<!-- /numbers:model -->

## What the model predicts well, and what it does not

_To write by hand after step 3, from the verdict above. If it does not beat the average, say so first._
