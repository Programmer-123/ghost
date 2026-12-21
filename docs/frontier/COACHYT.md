# coachyt: a first coach model trained on YouTube coaching clips

Owner: aryan. Package: `services/coachyt/`. Report only: nothing in the product reads it yet.

**Provenance.** Everything here is derived from the YouTube clip set and is tagged
`{"derived_from": "youtube_poc", "product_use": "coaching_model_only_no_media"}`. No video, still, link, title,
channel name or caption is stored in this repo or written to any result. The clips stay on aryan's Mac.

## 1. The question

Give the model a skeleton of someone moving, the sport and the stroke. Can the movement itself tell us
(a) which part of the body a coach would talk about, and (b) whether a named point is being done wrong or right,
for coaches and videos the model has never seen, better than simple methods that never look at the movement?

## 2. What the labels hold (counted 21 Dec 2026, 23:36 London, before any model existed)

| | |
|---|---|
| Usable checked clips | 7,417 rows, 7,409 clips, 2,517 videos, 724 channels |
| Who is on screen | coach demonstrating 5,321, several people 1,482, professional 444, **learner 169** |
| What the clip shows | the fix 3,219, neutral 2,855, the fault 706, both side by side 438, unclear 199 |
| Fault or fix, one person on screen | 3,404 rows, of which learners: 75 |
| Two checking models, 103 clips both called usable | same body-part group 85%, same fault/fix/neutral answer 67% |
| ... the 47 clips where both gave a clear fault or fix | same answer 47 of 47 |

Two things follow. Fault against fix is a clean label, neutral is not, so the test uses only fault and fix. And 98% of
the clips do not show a learner, so this data cannot prove the model works on a player's own faults. A coach acting
out a fault may move differently from a player who has it.

## 3. The test, fixed before any result

- **Unseen coaches.** Five folds by channel. Two channels that posted the same video count as one. Every score is on
  channels the model never trained on. Settings are chosen on a further set of held-back channels, never on the test.
- **Scored rows.** Rows with one person on screen. Rows with several people are used for training at half weight only,
  because the skeleton may be the wrong person.
- **Methods that never see the movement.** Share of each answer by sport and stroke. A linear model on sport, stroke,
  body part, phase and the words of the cue.
- **Simple movement models.** 220 plain measurements (joint angles, leans, turns, speeds) into a linear model and
  into boosted trees.
- **The network.** A small encoder that reads the skeleton as a sequence, first trained to fill in hidden pieces of
  movement (no labels), then trained on all tasks together. Three copies averaged.
- **The pick.** For each fold and task the model with the best score on the held-back channels is "the pick". The
  bars below are judged on the pick, so choosing a winner after seeing the test is not possible.
- **Ranges.** 95% ranges come from resampling whole channels 1,000 times.

## 4. Pass bars (frozen 21 Dec 2026, before any model was run)

- **Y1, the skeletons carry information.** The sport, named from movement alone, is right at least 60% of the time
  and at least 15 points more often than always guessing the commonest.
- **Y2, where a coach would look.** The body-part group is right at least 5 points more often than the best method
  that never sees the movement, with the range above 0.
- **Y2b, the same when playing, not explaining.** On learner and professional clips only, the gain is above 0 with
  its range above 0.
- **Y3, fault or fix.** Area under the curve at least 0.65, and at least 0.03 above the best method that never sees
  the movement, with the range above 0.
- **Y4, fault or fix on learners.** Area under the curve at least 0.65 on at least 200 learner rows. Fewer rows means
  "too few to tell".
- **Y5, trust.** Of the tenth of clips it is surest show a fault, at least 80% do.
- **Y6, the right cue out of ten.** Given the real cue and nine from other channels for the same sport and stroke, it
  picks the real one at least 15% of the time (chance is 10%), with the range above 10%.
- **K1, is a network needed?** The network beats the best simple movement model by 1 point (body part) or 0.01 (fault
  or fix) with its range above 0. If not, the simple model is the one to keep.

What may be said afterwards:

- **"Good enough to speak to a player"** needs Y3, Y4 and Y5.
- **"Good enough to order what gets checked first"** needs Y2, Y2b and Y6.
- Otherwise: **"not good enough to help a player yet"**.

Y4 cannot pass on this data (75 rows), so this version cannot be called good enough to speak to a player, whatever
the other numbers say. It is here so the next version is held to it.
