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

## 5. First result (22 Dec 2026, code 488e770, run once with the frozen settings)

7,305 rows from 720 channels, every one scored by models that never saw its channel. Dropped before the split: 63 rows
with no nameable body part and 49 with too little movement. The full numbers are in the run's own result file.

**Verdict by the frozen rule: not good enough to help a player yet.**

| Question | Without the movement | With the movement (the pick) | Difference, 95% range |
|---|---|---|---|
| Which sport | 26.7% (always the commonest) | 66.0% | not needed |
| Which body part the coach talks about | 31.4% | 36.0% | +4.6 points, 3.3 to 5.9 |
| ... learners and professionals only (591 rows) | 27.2% | 31.0% | +3.7 points, 0.3 to 7.5 |
| The right cue out of ten | 10% by chance | 19.4% | 18.3% to 20.5% |
| Fault or fix, area under the curve | 0.857 | 0.860 | +0.003, -0.004 to 0.010 |

| Bar | Result |
|---|---|
| Y1 skeletons carry information | passed |
| Y2 where a coach would look | **failed**, 4.6 points against a bar of 5 |
| Y2b the same when playing | passed, only just |
| Y3 fault or fix | **failed**, the movement adds nothing over the cue's words |
| Y4 learners | too few to tell, 74 rows |
| Y5 trust | **failed**, 68% right against a bar of 80% |
| Y6 right cue out of ten | passed |
| K1 network needed | yes on both tasks: +1.5 points (0.6 to 2.5) and +0.031 (0.020 to 0.043) over the best simple model |

**What went wrong with faults.** An area of 0.86 looks strong until it is set beside a linear model that only reads
the cue sentence and scores the same. The label was made by a model that saw the coach's caption, so a sentence that
warns against something was more likely to be labelled a fault. Until the labels are checked again without the caption,
`frames_show` says what the coach was talking about, not what the body did. The network's gain over the simple
movement models on this task is mostly that it uses the words better, so it is no evidence that it reads faults.

**What the movement does tell us.** A little about where a coach looks, on channels never seen before. Part of that
could still be a coach pointing at or exaggerating the part being talked about. The gain on learners and
professionals, who are playing and not explaining, is smaller and only just clear of zero.

**Control: everyone else's movement.** The same test with the skeletons shuffled between clips (simple models only)
finds nothing, as it must: body part 0.6 points worse than without the movement (-1.4 to 0.1), the right cue out of
ten 10.6% (9.8% to 11.5%), sport 23%. So the gains above come from the movement and not from a leak in the test.

## 6. With the coach's words hidden (22 Dec 2026, code 17c5730)

Added after the first result, so nothing here is a passed bar. The cue sentence was hidden from every method and the
rest left as it was, to see what the movement alone says.

| Fault or fix, area under the curve | Without the movement | With the movement |
|---|---|---|
| All 3,355 rows | 0.588 | the pick 0.586, the network alone 0.601 |
| Learners and professionals (273 rows) | 0.630 | the pick 0.553, the network alone 0.618 |
| Learners only (74 rows) | 0.598 | the pick 0.605, range 0.443 to 0.747 |

**The movement alone does not tell a fault from a fix here.** The pick's gain is -0.002 (-0.030 to 0.025). Of two
clips from the same video, one of each, the network scores the fault higher 55% of the time (49% to 61%), and a coin
would manage 50%. So the 0.86 in section 5 came from the words.

Three possible reasons, each being tested next:

1. **The label.** The checker read the caption. If its answer changes when the caption is hidden, the label was never
   about the body. A separate blind check of 300 clips is running.
2. **The question.** The network was asked "is this a fault?" without being told which way the fault goes. Now every
   fault is said in measurements first (`measures.py`), for example elbow to ribs, hitting side, at contact, lower.
   The code measures that one thing and says how far the clip sits in that direction.
3. **The people.** Coaches act a fault out for a moment and then show the right way in the same ten seconds.
   Real learners repeat theirs. A search for learner clips is running.

**Looking straight at the named part did not help (code dbeeef2, same rows).** A second path from the named body part's
joints to the fault answer, plus ranking a fault above a fix from the same video, finds a planted fault on made-up
clips. On the real ones the network falls to 0.522 from 0.601, and 52% on same-video pairs (46% to 57%). The simple
models given the same columns do not move (0.586 and 0.560). Both options stay off.
