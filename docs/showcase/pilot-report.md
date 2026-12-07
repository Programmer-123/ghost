# Pilot report: what can we really measure?

**TEMPLATE. The pilot is on Fri 4 Dec 2026 (moved from Thu 3 Dec, because the courts were busy) and nothing below is a result yet.**

The pilot tests the measuring system, not the swing: 60 minutes on court, one phone, one watch, seven short recordings. Each question below has one answer, the evidence for it (a plot or a crop), and what the plan loses if the answer is no. After the pilot, the measurement list is locked (gate G3): anything the pilot could not see is dropped or clicked by hand.

## How this file is filled in

Every command runs from `services/`, with the environment on:

```
cd ~/ghost/services && source ~/ghost-env/bin/activate
```

1. Copy the files by cable into `data/raw/sessions/2026-12-04-pilot/`, the clips in `phone/` and the watch exports in `watch/`. Then check each export (`pilot-sensor-logger.md`, "Check each export"):

   ```
   python -m wrist.watch_export ../data/raw/sessions/2026-12-04-pilot/watch/*
   ```

2. Answer the session questions, one at a time. session.yaml is written after every answer.

   ```
   python -m measure.pilot ask ../data/raw/sessions/2026-12-04-pilot
   ```

3. Build the hit table (Prompt 8, part 1). It needs session.yaml from step 2, and it runs the pose model around each hit, printing one line per clip as it goes. `0 clean` is expected: `clean` needs the wall point, which the build doesn't measure yet.

   ```
   python -m measure.build ../data/raw/sessions/2026-12-04-pilot
   ```

4. Fill every number block in this file:

   ```
   python -m measure.pilot numbers 2026-12-04-pilot --report ../docs/showcase/pilot-report.md --img ../docs/showcase/img
   ```

5. Do the hand checks (question 2's frames by eye, question 3's ball size, question 4's wall clicks), write them in `data/raw/sessions/2026-12-04-pilot/pilot_eye.yaml`, and run step 4 again. The layout of that file is at the end of this report.
6. Write each answer, the crops and the final table by hand, then add the decisions to `docs/showcase/DECISIONS.md`.

Rules for this file:

- Text between `<!-- numbers:... -->` and `<!-- /numbers:... -->` is written by step 4. Don't edit it by hand: run step 4 again. Everything outside those blocks is written by hand and step 4 leaves it alone.
- Every number in a block comes from the code: the hit table, its summary, the clips' own sound and frame times, or arithmetic on a hand check. A hand check (a frame read by eye, a clicked point) is labelled hand-checked wherever it appears.
- Made-up input is labelled MOCK in every block and every plot, and step 4 refuses to write MOCK numbers into this file.

## The session

<!-- numbers:session -->
_Not filled yet: run step 4._
<!-- /numbers:session -->

## 1. Sound

**Question.** In how many hits do we find both a racket sound and a second sound? Recording 3 is the test: if the second sound is the front wall, the gap must get shorter as the hit gets harder. Does it? Is the volume dip before the second sound present with the stock Camera app and gone with GhostCapture?

**Why it matters.** Contact time and ball speed both come from sound (claim C2). If the second sound is not the front wall, flight time has to come from video frames instead, which is coarser (4.2 ms a frame against 0.02 ms a sound sample).

<!-- numbers:q1 -->
_Not filled yet: run step 4._
<!-- /numbers:q1 -->

**Answer.** _To write after the pilot._

## 2. Sound against video

**Question.** For ten hits, find the frame where the ball reaches the front wall by eye, with crops anyone can check, and compare it with the sound's answer. Do they agree within one frame?

The sound's answer is the moment the ball struck the wall: the wall sound's onset less its travel to the phone (about 29 ms from spot A, 7 frames at 240 fps; `services/measure/timing.py`). The frame the phone heard it on is shown beside it in brackets, so the frames read by eye also check that travel time.

**Why it matters.** C2's target is that sound and video flight times agree within one frame. If they don't, one of the two clocks is wrong, and every speed carries that error.

Crops: _to add, one per hit, as `img/pilot-q2-<hit>.jpg`._

<!-- numbers:q2 -->
_Not filled yet: run step 4._
<!-- /numbers:q2 -->

**Answer.** _To write after the pilot._

## 3. Ball on the wall

**Question.** Can code find the ball at the wall automatically? Reuse the ball finding in `services/physics/validate_ball.py` where it helps. How many pixels across is the ball? Compare spot A and spot B.

**Why it matters.** The wall point is the outcome the model predicts (`wall_x_m`, `wall_y_m`). If code can't find it, every hit needs a click, and Saturday's 190 hits take about 10 minutes of clicking at 3 seconds a hit.

Crops: _to add, the ball at the wall from each spot._

<!-- numbers:q3 -->
_Not filled yet: run step 4._
<!-- /numbers:q3 -->

**Answer.** _To write after the pilot._

## 4. Wall mapping

**Question.** Using the four known points (both ends of the tin at 0.48 m and of the service line at 1.78 m, wall width 6.40 m), map pixels to metres. The taped cross is at a measured spot. How far off does the mapping put it?

**Why it matters.** C2's target is the cross within 5 cm. The mapping turns every wall point from pixels into metres, so its error is in every miss distance.

<!-- numbers:q4 -->
_Not filled yet: run step 4._
<!-- /numbers:q4 -->

**Answer.** _To write after the pilot._

## 5. Body

**Question.** How often is the hitting arm tracked through contact from behind? Compare spot A and spot B.

**Why it matters.** Six of the model's nine inputs are body numbers at contact (`FEATURE_COLUMNS` in `services/coach/hit_table.py`). A hit without them is not clean and can't train the model.

Crops: _to add, one tracked and one lost arm at contact from each spot._

<!-- numbers:q5 -->
_Not filled yet: run step 4._
<!-- /numbers:q5 -->

**Answer.** _To write after the pilot._

## 6. Watch

**Question.** What is the sync error on real hits? Does rotation flat-top? Do open and closed face separate in forearm roll at contact? Do early and late contact separate in anything the watch or camera gives? If `docs/showcase/rehearsal-report.md` exists, where does the court agree with the home rehearsal, and where does it not?

**Why it matters.** C3's target is a watch-to-phone timing error of 3 ms or less. The blind trials (C1) inject open face, closed face, early and late contact, so the agent can only name them if some measured number tells them apart.

<!-- numbers:q6 -->
_Not filled yet: run step 4._
<!-- /numbers:q6 -->

**Answer.** _To write after the pilot._

## What we can measure

<!-- numbers:table -->
_Not filled yet: run step 4._
<!-- /numbers:table -->

The decision for each quantity, written by hand from the evidence above:

| Quantity | Automatic, click-assisted or drop | Expected error | Phone spot |
|---|---|---|---|
| contact time | _decide_ | | |
| ball speed | _decide_ | | |
| wall point | _decide_ | | |
| launch angle | _decide_ | | |
| forearm roll | _decide_ | | |
| body pose | _decide_ | | |
| early or late contact | _decide_ | | |

**Recommendation for the phone spot.** _To write after the pilot._

**What the plan loses.** _To write after the pilot: each quantity dropped, and the claim it weakens._

## Hand checks: pilot_eye.yaml

Hand checks live in `data/raw/sessions/2026-12-04-pilot/pilot_eye.yaml`, never in this file, so step 4 can do the arithmetic on them. Left and right are as seen in the frame (the camera faces the front wall, so left is the left wall).

```yaml
wall_frames:               # question 2: the frame where the ball reaches the front wall, read by eye
  2026-12-04-pilot-001: 1234
ball_px_across:            # question 3: the ball's width at the wall, in pixels, by eye
  A: 9
  B: 7
wall_px:                   # question 4: clicked on one frame from each spot, [x, y] pixels
  A:
    tin_left: [212, 803]
    tin_right: [1710, 798]
    service_left: [230, 512]
    service_right: [1690, 508]
    cross: [1420, 702]
```

If recording 3, 4 or 5 doesn't have exactly the plan's 5 + 5 (+ 5) hits in the table, step 4 won't guess the groups. List each hit's group in session.yaml instead, in time order, with `skip` for a hit to leave out:

```yaml
pilot:
  groups:
    3: [soft, soft, soft, soft, soft, medium, medium, skip, medium, medium, medium, hard, hard, hard, hard, hard]
```

Known limit: `measure.build` uses spot A's phone position for every clip, so a clip filmed from spot B carries a small error in its sound travel time. Step 4 prints its size (the "spot B sound delay against spot A" line in the table block), worked out from session.yaml.
