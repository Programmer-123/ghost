# RACKET_VIDEO: what one phone can say about the racket

Report only. `services/racketvid/` is imported by nothing else, and no number from it may be shown to a player yet.
Unlike RACKET.md, the numbers here come from real clips. The clips themselves stay out of this public repo. They show
right-handers hitting forehand drives: 14 hits of one player at 240 pictures a second (shutter 1/1000 s), and 55 hits of
another at 60 a second. Both players were filmed side-on from low in the front corner opposite. The 240 set and 21 of
the 60 set were also filmed from behind.

## In short

| Filming | Face open or closed | Face sideways | Use |
|---|---|---|---|
| 60 a second, indoor light | No. The two phones disagreed by 21 degrees (sd) | No (24 degrees) | "The racket looked wider or narrower", set against set |
| 240 a second, 1/1000 s, side-on | About 4 degrees off when started from the right place; 6 when started by the code, and 2 of 14 came out 22 and 30 degrees wrong | 3 with a good start, 6.5 without | Research only |
| 240 a second, 1/1000 s, behind | 4 to 5 degrees off with a good start | 9 to 10 | Research only |

- The 14 hits differed from each other by only 5.6 degrees (sd), so one phone can't rank one player's ordinary swings.
  The two phones' separate readings of open or closed hardly agreed on which swings were more open (correlation 0.23).
- There was no sensor on the racket. "Off" means against a fit that used both phones together, which shares pictures
  with each single-phone reading and moved by up to 2.4 degrees when the racket's drawing was changed. The two phones
  compared directly differ by 5.4 degrees (sd), which fits an error near 4 degrees for each.
- Racket path from the side at 240: up or down 5 degrees (sd) against the two-phone fit, 3 degrees too steep on average.
  Movement towards or away from the phone, and speed from behind, can't be read.

## What holds up on ordinary video: how wide the racket looks

`find` picks out the strings, which are a little darker and greener than the court, with no training and no clicks.
`width` takes the picture nearest the hit, divides width by length, and refuses when the racket isn't seen twice, is the
wrong size, isn't moving fast enough, or no picture lies within 9 ms.

| Set (60 a second, one player, one afternoon) | Read | Median width / length |
|---|---|---|
| Normal swings, first video | 17 of 21 | 0.52 |
| Normal swings, second video | 13 of 15 | 0.59 |
| Wrist rolled over on purpose | 14 of 19 | 0.71 |

Rolled against normal: "wider" both times (p = 0.001 and below 0.001; a rolled swing looked wider than a normal one 84%
and 88% of the time). Normal against normal: "no clear change" (0.06 apart, p = 0.25).

The limits: one player, one fault that was exaggerated on purpose, sets filmed as blocks, and refusal rules chosen while
looking at these clips. It needs a second player and mixed-up swings before anyone sees it. It also needs strings that
look green or dark against a pale court.

## Where to stand

`fit` was also tried in a simulation in which the drawn outline is 1.7 px off, the one number set from the real clips.
It gives 4.5 degrees from behind and 3.6 from the front corner opposite, close to the real tests. So these are
PREDICTED errors for open or closed, for a forehand hit 4.9 m from the front wall:

| Phone | Predicted error |
|---|---|
| Side-on, level with the hit, across the court | 2 |
| Between side-on and the front wall | 3 |
| Front corner opposite (tested on real clips) | 4 |
| Diagonal from the back, on the other side | 4 |
| Behind, chest height (tested on real clips) | 4 to 7 |
| Behind, on the floor | 29, no use |
| Front corner on the same side as the hit | 18, no use |

Level with the hit the face is nearly edge-on, so the strings may be too thin for `find`. That spot is untested.

## Why one phone struggles

- **Blur.** At 60 a second indoors the shutter stayed open for 7 to 11 ms (fitted, not read from the phone), and the
  racket head travels 10 cm or more in that time.
- **Two answers.** A flat hoop in one picture fits two tilts about equally well. Ruling out faces that couldn't send the
  ball to the front wall removes most wrong ones, not all.
- **Timing.** Near the hit the face turns sideways by 1 to 3 degrees every millisecond.
- **Distance.** The fit needs the racket's distance to about 25 cm. Guessing it from the racket's size put the racket up
  to 2.3 m out and nearly doubled the error in open or closed (9.8 degrees against 5.9 in the same trial).

## What would settle it

1. 20 normal and 20 rolled swings in mixed order, two players, phone side-on in one spot, 240 a second, shutter 1/1000 s.
2. The iPhone's own Slo-mo beside it: its shutter isn't fixed, so it may smear like the 60 a second clips.
3. A small motion sensor on the racket for the true angle.

## Checks

`python -m pytest -q racketvid` from `services/` (11 tests on MOCK drawings, about 25 s).
