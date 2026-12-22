# Blind check (app/blind)

When you know which video is the new one, it's easy to see the change you hoped for. Here they pick the better of two swings up to twelve times with nothing to say which is which, and only then see how often they picked the new one.

It opens from a player's page ("Blind check", `#/p/<id>/blind`), and `#/blind` does the same for any two videos. It is fetched only when opened. The body tracker is the body check's.

## What the coach sees

1. **Two videos**, before and since the fix. Each becomes about twelve swings.
2. **Pairs.** Two plain shapes, the same colour, playing together. Pick A, pick B, or "Can't tell them apart". No score on the way.
3. **"Could you tell which ones were new?"**, before the answer. A yes, and the result says it wasn't blind.
4. **The answer**, and every pair again with old in orange and new in cyan.

## What makes it blind

| What could give a video away | What is done |
|---|---|
| Clothes, face, court, light, sharpness | Only the player's outline is drawn, softened, as lines. Nothing else of the picture is kept. |
| How near the phone stood | Every player is the same size (shoulders to ankles), in the same place, with their feet on the same line. |
| Pictures a second | The same 30 moments round the hit are taken from both. |
| A racket that's drawn in one video and not the other | It's drawn in both or in neither. |
| Which comes first | A coin toss for each pair, from the phone's own random numbers. |
| Filmed from opposite sides | Refused. |
| Feet out of the picture in one, slow motion in one | A warning. |
| Having seen the videos | A line that says somebody else would be a better judge. |

**It can't hide where the phone stood.** Filmed from another angle, the same swing makes another shape, and a coach could pick the camera. The page says so.

## What may be said

The exact two-sided sign test, called under 5%: 6 of 6, 8 of 9, 9 of 10, 10 of 12. Pairs they couldn't tell apart don't count. Under six picks nothing is called. It is one coach's eye on how a swing looks, never that more balls go in, and never that the fix did it.

## Files

| File | What it does |
|---|---|
| `blind-check.tsx`, `shapes.tsx` | The screens, and the clock that plays two swings together |
| `read.ts` | One video to shapes, through `readClip` in `app/swing/tracker.ts` (`moments`, `onShape`) |
| `outline.ts` | The tracker's cut-out to lines |
| `place.ts` | The same size and place for every swing |
| `racket.ts` | Finds the racket, which the tracker leaves out |
| `trial.ts`, `words.ts` | Pairs, sums, and what they're allowed to say |
| `kept.ts` | The last result for each player, `ghost.coach.blind.v1` in this browser. Never a shape. **Keep a copy** takes it along (`readDone`). |

**The racket.** With the phone standing still, the empty court is the middling colour of each spot over about 30 pictures. What differs from it and is joined to the playing hand is the racket. "Standing still" is read from the lines on the court: with a phone on a stand at most 17% of them are out of place in a middling picture, and one pixel of wander makes it 47% or more, so the line is at 30%. A hand-held video gets no racket, and the page says it isn't drawn.

