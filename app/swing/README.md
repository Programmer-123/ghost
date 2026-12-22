# Body check (app/swing)

Two videos of a player, before and after a fix, measured on the coach's own phone. Each hit is found by its sound, a body tracker finds the joints in the pictures round it, and the page shows:

1. **The two swings lined up at contact:** both bodies at the moment of the hit, hips on top of each other, the same size and facing the same way. Orange is before, cyan is after.
2. **What changed at the hit:** at most three numbers, big, and only the ones that moved by more than the player's own swings vary. Everything else is behind "Every number, both videos", with the reason any number couldn't be read.
3. **The count beside it**, for a player with a first count and a re-test: "The swing changed and so did the count. That's worth showing them, but it doesn't prove one caused the other."

If the count hasn't clearly moved (`verdict` in plan.ts), it says so instead. Nothing is called with fewer than three readable swings in either video.

It opens from the coach page's home ("Compare two swings", `#/swing`) and from each player ("Body check", `#/p/<id>/swing`). It is fetched only when opened, and so is the tracker.

## What it measures, and what it never does

| Number | How | Read when |
|---|---|---|
| Hitting hand ahead of the front foot (**held back**) | Playing wrist ahead of the front ankle, as a share of leg length | The camera is side on to the swing (the hand moves across the picture) |
| Elbow away from the body (**held back**) | Angle between upper arm and the side of the body | Both lie across the camera |
| Front knee bend | 180° minus hip-knee-ankle | Thigh and shin both lie across the camera |
| Lean into the shot | Hips-to-shoulders line from upright, forward positive | Side on to the swing |
| Racket hand up before the hit (**held back**) | How long before contact the playing wrist was at shoulder height or above (within a quarter of a torso) | The clip isn't slowed down (a forward swing over 1.5 s is taken as slow motion) |

**Held back** numbers (`HELD` in `measure.ts`) are read but never shown or compared. The first two have floors nobody has tested against the tracker's error on real footage. The third gives a wrong time on a slowed-down clip: the rule that spots one needs 1.5 s of look-back and the page reads 1 s. The first also took its leg length partly from the next hit's pictures.

Never: the racket's face, the grip, the wrist's angle, how fast anything moved, or anything in centimetres. The hitting elbow's bend is in the code but not shown: it didn't repeat (below).

The three rules (`measure.ts`):

1. A number is read only where both body parts it joins lie within about 30° of the picture's plane, judged by the tracker's own depth guess. A leg pointing at the camera looks straight whatever the knee does.
2. Every point it uses must be clearly seen (0.5 for the body, 0.3 for a blurred arm), and the hit's picture must sit on the line between its two neighbours: a tracker jump leaves that swing out of that number.
3. A clip's number is the middle of its readable swings (at least 3, and at least half of them), with a spread. A change is only called when it is bigger than the number's floor (what the tracker gets wrong on the same swing) **and** a shuffle test says the gap between the two middles is beyond chance, with Holm's correction across all the numbers compared (`compare.ts`).

## How it works on the phone

`tracker.ts`. The clip's sound is read with `app/film/listen.ts` and the hits found with `app/film/hits.ts`, up to 12 spread through the clip. Pictures from 1 s before to 0.1 s after each hit are read at 30 a second, plus the hit's own picture and its two neighbours at the clip's rate. Each is copied to a canvas (long side 1280) and read on its own (MediaPipe IMAGE mode).

The tracker is Google's MediaPipe Pose Landmarker **heavy** (Apache 2.0, code and model). `scripts/build-coach-site.mjs` downloads the model once, checks its fingerprint, keeps it in `node_modules/.cache` (never in git) and puts it in `out/coach/tracker/` in two halves, because Cloudflare serves no file over 25 MiB. The first body check downloads about 45 MB (model and tracker code), once. The page's security policy now allows WebAssembly and fetching its own files; it still blocks everything else, including the tracker's own usage report to Google (seen blocked in the browser test).

What is kept: each clip's numbers, the swing drawn and one frame, in this browser's own database (`store.ts`), never uploaded. Removing a player removes theirs. Not yet in **Keep a copy**.

## The moment of the hit

`contact.ts`. **Not live until `tracker.ts` calls it.** The sound alone (`app/film/hits.ts`) picked the front wall instead of the racket on 8 of 21 forehands filmed from behind, and measured the body 81 to 121 ms late. It also picked claps and dropped balls. So the hand is asked as well: **the sound gives the time, the hand says which sound was the racket.**

- For each hit, every sharp sound within 400 ms is tried, earliest first, on 14 pictures the page mostly reads anyway.
- The hand's fast stretch ends at the hit, from the side and from behind. (It is *fastest* 50 to 130 ms before, and from behind it is nearly still at the hit, so its top speed says nothing useful.) If the stretch ends beside the sound, that's the racket. If it was over well before, that's the wall. If there was none, nobody hit anything.
- When it can't tell, the hit is refused with a reason (`NO_CONTACT`), and another one is read in its place.
- With no sound, the coach's own mark is kept unless the hand clearly comes through at another time (`settleMark`).

Checked by eye, picture by picture, on 71 forehands and 6 other sounds in five of aryan's clips (11 Dec, one player, one court, straight drives only):

| Clip | Used to | Sounds picked | Right / wall / not a hit, sound alone | Right / wrong / real hits refused, now |
|---|---|---|---|---|
| Behind, 2557-a | set the rules | 11 | 4 / 6 / 1 | 10 / 0 / 0 |
| Side, 5380 | set the rules | 21 | 20 / 1 / 0 | 21 / 0 / 0 |
| Behind, 2557-b | check | 11 | 9 / 2 / 0 | 11 / 0 / 0 |
| Side, 5381 | check | 19 | 15 / 0 / 4 | 15 / 0 / 0 |
| Side, 5382 | check | 15 | 14 / 0 / 1 | 14 / 0 / 0 |

All 6 non-hits are refused. "Right" is the strings' own sound, 45 ms before to 25 ms after the hit seen by eye. The check clips weren't untouched: one rule (`EARLIEST.wallAfter`) was added after an earlier version refused 2 hits in 2557-b, and 5381 and 5382 had been seen to fail before the last tuning, which used only the first two clips. Moving every picture by up to 12 ms changed nothing with the heavy tracker. With the full one (first three clips) it was one real hit refused in three of six tries, and none wrong.

**Cost:** 159 pictures more than the page reads today over those 77 sounds, nearly all at the six it refused. Reading a false hit costs about 36, so refusing one early saves more than it spends.

**Sound's travel time.** Sound takes 2.9 ms a metre. From behind, at about 4 m, the hit is heard 11 ms after the camera took the picture, as it should be. `seenAt` takes off 5 m's worth and puts back the half picture the page's clock is early by. The settled moment is then within 6 ms of the eye from behind (middle swing, worst 17), and 24 to 33 ms early on the side clips, whose sound runs ahead of their picture by up to 45 ms (probably from re-encoding; it drifts through the clip). Working the distance out from the player's height was no better, so it isn't done. Filming one clip from 3 m and the other from 8 m moves the middle knee by 0.6 to 2.8° and the lean by 0.3° or less, well under their floors.

**The same swing from two sides, and by two trackers** (21 forehands filmed from the side and from behind at once, at the hit seen by eye). Half the swings differ by less than the first number, 9 in 10 by less than the second:

| | Side against behind, heavy | Side against behind, full | Heavy against full, side | Heavy against full, behind |
|---|---|---|---|---|
| Front knee | 7° / 14° (9 swings) | 5° / 12° (12) | 4° / 13° (9) | 4° / 13° (14) |
| Lean | 20° / 25° (6) | 19° / 27° (6) | 1.5° / 2.4° (20) | 0.5° / 1.2° (6) |
| Hand up | 91 / 217 ms (18) | 68 / 149 ms (5) | 67 / 100 ms (4) | 33 / 167 ms (21) |
| Elbow from body | can't be read side on | 25° / 35° (4) | can't be read | 3° / 4° (21) |

Lean from behind is the sideways tilt, not the lean into the shot, so it shouldn't be read there. Two clips to be compared must be filmed from the same place.

**What it can't do yet:**

- A foot stamp or a bounce as sharp as a hit, 50 to 130 ms before the strings, is usually taken for them (tried by adding made-up ones). Only one real hit in 71 had a sound there, and it came out right.
- Strings never heard at all, only the wall: refused every time from behind, but accepted about 1 time in 3 side on (tried by deleting the strings' sound; it never happened in the footage).
- Another court, an opponent, a feeder and two quick hits are covered only by made-up tests. There is no footage of them. Two hits under 1.5 s apart are one hit to `hits.ts` before they get here.
- A soft shot may be refused as no swing, and so is every hit in a slowed-down video, whose sound is 170 to 200 ms out anyway. Those need the coach's mark.

## What was checked

```
node --import jiti/register --test app/swing/*.test.ts
```
```
node --import jiti/register scripts/swing-check.mts clip <poses.json> <clip.mp4> right [other poses.json]
node --import jiti/register scripts/swing-check.mts thetis <folder of poses.json>
```

- **Made-up bodies (tests):** a knee bent across the picture reads within 1° at 20°, 40° and 60°; a shin pointing at the camera isn't read; a tracker jump leaves the swing out; the same player twice is no change, a 15° shift is; a 5° shift with no spread at all is never called.
- **aryan's side-on forehands (11 Dec, clip 5382, 640x360 at 60 a second, 15 hits by sound).** Heavy, each picture alone: lean 6° ± 1° on 13 of 14 swings, front knee 40° ± 4° on 10, hand up 720 ms ± 120 ms on 12. The arm numbers and contact in front could hardly be read: at that size the hitting arm is a blur at the hit. The same swing read by the full and heavy trackers: lean within 1° (9 in 10 within 3°), knee 5° (9 in 10 within 9°), hand up 30 ms. Splitting the clip in two (first half against second, odd hits against even) called no change after Holm's correction; before it, the odd/even split called a 9° knee change, which is why the correction is there.
- **The same video read twice in the browser** gave different numbers while each picture was tracked from the one before (MediaPipe VIDEO mode), and that mode also drew a blurred arm the tracker couldn't see. Reading each picture alone fixed both. Same clip, both sides, nothing called.
- **THETIS** (public tennis set, research use only, nothing from it is in the product): 55 people, three practice forehands each, 640x480 at 19 a second, filmed from the front. Each picture alone, heavy: 114 swings found. How much of a number's spread is the person rather than the moment (1 is all person): lean 0.92 (2° within a person), front knee 0.77 (3°), elbow from body 0.67 (7°, 5 people), hand up 0.64, contact in front 0.39 over 6 people (0.53 was reported first, with the wrong leg length). Hitting elbow bend 0.32 with 18° within a person on the few it could read: left out.
- **Not checked:** any real phone (how long it takes there), any squash player but aryan, a higher-resolution clip, a lab measurement to compare with, and whether a coach finds the numbers useful.
