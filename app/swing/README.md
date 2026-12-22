# Body check (app/swing)

Two videos of a player, before and after a fix, measured on the coach's own phone. Each hit is found by its sound, a body tracker finds the joints in the pictures round it, and the page shows:

1. **The two swings lined up at contact:** both bodies at the moment of the hit, hips on top of each other, the same size and facing the same way. Orange is before, cyan is after.
2. **What changed at the hit:** at most three numbers, big, and only the ones that moved by more than the player's own swings vary. Everything else is behind "Every number, both videos", with the reason any number couldn't be read.
3. **The count beside it**, for a player with a first count and a re-test: "The swing changed and so did the count. That's worth showing them, but it doesn't prove one caused the other."

If the count hasn't clearly moved (`verdict` in plan.ts), it says so instead. Nothing is called with fewer than six readable swings in either video: with five each, the shuffle can't get under the bar however far apart they are.

It opens from the coach page's home ("Compare two swings", `#/swing`) and from each player ("Body check", `#/p/<id>/swing`). It is fetched only when opened, and so is the tracker.

## What it measures, and what it never does

| Number | How | Read when |
|---|---|---|
| Hitting hand ahead of the front foot (**held back**) | Playing wrist ahead of the front ankle, as a share of leg length | The camera is side on to the swing (the hand moves across the picture) |
| Elbow away from the body (**held back**) | Angle between upper arm and the side of the body | Both lie across the camera |
| Front knee bend | 180° minus hip-knee-ankle | Thigh and shin both lie across the camera |
| Lean into the shot | Hips-to-shoulders line from the picture's upright, forward positive. A tipped phone moves it one for one, so its floor is 10° | Side on to the swing |
| Racket hand up before the hit (**held back**) | How long before contact the playing wrist was at shoulder height or above (within a quarter of a torso) | The clip isn't slowed down (a forward swing over 1.5 s is taken as slow motion) |

**Held back** numbers (`HELD` in `measure.ts`) are read but never shown or compared. The first two have floors nobody has tested against the tracker's error on real footage. The third gives a wrong time on a slowed-down clip: the rule that spots one needs 1.5 s of look-back and the page reads 1 s. The first also took its leg length partly from the next hit's pictures.

Never: the racket's face, the grip, the wrist's angle, how fast anything moved, or anything in centimetres. The hitting elbow's bend is in the code but not shown: it didn't repeat (below).

The three rules (`measure.ts`):

1. A number is read only where both body parts it joins lie within about 30° of the picture's plane, judged by the tracker's own depth guess. A leg pointing at the camera looks straight whatever the knee does.
2. Every point it uses must be clearly seen (0.5 for the body, 0.3 for a blurred arm), and the hit's picture must sit on the line between its two neighbours: a tracker jump leaves that swing out of that number.
3. A clip's number is the middle of its readable swings (at least 3, and at least half of them), with a spread. A change is only called when it is bigger than the number's floor (what the tracker gets wrong on the same swing) **and** a shuffle test says the gap between the two middles is beyond chance, with Holm's correction across all the numbers compared (`compare.ts`).

## How it works on the phone

| File | What it does |
|---|---|
| `tracker.ts` | One clip from file to bodies: the order of things, stopping, starting again after a lost graphics chip, letting the memory go |
| `files.ts`, `tracker-files.json` | Downloading the tracker, keeping it on the phone, carrying on after a dropped connection |
| `video.ts` | Finding one picture in a video, and making sure it is the one asked for |
| `pictures.ts` | Which pictures have to be read |
| `contact.ts` | Which sound was the racket, and the moment to measure the body at |
| `seen.ts` | The moment of a hit from the hand alone, when there is no sound to go by. Nothing calls it yet |
| `alone.ts` | Whether somebody else was in the picture, and which swings go because of it |
| `trouble.ts` | Every way it can fail, and what the coach is told |
| `store.ts` | The body checks kept on this phone |

**Hits.** The clip's sound is read with `app/film/listen.ts` a stretch at a time and the hits found with `app/film/hits.ts`, and each is then settled as the racket's own sound or refused (**The moment of the hit**, below), up to 12 real ones spread through the clip. The hearing comes before any download, so a clip that can't be measured costs nothing. A clip whose sound can't be read in stretches (not a phone's own MP4 or MOV) has to be loaded whole for its sound, and over 100 MB that isn't tried.

**Pictures.** Up to 36 pictures could be read round each hit: 1 s before to 0.1 s after at 30 a second, plus the hit's own picture and its two neighbours. Most don't matter, so `pictures.ts` runs `measure.ts` with very different stand-in bodies in the pictures not read yet, and stops when none of them can change any number. The numbers are the ones reading every picture would give, for anything worked out inside `readSwing`. **Anything worked out from `Clip.poses` outside it sees only those few pictures**, so a rule about speed, such as telling a slowed-down clip by how fast the hand moves, misfires there: keep it inside `readSwing`, or read without a hand. `readClip` with no `hand` reads every picture, and `most: 4` reads four hits spread through the clip. Each picture is copied to a canvas (long side 1280 at most) and read on its own (MediaPipe IMAGE mode).

**The swing that's drawn** needs more: once the numbers are in, every other picture round that one swing is read too, about 30 a second. They go in `Clip.played`, never in `Clip.poses`, so they can't change a number.

**The right picture.** A video can say it has finished seeking before the new picture is there, and then the picture before gets read. `video.ts` waits until the browser says which picture it is showing (`requestVideoFrameCallback`). Safari's engine copies only black from a video that isn't on the page, so it sits there as a dot while it's read, and black pictures get their own message.

**Somebody else in the picture.** The tracker is asked for two people, only to know when there are two: the first one it gives is the same as when it's asked for one. A swing is left out when any of its pictures shows two (settling its sound stops there, and it is never called a refused sound), or when the hips jump further than a person can move (0.25 torso lengths plus 8 a second). The whole clip is held back when a fifth of its swings go and two people were seen, or a third on jumps alone. It often sees only one of two people, so a clip that passes is not proof the player was alone.

**The tracker** is Google's MediaPipe Pose Landmarker **heavy** (Apache 2.0, code and model). `scripts/build-coach-site.mjs` downloads the model once, checks its fingerprint, keeps it in `node_modules/.cache` (never in git) and puts it in `out/coach/tracker/` in 8 pieces: Cloudflare serves no file over 25 MiB and ignores a request for part of one, so a dropped connection costs one piece, not the lot. The first body check downloads about 35 MB. It is kept in the browser's Cache Storage (`KEPT_IN` in `files.ts`), and a private window or a full phone downloads it again each time and says so.

**Not a Web Worker.** Safari 17 could run the tracker in one, but the page's security policy, written in the page itself, doesn't cover a worker, so Google's usage report would get out. On the page it is blocked (seen in the browser test). The page gets a turn between pictures, so Stop and the progress line work, but it can't be scrolled while one picture is being read.

### Memory

An iPhone closes a page that takes too much, so:

- The model goes in as a file, not as bytes. Given bytes, the tracker keeps several copies of the 30 MB inside itself.
- One clip is read at a time. The second waits.
- The tracker is let go a minute after the last clip, at once when the page is hidden or left, and started again from the kept files.
- Canvases are emptied as soon as they're used, and the video lets go of its decoder.
- The clip itself is never loaded whole, unless its sound can't be read any other way.

What is kept: each clip's numbers, the swing drawn and one frame, in this browser's own database (`store.ts`), never uploaded. Removing a player removes theirs, and "Clear these two swings" removes the pair that belongs to nobody. **Keep a copy** on the players screen takes them along; a new field in `Body` has to be read in `read-kept.ts` too, and a test fails until it is.

## The moment of the hit

`contact.ts`, called by `tracker.ts` before the pictures are chosen. What it reads is handed on, so no picture is read twice. The sound alone (`app/film/hits.ts`) picked the front wall instead of the racket on 8 of 21 forehands filmed from behind, and measured the body 81 to 121 ms late. It also picked claps and dropped balls. So the hand is asked as well: **the sound gives the time, the hand says which sound was the racket.**

- For each hit, every sharp sound within 400 ms is tried, earliest first, on 14 pictures the page mostly reads anyway.
- The hand's fast stretch ends at the hit, from the side and from behind. (It is *fastest* 50 to 130 ms before, and from behind it is nearly still at the hit, so its top speed says nothing useful.) If the stretch ends beside the sound, that's the racket. If it was over well before, that's the wall. If there was none, nobody hit anything.
- When it can't tell, the hit is refused with a reason (`Refused`), the nearest one not tried yet is read in its place, and the page says how many sounds were left out. If every sound was refused because no hand was swinging, it says the video may be slowed down.
- A body kept before this has no `refused` and isn't compared with anything: it may have been measured at the wall.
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

**Cost:** worked out from saved bodies, 14% more pictures over the five clips (1,652 to 1,886 at up to 12 hits each), and 13% at up to four (558 to 632). It is next to nothing on a clean clip and most where many sounds are refused (334 to 456 on 5381, whose claps and dropped balls were measured as swings before). In the page itself, up to 12 hits, headless Chromium, the before and after side by side on a busy 4-core machine:

| Clip | Pictures read | Time | Swings measured | At the hit / at the wall / not a hit |
|---|---|---|---|---|
| Behind, 2557-a | 319 to 325 | 706 to 722 s | 11 to 10 | 4 / 6 / 1 to 10 / 0 / 0 |
| Side, 5382 | 308 to 357 | 540 to 621 s | 11 to 12 | 11 / 0 / 0 to 12 / 0 / 0 |

Only the difference in time means anything. No phone has been timed.

**Sound's travel time.** Sound takes 2.9 ms a metre. From behind, at about 4 m, the hit is heard 11 ms after the camera took the picture, as it should be. `seenAt` takes off 5 m's worth and puts back the half picture the page's clock is early by. The settled moment is then within 6 ms of the eye from behind (middle swing, worst 17), and 24 to 33 ms early on the side clips, whose sound runs ahead of their picture by up to 45 ms (probably from re-encoding; it drifts through the clip). Working the distance out from the player's height was no better, so it isn't done. Filming one clip from 3 m and the other from 8 m moves the middle knee by 0.6 to 2.8° and the lean by 0.3° or less, well under their floors.

**A correction for sound that runs ahead of the picture was tried and left out.** The hand's own stop could give each clip an offset (the middle over its hits). It brings the side clips from 24 to 33 ms early to 3 to 6, but not one number got clearly better: the middle knee was 3.2, 2.0 and 1.4° off the by-eye one on 5380, 5381 and 5382, and is 0.0, 3.6 and 1.4° off with it; the lean 1.0, 0.0 and 0.4°, and 0.0, 1.2 and 0.1°. All are far under their floors. And the hand's stop is 11 ms after the hit seen from the side and 24 ms before it seen from behind, on the very same swings, so it would need to know where the camera stood, and would move with the player's follow-through, which is something a fix can change.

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

## The hit from the hand alone

`seen.ts`, for a loud hall, a soft shot or a video with no sound. Something else says roughly where the hit is (up to 150 ms off, or 250 if told so), and it settles the moment or refuses with a reason. The end of the hand's burst (`contact.ts`) says there was a swing; the moment is where the hand turns from coming down to going up beside it, because up and down look the same from behind and from the side. **Nothing calls it yet.**

Measured on the same 71 forehands, sound not used, against the moment seen by eye. 30 pictures a second first, and 60 where that gave no clear answer. Rules set on 2557-a and 5380 only; the share is over 13 rough moments a hit, from 150 ms early to 150 late:

| Clip | Settled | More than 50 ms out | Out by: middle / 9 in 10 / worst |
|---|---|---|---|
| Behind, 2557-a (set the rules) | 100% of 10 hits | 0 | 6 / 13 / 17 ms |
| Side, 5380 (set the rules) | 96% of 21 | 0 | 9 / 31 / 41 |
| Behind, 2557-b (check) | 99% of 11 | 0 | 8 / 15 / 17 |
| Side, 5381 (check) | 89% of 15 | 0 | 20 / 31 / 39 |
| Side, 5382 (check) | 97% of 14 | 0 | 10 / 32 / 48 |

- **At 30 a second alone** 5381 falls to 46% (refused, not wrong). The second look was added after seeing that, so its gain there isn't an untouched check; the rules themselves weren't changed.
- **The numbers:** the front knee moves by 0° / 2° / 5° (middle, 9 in 10, worst; 28 swings) and the lean by 0° / 1° / 3° (50), under their 10° floors. A few swings gain or lose a number, which moved 5381's middle knee by 7°.
- **It can't see the ball.** Scooping the ball up off the floor and a loose swing between points can be settled like a hit, and so can the follow-through when it is asked about more than 250 ms after a hit. The caller has to show these to the coach.
- **Only drives, one player.** A hand that comes through level, or rises through the ball, is `unclear`: on 165 practice tennis forehands (THETIS, 19 a second, from the front) it settled 1. A volley, a serve and a real drop have never been tried.
- **Slow hands, made up by stretching the same swings in time:** 1.5 times slower, 65% settled and 2.5% of those over 50 ms out, worst 113. Twice as slow, 37% settled and 10% over, worst 203. A soft shot found this way can be listed, but shouldn't be measured.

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

## To try on a real iPhone

Nothing here has been run on one. In the order it matters:

1. How long a clip of about ten swings takes, and how hot the phone gets.
2. Whether the page survives two clips in a row, and a long one filmed at 4K.
3. Whether the numbers from the same video, opened twice, are the same. Safari has to say which picture it is showing for that to be certain.
4. Locking the phone, taking a call and switching apps part-way, then coming back.
5. **What Photos hands over.** Filming in slow motion, then choosing the clip from Photos, is reported to give a re-made 30-a-second copy with the slow part slowed down, and one person reports the sound missing. WebKit's code asks Photos for a converted copy when a file button accepts only video, as this one does (`accept="video/*"`), and for the file as it is when it accepts pictures as well (`accept="image/*,video/*"`). Try both on a slow-motion clip and an ordinary one, and compare the size, pictures a second and sound, before changing it. Choosing the video from Files is the other way round it.
6. Low Power Mode, and a week without opening the page: an iPhone may clear the tracker and the checks.
