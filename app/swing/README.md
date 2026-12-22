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
| `alone.ts` | Whether somebody else was in the picture, and which swings go because of it |
| `trouble.ts` | Every way it can fail, and what the coach is told |
| `store.ts` | The body checks kept on this phone |

**Hits.** The clip's sound is read with `app/film/listen.ts` a stretch at a time and the hits found with `app/film/hits.ts`, up to 12 spread through the clip. This comes before any download, so a clip that can't be measured costs nothing. A clip whose sound can't be read in stretches (not a phone's own MP4 or MOV) has to be loaded whole for its sound, and over 100 MB that isn't tried.

**Pictures.** Up to 36 pictures could be read round each hit: 1 s before to 0.1 s after at 30 a second, plus the hit's own picture and its two neighbours. Most don't matter, so `pictures.ts` runs `measure.ts` with very different stand-in bodies in the pictures not read yet, and stops when none of them can change any number. The numbers are the ones reading every picture would give, for anything worked out inside `readSwing`. **Anything worked out from `Clip.poses` outside it sees only those few pictures**, so a rule about speed, such as telling a slowed-down clip by how fast the hand moves, misfires there: keep it inside `readSwing`, or read without a hand. `readClip` with no `hand` reads every picture, and `most: 4` reads four hits spread through the clip. Each picture is copied to a canvas (long side 1280 at most) and read on its own (MediaPipe IMAGE mode).

**The swing that's drawn** needs more: once the numbers are in, every other picture round that one swing is read too, about 30 a second. They go in `Clip.played`, never in `Clip.poses`, so they can't change a number.

**The right picture.** A video can say it has finished seeking before the new picture is there, and then the picture before gets read. `video.ts` waits until the browser says which picture it is showing (`requestVideoFrameCallback`). Safari's engine copies only black from a video that isn't on the page, so it sits there as a dot while it's read, and black pictures get their own message.

**Somebody else in the picture.** The tracker is asked for two people, only to know when there are two: the first one it gives is the same as when it's asked for one. A swing is left out when any of its pictures shows two, or when the hips jump further than a person can move (0.25 torso lengths plus 8 a second). The whole clip is held back when a fifth of its swings go and two people were seen, or a third on jumps alone. It often sees only one of two people, so a clip that passes is not proof the player was alone.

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
