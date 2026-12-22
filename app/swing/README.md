# Body check (app/swing)

Two videos of a player, before and after a fix, measured on the coach's own phone. Each hit is found by its sound, a body tracker finds the joints in the pictures round it, and the page shows:

1. **The two swings lined up at contact:** both bodies at the moment of the hit, hips on top of each other, the same size and facing the same way. Orange is before, cyan is after.
2. **What changed at the hit:** at most three numbers, big, and only the ones that moved by more than the player's own swings vary. Everything else is behind "Every number, both videos", with the reason any number couldn't be read.
3. **The count beside it**, for a player with a first count and a re-test: "The swing changed and so did the count. That's worth showing them, but it doesn't prove one caused the other."

It opens from the coach page's home ("Compare two swings", `#/swing`) and from each player ("Body check", `#/p/<id>/swing`). It is fetched only when opened, and so is the tracker.

## What it measures, and what it never does

| Number | How | Read when |
|---|---|---|
| Contact in front of the front foot | Playing wrist ahead of the front ankle, as a share of leg length | The camera is side on to the swing (the hand moves across the picture) |
| Elbow away from the body | Angle between upper arm and the side of the body | Both lie across the camera |
| Front knee bend | 180° minus hip-knee-ankle | Thigh and shin both lie across the camera |
| Lean towards the ball | Hips-to-shoulders line from upright, forward positive | Side on to the swing |
| Racket hand up before the hit | How long before contact the playing wrist was at shoulder height or above (within a quarter of a torso) | The clip isn't slowed down (a forward swing over 1.5 s is taken as slow motion) |

Never: the racket's face, the grip, the wrist's angle, how fast anything moved, or anything in centimetres. The hitting elbow's bend is in the code but not shown: it didn't repeat (below).

The three rules (`measure.ts`):

1. A number is read only where both body parts it joins lie within about 30° of the picture's plane, judged by the tracker's own depth guess. A leg pointing at the camera looks straight whatever the knee does.
2. Every point it uses must be clearly seen (0.5 for the body, 0.3 for a blurred arm), and the hit's picture must sit on the line between its two neighbours: a tracker jump leaves that swing out of that number.
3. A clip's number is the middle of its readable swings (at least 3, and at least half of them), with a spread. A change is only called when it is bigger than the number's floor (what the tracker gets wrong on the same swing) **and** a shuffle test says the gap between the two middles is beyond chance, with Holm's correction across all the numbers compared (`compare.ts`).

## How it works on the phone

`tracker.ts`. The clip's sound is read with `app/film/listen.ts` and the hits found with `app/film/hits.ts`, up to 12 spread through the clip. Pictures from 1 s before to 0.1 s after each hit are read at 30 a second, plus the hit's own picture and its two neighbours at the clip's rate. Each is copied to a canvas (long side 1280) and read on its own (MediaPipe IMAGE mode).

The tracker is Google's MediaPipe Pose Landmarker **heavy** (Apache 2.0, code and model). `scripts/build-coach-site.mjs` downloads the model once, checks its fingerprint, keeps it in `node_modules/.cache` (never in git) and puts it in `out/coach/tracker/` in two halves, because Cloudflare serves no file over 25 MiB. The first body check downloads about 45 MB (model and tracker code), once. The page's security policy now allows WebAssembly and fetching its own files; it still blocks everything else, including the tracker's own usage report to Google (seen blocked in the browser test).

What is kept: each clip's numbers, the swing drawn and one frame, in this browser's own database (`store.ts`), never uploaded. Removing a player removes theirs. Not yet in **Keep a copy**.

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
- **THETIS** (public tennis set, research use only, nothing from it is in the product): 55 people, three practice forehands each, 640x480 at 19 a second, filmed from the front. Each picture alone, heavy: 114 swings found. How much of a number's spread is the person rather than the moment (1 is all person): lean 0.92 (2° within a person), front knee 0.77 (3°), elbow from body 0.67 (7°, 5 people), hand up 0.64, contact in front 0.53. Hitting elbow bend 0.32 with 18° within a person on the few it could read: left out.
- **Not checked:** any real phone (how long it takes there), any squash player but aryan, a higher-resolution clip, a lab measurement to compare with, and whether a coach finds the numbers useful.

### Trying to break it (22 Dec)

```
node --import jiti/register scripts/swing-robust.mts worse|clips|halves|moment|shift|turn|people|slowed ...
```

The top of the script says what each one needs. Everything below was run on main at f22e3b7, on aryan's own clips unless it says otherwise. "Contact in front" is as it was before its leg length was fixed, and was hardly ever read. THETIS (tennis, research use only) and CMU motion capture (golf) only test the rules; no value in the code comes from them.

- **The same video saved worse.** 13 copies of 5382, from 480x270 down to 256x144, squeezed until blocky, and two squeezed about as hard as a messaging app might: nothing called on any. Lean moved by 2° at most, the knee by 6°, "hand up" by up to 280 ms. On the same swing, 9 in 10 were within 8.8° (knee, floor 10°), 2.6° (lean, floor 6°) and 134 ms (hand up, floor 60 ms, so that floor is too low).
- **Two normal videos, nothing changed on purpose (5380 and 5382).** Nothing called. Ten random swings from each, 1000 times: a change called on 6.6%, over the 5% aimed for (knee 39, hand up 27). The knee could be compared in only 267 of those, so when it was, it was wrong 1 time in 7. With the hits settled by `contact.ts`, and only knee and lean compared under feat/swing-more's rules (a8643ba), it was 0 of 1000. That is partly because the knee was compared in only 64 of them. Among swings whose knee was read, six from each video, a false knee change fell from about 1 in 6 to none in 1000.
- **Real changes, seen or missed.** With 3 or 4 readable swings in each video nothing can ever be called, however big, and with three numbers compared it takes 6. With 12 swings each: a knee 15° more bent is caught 59% of the time and 20° 76%; a lean of 8° 96%; a hand up 200 ms sooner 27%.
- **Which leg is in front.** When no way forward is found the code takes the foot opposite the hand. On THETIS backhands that was the wrong leg 22 times in 33 and the right one never.
- **A camera that moved.** aryan's 3D bodies turned round, not real cameras: two views 10° apart called nothing (0 of 11 pairs), 15° called 4 of 10 and 20° 8 of 9, nearly all lean. The rule about parts pointing at the camera doesn't catch it. Filmed from behind instead of the side, the same 20 swings were 23° apart in lean on the 6 where it was read at all.

### Slowed-down videos

An iPhone can hand over slow motion with the slowing baked in. Three of aryan's (iPhone 17, iOS 27.0.1, November) are like that: 30 pictures a second like any video, normal speed at both ends, 4 times slower in between, and the sound slowed with it so its pitch drops. How they were exported isn't known, and whether Safari's own picker does the same hasn't been tried.

- **What went wrong.** One swing in each, and the page read 6 "hits": one 37 ms after the ball was hit, the others while he waited, held the racket up, followed through or stood still. The front knee was 49°, 46° and 49° at the hit by eye, and 23°, 21° and 42° where the page read it. Slowed copies made from his normal videos called a change that never happened (table).
- **It is only the moment.** Given the right moment the slowed copies of 5380 and 5382 read the same: the knee within 2.7° and lean within 0.8°.
- **`slowed.ts`** tells a slowed clip by the highs missing from its sound. Set on 5380, 5381 and 5382; tried on 2557 (another phone, from behind), IMG_3522 (indoors, no court) and the three real files, none of which it was set on.

| | set on | not set on |
|---|---|---|
| normal, wrongly called slowed (3 s pieces) | 0 of 60 | 0 of 56 |
| slowed 4 times, caught (3 s of play) | 30 of 30 | 30 of 30 |
| slowed 8 times, caught (3 s of play) | 30 of 30 | 30 of 30 |
| real iPhone slow motion, caught | | 3 of 3 |

  That is six normal recordings, all indoors, so "under 2 in 100 wrongly refused" isn't proven, only not contradicted. It needs 2 s of sound, of any kind: no hits needed. A slowed stretch of half a second of play is enough. Silence, or sound saved under 24,000 bits a second a channel, is "unknown", because squeezing takes the highs too. Very quiet sound (40 dB down) is never wrongly refused, but 7 of 60 slowed pieces got through. A microphone muffled as if under thick cloth is wrongly refused (8 of 11 pieces of 30 s); one muffled a little isn't. It can't hear a clip slowed only twice, or slowed with its pitch kept.
- **What is left after it.** 60 slowed copies of five normal videos (4 and 8 times, the whole video or its middle 80%, pitch dropped, and pitch kept two ways), each compared with the video it was made from:

| | copies | the page before either check | slowed.ts catches | hits contact.ts keeps | false changes after both |
|---|---|---|---|---|---|
| pitch dropped | 20 | 12 with a false change | 20 | 0 to 2 | 0 |
| pitch kept | 40 | 13 with a false change | 0 | 0 to 2 | 0 |

  `contact.ts` (feat/swing-contact) refuses a sound the hand wasn't swinging at, and a slowed hand never seems to swing. It is what covers a clip slowed with its pitch kept. One or two swings can still get through there and be shown by themselves, now and then at the wrong moment, but no change can be called from so few. Slowed only twice, `contact.ts` keeps the hits, at the right moments, and knee and lean call nothing (4 copies); "hand up" does, falsely, on 2 of them.
- **Not checked:** a slow-motion clip picked in Safari on a phone, an Android's, one filmed outdoors, and any but aryan's.
