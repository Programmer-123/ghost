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
| Front knee bend | 180° minus hip-knee-ankle | Thigh and shin both lie across the camera |
| Lean into the shot | Hips-to-shoulders line from the picture's upright, forward positive. A tipped phone moves it one for one, so the tip is taken off when it can be told | Side on to the swing |

**Held back** (`LEFT_OUT` in `measure.ts`): the code can read these, but the page never reads, shows or compares them. Each comes back only with a floor measured on aryan's own footage. Bodies kept with one still open, and that number stays hidden.

| Number | How | Held back because |
|---|---|---|
| Hitting hand ahead of the front foot | Playing wrist ahead of the front ankle, as a share of leg length | No swing where two trackers could both read it at the hit (below) |
| Elbow away from the body | Angle between upper arm and the side of the body | No swing where either tracker saw that elbow from the side (below) |
| Racket hand up before the hit | How long before contact the playing wrist was at shoulder height or above (within a quarter of a torso) | Two trackers both read it on only 4 swings of 14 (below) |
| Hitting elbow bend | 180° minus shoulder-elbow-wrist | One person's varied by 18° from swing to swing (THETIS, below) |

Never: the racket's face, the grip, the wrist's angle, how fast anything moved, or anything in centimetres.

The racket hand's time once came out as 1 s, which is only how far back the pictures go, and wrong on a slowed-down clip. Now it is read only when the pictures show the hand down and then up, moving at a real swing's speed (5 torso lengths a second or more). What that can't catch: a clip played at half speed of a player whose hand goes up under half a second before the hit.

The three rules (`measure.ts`):

1. A number is read only where both body parts it joins lie within about 30° of the picture's plane, judged by the tracker's own depth guess. A leg pointing at the camera looks straight whatever the knee does.
2. Every point it uses must be clearly seen (0.5 for the body, 0.3 for a blurred arm), and the hit's picture must sit on the line between its two neighbours: a tracker jump leaves that swing out of that number.
3. A clip's number is the middle of its readable swings (at least 3, and at least half of them), with a spread. A change is never called with fewer than 6 readable swings on either side: at five against five, even two sets of swings with nothing in common can't be told from chance once two numbers are compared. A change is only called when it is bigger than the number's floor (what the tracker gets wrong on the same swing) **and** a shuffle test says the gap between the two middles is beyond chance, with Holm's correction across all the numbers compared (`compare.ts`).

### Filmed alike

The camera alone can move a number, so `compare` takes two whole bodies and checks how each was filmed before it calls anything. The reason is on every change it doesn't call (`Change.why`, words in `WHY_NOT_CALLED`), and `notAlike` gives the one that stops the whole comparison (words in `NOT_ALIKE`). The page then shows both sets of numbers, says why, and draws no overlay.

- **Where the camera stood.** Each clip keeps `Body.view`: the camera's angle round the player, from how the tracker's 3D shoulders and hips face it at the hits, and whether the playing arm was on the near or far side. More than 25° apart (`SAME_VIEW`), nothing is called. Closer than that, a change must beat its floor by 0.4° more for every degree between the two views (`VIEW_MOVES`). The angle is never shown: it is good for telling two views apart, not for saying what either one is.
- **Bodies kept before the view was** (before 22 December) can't show where they were filmed, so nothing is called on them and the page asks for the video again.
- **Which hand.** One read as right-handed and the other as left-handed are never compared.
- **How level the phone was.** Lean is read against the picture's upright, so a tipped phone moves it one for one. Knee bend is an angle between two parts of the body, so a tip doesn't touch it. `turnBetween` (`app/filming/level.ts`) works out how far the scene turned between the two saved frames, with each player's box left out, and `compare` takes that number of degrees, or null when it couldn't be told. A known tip is taken off each of the second video's swings (clockwise is more lean for a swing going right, less for one going left), the page says so, and lean's floor is 7°: 6° for the tracker and 1° for the worst error in telling the tip (0.83° in 106 pairs). Null keeps the floor at 10°. Past 12° (`MOST_TIPPED`) lean isn't called at all.

## How it works on the phone

`tracker.ts`. The clip's sound is read with `app/film/listen.ts` and the hits found with `app/film/hits.ts`, up to 12 spread through the clip. Pictures from 1 s before to 0.1 s after each hit are read at 30 a second, plus the hit's own picture and its two neighbours at the clip's rate. Each is copied to a canvas (long side 1280) and read on its own (MediaPipe IMAGE mode).

The tracker is Google's MediaPipe Pose Landmarker **heavy** (Apache 2.0, code and model). `scripts/build-coach-site.mjs` downloads the model once, checks its fingerprint, keeps it in `node_modules/.cache` (never in git) and puts it in `out/coach/tracker/` in two halves, because Cloudflare serves no file over 25 MiB. The first body check downloads about 45 MB (model and tracker code), once. The page's security policy now allows WebAssembly and fetching its own files; it still blocks everything else, including the tracker's own usage report to Google (seen blocked in the browser test).

What is kept: each clip's numbers, the joint positions of the swing drawn (about a second of it) and one frame, in this browser's own database (`store.ts`), never uploaded. Removing a player removes theirs. Not yet in **Keep a copy**.

## What was checked

```
node --import jiti/register --test app/swing/*.test.ts
```
```
node --import jiti/register scripts/swing-check.mts clip <poses.json> <clip.mp4> right [other poses.json]
node --import jiti/register scripts/swing-check.mts thetis <folder of poses.json>
```

- **Made-up bodies (tests):** a knee bent across the picture reads within 1° at 20°, 40° and 60°; a shin pointing at the camera isn't read; a tracker jump leaves the swing out; the same player twice is no change, a 15° shift is; a 5° shift with no spread at all is never called.
- **aryan's side-on forehands (11 Dec, clip 5382, 640x360 at 60 a second, 15 hits by sound).** Heavy, each picture alone: lean 6° ± 1° on 13 of 14 swings, front knee 40° ± 4° on 10, hand up 750 ms ± 130 ms on 10. The hitting elbow was never seen at the hit (his racket arm is on the far side from that camera). The same swing read by the full and heavy trackers: lean within 1° (9 in 10 within 3°), knee 5° (9 in 10 within 9°), hand up within one picture, 33 ms, on the only 4 swings both could read. Splitting the clip in two (first half against second, odd hits against even) called no change after Holm's correction; before it, the odd/even split called a 9° knee change, which is why the correction is there.
- **Why the hand ahead of the front foot is held back:** on none of those 14 swings could both trackers read it at the hit. At the 10 pictures of his forward swings where both could, 2 were 0.13 and 0.32 of a leg apart. The floor in use was 0.08. **Elbow away from the body:** there was no hit where either tracker saw that elbow, so its 8° floor had never been tested.
- **Filmed from further round:** the tracker's own 3D bodies on aryan's 14 side-on swings, turned about the upright and read again. Lean moves about 0.35° for each degree (he bends 9° to 20° to the side, seen from behind), knee up to 0.4°. Drawing 12 swings a side from the 14 again and again, floors alone (10° each) called a change that wasn't there in 1% to 6% of tries at 15° round, 3% to 33% at 20°, 15% to 59% at 25° and over half at 30°. With the 25° limit and 0.4° a degree, 4% or fewer at every angle from -45° to 45°, with lean's floor at 6° (it is 7° or more on the page). This is worked out from the tracker's 3D guess, not filmed from two places at once.
- **The view itself:** one swing's angle sits about 9° from the clip's middle, so two sets of 12 swings from one camera come out 3° apart (9 in 10 under 7°). Filmed from the side aryan's clip reads 82°, and five clips of him filmed from behind (three from November, two from 11 December) read -44° to -53°.
- **Phone tipped:** the same pictures tipped by up to 25° leave every knee number the same and move lean by exactly the tip. Past 12°, one of the 14 swings stopped reading the same way forward (heavy, the one the page uses).
- **Slowed down:** the same clip's pictures played two and three times slower give no time for the hand going up, only the reason.
- **The same video read twice in the browser** gave different numbers while each picture was tracked from the one before (MediaPipe VIDEO mode), and that mode also drew a blurred arm the tracker couldn't see. Reading each picture alone fixed both. Same clip, both sides, nothing called.
- **THETIS** (public tennis set, research use only, nothing from it is in the product): 55 people, three practice forehands each, 640x480 at 19 a second, filmed from the front. Each picture alone, heavy: 114 swings found. How much of a number's spread is the person rather than the moment (1 is all person): lean 0.92 (2° within a person, 14 people), front knee 0.77 (3°, 23 people). Held back: hand up 0.54 (270 ms, 16 people), elbow from body 0.67 (7°, 5 people), hand ahead of the front foot 0.39 (14% of a leg, 6 people; 0.53 was reported first, with the wrong leg length), hitting elbow bend 0.32 (18°, 3 people).
- **Not checked:** any real phone (how long it takes there), any squash player but aryan, a higher-resolution clip, a lab measurement to compare with, and whether a coach finds the numbers useful.
