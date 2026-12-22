# Body check (app/swing)

Two videos of a player, before and after a fix, measured on the coach's own phone. Each hit is found by its sound, a body tracker finds the joints in the pictures round it, and the page shows:

1. **The two swings lined up at contact:** both bodies at the moment of the hit, hips on top of each other, the same size and facing the same way. Orange is before, cyan is after.
2. **What changed at the hit:** at most three numbers, big, and only the ones that moved by more than the player's own swings vary. Everything else is behind "Every number, both videos", with the reason any number couldn't be read.
3. **The count beside it**, for a player with a first count and a re-test: "The swing changed and so did the count. That's worth showing them, but it doesn't prove one caused the other."

If the count hasn't clearly moved (`verdict` in plan.ts), it says so instead. When the count is from a later day than the after video was read, it says the two don't belong together, and asks for the newest video. Nothing is called with fewer than six readable swings in either video.

It opens from the coach page's home ("Compare two swings", `#/swing`) and from each player ("Body check", `#/p/<id>/swing`). It is fetched only when opened, and so is the tracker.

## What it measures, and what it never does

| Number | How | Read when |
|---|---|---|
| Front knee bend | 180° minus hip-knee-ankle, as the camera sees it | It is known which way they were hitting (from the pictures, or from the coach), the feet are well apart, and thigh and shin both lie near the picture's plane |
| Body lean (`lean3d`) | Hips-to-shoulders line against the picture's upright, in 3D, from the tracker's own 3D points. How far over, whichever way, so it is never minus | Any angle the shoulders and hips are clearly seen from |

**The knee is a coarse number, and not the true angle.** It is the bend as this camera sees it, usually a little straighter than the real one, and it is for comparing two videos filmed from the same spot. The page says so beside the numbers. Even with a perfect tracker, reading a true 3D knee this way was 4° out in the middle case and over 22° in one moment in ten, nearly always too straight (dance recordings, geometry only: `docs/frontier/BODY3D.md` on `feat/body-3d`).

**Body lean is read in 3D (22 December).** Until then it was read off the flat picture, which misses a lean towards or away from the camera: the same 21 swings of aryan's came out at 5° from the front quarter and 18° to 19° from behind. In 3D they come out at 21° and 20°. The tracker already gave the 3D points, so nothing more is downloaded. It is the only one of six body numbers that passed a test against real 3D, with four 3D readers tried (below). The picture's lean has another id (`bodyLean`), so an old one and a new one are never compared, and bodies kept with only the old one show no lean.

**It isn't "leaning into the shot".** Which way the body leans failed that same test, so the number says only how far over it is. Leaning back counts as much as leaning forwards, and going from 15° one way to 15° the other shows as no change.

**Held back** (`LEFT_OUT` in `measure.ts`): the code can read these, but the page never reads, shows or compares them. Each comes back only with a floor measured on aryan's own footage. Bodies kept with one still open, and that number stays hidden.

| Number | How | Held back because |
|---|---|---|
| Body lean in the picture | The same line in the flat picture, minus for left and plus for right | It depends on where the phone stood (above) |
| Hitting hand ahead of the front foot | Playing wrist ahead of the front ankle, as a share of leg length | From where aryan's clips were filmed, how far out to the side the hand is moves it as much as how far in front (below) |
| Elbow away from the body | Angle between upper arm and the side of the body | From the front quarter the hitting elbow is hidden. From behind two trackers agree on it (below), and it is waiting for its own check of when it may be shown |
| Racket hand up before the hit | How long before contact the playing wrist was at shoulder height or above (within a quarter of a torso) | Two trackers were up to 217 ms apart on the same swing, two cameras up to 801 ms, and the look back is 1 s (below) |
| Hitting elbow bend | 180° minus shoulder-elbow-wrist | A hit timed 17 ms out moves it by 8° to 13° |

Never: the racket's face, the grip, the wrist's angle, how fast anything moved, or anything in centimetres.

The racket hand's time once came out as 1 s, which is only how far back the pictures go, and wrong on a slowed-down clip. Now it is read only when the pictures show the hand down and then up, moving at a real swing's speed (5 torso lengths a second or more). What that can't catch: a clip played at half speed of a player whose hand goes up under half a second before the hit.

The three rules (`measure.ts`):

1. The knee is read only where the thigh and the shin lie within about 30° of the picture's plane, judged by the tracker's own depth guess. A leg pointing at the camera looks straight whatever the knee does. When the feet are less than half a torso apart across the picture, or the front leg changes from one picture to the next, the knee isn't read.
2. Every point it uses must be clearly seen (0.5 for the body, 0.3 for a blurred arm). A number comes from every picture within 40 ms of the hit, at least three of them and some on each side, where the straight line through them passes the hit. One picture more than 6° off that line is a tracker jump, and leaves that swing out of that number.
3. A clip's number is the middle of its readable swings (at least 3, and at least half of them), with a spread. A change is only called with 6 readable swings or more on each side, when it is bigger than the number's floor (what the tracker gets wrong on the same swing) **and** a shuffle test on the order of the swings says it is beyond chance, with Holm's correction across all the numbers compared (`compare.ts`).

### Which way they were hitting

The front knee needs it, to know which leg is in front. Body lean doesn't.

- **From the pictures** (`wayOf`): only when the hand is clearly crossing the picture at the hit, in the middle swing and the same way in nearly all of them. The whole clip decides, not one swing.
- **From the coach, when the pictures don't show it plainly** (from behind, from in front, and on some backhands filmed from the side). The page doesn't guess and doesn't blame the filming. Under the still it asks "Which way were they hitting?": **Left**, **Right**, or **Towards or away from the camera**. Each swing's knee was already read both ways and kept (`SwingRead.either`), so the answer is used at once, without the video, and can be changed. It is kept as `Body.told`. The third answer means no knee, and the reason says so.
- A swing whose own pictures plainly went the other way to the coach's answer has no knee.

### Filmed alike

The camera alone can move a number, so `compare` takes two whole bodies and checks how each was filmed before it calls anything. The reason is on every change it doesn't call (`Change.why`, words in `WHY_NOT_CALLED`), and `notAlike` gives the one that stops the whole comparison (words in `NOT_ALIKE`). The page then shows both sets of numbers, says why, and draws no overlay.

- **Where the camera stood.** Each clip keeps `Body.view`: the camera's angle round the player's chest, from how the tracker's 3D shoulders and hips face it at the hits, and whether the playing arm was on the near or far side. More than 25° apart (`SAME_VIEW`), nothing is called. Closer than that, a change must beat its floor by 0.4° more for every degree between the two views (`VIEW_MOVES`). The angle is never shown. It is against the chest and not the shot, so it can't say whether a clip was filmed side on, and a player who turns their body more than 25° further in the second video is refused too, which the page's reason says.
- **Bodies kept before the view was** (before 22 December) can't show where they were filmed, so nothing is called on them and the page asks for the video again.
- **Which hand, and which way they hit.** One read as right-handed and the other as left-handed are never compared, nor one hitting left with one hitting right, whether the page read the way or the coach gave it. The front leg of one would be the back leg of the other.
- **How level the phone was.** Body lean is read against the picture's upright, so a tipped phone moves it: one for one when the lean is across the picture, hardly at all when it is towards the camera. Knee bend is an angle between two parts of the body, so a tip doesn't touch it. `tiltBetween` (`tilt.ts`, with `turnBetween` from `app/filming/level.ts`) works out how far the scene turned between the two saved frames, with each player's box left out, and `compare` takes that number of degrees, or null when it couldn't be told. Each swing keeps its trunk's direction in 3D (`SwingRead.trunk`), so a known tip is turned back swing by swing in the second video (`leanOf`), the page says so, and lean's floor is 7°: 6° for the tracker and 1° for the worst error in telling the tip (0.83° in 106 pairs). Null keeps the floor at 10°. Past 12° (`MOST_TIPPED`) lean isn't called at all.

## How it works on the phone

`tracker.ts`. The clip's sound is read with `app/film/listen.ts` and the hits found with `app/film/hits.ts`, up to 12 spread through the clip. Pictures from 1 s before to 0.1 s after each hit are read at 30 a second, plus the hit's own picture and its two neighbours at the clip's rate. Each is copied to a canvas (long side 1280) and read on its own (MediaPipe IMAGE mode).

The tracker is Google's MediaPipe Pose Landmarker **heavy** (Apache 2.0, code and model). `scripts/build-coach-site.mjs` downloads the model once, checks its fingerprint, keeps it in `node_modules/.cache` (never in git) and puts it in `out/coach/tracker/` in two halves, because Cloudflare serves no file over 25 MiB. The first body check downloads about 45 MB (model and tracker code), once. The page's security policy now allows WebAssembly and fetching its own files; it still blocks everything else, including the tracker's own usage report to Google (seen blocked in the browser test).

What is kept: each clip's numbers, the joint positions of the swing drawn (about a second of it), the coach's answer to which way they were hitting, and one frame, in this browser's own database (`store.ts`), never uploaded. Removing a player removes theirs. **Keep a copy** on the players screen takes them along; a new field in `Body` has to be read in `read-kept.ts` too, and a test fails until it is.

## What was checked

```
node --import jiti/register --test app/swing/*.test.ts
```
```
node --import jiti/register scripts/swing-check.mts clip <poses.json> <clip.mp4> right [other poses.json]
node --import jiti/register scripts/swing-check.mts thetis <folder of poses.json>
```

- **Made-up bodies (tests):** a knee bent across the picture reads within 1° at 20°, 40° and 60°; a shin pointing at the camera isn't read; a tracker jump leaves the swing out; the same player twice is no change, a 15° shift is; a 5° shift with no spread at all is never called.
- **Where aryan's clips were filmed.** All forehands, one player, 11 December and three from November. 5380 (21 hits) and 5382 (14) are from the front quarter on his free-arm side: about 45° to 50° round towards the front wall from side on, going by the back wall's lines in the frame (43° to 52° over the likely range of lens widths). They were called side on here before 22 December, and they aren't. 2557-a (10 hits) and 2557-b (11) are from right behind the shot, and are the same 21 swings as 5380. Hits were timed by eye. **No clip is truly side on.**
- **Which way they were hitting.** At the hit his hand crosses the picture at 0.53 and 0.69 of its top speed in the two front-quarter clips (middle swing), and at 0.08 and 0.12 in the two from behind, where no swing is over 0.26. The limit, 0.4, is between the two groups. It comes from **one player's forehands**, so it only decides when the page needn't ask. On a real backhand filmed from the side (one swing repeated eight times, not aryan's as far as we know, so it says nothing about spread) the pictures don't show the way, the page asks, and the right answer reads the front leg on all eight; the wrong one reads the back leg, 7° different. The same tester's forehand from the side is read without asking.
- **Front knee.** Read on 11 of 21 swings and 9 of 14 (12 to 15 swings a video is safer than ten). 41° and 43° in the middle, from 29° to 51°. The same swing read by the heavy and full trackers, on the 8 swings both could read: 2.5° in the middle case, 5.4° at worst. Before the feet had to be apart and the pictures had to lie on a line, 9 in 10 were within 13° and the worst was 18°, which the 10° floor did not cover. A hit timed 15 ms late moves it by 2° at most. Asking for the leg to be flatter to the picture (0.4 or 0.3 of its length out of it, instead of 0.5) left 4 and 2 swings of 21, and 5 and 3 of 14, and halves of a clip agreed no better, so it stays at 0.5.
- **Body lean, clip by clip.** Read on every swing by eye-timed hits, all in 3D with the picture's own lean beside it:

  | Clip | Filmed from | Read | Middle | From, to | Picture's lean | Heavy against full, same swing: 9 in 10, worst |
  |---|---|---|---|---|---|---|
  | 5380 | front quarter | 21 of 21 | 21° | 12° to 27° | 5° | 6.3°, 7.2° |
  | 5382 | front quarter | 14 of 14 | 20° | 11° to 26° | 6° | 9.5°, 9.7° |
  | 2557-a | behind | 10 of 10 | 20° | 15° to 25° | 19° | 2.0°, 3.6° |
  | 2557-b | behind | 11 of 11 | 20° | 15° to 24° | 18° | 1.8°, 2.5° |

  The 21 swings of 5380 are the 21 of 2557-a and 2557-b. Swing by swing the two cameras are 1.3° and 1.5° apart in the middle and 7.8° at worst; the picture's lean was 14.6° and 12.0° apart, 18.5° at worst. **From the front quarter one swing's lean is rougher than the picture's was** (heavy against full was within 3.2°), because it now leans on the tracker's depth. A clip's middle moves by 2.1° at most between the two trackers. A hit timed 15 ms late or early moves a swing by 2.0° at most.
- **Body lean against real 3D.** ASPset-510 (CC0 1.0, archive.org/details/aspset510): people doing sport moves, filmed by up to three cameras, with their true 3D joints. The marks were written down before the videos were opened. The last check, on 286 moments of 15 people not used before and 65 moments of two new people, passed all four:

  | Question | 3D | Picture | Mark |
  |---|---|---|---|
  | One moment against the truth, new people: middle, 9 in 10 | 3.5°, 11.9° | | 12° for 9 in 10, only just |
  | The same six swings from two cameras, 9 in 10 | 5.8° | 5.6° | 7° |
  | Six swings against six, phone moved between, 9 in 10 | 7.7° | 7.7° | 10° |
  | Bodies truly 15° over or more, two cameras, 9 in 10 | 12.3° | 21.1° | 3D at least a quarter smaller |

  So on mixed moves 3D is no better than the picture; the gain is on a body that is well bent, which a hit in squash is. In the first check, on five other people, this reader just missed two single-moment marks. Knee, elbow, elbow away, lean along the shot and shoulder-hip turn failed with every 3D reader, which is why the knee is still read from the picture. All of it is in `docs/frontier/BODY3D.md` (`feat/body-3d`).
- **Calling changes that aren't there.** Halves of each clip, odd swings against even, 5380 against 5382 and 2557-a against 2557-b: nothing called, with the lean in 3D too. Then 2,000 pairs drawn from one clip's swings, at 6, 8 and 12 a side: a change called in 0.15% of pairs at most on any clip, and in none where a clip could be split without using a swing twice. Ten swings of 5380 against ten of 5382, 2,000 times: none. These draws can't show what a phone put down in a slightly different place does. The next three can. For the lean in 3D: 500 pairs of 12 from each clip, called in 0.4% at most; and 8 or 10 swings of 5380 against 2557-a or 2557-b, treated as if filmed alike though they are from the front quarter and from behind, called in none of 500.
- **Which shuffle test.** With a made change added to one side of his real swings, asking about the gap between the two middles missed real changes with 6 or 7 a side: a 12° knee change was past the floor and called in 38% of draws with 7 a side, against 79% asking about the order of the swings (54% and 65% with 6, no difference from 8 up). With nothing changed, the order test alone was under the bar for two numbers (2.5%) in 1.1% to 3.5% of draws, and the floor then stops nearly all of those.
- **Real changes it misses.** A made change added to one side of his real swings, 600 pairs drawn for each clip, 12 swings a video (the most the page reads). **Lean** (in 3D, 500 pairs), with the phone's tip known: 10° is called in 91% to 100% of pairs, 12° in 98% to 100%, and 8° in 68% to 90%. With the tip not known, 12° in 82% to 96%. **Knee**: 15° is called in 42% of pairs on one clip and 67% on the other, mostly because one of the videos has fewer than 6 knees that can be read. Where both had 6 it was 93% and 80%. That is why the page calls the knee a coarse number.
- **Filmed from further round:** the tracker's own 3D bodies of aryan's swings, turned about the upright and read again. From the front quarter a clip's knee moves by up to 0.42° for each degree and its lean in the picture by up to 0.42°; from behind that lean moves by 0.13° at most. The lean in 3D can't move in this test, because turning a body about the upright doesn't change it, so it keeps the same 0.4° a degree and the same 25° for now. 2,000 pairs of 12 swings a side for each clip, one side seen 10°, 15°, 20° or 25° further round either way: a change that wasn't there was called in 0.35% at most. Nothing is compared past 25°, which refused under 3% of pairs at 15° and half at 25°.
- **The same rule on other bodies (dance recordings, geometry only, a perfect tracker):** 3,606 moments of 30 people's real 3D bodies, seen by a made-up phone. With 10° plus 0.4° a degree and nothing called past 25°, at most 0.9% false knee changes and 0.6% false lean changes. A flat 10° called 22% at 25° apart for the knee. From `feat/body-3d`.
- **The view itself:** one swing's angle sits about 9° from the clip's middle, so two sets of 12 swings from one camera come out 3° apart (9 in 10 under 7°). The heavy and full trackers put the same clip about 20° apart, which is why the angle is never shown and one tracker does all the reading.
- **Phone tipped:** the pictures at the hits turned by 6° each way and read again by the tracker. From behind (2557-a) lean reads 26° and 15° where it was 20.5°, and 20.2° and 21.0° once the tip is taken off. From the front quarter (5382) a tip hardly moves it, since the lean is mostly away from the camera: 19.6° and 21.1° where it was 20.0°, and 18.9° and 19.9° after. Swing by swing 9 in 10 are back within 3.4°. The knee moved by 2° in the middle swing and 4° at most.
- **Slowed down:** the same clip's pictures played two and three times slower give no time for the hand going up, only the reason.
- **The same video read twice in the browser** gave different numbers while each picture was tracked from the one before (MediaPipe VIDEO mode), and that mode also drew a blurred arm the tracker couldn't see. Reading each picture alone fixed both. Same clip, both sides, nothing called.
- **THETIS** (public tennis set, research use only, nothing from it is in the product): 55 people, three practice forehands each, 640x480 at 19 a second, filmed from the front. Each picture alone, heavy: 114 swings found. How much of a number's spread is the person rather than the moment (1 is all person): body lean in the picture 0.87 (3° within a person, 38 people). No knee is read from the front under today's rules; with the front leg guessed it was 0.77 (3°, 23 people). Held back: elbow from body 0.66 (7°, 5 people), hand up 0.54 (270 ms, 16 people).
- **Not checked:** any real phone (how long it takes there), any squash player but aryan beyond one tester's swings, a clip filmed truly side on, a higher-resolution clip, a lab measurement to compare with, and whether a coach finds the numbers useful.
