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
| Body lean | Hips-to-shoulders line from the picture's upright, whichever way. Kept as minus for left and plus for right, tested that way, and shown by its size | Any angle. No number when some swings lean clearly left and others clearly right |
| Elbow from the body | Angle at the shoulder between the upper arm and the side of the body | Filmed from behind them on their racket arm's side: the camera 25° to 75° round from straight behind their chest. From the side the body hides that arm |

**The knee is a coarse number, and not the true angle.** It is the bend as this camera sees it, usually a little straighter than the real one, and it is for comparing two videos filmed from the same spot. The page says so beside the numbers. Even with a perfect tracker, reading a true 3D knee this way was 4° out in the middle case and over 22° in one moment in ten, nearly always too straight (dance recordings, geometry only: `docs/frontier/BODY3D.md` on `feat/body-3d`).

**Body lean isn't "leaning into the shot".** One camera can't split that from bending over the ball, unless it is truly side on, and the page can't tell that it is. So the number says only how far over the body is in the picture, which is true from anywhere, on a forehand or a backhand. It replaced "Lean into the shot" (22 December), which was read forwards from a guess at which way forward was: from behind the guess was luck, and lean came out as +19° on one forehand and -19° on another. That older number has another id, so the two are never compared.

**Held back** (`LEFT_OUT` in `measure.ts`): the code can read these, but the page never reads, shows or compares them. Each comes back only with a floor measured on aryan's own footage. Bodies kept with one still open, and that number stays hidden.

| Number | How | Held back because |
|---|---|---|
| Hitting hand ahead of the front foot | Playing wrist ahead of the front ankle, as a share of leg length | **Geometry.** From where aryan's clips were filmed, how far out to the side the hand is moves it as much as how far in front |
| Racket hand up before the hit | How long before contact the playing wrist was at shoulder height or above (within a quarter of a torso) | **Tracker error.** Two trackers were up to 217 ms apart on the same swing and two cameras up to 801 ms, and the look back is 1 s |
| Hitting elbow bend | 180° minus shoulder-elbow-wrist | **Timing.** The arm is straightening at the hit: 17 ms out moves it by 8° to 13° |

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
- **How level the phone was.** Body lean is read against the picture's upright, so a tipped phone moves it one for one. Knee bend is an angle between two parts of the body, so a tip doesn't touch it. `tiltBetween` (`tilt.ts`, with `turnBetween` from `app/filming/level.ts`) works out how far the scene turned between the two saved frames, with each player's box left out, and `compare` takes that number of degrees, or null when it couldn't be told. A known tip is taken off the second video's lean (clockwise is that much more to the right), the page says so, and lean's floor is 7°: 6° for the tracker and 1° for the worst error in telling the tip (0.83° in 106 pairs). Null keeps the floor at 10°. Past 12° (`MOST_TIPPED`) lean isn't called at all.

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

**Hits.** The clip's sound is read with `app/film/listen.ts` a stretch at a time and the hits found with `app/film/hits.ts`, up to 20 spread through the clip. This comes before any download, so a clip that can't be measured costs nothing. A clip whose sound can't be read in stretches (not a phone's own MP4 or MOV) has to be loaded whole for its sound, and over 100 MB that isn't tried.

**Pictures.** Up to 36 pictures could be read round each hit: 1 s before to 0.1 s after at 30 a second, plus the hit's own picture and its two neighbours. Most don't matter, so `pictures.ts` runs `measure.ts` with very different stand-in bodies in the pictures not read yet, and stops when none of them can change anything the hit gives to the clip: its numbers read each way round, and its say in which way they were hitting. That is 4 to 12 pictures a swing. The numbers are the ones reading every picture would give. **Anything worked out from `Clip.poses` outside `measure.ts` sees only those few pictures**, so a rule about speed, such as telling a slowed-down clip by how fast the hand moves, misfires there: keep it inside `readSwing`, or read without a hand. `readClip` with no `hand` reads every picture, and `most: 4` reads four hits spread through the clip. Each picture is copied to a canvas (long side 1280 at most) and read on its own (MediaPipe IMAGE mode).

**The swing that's drawn** needs more: once the numbers are in, every other picture round that one swing is read too, about 30 a second. They go in `Clip.played`, never in `Clip.poses`, so they can't change a number.

**The right picture.** A video can say it has finished seeking before the new picture is there, and then the picture before gets read. Browsers can't be relied on to say when it is: Safari's engine announces a picture (`requestVideoFrameCallback`) that often isn't there yet. So `goTo` in `video.ts` looks at the picture itself, and while it is exactly the same as the last one, waits. Every wait has a limit, because two pictures can really be the same. It gives back a number that only changes when the picture does, and a hit whose pictures all have the same one is left out, with its own words on the page. Anything else that reads pictures from a video should use it: `openFilm(file)`, `goTo(ms, 1000 / fps)`, copy from `video` at once, `close()`. Safari's engine copies only black from a video that isn't on the page, so it sits there as a dot while it's read, and black pictures get their own message.

**Somebody else in the picture.** The tracker is asked for two people, only to know when there are two: the first one it gives is the same as when it's asked for one. A swing is left out when any of its pictures shows two, or when the hips jump further than a person can move (0.25 torso lengths plus 8 a second). The tracker often finds the same player twice, so a second body only counts as somebody when its middle is half a torso or more from the player's and the two share less than a quarter of their area. Somebody close behind the player is not counted, and is only given away by the hips jumping to them, which takes about half a torso between one picture and the next. The whole clip is held back when a fifth of its swings go and two people were seen, or a third on jumps alone. It often sees only one of two people, so a clip that passes is not proof the player was alone. A new use of the pictures that reads fewer of them has fewer chances to see somebody: check it again (below).

**The tracker** is Google's MediaPipe Pose Landmarker **heavy** (Apache 2.0, code and model). `scripts/build-coach-site.mjs` downloads the model once, checks its fingerprint, keeps it in `node_modules/.cache` (never in git) and puts it in `out/coach/tracker/` in 8 pieces: Cloudflare serves no file over 25 MiB and ignores a request for part of one, so a dropped connection costs one piece, not the lot. The first body check downloads about 35 MB. It is kept in the browser's Cache Storage (`KEPT_IN` in `files.ts`), and a private window or a full phone downloads it again each time and says so.

**Not a Web Worker.** Safari 17 could run the tracker in one, but the page's security policy, written in the page itself, doesn't cover a worker, so Google's usage report would get out. On the page it is blocked (seen in the browser test). The page gets a turn between pictures, so Stop and the progress line work, but it can't be scrolled while one picture is being read.

### Memory

An iPhone closes a page that takes too much, so:

- The model goes in as a file, not as bytes. Given bytes, the tracker keeps several copies of the 30 MB inside itself.
- One clip is read at a time. The second waits.
- The tracker is let go a minute after the last clip, at once when the page is hidden or left, and started again from the kept files.
- Canvases are emptied as soon as they're used, and the video lets go of its decoder.
- The clip itself is never loaded whole, unless its sound can't be read any other way.
- A phone whose graphics start the tracker but can't run it is found out with one small picture, and the tracker then runs on the processor, slower. With WebGL switched off altogether neither works, because the tracker takes its pictures in through it, so the page says to switch it on.

What is kept: each clip's numbers, the joint positions of the swing drawn (about a second of it), the coach's answer to which way they were hitting, and one frame, in this browser's own database (`store.ts`), never uploaded. Removing a player removes theirs, and "Clear these two swings" removes the pair that belongs to nobody. **Keep a copy** on the players screen takes them along; a new field in `Body` has to be read in `read-kept.ts` too, and a test fails until it is.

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
- **Body lean.** Read on all 60 swings, always to the same side within a clip: 5° and 6° in the middle from the front quarter, 19° and 18° from behind. Heavy against full: 2.6° for 9 swings in 10 and 3.2° at worst from the front quarter, 1.0° and 1.2° from behind. A hit timed 15 ms late moves it by 1.4° at most.
- **Elbow from the body.** Read on all 25 hits filmed from behind (six clips, 11 December and November, all with the camera about 50° round from behind his chest), 34° to 71°, and on none from the front quarter. Heavy against full: 4.0° for 9 in 10, 4.7° at worst. A hit timed 17 ms late moves it by 2.6° at most. Turning his 3D bodies 15° further round moves a clip's number by up to 7.3°, and 25° by up to 14.1°, against the 16° and 20° a change needs there. The two long clips are 3° apart, and so are odd and even swings in each. With nothing changed it was called in 1.1% of 1,000 draws at most. A real 15° is called in 75% of draws with 8 swings a side and 88% with 12, and a real 10° in only 27% and 33%. Looking at one more number costs the lean almost nothing: 10° more lean is called in 69%, 77% and 87% of draws with 6, 8 and 12 a side, and was in 71%, 77% and 87% without it.
- **Calling changes that aren't there.** Halves of each clip, odd swings against even, 5380 against 5382 and 2557-a against 2557-b: nothing called. Then 2,000 pairs drawn from one clip's swings, at 6, 8 and 12 a side: a change called in 0.15% of pairs at most on any clip, and in none where a clip could be split without using a swing twice. Ten swings of 5380 against ten of 5382, 2,000 times: none. These draws can't show what a phone put down in a slightly different place does. The next three can.
- **Which shuffle test.** With a made change added to one side of his real swings, asking about the gap between the two middles missed real changes with 6 or 7 a side: a 12° knee change was past the floor and called in 38% of draws with 7 a side, against 79% asking about the order of the swings (54% and 65% with 6, no difference from 8 up). With nothing changed, the order test alone was under the bar for two numbers (2.5%) in 1.1% to 3.5% of draws, and the floor then stops nearly all of those.
- **Real changes it misses.** A made change added to one side of his real swings, 600 pairs drawn for each clip, 12 swings a video (the most the page read then; it is 20 now, and that has not been drawn again). **Lean**, with the phone's tip known: 10° is called in 83% to 94% of pairs, 12° in 97% to 100%, and 8° in 40% to 59%. With the tip not known, 12° in 65% to 82%. **Knee**: 15° is called in 42% of pairs on one clip and 67% on the other, mostly because one of the videos has fewer than 6 knees that can be read. Where both had 6 it was 93% and 80%. That is why the page calls the knee a coarse number.
- **Filmed from further round:** the tracker's own 3D bodies of aryan's swings, turned about the upright and read again. From the front quarter a clip's knee moves by up to 0.42° for each degree and its lean by up to 0.42°; from behind lean moves by 0.13° at most. 2,000 pairs of 12 swings a side for each clip, one side seen 10°, 15°, 20° or 25° further round either way: a change that wasn't there was called in 0.35% at most. Nothing is compared past 25°, which refused 3% of pairs at most at 15° and half at 25°.
- **The same rule on other bodies (dance recordings, geometry only, a perfect tracker):** 3,606 moments of 30 people's real 3D bodies, seen by a made-up phone. With 10° plus 0.4° a degree and nothing called past 25°, at most 0.9% false knee changes and 0.6% false lean changes. A flat 10° called 22% at 25° apart for the knee. From `feat/body-3d`.
- **The view itself:** one swing's angle sits about 9° from the clip's middle, so two sets of 12 swings from one camera come out 3° apart (9 in 10 under 7°). The heavy and full trackers put the same clip about 20° apart, which is why the angle is never shown and one tracker does all the reading.
- **Phone tipped:** 5382's own pictures turned by 6° each way and read again by the tracker (15 hits found by sound): lean reads 0.3° and 12.5° where it was 6.5°, and 6.3° and 6.5° once the tip is taken off. The knee moved by 2° in the middle swing and 4° at most.
- **Slowed down:** the same clip's pictures played two and three times slower give no time for the hand going up, only the reason.
- **The same video read twice in the browser** gave different numbers while each picture was tracked from the one before (MediaPipe VIDEO mode), and that mode also drew a blurred arm the tracker couldn't see. Reading each picture alone fixed both. Same clip, both sides, nothing called.
- **THETIS** (public tennis set, research use only, nothing from it is in the product): 55 people, three practice forehands each, 640x480 at 19 a second, filmed from the front. Each picture alone, heavy: 114 swings found. How much of a number's spread is the person rather than the moment (1 is all person): body lean 0.87 (3° within a person, 38 people). No knee is read from the front under today's rules; with the front leg guessed it was 0.77 (3°, 23 people). Held back: elbow from body 0.66 (7°, 5 people), hand up 0.54 (270 ms, 16 people).
- **Golf, geometry only:** real 3D joints of one casual golfer's ten swings (Carnegie Mellon motion capture, subject 64, free to use), seen by a made-up phone. See "Golf" below.
- **Not checked:** any real phone (how long it takes there), any squash player but aryan beyond one tester's swings, a clip filmed truly side on, a higher-resolution clip, a lab measurement to compare with, and whether a coach finds the numbers useful.

## What footage would settle the rest

All at normal speed, 60 pictures a second if there's a choice, the phone level on something that doesn't move, only the player in the picture, whole body in it, 5 s between hits.

- **Hitting hand ahead of the front foot** failed on geometry: no clip is side on. It needs 10 or more straight drives fed to the **middle** of the court, with the phone against the side wall he faces, level with where he hits the ball and pointing straight across the court. Then pick the phone up, put it back on the same spot, and film 10 more. Then 10 hit late on purpose and 10 early. It passes if the two normal videos aren't called different, two trackers are within half its floor on 9 swings in 10, and late and early both show. It also needs a way to know a camera is side on, which the tracker can't tell: the side wall's lines in the picture, or one more question.
- **Racket hand up before the hit** failed on tracker error. It needs 10 or more drives from behind on the racket arm's side, each starting from a ready position with the racket **down**, then 10 with the racket up as early as he can. The picture where the hand first passes the shoulder is marked by eye on each. It passes if the tracker is within 2 pictures (67 ms) of the eye on 9 swings in 10. The tracker would have to read 2 s before each hit, not 1: on 8 of his 25 hits from behind the hand was already up at the first picture.
- **Follow-through height** has never been tested: nothing after 0.1 s past the hit is read. The same two sets would do for it, with 0.6 s after each hit read.

## Golf

Designed and tried on 3D joints only. Nothing is built, because there is no golf video to measure the tracker on, and a club swing is faster than its pictures. What a coach looks for is from the [Titleist Performance Institute's list](https://www.mytpi.com/improve-my-game/swing-characteristics).

| Number | Camera | What it's for | Moves with the phone 10° / 20° round | Verdict |
|---|---|---|---|---|
| Hips towards the target, set-up to hit, share of a leg | Face on | Slide, hanging back | 0.4% / 0.7% | First to try. His own swings vary by 3.7% |
| Head sideways, set-up to hit, share of a leg | Face on | Forward lunge | 0.1% / 0.3% | First to try. His own swings vary by 3.8% |
| Body angle kept, set-up to hit | Down the line | Loss of posture | 1.1° / 2.6° | First to try. A tipped phone cancels out, because both moments are in one video. His own swings vary by 2.9° |
| Hips away from the target, set-up to top | Face on | Sway | 1.1% / 3.0% | Worth trying |
| Stance width at set-up, share of a leg | Face on | Set-up | 2.1% / 6.4% | Worth trying, with the phone square on |
| Trail knee bend at the hit | Down the line | Legs straightening through the hit | 2.9° / 7.9° | Worth trying. Within 1.7° of the real angle on every swing. From face on it was up to 26° out |
| Lead arm straight at the hit | Face on | Chicken wing | 0.5° / 1.5° | No: up to 20° from the real angle on one swing |
| Lead arm straight at the top | Either | Width | 4.3° / 8.5° | No: up to 43° out down the line |

All but the last three need the set-up, which was 1.6 to 2.4 s before the hit on these ten swings, and the tracker reads 1 s. They need 2.5 s, and a way to find the set-up (the stillest the hands are while low).

**Footage that would settle them:** one golfer, one club, 10 or more swings face on and 10 down the line, the phone at hand height and square to the target line, put back on the same spot for 10 more of each, and then 10 with a sway or a slide on purpose.

**Asking for the sport:** don't ask on this page. A player's plan already says it (`sportOf` in `app/coach/words.ts`), so pass that in beside `hand`. Only "Compare two swings", which has no player, would need one more row of buttons like the hand's, starting on racket sport, so nothing changes for anyone who doesn't touch it.

## To try on a real iPhone

Nothing here has been run on one. In the order it matters:

1. How long a clip of 15 to 20 swings takes, and how hot the phone gets.
2. Whether the page survives two clips in a row, and a long one filmed at 4K.
3. Whether the numbers from the same video, opened twice, are the same. That is the quickest sign that it always copied the right picture.
4. Locking the phone, taking a call and switching apps part-way, then coming back.
5. **What Photos hands over.** Filming in slow motion, then choosing the clip from Photos, is reported to give a re-made 30-a-second copy with the slow part slowed down, and one person reports the sound missing. WebKit's code asks Photos for a converted copy when a file button accepts only video, as this one does (`accept="video/*"`), and for the file as it is when it accepts pictures as well (`accept="image/*,video/*"`). Try both on a slow-motion clip and an ordinary one, and compare the size, pictures a second and sound, before changing it. Choosing the video from Files is the other way round it.
6. Low Power Mode, and a week without opening the page: an iPhone may clear the tracker and the checks.
