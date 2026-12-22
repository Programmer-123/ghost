# body3d: can one phone read a body angle in 3D, from more filming spots?

Code: `services/body3d/`. Owner: aryan. **REPORT ONLY**: nothing in the app imports it.

The live body check (`app/swing`) measures angles as they look in the picture. That is only right when the body part
lies flat to the camera. This page asks two things: how wrong does that go from each filming spot, and does a 3D body
model do better on real sports video where the true 3D body is known?

## 1. Flat reading with a perfect tracker (done 22 Dec 2026)

`python -m body3d.viewpoint <AIST++ folder>`: 3,606 fast-arm moments, 30 people, real recorded 3D bodies (AIST++
annotations, CC BY 4.0, dance), looked at by a made-up phone 4 m away at every angle. The tracker makes no mistakes
here, so what is left is geometry and no better tracker can remove it. "Read" uses the live rule (both parts within
about 30 degrees of the picture's plane, from the TRUE depth).

| Number | Read | Middle error | Worst tenth, beyond | Middle error if everything were read |
|---|---|---|---|---|
| Front knee bend | 70% | 4.4 deg | 22 deg | 7.3 deg |
| Elbow away from the body | 55% | 3.5 deg | 20 deg | 9.0 deg |
| Hitting elbow bend | 32% | 3.5 deg | 17 deg | 10.4 deg |
| Lean, side on exactly | all | 0.2 deg | 0.6 deg | |
| Lean, 15 deg off side on | all | 1.4-1.6 deg | 4.8 deg | |
| Lean, 30 deg off side on | all | 2.8-3.2 deg | 9.6 deg | |

The same body looked at from two spots, which should read the same (any gap is a change that never happened):

| Phone moved round the player by | Knee: middle / worst tenth | Lean: middle / worst tenth |
|---|---|---|
| 5 deg | 1.2 / 3.0 | 0.5 / 1.6 |
| 15 deg | 3.4 / 8.5 | 1.5 / 4.8 |
| 25 deg | 5.3 / 13.5 | 2.5 / 8.0 |
| 45 deg | 8.4 / 21.8 | 4.5 / 14.2 |

A tipped phone moves lean by exactly the tip and moves no joint angle. AIST++ is dance, not a racket sport, and its
3D comes from nine cameras, not markers.

## 2. The test of the 3D models: rules written before any of its data was opened

**Data.** ASPset-510 (La Trobe University and the Australian Institute of Sport, CC0, so a shipped figure may be set
from it): 17 amateurs, 30 sports actions each, three cameras. Its 3D comes from several cameras, not markers.

**Readers.** (A) flat: MediaPipe heavy in the picture with the live 30 degree rule and MediaPipe's own depth.
(B) MediaPipe's own 3D points. (C) InstantHMR medium-commercial's 3D body on MediaPipe's box. (D) C, read only when
B and C agree within a limit. Every picture is read alone. No reader is told the camera's true position, lens or which
moment is which; up is taken as the picture's up, as on a phone held level.

**Moments.** The fast-hand moments of each clip (`viewpoint.moments`), the same moments from every camera.

**People.** Split by person. The dataset's train and val people are for development: the agreement limit for D and one
fixed offset per number and reader (trackers place joints a little differently) are chosen there. The test people are
read once, for the verdict. If the test videos can't be used, a third of the people, picked by sorted name, every
third one, are held out instead.

**Numbers.** Front knee bend, hitting elbow bend, elbow away from the body, trunk tilt from upright, lean along the
hand's direction, shoulders turned against hips.

**Settled after reading the data's 3D and camera files, before opening any video (22 Dec 2026).** The dataset's own
test part has two people, each clip from one camera, so mark 2 can't be tested there. As the rule above says, the
held-out people are every third name of the 15 with all three cameras, sorted: 14ce, 5ff4, b3c1, c9f8, fb7c. The other
ten are for development. The cameras stand about 18 m away, 30 to 38 degrees apart, and are level within about 2
degrees; the player is only a sixth of the picture's height. A phone in a player's hands is nearer, so each picture is
cut to a 16:9 window in which the player fills 45% of the height, centred on the dataset's box, before any reader sees
it. InstantHMR assumes an ordinary phone lens unless told; the cut picture is a long lens, so it is given the true
focal length (its result with the assumed lens is reported too). The long lens also flattens perspective, which a
phone at 4 m would not.

**How each reader is read (also settled before any video was opened).** The coach says which hand the player uses, so
every reader is told the arm. Nothing else is told: each works out the hand's direction from its own points one picture
either side, and the front leg from that, as the live code does. The flat reader keeps the live seen, wobble and
picture-plane rules. The 3D readers take the middle of the three pictures' values. A fifth reader, (E), is the average
of B and C. The agreement limit for D is the one of 5, 8, 10, 12, 15 or 20 degrees with the smallest nine-in-ten error
on the development people that still reads 60%.

**Pass marks, on held-out people.** A number passes for a reader only if ALL hold:

1. *Right:* the error against the true 3D is at most 5 degrees in the middle case and at most 12 for nine in ten.
2. *Same from anywhere:* the same moment read from two cameras differs by at most 10 degrees for nine in ten.
3. *Sees change:* between two moments of one person on one camera, the error in the change is at most 14 degrees for
   nine in ten, and the read change grows by 0.8 to 1.2 degrees per true degree (a reader that always says "average"
   fails here).
4. *Reads enough:* at least 60% of moments.
5. *Beats what is live:* its nine-in-ten error is at least 25% below reader A's.

The 95% interval over people (resampling whole people) is reported beside each mark. A pass must hold at the point
estimate; if the interval crosses the mark it is called "passes, not certain". Six numbers and four 3D readers are 24
chances, so a single lone pass near its mark is reported as weak.

**What a pass allows.** Showing that number from the camera angles tested, for before-and-after comparisons, labelled
as being tested. It doesn't show how it does on a blurred racket arm in a dim court.

## 3. Result of the first check (22 December, one look at the held-out people)

One number of six passed: **how far the trunk is over from upright** ("tilt" in the tables, "body lean" on the page).
Knee bend, elbow bend, elbow away from the body, lean along the shot and shoulder-hip separation failed for every reader.

| Trunk from upright, held-out people | Middle error | 9 in 10 within | Two cameras, 9 in 10 within | Change, 9 in 10 within | Slope | |
|---|---|---|---|---|---|---|
| B, MediaPipe's own 3D points | 3.7 | 10.0 | 10.8 | 15.0 | 0.82 | just misses two marks (10 and 14) |
| C, InstantHMR | 3.1 | 8.6 | 8.5 | 12.2 | 0.85 | passes |
| D, C where B agrees within 5 | 3.0 | 7.7 | 8.0 | 12.0 | 0.82 | passes |
| E, average | 3.2 | 8.5 | 7.8 | 12.3 | 0.83 | passes |

The change and slope columns come from random pairs, drawn in an order that wasn't fixed at first: the first look had them up
to 1.1 degrees different, with the same passes and fails. The order is fixed now and these are its figures.

InstantHMR is about 140 MB to download with its body model. MediaPipe is on the page already.

Mark 5 ("beats what is live") was empty for this number: the live reader as coded here had no trunk-from-upright.

## 4. Second check, fixed before its videos were opened

Written after section 3 and after looking at all fifteen people's first-check moments, so B's near miss is known. The
question is only whether **B, the tracker already on the phone,** reads the trunk's angle well enough for how the page
uses it: the middle of six or more swings, compared between two videos.

- **Fresh moments:** the same fifteen people, fast-hand moments at least 0.7 s from every one used before. New pictures,
  not new people.
- **New people:** the archive's test split, 1e28 and 8a59, never opened. One camera a clip.
- B's readings are used as they come, less one fixed offset taken from the ten development people in the first check.
- "Picture lean" is what the live page reads: the trunk's angle from upright as it looks in the picture.

All must hold:

1. *New people:* middle error at most 5 degrees, nine in ten within 12.
2. *Same six swings from two cameras:* the two middles within 7 degrees (the page's floor) nine times in ten.
3. *Six swings against six others from another camera:* the change is wrong by at most 10 degrees nine times in ten.
4. *Better than the picture:* on moments truly 15 degrees over or more, the gap between two cameras (nine in ten) is at
   least 25% smaller than picture lean's.

## 5. Result of the second check (22 December, one run)

B passes all four, the first of them only just. 286 fresh moments of the fifteen people, and 65 moments of the two new ones.

| | 3D lean (B) | Picture lean | Mark | |
|---|---|---|---|---|
| New people, middle error | 3.5 | | 5 | passes |
| New people, nine in ten within | 11.9 | | 12 | just passes, two people only |
| Same six swings from two cameras, nine in ten within | 5.8 (5.2 to 6.8) | 5.6 | 7 | passes |
| Six swings against six, phone moved, nine in ten within | 7.7 (6.5 to 9.0) | 7.7 | 10 | passes |
| Truly 15 degrees over or more: two cameras, nine in ten within | 12.3 (10.6 to 13.5) | 21.1 | 25% under the picture's | passes, 42% under |

The brackets are 95% intervals over whole people. The cameras were 29 to 73 degrees apart (middle nine tenths).

**Where the gain is, and isn't.** On mixed sets of six the picture does as well as 3D, because these moments lean every
way and the picture's errors cancel. A player repeating one shot leans the same way every time, and then they don't:
aryan's 21 squash swings, filmed at once from the front quarter and from behind, read 5 or 6 and 18 or 19 degrees in the
picture (app/swing/README.md on feat/swing-more), and **20.2 and 19.8 in 3D**. Swing by swing nine in ten were within 5.5.
InstantHMR put the same two views at 14.7 and 19.9, so the bigger model isn't clearly better on squash.

**What to use.** The trunk's lean from the tracker's own 3D points (`lean3d` in `app/swing/measure.ts`, PR #260), nothing to download. InstantHMR
stays a bench tool.

**What it misses.** It says how far over the trunk is and not which way, so a body already 20 degrees over that tips sideways
hardly changes it. With aryan's 3D trunks bent by a made 10 degrees and the page's full rule, from the front quarter: bent
further the way he already leans, 3D calls it in 80 to 100% of pairs and the picture in none; tipped sideways across the
picture, the picture calls it in 97 to 100% and 3D in 8% at most. Compared together, both kinds are called in 84 to 100%.
So it goes beside the picture's lean and doesn't replace it.

**What still can't be read from one phone,** by any reader here: a true knee or elbow angle, the elbow's distance from
the body, how far the shoulders are turned against the hips, or whether a lean is into the shot or just bent over.

## 6. The live page's two numbers on the same video

`python -m body3d.live`, all fifteen people's first-check moments, written after the results, so a description.

- **Front knee:** one reading is 7 degrees out in the middle case and 23 at nine in ten against the true knee, and reads about
  7 too straight. Eight swings against eight others whose true knees were within 3 degrees went past the 10 degree floor
  20% of the time on one camera, so **the floor alone doesn't protect it**. The page's shuffle test does: with both, 0.6%.
  Filmed from two places it is 6.0%, so the page is right not to compare those.
- **Body lean in the picture:** 0.1% false changes with the phone still.
- These moments are throws, kicks and swings of all sorts, so they spread more than one player's repeated shot. That makes
  the floor look worse than it would on one shot, and the shuffle test better.

**Data:** ASPset-510, La Trobe University and the Australian Institute of Sport, CC0 1.0
(https://creativecommons.org/publicdomain/zero/1.0/, https://archive.org/details/aspset510): 17 amateurs, 50 pictures a
second, three cameras, 3D worked out from many cameras without markers, so the truth itself has a few degrees of error.
Nothing here was checked on a real phone, at night on a court, or on any squash player but aryan.
