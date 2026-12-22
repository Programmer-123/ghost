# Box count: In or Out against the coach's taped floor box (REPORT only)

Owner: aryan. Code: `services/bounce/box*.py`. Bars: [BOXCOUNT_BARS.md](BOXCOUNT_BARS.md) (registered before any
code, never edited).

## What it is

The coach page sets one shot and a floor box. The coach tapes the box on the floor. Today someone taps In or Out
for 40 balls by hand. The box count does that from one phone video.

- The taped box is the calibration. Its 4 corners are floor points whose places are known (the coach page's
  numbers). They are in the same frame as the bounce, and close to it. So 4 clicks give an exact floor map for that
  patch of floor. No full court map is needed.
- The clip's own sound gives each ball's front-wall moment.
- bounce's finder (unchanged) finds the ball's first floor bounce in pixels, with its uncertainty.
- That pixel is judged against the box: IN, OUT, UNSURE ("too close to call": the 2 SD region crosses an edge) or
  NOT SEEN (with the finder's reason). A ball on the tape is IN. The side wall is never an edge.
- The set's line: "IN n of N (u too close to call, s not seen)".

It is REPORT only. Nothing in coach, measure, model or the trial code reads it. It never writes
`docs/showcase/results.json`. Hand counting stays the default. The coach page may offer this count as its default
only after the real bars R1, R2 and R3 pass on two separate sessions (the Switch rule).

## The box moved before any bar run

The bars were registered on 21 Dec 2026 against the old box (straight drive 6.2 to 8.2 m from the front wall).
On 22 Dec PR #195 moved the coach page's boxes. The straight drive's standard box is now **0 to 1.0 m from the
forehand side wall and 7.14 to 8.64 m from the front wall**. Its near edge is the back edge of the service box's
back line, a painted line. Small is 0.7 times as wide and as long (0.7 m by 7.14 to 8.18 m); big is 1.4 times
(1.4 m by 7.14 to 9.24 m). A bigger box grows away from the side wall and the line. `/ghost/target` and
`services/targetmode` keep the old boxes.

What this changed, in order:

1. The placement search had already run on the old box (its result is kept below). It ran again on the new box.
2. A registered MOCK run had started on the old box (commit 2edd893). It was stopped when the box moved, with
   0 sets finished. No bar result on the old box exists.
3. The MOCK player now aims at the box's middle (the box is 0.69 m deeper). The near tape now touches the painted
   line. These were set before the new run.
4. The bar thresholds stand as written. They are judged on the new box.

The painted line helps. Its back edge is clicked too (box.yaml `near_line_px`). Each click must land on 7.14 m in
the box's map, or the map is refused (see "Checks" below). The box's numbers are copied in one place
(`boxfile.SHOT_BOX`), and a test checks them against `app/coach/plan.ts` and `app/ghost/target/target.ts`.

## How to film (one page, for the court)

You need: a base iPhone 17, one tripod with a phone clamp, a tape measure, white tape (about 5 cm wide), and the
coach page's box for the drill (straight drive, standard).

**1. Tape the box.** Straight drive, right-hander: the forehand side wall is the right wall.

- The near side goes just behind the service box's back line, touching it. The far side is 1.5 m further back
  (8.64 m from the front wall). The open side is 1.0 m out from the side wall.
- Put L-shaped tape at each corner, at least 25 cm along both edges. The corner of the box is the tape's outer
  corner. Two corners sit in the nick (where the side wall meets the floor).
- A ball on the tape is IN. A ball on the painted line is short (OUT): the box starts behind it.

**2. Place the tripod.**

- In the front court, facing the back wall.
- The lens is **3.2 m from the forehand side wall** (halfway across the court) and **3.2 m from the front wall**.
- The lens is **1.7 m above the floor**.
- Turn the phone **27 degrees towards the forehand side wall** from facing straight back. Tilt it **17 degrees
  down**. In practice: aim the middle of the screen at the middle of the box (next step).
- Landscape. The phone must be level (no roll).

**3. Set the camera.**

- Settings > Camera > Record Slo-mo > **1080p at 240 fps**. Use the **1x** lens (not 0.5x).
- Settings > Camera: turn on **Grid** and **Level**.
- Camera app > SLO-MO. Lock focus and exposure on the box (press and hold on the box).

**4. Check the aim (under a minute).**

1. The whole taped box sits inside the **middle square** of the 3 x 3 grid, about centred. (Seen from here the
   standard box is about 400 x 130 px of the 1920 x 1080 frame. The big box also fits in the middle square.)
2. The level line shows level.
3. You can see the service box's back line next to the box, and the nick running from the lower left towards the
   back corner.
4. Record 5 seconds. Play it back. The tape corners are sharp. If not, fix and check again.

**5. Measure and write down** the lens's place with the tape measure: from the forehand side wall, from the front
wall, and height. You type these on the box page later. They matter: four corners alone pin the camera's distance
only loosely.

**6. Film the drill.**

- One clip per set of balls. Start recording before the first feed. Stop after the last bounce.
- Keep at least 3 seconds between balls (a fed drill does this).
- Do not move or touch the tripod during a clip. If it moves, stop and start a new clip.
- Keep the clip's sound. Do not edit or "render" the Slo-mo clip in Photos. AirDrop the original to the Mac
  (Share > Options > All Photos Data, if the option is there). The count refuses a clip whose sound was slowed.
- Count In and Out by hand as usual, on the coach or target page. That count is kept beside the automatic one.

**Where a ball could still hit the phone.** The phone is in the front court, 2.3 m in front of the T. No MOCK
straight drive came within 1.5 m of it (closest 1.94 m). But a cross-court drive, a boast, a drop, a ball off the
tin rolling back, or any shot played to the middle of the front wall can reach it. A player who runs forward past
the T can walk into it. Use this spot only for a fed straight-drive drill. Stop the drill if a ball comes near.

## How to run it after the session (on the Mac)

Copy each clip into `data/raw/box/` (copy, do not move it out of Downloads). Each command in its own block. First:

```
source ~/ghost-env/bin/activate
```
```
cd services
```

1. Click the box on a still of the clip (a local page, 127.0.0.1 only):

```
python -m bounce.box click --clip ../data/raw/box/IMG_0001.MOV --out ../data/raw/box/box-IMG_0001.yaml
```

   Open the address it prints. Click the 4 tape corners (keys 1 to 4), then a few points on the side wall's floor
   line (key e), then a few points on the back edge of the service box's back line (key l), past the box's open
   corner too. Type your name and the lens's place. Save. The page refuses a box that fails its checks and says why.
   It never overwrites a file.

2. Count:

```
python -m bounce.box count --clip ../data/raw/box/IMG_0001.MOV --box ../data/raw/box/box-IMG_0001.yaml --out ../data/processed/box/IMG_0001
```

   It writes `count.json` and `count.txt`: one row per ball (ball, wall time, call, why, bounce pixel, distance to
   the nearest box edge with its sd) and the set line. MEASURED only when a named person hand-clicked the corners.

3. Blind review, by someone who has not seen the count:

```
python -m bounce.box review --count ../data/processed/box/IMG_0001 --out ../data/processed/box/review-IMG_0001.json
```

   The page shows the frames round each ball's bounce with the box drawn. Tap IN, OUT or CAN'T TELL. It never shows
   Ghost's call.

4. Score (R1 to R4, worded as BOXCOUNT_BARS.md words them). Give one `--count` and `--review` per set, and the live
   hand count of IN for each set:

```
python -m bounce.box score --count ../data/processed/box/IMG_0001 --review ../data/processed/box/review-IMG_0001.json --hand 23
```

   It refuses MOCK counts and MOCK reviews.

Videos stay in `data/raw/`, outputs in `data/processed/` (both git-ignored). Never commit them.

A MOCK set end to end, to see the outputs (labelled MOCK): `python -m bounce.box mock --world tidy --out <new folder>`.

## How it works

**The box map (boxmap.py).** The 4 corners give an exact homography from the floor to the image (8 numbers from
8 pixel coordinates). A pixel inside the clicked box is inside the box on the floor, whatever the lens or the phone's
place. The box is judged in its own frame, so where the tape really is does not matter: the tape is the box. The
ball's centre is a radius above the floor at touch-down; that is taken off using the corner camera's lens position.

**The corner camera.** The finder fits the ball's arcs in metres, so it needs a camera. It is the pinhole that best
explains the corners, the line clicks, the lens's ASSUMED field of view and the tape-measured lens place.

**Checks.** Each is a refusal with its reason, never a guess:

- every corner in the frame (and the box not folded, not tiny);
- the corners fit a pinhole camera (rms under 6 px);
- the side wall's floor edge clicks map to the wall line (within 3 of their own sd plus 3 cm);
- the service box's back line clicks map to 7.14 m from the front wall, between the side wall and the service
  box's inner line (same allowance). This fails when the near tape is off the line or a corner is mis-clicked;
- the clip: same frame size as the still, at least 60 fps, a sound track that is not slowed down.

**Wall moments (boxwall.py).** Chosen: the clip's own sound. Why: the phone films the box, not the front wall, so
the video cannot see the wall moment. A pose run (measure.build) is heavy and needs the player in view. GhostCapture
is not needed. The iPhone's 48 kHz sound is on the same clock as its frames. acoustic's onset detector (unchanged)
times every sharp sound. Which sound is the wall is the hard part: acoustic's own labelling found 80 "hits" in 40
MOCK balls, because the fed ball's bounce pairs with the drive. So the count picks racket-and-wall pairs for the
whole clip at once, loudest first, and each pair claims its own ball's sounds. On MOCK sound this matched 40 of 40
walls in each of 6 sets (tidy and messy), with no extra balls, median error 0.05 to 0.07 ms. None is silently
dropped: a racket-loud sound with no wall sound after it is a ball too, NOT SEEN.

**The call (boxcall.py).** IN when the bounce is inside and at least 2 sd from every open edge. OUT when it is
outside and at least 2 sd away (Mahalanobis). Otherwise UNSURE. The sd adds the finder's own parts (fit, time,
registration) and the box map's error from the corner clicks (1.5 px each, ASSUMED). A set's RANGE is [IN, IN + UNSURE + NOT SEEN].

## Placement (PREDICTED)

`python -m bounce.boxplace`. bounce's pinhole camera, an iPhone 17's ASSUMED fields of view (1x about 70 deg,
0.5x about 106 deg), and the MOCK world's balls and players. A spot is judged with the tripod's aim off by up to
2 degrees either way. It must see the standard box and, so the coach can change size without moving the phone, the
big box (to 9.24 m).

- P1: all 4 corners at least 20 px inside the frame, and the ball at least 6 px across at the farthest corner.
- P2: the share of MOCK balls whose track the player hides from 0.15 s before the bounce to 0.05 s after
  (the finder needs that track). The player stands at the usual straight-drive hitting spot (1.1 to 1.8 m from the
  forehand wall, 7.5 to 8.7 m from the front wall) when the ball is struck, then walks to the T.
- P3, how it is judged: 400 MOCK ball paths (the drive from the racket to the front wall, then on for 1.5 s past
  the first bounce, so off the back wall too). No more than 0.2% may come within 1.5 m of the lens. And the lens
  must be at least 2.0 m from every hitting spot and from the T (racket, arm and a step; ASSUMED).

**Recommended (new box): 1080p 240 fps on the 1x lens; lens 3.2 m from the forehand side wall, 3.2 m from the front
wall, 1.7 m up, facing the back wall, turned 27 deg towards the forehand side wall, tilted 17 deg down.**

| | P1 corners margin | P1 ball at far corner | P1 big | P2 hidden (tidy / messy) | P3 closest flight, reach | grain (cm/px along, across) |
|---|---|---|---|---|---|---|
| Recommended, new box | 402.8 px | 8.4 px | 383.6 px, 7.8 px | 0.5% / 3.5% | 1.94 m, 2.27 m (T) | 1.59, 1.01 |
| Target page centre-back-wall (0.5x 4K) | -461.5 px | 17.4 px | -1260.5 px | 11% / 49% | 2.08 m, 1.66 m | 0.33, 0.35 |
| Target page backhand-corner (0.5x 4K) | 228.7 px | 12.2 px | -135.7 px | 66.5% / 66% | 3.25 m, 3.41 m | 0.38, 0.79 |

So P1 PASS, P2 PASS, P3 PASS at the recommended spot. Neither of the target page's spots passes for counting: the
centre-back-wall spot does not see the box at all (it is below the frame), and it is 1.66 m from the hitting spot;
from the backhand corner the player hides the ball in two thirds of the balls, and the big box is out of frame.
From every back-wall spot the player, walking from the hitting spot to the T, crosses the line of sight to the box
just before the bounce. A lens in the front court looking back sees the box past the player.

Why 1080p 240 fps on 1x and not 4K 60 fps on 0.5x: both pass P1 to P3 at this spot (4K 0.5x: margin 935 px, ball
8.9 px, grain 1.51 and 0.96 cm/px). But on dev seeds (old box, a back-wall spot) the finder's sd at 4K 60 fps was
about twice that at 240 fps (2.0 and 4.8 cm against 0.9 and 1.6 cm), with the same grain. Time resolution wins.
1080p 240 fps on the 0.5x lens fails P1 (ball under 6 px) at most spots.

Old box, kept for the record (run first): recommended then 3.2 m from the forehand wall, 2.6 m from the front wall,
1.7 m up, turned 150 deg (30 towards the forehand wall), tilted 18 deg down; P1 margin 395.8 px, ball 8.2 px; P2
0.3% / 2%; P3 closest 1.92 m, reach 2.87 m. The target page's spots failed then too (centre-back-wall: margin
-94.6 px, hidden 25% / 55.5%, reach 1.66 m; backhand-corner: hidden 75.5% / 60.5%).

## MOCK result (registered run, MOCK)

Registered run: `python -m bounce.boxvalidate run`, seeds 7001 to 7025 (tidy) and 8001 to 8025 (messy), fixed in
commit 64a417e before the run; 25 sets of 40 balls per world at the recommended spot. Every number here is MOCK.
Nothing was changed after seeing a result: there is no post hoc run. The machine restarted once during the run
(17 sets done); the run was resumed with the same code (only the click page's text and options changed since 64a417e)
and skipped the finished sets.

Bars are judged on tidy; messy is REPORT.

| Bar | Tidy (judged) | Messy (REPORT) |
|---|---|---|
| M1 calls right (at least 97%) | **PASS** 100.0% (913 of 913) | 99.5% (747 of 751) |
| M2 decided (at least 85%) | **PASS** 91.3% (913 of 1000) | 75.1% (751 of 1000) |
| M3 range holds the truth (at least 95% of sets) | **PASS** 100.0% (25 of 25) | 88.0% (22 of 25) |
| M4 range at most 4 wide (at least 90% of sets) | **FAIL** 60.0% (15 of 25) | 4.0% (1 of 25) |
| M5 within 10 cm of an edge (REPORT) | 154 balls: right 74.7%, unsure 24.7%, not seen 0.6%, wrong 0% | 142 balls: right 64.8%, unsure 24.6%, not seen 7.7%, wrong 2.8% |
| M6 three maps (REPORT) | 4 corners (the count's): 913 decided, 100% right; corners and side wall edge: 909, 100%, 4 calls changed; full court map: 811, 100%, 102 changed | 751, 99.5%; 750, 99.7%, 11 changed; 675, 100%, 80 changed |
| G1 honesty | **PASS** (below) | |

What the numbers say, in plain words:

- When Ghost calls a ball IN or OUT on the tidy world, it was right every time (913 of 913). On messy it was wrong
  4 times in 751. All 4 landed within 6 mm of the box edge and were called at 2.1 to 2.7 sd.
- M4 fails. The count is right, but its RANGE is often wider than 4. In tidy the RANGE widths were 0 to 8 (mean
  3.9): 39 UNSURE balls and 59 NOT SEEN over 25 sets. 11 of the NOT SEEN are extra calls with no ball behind them
  (11 "phantoms": a sound pair or a racket-loud sound that was not a ball). They widen the RANGE but never change
  IN or OUT. Most of the other NOT SEEN are balls lost just before the bounce (29).
- M6: the 4-corner map is the one the count uses. Adding the side wall edge to the fit changed 4 calls in 1000 and
  no rightness. A full court map with the box at its plan place decided 102 fewer balls (it called them UNSURE):
  its sd at the box is larger.
- Messy (REPORT) loses many more balls before the bounce (133 of 1000): slower, lingering players, more noise, a
  wobblier tripod. One messy set was refused by the side wall check (an edge click 18.6 cm off the wall line,
  allowed 16.3 cm): refused, not guessed. It counts as a failed set for M3 and M4.
- G1: every MOCK output says MOCK and report_only true (count.json, count.txt, every row, the run's files). The
  refusals are tested: a corner out of frame, a frame rate below 60, no sound or slowed sound, corners that fit no
  pinhole, a side wall or service line check that fails, an --out that already holds outputs. `score` refuses MOCK
  counts and reviews. One refusal happened in the run itself (above).
- P2 on the run's own balls: the player hid the bounce point for 0.1% (tidy) and 2.2% (messy) of balls.

The scorer's own bar text:

```
MOCK box count bars (bounce.boxvalidate; BOXCOUNT_BARS.md wording; MOCK, report_only)
tidy: 25 sets, 1000 balls; dropped 0, phantom 11, refused sets 0; map checks passed: side wall 25, service line 25 of 25 counted sets
  M1 of IN/OUT calls, share matching truth >= 97%: 100.0% (913 of 913) PASS
  M2 IN + OUT >= 85% of balls: 91.3% (913 of 1000) PASS
  M3 true IN count inside RANGE in >= 95% of sets: 100.0% (25 of 25) PASS
  M4 RANGE <= 4 wide in >= 90% of sets: 60.0% (15 of 25; widths [0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 6, 6, 6, 6, 7, 8, 8]) FAIL
  M5 (REPORT) balls within 10 cm of an edge: 154; right 74.7%, unsure 24.7%, not seen 0.6%, wrong 0.0%
  M6 (REPORT) the same found bounces judged three ways (the count uses the 4 corners):
    corners: decided 913, right 100.0%, calls changed from the count's 0
    corners_and_edge: decided 909, right 100.0%, calls changed from the count's 4
    court_map: decided 811, right 100.0%, calls changed from the count's 102
  NOT SEEN why: {"no kink in the ball's track": 10, 'ball lost before a bounce': 29, 'a racket-loud sound with no wall sound after it': 6, 'two ball-like tracks': 1, 'ball left the bottom of the frame before a bounce': 1, 'no ball track after the wall': 1}
  P2 on these balls: the player hides the bounce point 0.1%, the ball at some moment 0.15 s before to 0.05 s after it 0.1%; lost before a bounce 2.9%
messy: 25 sets, 1000 balls; dropped 0, phantom 15, refused sets 1; map checks passed: side wall 24, service line 24 of 24 counted sets
  M1 of IN/OUT calls, share matching truth >= 97%: 99.5% (747 of 751) PASS
  M2 IN + OUT >= 85% of balls: 75.1% (751 of 1000) FAIL
  M3 true IN count inside RANGE in >= 95% of sets: 88.0% (22 of 25) FAIL
  M4 RANGE <= 4 wide in >= 90% of sets: 4.0% (1 of 25; widths [4, 5, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 12, 12, 13, 13, 14, 15]) FAIL
  M5 (REPORT) balls within 10 cm of an edge: 142; right 64.8%, unsure 24.6%, not seen 7.7%, wrong 2.8%
  M6 (REPORT) the same found bounces judged three ways (the count uses the 4 corners):
    corners: decided 751, right 99.5%, calls changed from the count's 0
    corners_and_edge: decided 750, right 99.7%, calls changed from the count's 11
    court_map: decided 675, right 100.0%, calls changed from the count's 80
  NOT SEEN why: {'ball left the bottom of the frame before a bounce': 1, 'ball lost before a bounce': 133, 'no ball track after the wall': 8, "no kink in the ball's track": 23, 'a racket-loud sound with no wall sound after it': 7, "bounce at the frame's edge": 1}
  P2 on these balls: the player hides the bounce point 2.2%, the ball at some moment 0.15 s before to 0.05 s after it 4.5%; lost before a bounce 13.3%
```

## What is not known until real footage

- Whether the finder sees an 8 px ball on a real floor at 240 fps, with real light flicker, real motion blur and
  real ball marks. Every finder number here is MOCK.
- Whether the wall sounds pair up on a real court: the echo, other courts, the coach's voice, a ball off the tin.
  The MOCK sound's levels do not fall with distance (ASSUMED).
- How well a person clicks tape corners on a real still (1.5 px is ASSUMED) and how straight real tape lies.
- The iPhone 17's real fields of view and lens distortion (the pinhole has none). A lens that bends straight lines
  makes the 4-corner map wrong between the corners; the line checks would show it.
- Whether the front-court spot is safe in a real drill, and whether players mind a tripod there.
- Whether a player really stands where the MOCK player stands. A player who stays near the box after the hit can
  hide the bounce.
- The real bars R1 to R4. They are filled in only by `python -m bounce.box score` on a blind review, never by hand.

## A first look at the footage we have (DIAGNOSTIC)

No recorded session has a taped box, and none can be mapped to the court. The 11 Dec back clip (60 fps) is the only
one where a bounce is clearly visible. `python -m bounce.box pixels --clip <video> --hits <hits table> --out <new
folder>` runs the finder with an ASSUMED camera and writes only pixels and times: no box, no metres, labelled
DIAGNOSTIC, in no bar. It is for checking the finder by eye. It has not been run on a real clip here (no clips on
this machine).

## Files

- `services/bounce/boxfile.py`: the coach page's box (copied numbers) and box.yaml.
- `services/bounce/boxmap.py`: the 4-corner map, the corner camera, the checks.
- `services/bounce/boxwall.py`: wall moments from sound.
- `services/bounce/boxcall.py`: the call and the set line.
- `services/bounce/box.py`: the command (count, mock, click, review, score, pixels).
- `services/bounce/boxpage.py`: the box page and the blind review page (127.0.0.1 only, Host, Origin and
  Sec-Fetch-Site checks, new files only, read back after writing).
- `services/bounce/boxscore.py`: R1 to R4 from a count and a blind review.
- `services/bounce/boxsynth.py`: the MOCK world (tidy and messy).
- `services/bounce/boxplace.py`: the placement search (PREDICTED).
- `services/bounce/boxvalidate.py`: the registered MOCK run and its bar table.
- `services/bounce/track.py`: one guarded change, so a lens in the front court facing back can be read. bounce's
  own outputs are pinned unchanged on its MOCK (`tests/test_box_identity.py`).
