# Two views: a second camera turned into measurements (`twoview`)

**Report only.** Nothing here is read by the coach, the trials or the counted measurement.

Labels used on this page:

- **MOCK**: simulated. Every check in section 3 is MOCK.
- **PREDICTED**: worked out by the placement tool's error propagation from a MOCK swing.
- **ASSUMED**: a device or detector number that nobody has measured yet.
- Nothing on this page is MEASURED. There is no two-view recording in the container yet.

## 1. What it is

The iPhone films from behind, so the things that decide the ball (contact early or late, the racket face, the
ball's launch angles) lie along its lens axis, where one camera is weak. `twoview` takes a second camera in
front of the player, the iPad Pro with GhostCapture, and turns the two pictures into 3D positions of the
joints, the racket and the ball in court metres, each with an error bar. It also says where to stand the iPad
before you film: `python -m twoview.place`.

Where it sits in Ghost's loop: film, measure, predict, pick a fix, test it. `twoview` stands beside the
measure step as an extra. It reads the two cameras' 2D detections and hands 3D points on (`handoff.Points3D`)
for the fusion solver. The counted pipeline does not import it.

## Where to put the iPad

### The answer

**A zone, not a point.** On the front wall, the lens 0.30 m out from it, about **1.6 to 2.8 m from the backhand
side wall**, with the lens about **0.8 to 1.2 m above the floor**. Many spots in that zone score within a few
per cent of each other (see "How far to trust the table"). All PREDICTED from a MOCK swing.

**The spot to use inside it: 0.30 m from the front wall, 2.00 m from the backhand side wall (4.40 m from the
forehand side wall), lens 1.20 m above the floor.** (PREDICTED, from `python -m twoview.place --at 4.4,0.3,1.2`.)

- **First, check your contact height** (below). The answer depends on it more than on anything else.
- **What it stands on:** a lens at 1.20 m needs a tripod or a high stool.
- **Which way to hold it:** long side level (landscape).
- **Which way to point it:** back down the court at the player's belt. The middle of the picture should be the
  spot 5.0 m from the front wall and 4.7 m from the backhand side wall, 1.0 m above the floor.
- **How to record:** GhostCapture, 1920 x 1080, 240 frames a second, shutter locked at 1/1000 s. Not the stock
  Camera app (see "What a slow shutter costs" below).

**Why 2.00 m and not the table's row 1** (2.40 m from the backhand side wall, lens 1.00 m). Both pass every
check and the tool predicts the same precision for both: score 0.94 against 0.97, the racket hand along the court
to 1.1 cm per swing at both (1.5 cm against 1.6 cm with the calibration's share). In the worst stress case the
sight line to the hand and strings clears the body by 11 cm against 13 cm (comfortable from 10 cm). The gain is
the ball: a drive pulled 20 degrees towards the middle of the court passes 0.97 m from the lens instead of
0.67 m, and one pulled 25 degrees 0.47 m instead of 0.21 m. The table cannot pick 2.00 m by itself: its grid
along the front wall has 0.8 m steps (0.8, 1.6, 2.4, 3.2 m and on), and pulled drives are printed beside the
margin, not ranked in it. The table's row 1 is still an acceptable spot.

**Ball safety.** The tool's ball check covers drives within about 5 degrees of the planted straight line. From
2.00 m those pass no closer than 3.1 m (2.7 m from row 1). Drives that go off line are printed beside it, the
closest pass of each over two speeds and three launch heights (PREDICTED, from `place`'s printout and `--json`):

| Drive pulled towards the middle of the court | 10 deg | 15 deg | 20 deg | 25 deg | 30 deg |
|---|---|---|---|---|---|
| 2.00 m from the backhand wall, lens 1.20 m (use this) | 2.2 m | 1.5 m | 0.97 m | 0.47 m | 0.07 m |
| 2.40 m, lens 1.00 m (row 1) | 1.8 m | 1.2 m | 0.67 m | 0.21 m | 0.18 m |
| 3.20 m, lens 0.50 m (row 2, the chair spot) | 1.2 m | 0.72 m | 0.48 m | 0.46 m | 0.64 m |
| 1.60 m, lens 1.00 m (row 5) | 2.6 m | 1.9 m | 1.3 m | 0.73 m | 0.27 m |
| front corner, backhand side, lens 1.00 m (row 14) | 3.7 m | 3.0 m | 2.2 m | 1.6 m | 1.0 m |

So from anywhere in the zone a drive pulled 20 to 25 degrees can reach the iPad, and from 2.00 m one pulled 30
degrees goes almost straight at it. Drives sliced 15 or 20 degrees the other way, towards the forehand side wall,
pass 4.0 and 3.7 m from the 2.00 m spot. Only the backhand corner keeps every pull at 1 m or more, and from there
the body nearly hides the racket hand (see below). The angles are ASSUMED; how often you mis-hit that far is not
known.

**Check your contact height before you go on court.** The default is 0.6 m (the ball's height when the strings
meet it). An independent review reran the tool at other heights (PREDICTED): at 0.5 m row 1's margin falls to
0.73 (the worst sight line is 7 cm) and the middle of the front wall leads, though a 20-degree pull passes 0.1 m
from it there; at 0.45 m and 0.4 m no front-wall spot passes the 10 cm sight-line rule (the hand is 4 to 10 cm
clear). Run this with your own contact height in place of 0.5, before Saturday:

```bash
python -m twoview.place --spot 1.0,5.0,0.5 --at 4.4,0.3,1.2
```

`--spot` is X,Z,H: metres from the forehand side wall, from the front wall, and the contact height. If the
`--at` block says FAILS, use the table's row 1 for that height and do the look test (on-court step 3).

**Heavier detector noise moves the answer towards 1.6 m** from the backhand side wall. With twice or three times
the ASSUMED 2D noise the review's reruns put row 1 at 1.6 m (lens 1.0 or 1.5 m): precision then decides, and the
spots nearer the backhand wall measure slightly better.

What one swing gives from 2.00 m, lens 1.20 m (PREDICTED, per swing):

| What | sd | Needs |
|---|---|---|
| Racket hand along the court at contact | 1.1 cm (1.5 cm with the calibration's share) | MediaPipe joints (exist) |
| Racket face, open or closed | 2.1 deg | a hoop detector (does not exist yet) |
| Racket face, left or right | 1.6 deg | a hoop detector (does not exist yet) |
| Ball's launch elevation | 0.07 deg | a ball detector for the iPad (does not exist yet) |
| Ball's launch direction | 0.09 deg | a ball detector for the iPad (does not exist yet) |

The face and ball rows assume detectors that find the racket hoop's four points and the ball in each picture.
Nothing in Ghost does that yet (limit 2), so a real recording gives the hand's row only until they are built.
The two sight lines cross at 126 degrees at the racket hand. 14 court landmarks can be clicked from there.

**If you only have a chair:** the table's row 2 (the middle of the front wall, 3.20 m from the backhand side
wall, lens 0.50 m, margin 0.97) is held back by the ball: a straight drive passes 1.9 m away and a drive pulled
15 degrees 0.72 m away. Row 4 (2.40 m, lens 0.50 m, margin 0.91, worst sight line 9 cm) keeps pulled drives
farther off: 0.82 m at 20 degrees against 0.48 m.

### How positions are ranked

The tool prints this rule above its table. In short:

1. A position is ranked only if it passes **every** check:
   - the body does not hide the racket hand at contact, and the sight lines to the hand and to the strings
     clear the body by 10 cm or more;
   - the racket hand is in view for 60% of the swing or more, and 3 or 4 of the hoop's 4 points are in view at
     contact;
   - the whole swing fits in the picture with 4% of the frame to spare;
   - 6 or more court landmarks can be clicked, so the court's lines can calibrate the camera. A painted line
     must look 1 pixel thick or more to count (ASSUMED);
   - a straight drive (within about 5 degrees of the planted line) and its rebound pass 1 m away or more;
   - the two sight lines cross at 50 degrees or more (check T4 covers only that);
   - on the floor the device leans on the wall behind it, so it looks straight out from that wall, and the
     swing must be in that picture.
2. Positions that pass are ranked by **margin**, the largest first. Margin is the smallest of four ratios.
   Each ratio is 1.0 when it is just comfortable, and bigger is better:
   - **precision** = 1 / score. Score is the rms of (sd / useful precision) over the five numbers: 1 cm for the
     hand, 2 deg for the face angles, 0.5 deg for the ball's angles, the calibration's share included. A lower
     score is better.
   - **sight line** = the gap between the body and the sight line to the hand or strings in the worst stress
     case, over 10 cm.
   - **frame** = the spare frame in the worst stress case, over 4%.
   - **ball** = how far a straight drive (within about 5 degrees of the planted line) or its rebound passes,
     over 2 m.
3. **Mis-hits are printed, not ranked.** For the tool's row 1 (and any `--at` position) the tool
   prints how close drives pulled 10 to 30 degrees towards the middle of the court, and sliced 15 and 20
   degrees towards the forehand side wall, pass the lens, and the smallest pull that comes within 1 m. They are
   kept out of the margin so the ranking stays the one bar T6 and the tests were built on; "Ball safety" above
   says what they change.

Stress cases (ASSUMED): the body turned 15 degrees either way, the player 0.5 m nearer or farther along the
court or 0.3 m either way across it, and a field of view 15% narrower than assumed.

**The table is not ranked by score.** Precision changes little from spot to spot. A position that measures 5%
better but loses sight of the racket hand when the player turns is the worse choice. In the table: score, lower
is better; margin, higher is better.

### What each lens height needs

| Lens height | What the iPad stands on | Best position (all 0.30 m from the front wall) | Margin | Weakest point |
|---|---|---|---|---|
| 0.10 m | the floor, leaning on the wall | no position passes | none | see below |
| 0.50 m | a chair | front wall, 3.20 m from the backhand side wall | 0.97 | ball |
| 1.00 m | a tripod or a high stool | front wall, 2.40 m from the backhand side wall | 1.03 | precision |
| 1.50 m | a tripod | front wall, 1.60 m from the backhand side wall | 0.75 | sight line |
| 2.00 m | a tripod | front wall, 1.60 m from the backhand side wall | 0.23 | sight line |

All PREDICTED. Higher is not better. At the spot 1.60 m from the backhand side wall the gap between the sight
line and the body in the worst stress case goes from 8 cm with the lens at 1.00 m (row 5) to 7 cm at 1.50 m
(row 6) and 2 cm at 2.00 m (row 12).

**Do not put it on the floor.** The tool checked whether a device on the floor can still be turned to face the
player. Against a flat wall it cannot: it leans on the wall and looks straight out from it, and for 18 of the
27 floor positions the swing is not in that picture. In a corner it leans on both walls and can be turned. But
from a lens 0.10 m high the floor's painted lines look thinner than one pixel, so fewer than 6 landmarks can
be clicked from any of the 27 floor positions, and the court's lines cannot calibrate the camera.

### The front corner on the backhand side

This is the spot a straight forehand drive reaches least, so it gets its own line.

- **Its best lens height is 1.00 m** (a tripod or a high stool), long side level.
- **What it loses against the table's row 1:** its margin is 0.07 against 1.03. The sight line to the racket hand
  clears the body by 11 cm against 15 cm at contact, and by 1 cm against 13 cm in the worst stress case. From
  the corner the nearest body part is the front leg. From row 1 it is the other arm.
- **What it keeps or gains:** the hand along the court to 1.0 cm against 1.1 cm, and a straight drive passes no
  closer than 4.8 m against 2.7 m (a drive pulled 20 degrees 2.2 m against 0.67 m).

So the corner is the safest spot for the iPad and measures as well. But from there the sight line to the
racket hand passes just beside the player's front leg, and when the body is turned 15 degrees it all but
touches it. Use the corner only if the **look test** passes: stand at the hitting spot as you are at contact,
and have someone look from where the lens will be. They must see the racket hand and the whole racket head
clear of the body, the front leg and the other arm included, by a hand's width.

### The table behind it

Copied from `python -m twoview.place` with default arguments: phone 9.50 m from the front wall, 3.20 m from
the forehand side wall, lens 1.30 m; hitting spot 5.00 m from the front wall, 1.00 m from the forehand side
wall, contact 0.60 m high; right-hander. Every number is PREDICTED from a MOCK swing (wrist 10.0 m/s, racket
head 29.8 m/s, ball 38.9 m/s at contact). Device numbers are ASSUMED: iPad 62.0 deg wide, readout 3.5 ms; 2D
noise joints 1.5 px and 1.2 cm, hoop 1.5 px and 0.6 cm, ball 1.0 px and 0.4 cm, plus blur; missing 5%, 10%,
30%.

```text
 #  zone                         front  bhand  lens  way | hand-z  tilt   l/r  elev   dir | +cal-z  clock | cross clear worst hoop frame marks  ball | score margin  weakest point
                                     m      m     m       |     cm   deg   deg   deg   deg |     cm     ms |   deg    cm    cm   /4     %           m |
 1  front wall                    0.30   2.40  1.00  wide |   1.07  2.10  1.58  0.07  0.09 |   1.16   0.75 |   130    15    13  4/4    19    12   2.7 |  0.97   1.03  precision
 2  front wall                    0.30   3.20  0.50  wide |   1.14  2.15  1.59  0.07  0.08 |   1.07   0.66 |   139    18    14  4/4    18     8   1.9 |  0.95   0.97  ball
 3  front wall                    0.30   3.20  1.00  wide |   1.15  2.19  1.60  0.07  0.08 |   1.22   0.76 |   138    13    12  4/4    17    12   1.9 |  1.01   0.94  ball
 4  front wall                    0.30   2.40  0.50  wide |   1.04  2.08  1.57  0.07  0.09 |   1.26   0.66 |   131    17     9  4/4    20     6   2.7 |  0.98   0.91  sight line
 5  front wall                    0.30   1.60  1.00  wide |   1.01  2.05  1.58  0.07  0.09 |   1.13   0.74 |   123    17     8  4/4    22    12   3.5 |  0.95   0.79  sight line
 6  front wall                    0.30   1.60  1.50  wide |   1.05  2.06  1.55  0.07  0.09 |   1.16   0.84 |   122    15     7  4/4    21    14   3.5 |  0.97   0.75  sight line
 7  front wall                    0.30   4.00  0.50  wide |   1.33  2.24  1.63  0.07  0.07 |   1.17   0.66 |   148    20    19  4/4    16     8   1.2 |  1.04   0.59  ball
 8  front wall                    0.30   4.00  1.00  wide |   1.32  2.30  1.62  0.07  0.08 |   1.09   0.78 |   146    15    13  4/4    15    14   1.1 |  1.03   0.54  ball
 9  front wall                    0.30   1.60  0.50  wide |   0.99  2.05  1.58  0.07  0.09 |   1.31   0.67 |   124    13     5  4/4    22     6   3.5 |  0.97   0.45  sight line
10  front wall                    0.30   0.80  1.00  wide |   0.98  2.05  1.58  0.07  0.09 |   1.11   0.74 |   117    13     3  4/4    24    12   4.3 |  0.93   0.34  sight line
11  front wall                    0.30   0.80  1.50  wide |   1.01  2.05  1.57  0.07  0.09 |   1.10   0.82 |   116    13     3  4/4    24    15   4.3 |  0.94   0.30  sight line
12  front wall                    0.30   1.60  2.00  wide |   1.11  2.14  1.53  0.07  0.09 |   1.40   0.96 |   121    12     2  4/4    21    14   3.5 |  1.04   0.23  sight line
13  front wall                    0.30   0.80  2.00  wide |   1.07  2.04  1.54  0.07  0.09 |   1.28   0.92 |   115    11     1  4/4    24    16   4.3 |  1.00   0.13  sight line
14  front corner, backhand side   0.30   0.30  1.00  wide |   0.96  2.09  1.59  0.07  0.09 |   0.99   0.73 |   114    11     1  4/4    26    12   4.8 |  0.90   0.07  sight line
15  front corner, backhand side   0.30   0.30  1.50  wide |   1.01  2.04  1.57  0.07  0.09 |   1.10   0.81 |   113    11     0  4/4    25    16   4.8 |  0.94   0.05  sight line
```

How to read the columns. front, bhand, lens: metres from the front wall, from the backhand side wall, and lens
height. way: wide = long side level, tall = long side upright. hand-z: sd of the racket hand's position along
the court at contact. tilt, l/r: sd of the racket face's open or closed angle and its left or right angle.
elev, dir: sd of the ball's launch angles. All per swing. +cal-z: what the court-line calibration adds to
hand-z, the same for every swing of a session. clock: sd of the clock offset after the wrist's motion refines
it. cross: angle between the two sight lines. clear: gap between the sight line to the racket hand and the body
at contact. worst: the same gap (hand or strings) in the worst stress case. hoop: hoop points in view at
contact. frame: spare frame round the swing. marks: court landmarks that can be clicked. ball: closest a
straight drive or its rebound passes.

```text
15 of 135 positions pass every check. The other 120 fail for these reasons (a position can fail for more than one):
   60  a straight drive or its rebound passes closer than 1 m
   38  fewer than 6 court landmarks can be clicked
   25  its view is too like the phone's
   25  the racket or the ball cannot be solved from here
   25  the player and racket do not fit in the frame
   23  a sight line to the hand or racket passes within 10 cm of the body
   18  fewer than 3 of the 4 hoop points are in view at contact
   18  on the floor it looks straight out from the wall and the swing is not in that picture
   15  the body hides the racket hand at contact
```

How row 1 holds up when the player stands differently (PREDICTED; the tool prints this for its own row 1):

```text
  case                                              sight line clear of the body    spare frame    nearest body part
  body turned 15 deg one way                                               14 cm              -    the other arm
  body turned 15 deg the other way                                         13 cm              -    the front leg
  player 0.5 m nearer the front wall                                       16 cm            16%    the other arm
  player 0.5 m farther from the front wall                                 14 cm            22%    the other arm
  player 0.3 m nearer the forehand wall                                    16 cm            20%    the other arm
  player 0.3 m farther from the forehand wall                              13 cm            18%    the other arm
  field of view 15% narrower than assumed                                      -            12%    -
```

### What a slow shutter costs

The stock Camera app picks its own shutter. In slow motion it is near 1/240 s (ASSUMED). GhostCapture locks
1/1000 s. At the table's row 1, 2.40 m from the backhand side wall (per swing, PREDICTED; the 2.00 m spot
measures the same at 1/1000 s, see "The answer"):

```text
  second camera                               blur streak in pixels    hand-z  tilt   l/r  elev   dir  clock
                                              wrist  racket tip  ball      cm   deg   deg   deg   deg     ms
  240 fps, 1/1000 s (GhostCapture, the plan)    1.8         6.2   6.9    1.07  2.10  1.58  0.07  0.09   0.75
  240 fps, 1/240 s (stock Camera, ASSUMED)      7.4        25.9  28.6    1.14  2.59  1.96  0.09  0.14   0.79
  120 fps, 1/1000 s                             1.8         6.2   6.9    1.28  2.41  1.75  0.09  0.11   0.89
  60 fps, 1/1000 s                              1.8         6.2   6.9    1.62  2.74  1.96  0.11  0.14   1.10
```

The blur streak is how far the point moves across the picture while the shutter is open. With the slow shutter
the racket tip smears over 25.9 pixels instead of 6.2, and the ball over 28.6 instead of 6.9. That costs the
racket face most: 2.59 deg against 2.10 deg (open or closed) and 1.96 deg against 1.58 deg (left or right).
The ball's direction goes to 0.14 deg from 0.09 deg. The hand barely moves: 1.14 cm against 1.07 cm. The noise
model adds 0.29 x streak to the detector's error along the motion (ASSUMED). A real detector may do worse on
a smeared racket than this model says, so treat the slow-shutter row as the least it costs.

The 120 and 60 frames a second rows are the prediction only. Check T6 tests the prediction at 240 frames a
second. Checks T4.120 and T4.60 show what the lower rates do to the wrist.

### On court: six steps

1. **Before you leave: check your contact height and set GhostCapture.** Run
   `python -m twoview.place --spot 1.0,5.0,<your contact height> --at 4.4,0.3,1.2` and read the `--at` block
   (see "Check your contact height"). On the iPad Pro set GhostCapture to 1920 x 1080, 240 frames a second,
   shutter 1/1000 s, block name `PAD01`. Turn **Send to Mac after Stop** off, and leave the Mac address and the
   token empty.
2. **Stand it.** Tripod or high stool. Lens 0.30 m from the front wall, 2.00 m from the backhand side wall,
   1.20 m above the floor (anywhere from 1.6 to 2.8 m and 0.8 to 1.2 m is in the zone). Long side level.
3. **Point it and do the look test.** Stand at the hitting spot as you are at contact. Turn the iPad until your
   belt is in the middle of the picture. Play one slow full swing: the racket must stay in the picture from the
   top of the backswing to the end of the follow-through. Someone at the lens must see the racket hand and the
   whole racket head clear of your body, your other arm and your front leg included, by a hand's width. If
   they cannot, try the table's row 1 (2.40 m, lens 1.00 m), then the middle of the front wall on a chair
   (row 2), and look again. Go no nearer the forehand side than the middle of the front wall: at 4.00 m from
   the backhand side wall a straight drive passes only 1.2 m away (row 7).
4. **Measure the lens with the tape and write it down.** Three numbers for the lens itself, not the tripod's
   feet: from the front wall, from the forehand side wall, and the height. On a 6.40 m wide court, 2.00 m from
   the backhand side wall is 4.40 m from the forehand side wall. Check that 6 or more court landmarks are in
   the picture (the tool counts 14 from this spot). Do not touch either device after this.
5. **Every block: start both recordings, then clap.** Three claps at the start and three at the end, in view
   of both cameras. The claps tie the two clocks. Hit straight drives only. A drive pulled 20 degrees towards
   the middle of the court passes about 1 m from the lens (0.97 m) and one pulled 25 degrees 0.47 m (PREDICTED,
   "Ball safety"). In the warm-up, watch where the balls go: if any pass within about 1 m of the tripod, move it
   towards the backhand side wall (no nearer than 1.6 m) and do the look test again.
6. **Afterwards, copy and check.** Copy the iPad's clips and sidecars by cable into
   `data/raw/second/<session>/`. **Never** into `data/raw/sessions/<session>/phone/`: that is the folder the
   counted measurement reads. Then run the sound tie (`python -m secondcam.hometest`, section 4).

### Run it for your own court

Activate the environment and go to `services` first:

```bash
source ~/ghost-env/bin/activate
```
```bash
cd ~/ghost/services
```

The default court, as above:

```bash
python -m twoview.place
```

Your session's own positions and hand:

```bash
python -m twoview.place --session-yaml ../data/raw/sessions/<session>/session.yaml
```

Positions by hand. `--phone` and `--spot` are X,Z,H: metres from the forehand side wall, from the front wall,
and the height. `--fov` is the iPad's field of view; after the first recording read `video.field_of_view_deg`
from the iPad's sidecar and put it here:

```bash
python -m twoview.place --phone 3.2,9.5,1.3 --spot 1.0,5.0,0.6 --hand R --fov 62
```

Only what you can stand it on, for example a chair or a tripod at 1 m:

```bash
python -m twoview.place --heights 0.5,1.0
```

Your own contact height (here 0.5 m), with the 2.00 m spot checked beside the table. `--at` takes X,Z,H like
`--phone`, can be given more than once, and is reported but not ranked:

```bash
python -m twoview.place --spot 1.0,5.0,0.5 --at 4.4,0.3,1.2 --at 4.4,0.3,1.0
```

Every position with the reason each failing one fails, and the numbers as a file (the file also holds each
position's mis-hit distances, `mishit_clear_m`):

```bash
python -m twoview.place --all --json ../data/processed/frontier/twoview/place.json
```

The run takes about 20 seconds and prints the same table every time for the same arguments.

### How far to trust the table

- **The per-swing sd columns are checked.** Check T6 runs the full MOCK simulator 150 times at each of five
  positions and compares the spread with what the tool predicted. The worst disagreement is 9% (bar 25%, MOCK).
- **The zone is fairly stable; the exact spot is not.** An independent review reran the tool under 21 changed
  assumptions plus the default (22 runs, all PREDICTED):
  - **13 of 22 gave the same row 1** (2.40 m from the backhand side wall, lens 1.00 m): the default; noise x0.5
    and x1.5; readout 0 and 8 ms; field of view 55 and 70 deg; hitting spot 4.5 or 5.8 m from the front wall;
    contact 0.9 m high; 120 fps; wrist speed 8 and 13 m/s. (`--fov 52` and `--fov 72` also keep it.)
  - **7 moved one grid step along the front wall.** To the middle of the front wall on a chair (3.20 m, lens
    0.50 m): no tape prior, 4 px clicks, the stock 1/240 s shutter, the hitting spot 0.7 m from the forehand
    side wall. To 1.60 m (lens 1.0 or 1.5 m): noise x2, noise x3, the hitting spot 1.4 m from the forehand
    side wall.
  - **1 changed zone:** with the phone 2.0 m from the forehand side wall, the backhand side wall 8 m from the
    front wall comes first (the sight lines cross at 50 degrees there).
  - **1 had nothing pass at all:** contact 0.4 m high.
- **Contact height is the biggest lever.** At 0.5 m row 1's margin falls to 0.73 (worst sight line 7 cm) and
  the middle of the front wall leads; at 0.45 and 0.4 m no front-wall spot passes the 10 cm sight-line rule
  (the hand is 4 to 10 cm clear). That is why on-court step 1 runs the tool with your own contact height.
- **Heavier noise moves the answer towards 1.6 m** from the backhand side wall (noise x2 and x3 above): precision
  then decides.
- **The top of the table is a flat plateau.** On a 0.4 m grid at 0.6 m contact, the review found spots 2.0 to
  2.8 m from the backhand side wall with the lens 0.5 to 1.2 m all within margins of 1.03 to 1.07. So the
  choice of 2.00 m inside the zone is made on ball safety (above), not on precision.
- **What the table cannot know:** your real stance. The body is a simple capsule model (ASSUMED). The 2D noise
  numbers are ASSUMED. The swing is MOCK. The mis-hit angles are ASSUMED. See section 5.

## 2. How it works

### The camera

A pinhole camera with two radial distortion terms and a rolling shutter (`camera.py`):

```text
Xc = R (X - C)                        X: a court point. C: the lens. Rows of R: the camera's right, down, forward
(x, y) = (Xc_x, Xc_y) / Xc_z
d = 1 + k1 r^2 + k2 r^4               r^2 = x^2 + y^2
(u, v) = f d (x, y) + (cx, cy)        pixels
row v of a frame stamped t is exposed at   t + (v / height) x readout
```

Eleven numbers describe a camera: f, cx, cy, k1, k2, three for its rotation and three for its position. Court
coordinates are the repo's (`physics/ball.py`): x across the court from the left wall, y up, z from the front
wall to the back wall, in metres.

### The 2D noise model (ASSUMED until a recording replaces it)

```text
sd across the motion = sigma = sqrt(floor_px^2 + (metric_m x f / Z)^2)        Z: distance along the lens axis
sd along the motion  = sqrt(sigma^2 + (0.29 x b)^2)                           b = image speed x exposure
```

b is the blur streak in pixels. 0.29 is 1 / sqrt(12), the sd of a point placed anywhere along the streak with
equal chance. Defaults (ASSUMED): joints 1.5 px and 1.2 cm, the racket hoop's points 1.5 px and 0.6 cm, the
ball 1.0 px and 0.4 cm. The pass bars that say "2 px" use a flat 2 px.

### Calibrating each camera from the court's lines

You click six or more named court landmarks in one frame (`court.LANDMARKS`): the floor's corners, the ends
and crossings of the floor's lines, and the ends of the tin's top edge, of the front wall's service line and
of the out lines. A direct linear solution starts the fit and `scipy.optimize.least_squares` refines it with a
soft-L1 loss, so one bad click cannot drag it:

```text
minimise   sum_i rho( |click_i - project(landmark_i)| / 2 px )
         + ((f - f0) / (s_f x f0))^2 + |(cx, cy) - frame middle|^2 / (25 px)^2 + (k1^2 + k2^2) / 0.02^2
         + |C - C_tape|^2 / (3 cm)^2                 only when a tape-measured lens position is given

covariance = inverse of J'J at the answer            J: derivative of the whitened residuals by the 11 numbers
```

Two optional priors make the weak directions firm:

- **The sidecar's field of view.** `f0 = (width / 2) / tan(fov / 2)`, with `fov` the GhostCapture sidecar's
  `video.field_of_view_deg`. Then `s_f` is 3% (ASSUMED). Without a sidecar `s_f` is 15%.
- **A tape-measured lens position**, sd 3 cm by default (ASSUMED).

When a tape reading is given, the result also says how far the court's lines alone put the lens from it, in
centimetres. A wrong reading or a mis-clicked landmark then shows up instead of being averaged in.

### Tying the two clocks

Two stages.

**(a) Sound, coarse.** For real clips this is `python -m secondcam.hometest`
(`docs/frontier/SECOND_CAMERA.md`). `twoview` does not find sounds in audio and does not rebuild that tool. It
takes the tie as two numbers:

```text
second_s = offset_s + (1 + drift_ppm / 1e6) x phone_s
```

`twoview`'s own part is the pure function on onset lists (`clock.sound_tie`): take each sound's travel time
out (`tau = onset - distance / c`), then fit the line `t_B = a + b t_A`. Errors in where a sound was made are
shared between sounds (every racket impact comes from about the same wrongly known spot), so the fit carries
a full covariance and its stated sd includes that shared part. A robust first pass throws out pairs that are
not the same sound.

**(b) Motion, fine.** A wrist at 10 m/s moves 1 cm in 1 ms. If the second camera's clock is wrong by `delta`,
its sight line to the wrist points at where the wrist was `delta` earlier or later, and the two sight lines
miss each other. So `delta` is solved together with the wrist's path, with the sound tie's sd as its prior.

### Triangulation in continuous time

The two cameras are not shutter-locked and may run at different rates, so frames are never paired. Each
tracked point gets a path `X(t)` on camera A's audio clock, and every 2D detection is one equation at its own
time (frame stamp plus its row's delay):

```text
X(t) = sum_i B_i(t) c_i                               cubic B-spline, one control point every 1/80 s

cost = sum_j huber( | L_j ( uv_j - project_cam( X(t_j - s x delta) ) ) | )      s = 1 second camera, 0 phone
     + q x integral |X'''(t)|^2 dt                    a weak brake on jerk
     + (delta / sd_tie)^2

cov( X(t) ) = B(t) H^-1 B(t)'                         H: the normal matrix at the answer
```

`L_j` whitens each detection by the noise model. A damped Gauss-Newton solver does the fit. Positions and 3 x 3
covariances are read off the spline at any time. Missing detections in either view are normal: a missing one
is simply one equation fewer.

### The racket and the ball

The racket is a rigid body. The caller names model points in its own frame (the four ends of the hoop):

```text
X_k(t) = T(t) + R_ref Exp(phi(t)) m_k                 T: the racket's origin. phi: a rotation vector. Both splines
n(t)   = R(t) e_z                                     the face normal
```

The face's tilt (open or closed) and its left or right angle come from `n`, with a covariance by the delta
method.

The ball's flight is `physics/ball.py`'s model, gravity plus drag:

```text
dv/dt = -g y - k |v| v                                unknowns: position p0 and velocity v0 at contact
speed = |v0|     elevation = asin(v0_y / |v0|)     direction = atan2(v0_x, -v0_z)
```

With two cameras the flight is fully fixed. With one camera and a known contact point it can still be fitted,
and that result is flagged `weaker`.

### The hand-off

`handoff.Points3D` is plain arrays: `times` (seconds on camera A's audio clock), `joints` (MediaPipe indices),
`xyz` (n, 3) in court metres and `cov` (n, 3, 3). It does not import the fusion package. Two functions convert
to the swing files' hip-centred, y-up frame and back:

```text
p_swing = M (p_court - hip centre)                    M = diag(-1, 1, -1) for a phone looking down the court
```

### The placement tool

For each candidate position the tool films the MOCK swing without noise and runs the same fits the estimator
uses, each detection weighted by its chance of being found. The fits land on the truth, and the spread to
expect is read off their normal matrices, with a correction for detections that go missing at random.
Nothing is tuned to a Monte Carlo run: check T6 tests that the two agree. The calibration's share is added
from each camera's calibration covariance and the answer's sensitivity to the camera's 11 numbers. Then come
the checks and the margin described under "How positions are ranked". Mis-hit drives are worked out with
`physics.ball.predict_ball_path` at ASSUMED angles and printed beside the margin.

The grid is 135 positions: along the front wall, along both side walls and in the front corners, at lens
heights 0.1, 0.5, 1.0, 1.5 and 2.0 m. Each is tried long side level and long side upright, and the better is
kept.

## 3. The checks

Copied from `python -m twoview.validate --synthetic`.
32 lines: 18 PASS, 1 FAIL (T1.b), 13 REPORT. It took 104 s on one thread.
Every value is MOCK. A bar that says "within" is judged on the median, and the 95th percentile is printed
beside it. The command exits 1 because of the one FAIL.

| Check | What it checks | Value | Bar | Result | Label |
|---|---|---|---|---|---|
| T1 | calibration: phone view, 10 court points clicked to 2 px, lines alone | position 3.1 cm (95%: 7.8), focal 0.37% (95%: 0.94), sd of z 1.00, 105 calibrations; 91% of the squared position error lies along the lens axis (correlation with the focal error -0.80); 15 draws left out before calibrating: fewer than 10 landmarks in view | position <= 5 cm, focal <= 1.5% (medians), sd of z in [0.8, 1.3] | PASS | MOCK |
| T1.b | calibration: second camera, 10 points, lines alone | position 6.8 cm (95%: 18.8), focal 0.96% (95%: 3.33), sd of z 1.57, 120 calibrations; 94% of the squared position error lies along the lens axis (correlation with the focal error -0.95) | position <= 5 cm, focal <= 1.5% (medians), sd of z in [0.8, 1.3] | FAIL | MOCK |
| T1.c | calibration: second camera, 10 points + sidecar focal (3%) + tape position (3 cm) | position 2.7 cm (95%: 5.8), focal 0.39% (95%: 1.07), sd of z 0.99, 120 calibrations, lines alone are 9.2 cm from the tape reading (median) | position <= 5 cm, focal <= 1.5% (medians), sd of z in [0.8, 1.3] | PASS | MOCK |
| T1.d | calibration: phone view, 6 points alone | position 7.0 cm (95%: 216.7), focal 0.94% (95%: 22.51), sd of z 1.01, 60 calibrations | none | REPORT | MOCK |
| T1.e | calibration: phone view, 6 points + the two priors | position 2.6 cm (95%: 5.5), focal 0.38% (95%: 1.03), sd of z 1.05, 60 calibrations, lines alone are 6.8 cm from the tape reading (median) | none | REPORT | MOCK |
| T1.f | calibration: second camera, 6 points alone | position 14.2 cm (95%: 67.5), focal 2.11% (95%: 10.43), sd of z 1.23, 60 calibrations | none | REPORT | MOCK |
| T1.g | calibration: second camera, 6 points + the two priors | position 3.4 cm (95%: 5.9), focal 0.37% (95%: 1.01), sd of z 0.96, 60 calibrations, lines alone are 12.4 cm from the tape reading (median) | none | REPORT | MOCK |
| T2 | sound tie: planted offset and drift, sources known to 0.5 m (3 claps, 10 hits and wall impacts over 38 s) | worst clock error over the block 1.00 ms (95%: 2.43); spread: offset sd 1.08 ms, drift sd 17.2 ppm, sd of z 0.96 | within 3 ms (median) | PASS | MOCK |
| T3 | motion refinement of the clock offset (sound tie sd 2 ms, 2 px, 240 + 240 fps), wrist at 8, 10 and 13 m/s | 0.24 / 0.30 / 0.23 ms (medians); 95%: 0.71 / 0.78 / 0.63 ms | <= 0.5 ms (median) at every speed | PASS | MOCK |
| T4 | wrist position at contact, 2 px, 240 + 240 fps, sight lines crossing at 130 deg | 0.57 cm (95%: 1.15); sd of z across, up, along the court: 0.94, 0.94, 0.88 | <= 1.5 cm (median), sd of z in [0.8, 1.3] | PASS | MOCK |
| T4.50 | the same where the sight lines cross at 51 deg, the edge of the bar's range (second camera on the backhand side wall, 6.5 m from the front wall; wrist 10 m/s) | 0.62 cm (95%: 1.30); sd of z: 0.93, 0.91, 0.95 | <= 1.5 cm (median), sd of z in [0.8, 1.3] | PASS | MOCK |
| T4.120 | the same with the second camera at 120 fps (wrist 10 m/s) | 0.73 cm (95%: 1.52); sd of z: 0.87, 1.11, 0.93; clock 0.27 ms (median) | none | REPORT | MOCK |
| T4.60 | the same with the second camera at 60 fps (wrist 10 m/s) | 0.84 cm (95%: 2.07); sd of z: 0.87, 1.00, 0.90; clock 0.46 ms (median) | none | REPORT | MOCK |
| T5 | rolling shutter, 5 ms readout: share of the extra wrist error that modelling it removes | 101% (rms wrist error: no rolling shutter 0.72 cm, ignored 3.20 cm, modelled 0.70 cm) | >= 80% | PASS | MOCK |
| T6.1 | placement tool against 150 simulated swings: front wall 2.4 m from the backhand wall, lens 1.0 m (recommended) | predicted / Monte Carlo sd: hand-z 0.96, tilt 0.99, l/r 1.03, elev 0.95, dir 0.97; sd of z 0.90 to 1.02; clock 0.89; 0 failed fits | every ratio in [0.75, 1.25] | PASS | MOCK |
| T6.2 | placement tool against 150 simulated swings: front corner on the backhand side, lens 1.0 m | predicted / Monte Carlo sd: hand-z 0.95, tilt 1.00, l/r 1.06, elev 0.96, dir 0.99; sd of z 0.88 to 1.03; clock 0.88; 0 failed fits | every ratio in [0.75, 1.25] | PASS | MOCK |
| T6.3 | placement tool against 150 simulated swings: front wall, middle, lens 1.5 m | predicted / Monte Carlo sd: hand-z 0.98, tilt 1.04, l/r 1.02, elev 0.95, dir 0.97; sd of z 0.90 to 1.01; clock 0.90; 0 failed fits | every ratio in [0.75, 1.25] | PASS | MOCK |
| T6.4 | placement tool against 150 simulated swings: backhand side wall behind the player, lens 0.5 m | predicted / Monte Carlo sd: hand-z 1.00, tilt 1.00, l/r 1.05, elev 1.09, dir 0.97; sd of z 0.90 to 1.02; clock 0.94; 0 failed fits | every ratio in [0.75, 1.25] | PASS | MOCK |
| T6.5 | placement tool against 150 simulated swings: front wall 1.6 m from the backhand wall, lens 0.5 m | predicted / Monte Carlo sd: hand-z 0.96, tilt 0.97, l/r 0.95, elev 0.93, dir 0.96; sd of z 0.98 to 1.03; clock 0.89; 0 failed fits | every ratio in [0.75, 1.25] | PASS | MOCK |
| T6 | placement tool: worst disagreement with Monte Carlo over 5 placements | 9% | <= 25% | PASS | MOCK |
| T7 | ball launch from two views, 2 px, 30% of detections missing | elevation 0.066 deg (95%: 0.153), direction 0.082 deg (95%: 0.267); sd of z 0.96, 0.99 | elevation and direction within 0.5 deg (medians) | PASS | MOCK |
| T7.a | ball launch from the phone alone plus a contact point known to 2 cm (flagged weaker) | sd of error: elevation 0.35 deg, direction 0.48 deg (stated: 0.36, 0.46) | none | REPORT | MOCK |
| T7.b | ball launch from the second camera alone plus a contact point known to 2 cm (flagged weaker) | sd of error: elevation 0.25 deg, direction 1.64 deg (stated: 0.22, 1.58) | none | REPORT | MOCK |
| T8 | racket face from the hoop's four points, both cameras: planted tilt and left or right angle recovered | planted +6, +2 deg: median error -0.07, -0.02 deg; planted -8, +12 deg: median error -0.33, -0.14 deg | median error within 0.5 deg (this build's reading of "recovered") | PASS | MOCK |
| T8.a | racket face, sd of one swing's error: back camera (phone) alone | tilt 3.29 deg, left or right 2.56 deg (stated: 3.51, 2.85); 80 of 80 fits | none | REPORT | MOCK |
| T8.b | racket face, sd of one swing's error: front-side camera alone | tilt 4.03 deg, left or right 2.96 deg (stated: 3.84, 3.43); 80 of 80 fits | none | REPORT | MOCK |
| T8.both | racket face, sd of one swing's error: both | tilt 1.85 deg, left or right 1.44 deg (stated: 2.21, 1.67); 80 of 80 fits | none | REPORT | MOCK |
| T9 | Points3D to the swing files' frame and back (33 joints, 40 times) | largest change 4.2e-17 m in position, 0.0e+00 m^2 in covariance | <= 1e-12 | PASS | MOCK |
| T10 | one swing, two views, all joints, the racket and the ball, on one thread | 0.60 s (median of 3); 33 of 33 joints solved, median error at contact 1.22 cm; 0 left out (seen by one camera only) | <= 5 s | PASS | MOCK |
| T11 | sound tie from 6 claps in two groups 60 s apart, positions known to 5 cm (pure function on onset lists) | offset 0.088 ms (95%: 0.254), drift 2.91 ppm (95%: 8.24) | offset within 0.3 ms, drift within 5 ppm (medians) | PASS | MOCK |
| T12 | pairing clips by UTC with a 2 s wall-clock error | not built: superseded by `python -m secondcam.hometest` (the lead's update) | none | REPORT | NOT BUILT |
| T13 | an unpaired clip is reported, exit code 0 | not built: superseded by `python -m secondcam.hometest` (the lead's update) | none | REPORT | NOT BUILT |

Four notes on reading the table:

- **T6.1's "(recommended)" is the table's row 1** (2.40 m from the backhand side wall, lens 1.00 m). The 2.00 m
  spot this page recommends is not one of T6's five placements. It lies between T6.1 and T6.5 (1.6 m, lens
  0.5 m), where the five predicted per-swing sd agree with the Monte Carlo run within 5% and 7%.

- **T7's 0.07 deg is an ideal case.** The fit uses the simulator's own drag constant (physics.ball's) and the
  MOCK ball has no spin, so the test has no model error at all. On a real ball, drag that differs from the
  model and spin will add error that T7 does not show.
- **Two bars pass with little room.** T8's worst bias is 0.33 deg here against a 0.5 deg bar (0.43 deg in an
  earlier run, 0.32 deg with another seed in the review). T3 at 8 m/s gave 0.41 ms with another seed in the
  review, against a 0.5 ms bar. Neither bar was loosened. Another seed could fail either one.
- **T1.b's FAIL is half robust** (see below).

### What can a camera see of the racket face? (T8)

sd of one swing's error at contact, 80 MOCK swings each, hoop points found to 1.5 px and 0.6 cm with 10%
missing (ASSUMED):

| View | Open or closed (tilt) | Left or right |
|---|---|---|
| Back camera (the phone) alone | 3.29 deg | 2.56 deg |
| Front-side camera (the iPad) alone | 4.03 deg | 2.96 deg |
| Both | 1.85 deg | 1.44 deg |

All MOCK. A single camera cannot tell a racket face from its mirror image by itself, so the two one-camera
rows start the fit near the truth. They are the spread once the right one of the two is known.

### The one FAIL, and what the two priors buy (T1)

- **T1.b fails, on position at every seed tried.** The second camera, calibrated from 10 clicked points and the
  court's lines alone, is 6.8 cm out here (bar 5 cm) and 6.7 cm with seed 21 in the review (MOCK). Its error is
  almost all along the lens axis (94% of the squared error) and goes with the focal error (correlation -0.95):
  moving the lens back and zooming in look alike in the picture.
- **The "stated sd too small" part depends on the seed.** Here the sd of z is 1.57 (bar 0.8 to 1.3); with seed
  21 the review got 1.04, inside the bar. The check pools all four z components with one `np.nanstd`
  (`checks.py`, the T1 block), so a few outlying calibrations drive it. Read it as "the stated sd can be too
  small", not as a steady 57% under-statement. The phone's view has the same weakness (91%, -0.80) but less
  of it, and passes the same bar (T1: 3.1 cm, 0.37%, sd of z 1.00).
- **With the two priors it passes.** T1.c: sidecar focal (3%) and a tape position (3 cm) give 2.7 cm, 0.39%
  and sd of z 0.99. So measure the iPad's lens position with the tape (step 4 of the on-court list).
- **Six points alone are not enough for either camera.** Phone: 7.0 cm (95%: 216.7 cm). Second camera:
  14.2 cm. Six points plus the two priors: 2.6 cm and 3.4 cm.
- **The warning number.** With a correct tape reading the lines alone still sit 9.2 cm (10 points) or 12.4 cm
  (6 points) from it in the median for the second camera. So only a gap of several tens of centimetres says the
  tape reading or a click is wrong.

### Not built

T12 and T13 (pairing clips by time, reporting an unpaired clip) belonged to a `twoview.pair` command. It was
superseded by `python -m secondcam.hometest`, which pairs the recordings and ties them by sound. T11 is kept
as a check of the pure function `clock.sound_tie`.

## 4. The pre-registered test on court data

**There is no two-view recording in this container.** The first will be the pilot or Saturday's session. So
nothing below has run on real data. It is **report only**: no result here is read by the coach, the trials or
the counted measurement, and it is never called MEASURED.

### What the command needs

1. **Two detection folders**, one per camera. Each holds one file, `detections.json` (layout at
   `twoview.io.read_detections`): the camera's size and frame rate, optionally the sidecar's
   `field_of_view_deg` and a tape-measured `lens_position`; the clicked court landmarks; and for each swing
   the frame times and the 2D tracks. Track names are MediaPipe joint indices as text ("16" is the right
   wrist, "14" the right elbow), `hoop_tip`, `hoop_throat`, `hoop_left`, `hoop_right` and `ball`. Times are
   seconds on each clip's own audio clock. The phone's folder also gives each swing's contact time. Joints
   alone are enough for both tests below. `twoview` does not make these files from video (see section 5).
2. **The session's `session.yaml`.**
3. **The first clock tie.** Either the JSON that `python -m secondcam.hometest ... --json PATH` writes, or the
   two numbers by hand.

### Test 1: the clocks (line R2)

- **Hypothesis.** After the sound tie, the wrist's motion finds the same leftover clock offset in every swing
  of a block.
- **Metric.** The robust sd (1.4826 x the median absolute deviation) of the per-swing refined offset, over
  swings whose wrist speed at contact is 8 m/s or more. With 6 or more swings it is taken about a straight
  line in time, so a drift the sound tie missed does not count against it.
- **Pass bar.** 1.0 ms or less, on 10 swings or more. With fewer swings the line says REPORT and gives no
  verdict.
- **What would falsify it.** A spread above 1.0 ms. Then the two views do not agree on when the wrist was
  where, and no sub-millisecond timing may be claimed from them.

### Test 2: the 3D geometry (line R3)

- **Hypothesis.** The triangulated racket forearm keeps its length through the swing. Bones do not stretch.
- **Metric.** The robust sd of the triangulated elbow-to-wrist distance about each swing's own median, from
  50 ms before contact to 50 ms after, pooled over the swings.
- **Pass bar.** 1.5 cm or less, on 10 swings or more.
- **What would falsify it.** A spread above 1.5 cm. Then the 3D positions are not good to the centimetre near
  contact, and the error bars in this document are too small for real clips.

Both bars were fixed before any real clip existed. They do not change when the data arrives.

### The exact commands

First the sound tie, once the iPad's files are in `data/raw/second/<session>/` (this only reads):

```bash
cd ~/ghost/services && source ~/ghost-env/bin/activate && python -m secondcam.hometest ../data/raw/sessions/<session>/phone ../data/raw/second/<session> --all --json ../data/processed/frontier/secondcam/<session>.json
```

Then the two-view checks:

```bash
python -m twoview.validate --real <phone detections folder> <second detections folder> --session-yaml ../data/raw/sessions/<session>/session.yaml --tie-json ../data/processed/frontier/secondcam/<session>.json --json ../data/processed/frontier/twoview/<session>_real.json
```

The tie file holds one pair of clips for each block, the oldest first. `--tie-json` uses the last pair, the
newest block. The two detection folders must be that same block. For another block add `--tie-block` with a
piece of that block's file name, for example `--tie-block B03`.

Or with the tie typed by hand:

```bash
python -m twoview.validate --real <phone detections folder> <second detections folder> --session-yaml ../data/raw/sessions/<session>/session.yaml --offset-s <offset_s> --drift-ppm <drift_ppm>
```

To see what the output looks like today, on a made-up session (every line is labelled MOCK):

```bash
python -m twoview.validate --write-mock /tmp/twoview-mock
```
```bash
python -m twoview.validate --real /tmp/twoview-mock/phone /tmp/twoview-mock/second --session-yaml /tmp/twoview-mock/session.yaml --tie-json /tmp/twoview-mock/tie.json
```

On that MOCK session (12 swings) it prints R2 0.53 ms and R3 1.04 cm, both PASS, both MOCK. It also prints,
with no bar: each camera's calibration and how far the lines alone are from the tape reading (R1), the stated
sd of the hand along the court (R4), how well the 2D noise model fits (R5), what the motion changed in the
sound tie (R6), and the stated sd of the ball's launch and the racket face when those tracks exist (R7, R8).
Lines from a real recording are labelled PREDICTED.

## 5. Limits and assumptions, most serious first

1. **No real two-view recording yet.** Every number here is MOCK or PREDICTED. The 2D noise numbers are
   ASSUMED. A pose network on a fast arm seen from the front may be several times worse than 1.5 px and 1.2 cm,
   and its errors are not bell-shaped. Every sd on this page scales with those numbers.
2. **No detectors here.** `twoview` starts from 2D detections. MediaPipe gives the joints. Nothing in Ghost
   yet finds the hoop's four points or the ball in the iPad's picture, and nothing here writes
   `detections.json` from video. Until that exists, real clips give the joints only (so the hand's place), and
   the racket face and ball numbers stay MOCK.
3. **The second camera cannot be calibrated well from the court's lines alone** (T1.b FAIL). It needs the
   sidecar's field of view and a tape-measured lens position. A tape reading that is wrong by a few
   centimetres is not caught: the warning number only shows large mistakes.
4. **Calibration error is shared by every swing of a session.** At the table's row 1 the hand along the
   court is 1.07 cm per swing, plus 1.16 cm from the calibration that does not average down (PREDICTED).
   Differences between swings of one session do not carry it. Absolute positions do. The refined clock offset
   can carry a shared part too, so line R6 is not an absolute check of the sound tie. Line R2 looks only at the
   spread between swings, which the shared part does not touch.
5. **The body in the placement tool is a simple capsule model, and the swing is MOCK.** Whether the body hides
   the racket hand from the front depends on your real stance. That is why the on-court list has a look test.
6. **What check T6 does not cover.** It tests the per-swing sd at 240 frames a second and 1/1000 s. The
   calibration's share (+cal-z), the 1/240 s row and the 120 and 60 frames a second rows are predictions that
   no Monte Carlo run has checked. Nor have the mis-hit distances: they come straight from physics.ball's
   flight model, with ASSUMED angles, speeds and launch heights.
7. **The iPad's field of view (62 deg) and its readout time (3.5 ms) are ASSUMED.** The sidecar gives the
   first. Nobody has measured the second. T5 shows why it matters: ignoring a 5 ms readout gives a 3.20 cm rms
   wrist error against 0.70 cm when it is modelled (MOCK).
8. **The stated error bars are a little cautious for the wrist and the face** (sd of z 0.88 to 0.94 in T4;
   stated 2.21 deg against a spread of 1.85 deg in T8.both). The racket face also has a small bias, up to
   0.33 deg in T8.
9. **One camera plus a known contact point is weak for the ball's direction from the front**: sd 1.64 deg
   from the second camera alone against 0.48 deg from the phone alone (T7.a, T7.b, MOCK).
10. **Private names from physics.ball.** `body.py` steps the MOCK ball with `physics.ball._rk4` and
    `flight.py` uses `physics.ball._K_DRAG`. physics.ball has no public names for them, so they stay. If
    physics.ball renames them, `twoview` fails to import (loudly); if it changes the drag formula, the
    simulator and the fit change together, so T7 would not notice.
11. **Scope.** One player, a forehand drive, one court. A left-hander's court is mirrored. The devices must
    not move or refocus after the landmarks are clicked. Court sizes are typed from the World Squash
    specification: check your court with a tape before trusting a calibration to the centimetre.

### What was not built

- `twoview.pair` (T12, T13): superseded by `python -m secondcam.hometest`.
- Finding sounds in audio. `secondcam` does that.
- Detectors for the hoop's points and the ball, and the exporter that writes `detections.json` from the pose
  pipeline's output and the sidecar's frame times.
- A tool for clicking the court landmarks.
- Refining the second camera's calibration from the swing itself.
- Any link into the coach, the trials or the counted measurement. That is on purpose.
