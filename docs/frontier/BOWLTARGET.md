# BOWLTARGET: cricket bowling target practice

Report only. Nothing in the coach, the trial runner, the measuring code or the trial model imports
`services/bowltarget`. Every number below was printed by `python -m bowltarget report --mock` and carries its
label: MOCK (the made-up session), PREDICTED (worked out from the calibration's error model), ASSUMED (a setting:
your target, or a rule written down before any session), MEASURED (only ever on a real session).

## 1. What it is

The squash target mode (`/ghost/target`, `services/targetmode`) brought to the cricket nets. Before each block of
deliveries the bowler picks a zone on the pitch: a length band from the batter's stumps and a line to the batter's
off side. A phone or iPad at the end of the run-up shows the zone big while they bowl. Afterwards one camera clip,
clicked by hand, gives each delivery's pitching point, and the report says, per block:

- a small pitch map, the zone in cyan and a dot per delivery in orange (hollow when too close to call);
- "N of M in the zone";
- where the misses went: too full, too short, wide of off, down leg (or just to the off or leg side of a zone that
  sits on the stumps);
- what the in-zone deliveries did differently, on body, watch and radar measures when you give them, with
  targetmode's own statistics (at least 8 in the zone and 8 misses, else it says there are not enough deliveries);
- across blocks, the target hit most reliably, with Fisher's exact test saying whether the gap to the next one is
  bigger than chance.

Code measures and judges. Sentences that read the numbers for you are tagged "Ghost's coaching text", and every
number in them comes from the report's ledger.

## 2. Set the targets

Open `/ghost/target/bowling` on the phone or iPad you will prop up at the nets.

1. Name the block (the same name you will tag deliveries with on the label page).
2. Pick a length (Yorker, Full, Good length, Short) and a line (Off-stump channel, Middle, Leg stump), or tap or
   drag the zone on the pitch, or type its edges. Arrow keys move it too. The pitch is drawn wider than to scale so
   the line can be seen at all.
3. Say which hand the batter bats with in this block, and how you bowl (right- or left-arm, over or round the
   wicket). The page says which side is off as you run in: to a right-hand batter it is on your left.
4. "Show it at the nets" fills the screen with the block's name, "Aim here" and the zone, and asks the browser to
   keep the screen on (if it can't, set Auto-Lock to Never). Done or Escape goes back.
5. Copy the `bowling:` snippet into the session's `session.yaml` and check it:

```
python -m bowltarget check ../data/raw/nets/<day>
```

It prints each block's zone in plain words and ends "Every number here is your setting: ASSUMED, not measured."

The presets are ASSUMED, written down before any session from common coaching words for a seam bowler, not fitted
to anyone's data: yorker 0.40 to 2.00 m, full 2.50 to 4.50 m, good length 6.00 to 8.00 m, short 9.00 to 11.00 m
from the batter's stumps; off-stump channel 0.10 to 0.40 m to the off side of the middle-stump line, middle -0.11
to 0.11 m, leg stump -0.20 to 0.00 m. A spinner's good length is fuller: type your own. The page keeps everything
in this browser only (no server, no network). A test checks that the page's presets and pitch sizes are the same
as the Python's.

## 3. Film the session

- One phone behind the bowler's end, high and looking down the pitch, landscape, as many frames a second as it
  will do. The MOCK camera stands 4.0 m behind the bowler's stumps and 3.0 m up (ASSUMED, for the made-up clip
  only). Lock focus and exposure and don't move it.
- Both creases at the batter's end must be in view. The bowler's popping crease helps, and so do tape marks laid
  at 4, 6, 8 or 10 m from the batter's stumps in line with the return creases (the label page names them): lengths
  are judged in the middle of the pitch, far from the creases.
- Optional: a radar gun (type each reading on the label page, or give a file), and the body and watch measures per
  delivery (a json or csv file with a `delivery_id` column).

## 4. Click each delivery's pitching point

```
python -m bowltarget label --clip ../data/raw/nets/<day>/behind_bowler.mov --session <day> \
    --config ../data/raw/nets/<day>
```

The page opens at http://127.0.0.1:8775, on this computer only and offline (it is serve's label page, copied with
credit and changed for the pitch). Click the big frame to choose where to look; every point is placed in the zoom.

1. Pitch mode (key m switches): click the named crease corners in the order shown, the inner back corner of each
   painted crease (x = can't see it, Backspace = undo). Six or more lets the code measure its own click error;
   fewer uses an ASSUMED one.
2. Delivery mode: pick the block (keys 1 to 9), step to the frame where the ball lands (arrows, Shift for 10,
   `[` and `]` for 60) and click where the ball meets the pitch. Key v shows the frames either side faintly: click
   where the ball's path comes down to the pitch between them. Never click the ball in the air, and never its
   centre (section 6). f marks a full toss, n a delivery you couldn't see: neither has a pitching point and neither
   is ever judged. r types a radar reading. Enter saves.

Every action is saved at once to `data/processed/frontier/bowltarget/labels/<session>.jsonl` (git-ignored).
Try the page without a clip: `python -m bowltarget label --mock`.

## 5. The report

```
python -m bowltarget report --config ../data/raw/nets/<day> \
    --labels ../data/processed/frontier/bowltarget/labels/<day>.jsonl --radar radar.csv --measures measures.json
```

It writes `deliveries.json` (a row per delivery, every column labelled), `target_practice.html` and
`target_practice.json` under `data/processed/frontier/bowltarget/<session>/`, each a new file (never an overwrite).

How a delivery is judged: the pitching point comes from the click through the pitch calibration, with its
uncertainty from three sources (the calibration's own error, the click's error, and the half frame either side of
the bounce along the ball's path). For length and for line the margin to the zone's nearer edge is compared with
2.0 SDs (ASSUMED) of that uncertainty, the shotq rule: in the zone only when both pass by more than that; a miss
when either fails by more than that; otherwise too close to call, which is never counted as a hit.

On the MOCK session (three blocks, 50 deliveries, right-arm over the wicket, the yorkers bowled to a left-hand
batter), the command line printed:

```
Target practice (MOCK, report only):
  good-length: 11 of 23 in the zone
  yorkers: 6 of 15 in the zone
  short: 6 of 10 in the zone
```

The page said, among other things (all MOCK; the page's bracketed labels are left out here):

- good-length: "Misses went 3 too full, 3 too short, 2 wide of off and 2 down leg. 2 too close to call, never
  counted in. 1 with no pitching point." and "Your in-zone deliveries had more front knee angle at release
  (bigger is straighter): 172.5° against 163.1° on your misses. The test says this is more than chance in this
  block: a lead to try, not a proven cause." The mock planted that knee difference on purpose.
- yorkers and short: "Not enough deliveries to tell what your in-zone deliveries did differently: the test needs
  at least 8 in the zone and as many misses; this block had 6 and 8" (and 6 and 4).
- Most reliable target: "short: 6 of 10 in the zone, against 11 of 23 for good-length. Fisher's exact test
  (two-sided) gives p 0.708 against a threshold of 0.050: the gap is small enough to be chance with this many
  deliveries."
- The pitching points' median one-SD uncertainty (PREDICTED, MOCK): 0.12 m in length and 0.02 m in line at a
  good length, 0.20 m and 0.03 m for the yorkers, 0.09 m and 0.02 m when short. From behind the bowler, length is
  the coarse direction and it gets coarser towards the batter.

## 6. What it can't do (yet)

- A ball clicked in the air, or on its centre, maps further from the camera than it was: from behind the bowler
  that is nearer the batter, so too full. The uncertainty does not cover this; clicking the contact point is the
  only fix. A test checks the direction.
- Length is resolved far worse than line from behind the bowler, and worst at yorker length. A yorker zone is
  judged with the widest uncertainty, so more yorkers are too close to call.
- The release spot is ASSUMED from the bowler's arm and side (it only sets the direction of the frame-timing
  error), and so is the ball's speed at the bounce when there is no radar reading.
- One camera, one bowler, clicks by hand. No ball tracking, no bounce detection, no swing or seam.
- The in-zone against miss test only finds differences in what you give it, and a difference is a lead to try,
  not a cause.

## 7. Files

`services/bowltarget/`: `targets.py` (the `bowling:` map and its words), `pitch.py` (MCC Laws sizes, which side is
off), `homography.py` (serve's pitch maths, copied with credit; a test checks it still matches serve's text),
`labelpage.py` and `labels.py` (the click page and its log), `deliveries.py` (the table), `zone.py` (judging),
`stats.py` (imports targetmode's statistics), `report.py` and `ledger.py` (the page and every number's label),
`mock.py` and `camera.py` (the MOCK session), `cli.py`. The web page is `app/ghost/target/bowling/`, in its own
folder: no file of the squash target page is changed or imported.

Tests: `python -m pytest -q bowltarget` from `services/`, and the page's logic with
`JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/target/bowling/bowl.test.ts`
from the repo root.
