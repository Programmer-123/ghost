# Target mode: shot types, floor zones and what the camera can see

## 1. What it is

Target mode is practice with a target. A session is played in blocks; each block (one clip) has its own target, and
the report counts how many shots hit it, where the rest went and what the in-zone shots did differently. Until now
every block was a forehand straight drive aimed at a box on the front wall. Shot types (added 15 Dec 2026) let a
block name the shot it practises:

| Shot | Target parts | Preset (ASSUMED, right-hander, from the forehand side wall) | Rules (squash spec only) |
|---|---|---|---|
| straight drive | front-wall box and floor zone | box 0.80 m across, 1.78 m high (shotq's own); first bounce 0 to 1.00 m across, 6.20 to 8.20 m back | fh_drive faults |
| cross-court drive | both | box 3.60 m across, 1.90 m high; first bounce 4.80 to 6.40 m across, 6.20 to 8.20 m back | fh_drive faults (symptom words written for the straight drive) |
| drop | floor zone | first bounce 0 to 1.00 m across, 0.30 to 1.70 m back | none yet |
| boast | both (side-wall hit not measured) | box 5.40 m across, 0.90 m high; first bounce 4.80 to 6.40 m across, 0.80 to 2.80 m back | none yet |
| lob | both | box 1.00 m across, 3.60 m high; first bounce 0 to 1.20 m across, 8.25 to 9.75 m back | none yet |
| volley drive | both | as the straight drive | none yet |
| volley drop | floor zone | as the drop | none yet |

Every preset number is ASSUMED: a starting point the player moves to their own aim, never measured and never
fitted. Only the straight drive's box is shotq's standard target and size. The presets live in
`services/targetmode/shots.py`; the web page keeps a copy (`app/ghost/target/shots.ts`) that a test compares with
the Python.

Rules come only from the squash spec (`sports-engines/specs/squash.md`, SPEC ONLY). Its one built skill is the
forehand drive (fh_drive, six faults), so the two forehand drives list those faults and every other shot says
"no shot-specific rules yet". The spec marks its cues LORE, so no cue is shown.

A boast hits the side wall before the front wall. Ghost maps the front wall and the floor only, so the side-wall hit
is never measured, and the page and the report say so.

**Report only:** target mode measures nothing itself. It reads shotq's labels (front-wall point and first bounce,
MEASURED by shotq and bounce) and placement's camera model (PREDICTED), both run as commands, never imported.

## 2. session.yaml

A block with no `shot:` is exactly the old form and loads exactly as before:

```yaml
targets:
  B1:
    from_forehand_wall_m: 0.40
    height_m: 1.78
```

A shot block names the shot and gives its parts: each part in metres, or `preset` for the shot's own (ASSUMED). A
part left out is not part of the target, and a block needs at least one:

```yaml
camera_spot: centre-back-wall
targets:
  cross:
    shot: cross-court drive
    wall:
      from_forehand_wall_m: 3.6
      height_m: 1.9
      half_width_m: 0.5
      half_height_m: 0.5
    floor:
      from_forehand_wall_m: 5.6
      from_front_wall_m: 7.2
      half_width_m: 0.8
      half_length_m: 1.0
  drop:
    shot: drop
    floor: preset
```

`camera_spot:` is optional: a named spot (`centre-back-wall`, `backhand-corner`) or the spot's numbers
(`{lens: 0.5x, from_forehand_wall_m: 3.2, from_front_wall_m: 9.6, height_m: 2.3, yaw_deg: 0, pitch_deg: -35,
frame: 3840x2160}`). With no `camera_spot:` every part is scored, as before, and the report says that no spot was
given.

Check a session before playing it, from `services/`:

```
python -m targetmode check ../data/raw/sessions/<session>
```

It prints each block's shot and target in words, which parts the camera spot can score and why not, and each
shot's rules.

## 3. Can the camera see it?

A part the camera cannot see is never scored: a front-wall point above the picture or a bounce below it is never
found, so a count over the rest would lean. `targetmode/coverage.py` asks placement (`python -m placement cover`,
its own process) about a 3 x 3 grid over each part (the box as drawn, cut off above the tin; or the floor zone). A
part is scored only when all 9 points are at least 20 px inside the 4K frame and placement says the map it needs
(front wall or floor) can be solved from there. Every verdict is PREDICTED from ASSUMED spot numbers.

The two named spots (both mirror for a left-hander, with identical verdicts):

- **centre-back-wall**: the spot aryan offered on 15 Dec. iPhone 0.5x at 4K, 3.20 m from either side wall, 9.60 m
  from the front wall, 2.30 m high, square, tilted 35 deg down.
- **backhand-corner**: the old on-court spot. 0.5x at 4K, 1.20 m from the backhand side wall, 8.50 m back, 2.20 m
  high, turned 38 deg towards the forehand side, tilted 36 deg down.

Points of each preset part in view (PREDICTED):

| Shot | centre-back-wall: box | floor | backhand-corner: box | floor |
|---|---|---|---|---|
| straight drive | 9 of 9 | 9 of 9 | 6 of 9 (its top out) | 9 of 9 |
| cross-court drive | 9 of 9 | 9 of 9 | 6 of 9 (its top out) | 5 of 9 (deep end out) |
| drop | (none) | 9 of 9 | (none) | 9 of 9 |
| boast | 9 of 9 | 9 of 9 | 9 of 9 | 9 of 9 |
| lob | 0 of 9 | 2 of 9 | 0 of 9 | 6 of 9 (deep end out) |
| volley drive | 9 of 9 | 9 of 9 | 6 of 9 (its top out) | 9 of 9 |
| volley drop | (none) | 9 of 9 | (none) | 9 of 9 |

From the centre of the back wall both maps can be solved, the whole body at the drive's contact spot is in view,
and the floor is seen to about 8.8 m from the front wall (backhand corner: about 8.0 m). So the lob cannot be scored
from either spot: its box is 3.1 to 4.1 m up and its bounce is in the back corner. Everything else is scored from
the centre spot.

The tilt matters most. At 2.30 m high, placement sees the front wall up to 2.50 m at 35 deg down, 2.00 m at 38 deg
and 1.66 m at 40 deg. The spot uses 35 deg, the shallow end of placement's 35 to 40 deg range, on purpose: tilted
further, the top of the drives' boxes (2.28 m for the straight drive) leaves the frame.

## 4. Judging a shot

Each part is judged with shotq's verdict rule (pass when the margin is at least the uncertainty, fail when it is at
most minus it, unsure otherwise):

- **Front-wall box**: shotq's aim and height components, as before (re-worked by shotq's arithmetic for a box of
  another size).
- **Floor zone**: shotq reads the first bounce from bounce's `bounces.json` (`--bounces`) and writes it into its
  labels with its uncertainty (2.5 sd per axis). Each axis passes, fails or is unsure against the zone's nearer
  edge; an edge on a wall sets no limit.

A part is IN, a MISS (with its direction: too low, too high, nearer a side wall, short, past), TOO CLOSE TO CALL,
or NOT MEASURED (no front-wall point, no bounce found, no `bounces.json`). A shot counts as:

- **in** only when every part is in;
- **not measured**, never counted, when any part is not measured, whatever the other part did (counting it only
  when the other part missed would make the zone look harder than it is; the report says how many of them missed
  on the part that was measured);
- **a miss** when either part missed; otherwise **too close to call**.

A part the camera cannot see is **not scored** for the whole block. The block is then not judged as a whole, and
its other part is tallied on its own, labelled as that part alone.

## 5. The report

`python -m report session ...` runs shotq once per block (with `--bounces` when the block has a floor zone, and
once more without it if bounce's file is missing), runs the coverage check for the session's `camera_spot:`, and
adds Target practice to page 1 for a session with shot types:

- per block: the shot's name, a front-wall and/or top-down floor map (cyan zone, orange dots, hollow dots too close
  to call, dashed grey for a part not scored), "N of M in the zone (both parts in)", where the misses went, too
  close to call and not measured counts;
- the in-zone against misses contrast per block, only with at least 8 of each, said as a lead to try, not a cause;
- the most reliable shot, against the least, with Fisher's exact test said plainly (each shot has its own target,
  so it compares shots and targets together);
- the key improvement: shots that hit their block's target over the blocks judged as a whole. Length is judged by
  each block's floor zone, not the straight drive's length rule (which would call a good drop short). The fix
  finder looks only at straight-drive blocks.

Page 2 has each part alone, the coverage verdicts and why, the test's numbers and each shot's rules. A session with
no `shot:` gives exactly the old report (`report/tests/test_practice.py`, unchanged).

## 6. The web page

`/ghost/target` is made for a player on a phone, with nobody explaining it (21 Dec 2026):

- **The first screen**: the shot, how hard (easy, medium, hard, for the drives), one picture of the court with a box to
  hit on the wall and a box to land in on the floor, and a Start button that is always in reach. Drag a box, tap, or
  use the arrow keys (Shift moves five times further).
- **What counts**: every shot starts judged by where its first bounce lands, the floor box. The wall box is then an
  outline: a guide, not part of the target. "Change the target" can make the wall box, or both, count instead.
- **How hard moves the wall box**: a harder ball comes back further, so it is aimed lower. `targetmode/pace.py` works
  out the height for each pace and landing depth with the repo's ball flight (PREDICTED, from ASSUMED speeds of 110,
  130 and 160 km/h and an ASSUMED contact spot). The straight drive to 7.0 m is about 1.8, 1.4 and 1.05 m high. The
  order is safe; the heights are not exact (a livelier wall lowers them by about a quarter), so the player can move the
  box. `python -m targetmode pace --write` writes the page's copy and a test keeps the two the same.
- **The count is by hand**: the on-court screen has two big buttons, In and Out, for a partner. A set is 40 balls (or
  10 or 20). At the end its hit rate sits next to the last set at the same target (same shot, pace, hand and counted
  box), and the page says whether the gap is more than luck usually gives (Fisher's exact test, 5%). Every such
  number is labelled COUNTED BY HAND. Results stay in that browser (`app/ghost/target/tally.ts`); a set that is cut
  off by a locked phone carries on where it stopped.
- **For developers** holds what only a filmed session needs: the block's name, the filming camera's spot and what it
  can see, and the session.yaml snippet, which has the parts that count and never the guide box.

The page used to remember its targets under another key, so targets saved before 21 Dec are not carried over.

To open it on a phone from the Mac, on the same Wi-Fi or hotspot: `npm run dev:phone`, then
`https://<the Mac's address>:3000/ghost/target`. It runs over https because a phone keeps its screen on only for a
secure page; the phone warns once about the certificate. `next.config.ts` lets private addresses load the
development page; without that the page shows but its buttons do nothing.

The page's coverage is a TypeScript copy of placement's pinhole model with placement's map verdicts copied in for
the two named spots; `app/ghost/target/shots.test.ts` pins its counts to the table above.

## 7. MOCK data

```
python -m targetmode mock --shots --out ../data/processed/frontier/targetmode-mock
```

writes a MOCK session of five blocks (straight, cross, drop, boast, lob) at the centre back-wall spot, with made-up
labels and bounces. Every number from it is labelled MOCK. Its report's page 1 starts "Squash · Shots: straight
drive, cross-court drive, drop, boast and lob" and says, for the lob, "Not scored: from the centre back-wall spot
the camera sees 0 of 9 points of the front-wall box and 2 of 9 of the floor zone".

## 8. Limits

- No real session has a measured front-wall point or first bounce yet, so no real block has been scored by camera.
  Until one is, the hand count is the only score a player gets.
- "Dying at the back wall" (the second bounce) is not measured, and the camera spots don't see the last metre of floor.
- The hand count is only as good as the person tapping. Mark the box's corners on the floor first.
- Every preset and both named spots are ASSUMED. The coverage table is a model of a planned spot, not a test on
  court. A tripod a few degrees steeper than 35 deg loses the top of the drives' boxes.
- A part counts as in view only when all 9 grid points are. A zone mostly in view is still not scored.
- The cross-court drive borrows the forehand drive's faults; the spec's symptom words are written for the straight
  drive. Drops, boasts, lobs and volleys have no rules until the spec has them.
- The side-wall hit of a boast is never measured.
- The fix finder and the swing contrast use the hit table's drive columns for every shot; only straight-drive
  blocks feed the fix finder.
- Page 1 is longer with five blocks than the old report.
