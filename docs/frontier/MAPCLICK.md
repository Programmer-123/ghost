# mapclick: hand-click the court for one phone spot

## 1. What it is

mapclick opens a page on your own computer where you click the front wall marks and the floor points of one frame of
a clip. It saves them as the session's `wall_px` and `floor_px` blocks for that phone spot, marked
`source: hand-clicked` and `clicked_by: <you>`. Those are the blocks the measuring code reads: `measure.fixes.wall_map`
and `measure.wall_point` map the ball on the front wall with `wall_px`, and `bounce` finds floor bounces with
`floor_px`. Their numbers can count as MEASURED only when a person clicked the map. Until now no session had one: on
11 Dec 2026 the wall points came from a stand-in map that code had fitted (PREDICTED), and bounce and shotq had the
same gap.

**The map is a person's clicks. mapclick cannot verify who clicked, or that a click is on the right mark.** It only
checks that the clicks agree with one camera and one front wall. The page, the command and every saved file say so.

A second mode, `--marks bounce` (section 9), marks where the ball first touches the floor on each hit, for bounce's
pre-registered court test (BOUNCE.md section 4).

## 2. The one command

From `services/`, with `~/ghost-env` active. Use the phone spot that `session.yaml` gives (`phone: spot:`):

```
python -m mapclick 2026-12-11-data1-back --spot A --video IMG_2557.MOV --by aryan --apply
```

The browser opens at http://127.0.0.1:8775/. Click the marks (section 3) and press **Save**. Then press Ctrl+C in
the terminal. `--video` takes a clip's name in the session's `phone/` folder, or a path to a clip. `--frame N`
opens on frame N. `--by` is required: it is the name written as `clicked_by`.

Without `--apply`, Save writes only `data/processed/mapclick/<session>/pilot_eye_clicks.yaml`. With `--apply` it
also merges the spot into `data/raw/sessions/<session>/pilot_eye.yaml`, after a backup (section 5). After an
`--apply`, rebuild the session (`python -m measure.build ...`) and rerun bounce so they read the new map.

## 3. How to click

1. Scrub to a frame where the marks are not hidden by the player: the slider, `,` and `.` (one frame), `<` and `>`
   (10), `[` and `]` (100). The phone does not move, so one frame is enough. You can click different marks on
   different frames.
2. The list on the right asks for one mark at a time, in plain words. First the front wall: both ends of the tin,
   the service line and the out line, each at its **top edge** where it meets a side wall. Then the optional taped
   cross. Then the floor points, each on the **middle** of the painted lines.
3. Click the frame to aim the loupe there. Then click the mark inside the loupe, which is enlarged so a click
   lands within a fraction of a pixel. From the keyboard: the arrow keys move the loupe (Shift moves 10 px), and
   Enter places the mark at the loupe's centre.
4. `x` means the mark is not in view. Backspace undoes. A row button in the list selects that mark again, to
   re-click it.
5. Optional line clicks (line short, line half, and so on) take as many clicks anywhere along a line as you like.
   They help when a corner is hidden.

Left and right are as seen in the frame (the phone faces the front wall, so left is the left wall).

## 4. The live check

Once there are enough clicks, the page fits both maps with the same functions that will read the saved blocks
(read only, nothing reimplemented). It draws where the maps put every court line and mark (cyan) over your clicks
(orange), and shows each click's error in pixels.

- **Front wall** (`measure.pilot.wall_homography`): the plane-to-plane map H with
  `[x, y, 1] ~ H [u, v, 1]` from pixels (u, v) to metres on the wall (x from the left wall, y up). It needs two of
  tin, service and out on each side. A mark's error is `|H^-1 (x, y) - (u, v)|`. Four marks fix H exactly, so
  their errors are 0 and check nothing. The page says so. The out line's two ends make it a real check.
- **Floor, the phone's camera** (`bounce.floor.solve_clicks`): a pinhole camera with rotation R, lens position C
  and focal length f. A court point X projects to `(u, v) = f (Xc_x, Xc_y) / Xc_z + (cx, cy)`, with
  `Xc = R (X - C)`. It is fitted to every named point (wall marks included) and every line click. A point's error
  is the distance from its click to its projection. A line click's error is the distance to its line's projection.
  bounce needs 4 floor points for a clicked floor map, and 7 constraints for any camera (2 per point, 1 per line
  click).
- **Taped cross** (`measure.pilot.wall_mapping_check`): this shows when session.yaml has `cross:` and you clicked
  the cross. It reports how far the wall map puts your cross click from the taped place, in cm (within 5 cm or not).
- **Flags.** A click is flagged when its error is over 3 times bounce's assumed click error (`CLICK_SD_PX`, 2 px at
  1080p), scaled to the frame: 6 px at 1080p, 4 px at 720p, 12 px at 4K (ASSUMED). Mis-clicks are found one at a
  time. While any click is over the bar, each of the worst clicks is left out in turn and the rest refitted. The
  one whose leaving out makes the rest agree best is flagged, and its error is measured against the map without
  it. That way one bad click does not drag the good ones over the bar. A click is left out only when the rest still
  over-determine the map (5 or more wall marks; 8 or more camera constraints). Otherwise every click over the bar
  is flagged.
- The page also says the label bounce would give the floor map, using bounce's own rule (`clicked floor map`, or
  PREDICTED with bounce's reason). It warns when `--by` contains a word bounce reads as a machine.

## 5. What Save writes, and what it refuses

Save refuses, and writes nothing, when:
- either map lacks points. It names them, for example "right side has 1 of the 2 wall marks needed (tin_right):
  click 1 more of service_right, out_right" or "the floor map needs 4 floor points and has 3 ...".
- any click is flagged, unless you press **Save with flagged clicks**. The note in both blocks, and the record,
  then name the flagged clicks.
- either block does not read back through `measure.fixes.wall_map` and `bounce.floor.parse_clicks` plus
  `solve_clicks`.

Every save writes these, and only these:
1. `data/processed/mapclick/<session>/pilot_eye_clicks.yaml`. It is a pilot_eye-shaped file with the spot's
   `wall_px` and `floor_px`, plus a `mapclick:` record. The record holds `report_only: true`, `verified_by_mapclick:
   false`, every error, the flags, the skipped marks, and the label bounce would give once the map is in the session.
   bounce can read the file with `--floor-file`, as PREDICTED, because it is outside the session.
2. With `--apply`: `data/raw/sessions/<session>/pilot_eye.yaml`. A backup `pilot_eye.yaml.bak-<UTC time>` is
   written first, and never overwrites another backup. Then the spot's two blocks are merged in line by line.
   Every other key, comment and line stays exactly as it was. The merged text must read back (yaml) as the old
   content plus only those two blocks, or nothing is written. A file with a layout that cannot be edited line by line
   (flow style) is rewritten only if it holds no `#`, so no comment is ever lost. After writing, the file is read
   back with `measure.pilot.load_eye` plus `measure.fixes.wall_map`, and with bounce's own session reader
   (`bounce.__main__.floor_map`). bounce must read back the same `clicked_by` and `source`. If anything fails, the
   old file is put back.

An existing block for the spot is refused without `--replace`. The one exception is a block this same page saved
earlier, unchanged since: it may be saved over again, after a new backup. A file that changed on disk while the page
was open is never overwritten. The session must be a folder in `data/raw/sessions`. Symlinked session folders, target
files and output folders are refused. So is any path with a folder named `trials`: nothing in
`data/processed/trials/` is opened or listed.

The saved blocks look like this (bounce's `floor_px` takes only `source`, `clicked_by`, `frame`, `note`, point names
and `lines`):

```yaml
wall_px:
  A:
    source: "hand-clicked"
    clicked_by: "aryan"
    frame: 1200
    date: "2026-12-14T10:15:03+00:00"
    clip: "IMG_2557.MOV"
    note: "clicked by hand with mapclick"
    tin_left: [412.3, 655.1]
    ...
floor_px:
  A:
    source: "hand-clicked"
    clicked_by: "aryan"
    frame: 1200
    note: "clicked by hand with mapclick; clip IMG_2557.MOV; date 2026-12-14T10:15:03+00:00"
    front_left: [410.8, 702.4]
    ...
```

Labels afterwards (each reader's own rule, unchanged):
- bounce: MEASURED for a real (not mock) recording with 4 or more floor points, whose `source` and `clicked_by` name
  no machine. Otherwise PREDICTED. A `--by` such as "Claude" or "agent" stays PREDICTED by bounce's own rule.
- shotq: a wall point can be MEASURED only with `--wall-hand-clicked` (your statement), a wall_px block that maps the
  wall, and no machine word in the block or in **any comment line** of pilot_eye.yaml. mapclick keeps every
  comment. After `--apply`, Save lists the comments it kept so you can read them.

## 6. The checks (tests, synthetic court only, MOCK)

`python -m pytest -q -p no:cacheprovider mapclick/tests` runs 58 tests, in about 22 s on one thread (31 for the
map, 8 for the bounce marks of section 9, 19 for the wall marks and the wall court test of section 10). The court
in the tests is drawn by a known camera (`mapclick/synth.py`), never a real clip.

| Check | Result |
|---|---|
| True clicks (6 wall marks, 5 floor points, 1920 x 1080): measure and bounce accept them | yes |
| ... every reprojection error (wall map, camera) | under 1 px (0.0 px) |
| ... bounce's label for the floor map | "clicked floor map" |
| A 40 px mis-click on t_point | flagged alone: 40 px; the rest under 1 px |
| A 25 px mis-click on service_right, only 4 wall marks | flagged by the camera |
| A mis-click on out_left, 6 wall marks | flagged by the wall map |
| A 360 px wild click that breaks bounce's fit | found (one left out at a time); save refused |
| A click 35 px off a clicked line | flagged |
| Too few points | save refused, naming the missing marks |
| `--apply`: backup | equals the old bytes |
| `--apply`: old lines and comments | all kept, in order; the other spot untouched |
| `--apply`: read back | measure and bounce accept it; bounce's label MEASURED |
| Existing spot without `--replace`; file changed on disk | refused, nothing written |
| Failed read-back | refused, the old file put back |
| `--by "Claude (agent)"`; a `mock: true` session | PREDICTED; MOCK (bounce's own rule) |
| trials paths; symlinked session, pilot_eye.yaml or output folder | refused |
| A folder outside data/raw/sessions | refused |
| HTTP: page, state, frame, click, line, skip, undo, save | work |
| HTTP: other origin, non-JSON, other Host; bad clicks | 403; 400 |
| Isolation: who imports mapclick (coach, measure, pipeline, trial code named) | nobody |
| Isolation: where mapclick imports bounce | floormap.py only |
| Bounce marks: the page and its state | never hold bounce's pixel or floor point; the found frame only as a window |
| Bounce marks: save; resume; another person's file; changed on disk | saved; resumed; needs `--replace`; refused |
| Bounce marks: HTTP mark, status, held-out, undo, save; other origin, non-JSON | work; 403, 400 |
| Bounce marks: `--marks bounce` with a real frame clock; `--by "Claude (agent)"` | work; a PREDICTED warning |
| Bounce marks read by `python -m bounce.courttest` (a separate process) | MEASURED by its rule; A, B scored |
| Wall marks: the page and its state | never hold wall_x_m, wall_y_m, wall_unc_m or miss_m; only found or not |
| Wall marks: save; resume; another person's file; changed on disk; a bounce marks file | as bounce marks; refused |
| Wall marks: HTTP mark, status, undo, save; held-out route; other origin, non-JSON | work; 404; 403, 400 |
| Wall test: a known error added to each found point | given back to 0.02 cm on every scored hit |
| Wall test: error 0.6 x the stated sd; 2.5 x the stated sd (MOCK) | PASS, scale 1.0; FAIL, scale 1.7 to 3.5 |
| Wall test: labels | MEASURED (person, hand-clicked wall_px); PREDICTED (Claude, autocal, agent); MOCK |
| Wall test: nothing visible | NOT RUN, no wall-calibration.json |
| Wall test: outputs there; out in the session or raw; marks for another session, spot or clip | refused |
| Wall test, MOCK end to end: marks, walltest, then `shotq label --wall-calibration` (separate processes) | widened |
| ... the same file after wall_px's tin_left moved 2 px | refused by shotq (exit 2) |

One check by hand in headless Chrome (MOCK, 1280 x 720 drawn court; not a test): the real mouse and keyboard handlers
placed six wall marks through the loupe 0.08 to 0.19 px from the true pixels. x, Backspace, the arrows, Enter and
Save all worked. The same by hand for the bounce marks page (14 Dec 2026, MOCK 1280 x 720 court, two hits): a
click in the frame aimed the loupe, a click in the loupe marked the hit, and `.`, `g`, Backspace, `x`, the arrows,
Enter (a held-out point), `p`, `b` and Save all worked; the saved file is as section 9 says.

## 7. A decision recorded: mapclick imports bounce

The floor map must be checked by bounce's own fit, not a copy that could drift. So `mapclick/floormap.py` imports
bounce, read only. It is the only mapclick file that does. bounce's test "nothing outside bounce imports it"
(`bounce/tests/test_isolation.py`) now names that one file in a commented allow list (agreed by the lead, 14 Dec
2026). Any other importer still fails it. Nothing imports mapclick, so bounce stays out of the coach, the trial
runner and the measuring code. The bounce marks of section 9 add no importer: `mapclick/marks.py` reads bounces.json
as a file, and `bounce.courttest` reads `bounce_marks.yaml` as a file (it does not import mapclick).

## 8. Limits, most serious first

1. mapclick cannot tell who clicked, or whether a click that agrees with the map is on the right mark. A map that is
   wrong in a consistent way (every mark one line too far up, left and right swapped) can agree with itself. The
   cyan lines over the frame are the person's check for that.
2. Lens distortion is ignored, as in measure and bounce. On a wide lens, correct clicks near the frame's edge can
   be flagged. Save with flagged clicks exists for that case, and records it.
3. The flag bar (3 click sds) is ASSUMED, not measured on real clicks.
4. With exactly 4 wall marks the wall map is exact, so only the camera checks them. Click the out line's ends where
   they are in view.
5. The frame shown is read by seeking. On iPhone HEVC it can land a frame off. This is harmless for a phone that
   does not move, but `frame` in the block may be one off.
6. Unsaved clicks live only while the command runs. A page reload keeps them; Ctrl+C loses them.
7. HLG HDR clips (such as IMG_2557.MOV) can look dark or washed out through cv2, the reader measure and bounce use.
   The marks are still there; the loupe helps.
8. shotq's broader machine words apply to the wall block's `note`, `source` and `clicked_by`. mapclick's own words
   pass both lists (a test checks this). A `--by` name that contains one of them (for example "auto", "code" or
   "fit") makes that reader say PREDICTED. The clip's name goes only where neither reader looks.
9. Bounce marks (section 9) carry the same trust as the map: a person's clicks, unverified. A click is on a frame,
   not between frames: a ball centre clicked on the frame before contact sits a little above the floor, which moves
   its floor point along the court (the court test reports by how many cm per cm of height; more at 60 fps than at
   240 fps).
10. Wall marks (section 10) are the same: a person's clicks, unverified. The wall test scores wall_unc_m only: the
   found point and the click share the wall map, so the map's own error is not measured. It cannot check that the
   hit table was built with the wall_px in pilot_eye.yaml now; rebuild the session after any change to wall_px. A
   click's own error counts as wall_point's, so a scale is a little high when wall_unc_m is near the click error.
   The test has been run on MOCK data only (15 Dec 2026); no real session has been marked.

## 9. Bounce marks for bounce's court test (`--marks bounce`)

From `services/`, after bounce has run on the session (BOUNCE.md section 4):

```
python -m mapclick <session> --spot A --video <clip> --by aryan --marks bounce \
    --bounces ../data/processed/frontier/bounce/<session>/bounces.json
```

Without `--bounces` the hits come from the session's hit table (`--hits <hits.parquet>` to give another), and the
page shows no found frames at all. With a bounces.json made from more than one clip, `--hits` says which hits are in
this clip. `--apply` is refused in this mode (the marks never touch pilot_eye.yaml), and `--bounces` and `--hits`
are refused without `--marks bounce`.

The page is the map page's viewer, loupe and keys with a different list:
- Each hit's frames run from its wall time to 1 s after (the frames bounce searches); the page opens 2 frames after
  the wall time. Without bounces.json they start 0.03 s before the wall sound. bounce's found frame is shown only as
  a window of 3 frames either side (`b` jumps there); its pixel and floor point never reach the page, so the marks
  are the person's own.
- For each hit, scrub to the first frame where the ball touches the floor, aim the loupe and click the ball's centre
  where its streak turns (or Enter at the loupe's centre). Or press `x` not visible, `g` gathered on the racket,
  `u` unclear. Backspace undoes, `n` and `p` move between hits, `w` goes to the hit's first frame.
- Optional held-out floor points: click painted floor points (for example the T or a service box corner) for the
  floor map's test (Metric B). The court test refits the map without them.

Save writes only `data/processed/mapclick/<session>/bounce_marks.yaml` (schema `mapclick-bounce-marks-v1`,
`report_only: true`, `source: hand-clicked`, `clicked_by`, `verified_by_mapclick: false`, the date, the clip, the
frame size and fps, per hit `{status, frame, u, v}` with status visible, not_visible, gathered_on_racket, unclear or
not_marked, and `held_out: {name: {frame, u, v}}`). A marks file already there is resumed when it is the same
person's for the same clip and spot; anyone else's is refused unless `--replace`, and the first save over it keeps
a backup (`bounce_marks.yaml.bak-<time>`). A file changed on disk while the page was open is not overwritten. The
paths are guarded as for the map (no symlinks, nothing under a trials folder).

Then `python -m bounce.courttest` scores it (BOUNCE.md section 4).

## 10. Wall marks and the wall point's court test (`--marks wall`, `python -m mapclick.walltest`)

Added 15 Dec 2026 (feat/wall-courttest). Contract: `frontier-specs/wall-calibration-v1.md`, with its bars written
before the first run. From `services/`, after the session's hit table is built:

```
python -m mapclick <session> --spot A --video <clip> --by aryan --marks wall [--hits <hits.parquet>]
```

The hits come from the hit table (default the session's built one). For each hit with a wall sound the page opens
the frames 0.10 s either side of the wall moment (the sound less 0.03 s, its travel back to the phone). It says only
whether measure.wall_point found a point for the hit (or that a hand wall fix is in force), never where: the hit
table's wall_x_m, wall_y_m, wall_unc_m and miss_m never reach the page. Scrub to the frame of the impact, aim the
loupe and click the ball's centre where its streak turns, or press `x` not visible, `u` unclear. The keys, the guards
and the server are the bounce marks' (section 9) without held-out points; `--apply` and `--bounces` are refused.

Save writes only `data/processed/mapclick/<session>/wall_marks.yaml` (schema `mapclick-wall-marks-v1`,
`report_only: true`, `source: hand-clicked`, `clicked_by`, `verified_by_mapclick: false`, the date, the clip, the
spot, the frame size and fps, per hit `{status, frame, u, v}`). Resuming, `--replace`, the backup and the
changed-on-disk guard are the bounce marks' own (mapclick.marks.MarkSession, whose behaviour for bounce is unchanged).

Then score it (report only):

```
python -m mapclick.walltest --session ../data/raw/sessions/<session> [--hits <hits.parquet>] [--marks <file>] \
    [--out <new folder>]
```

Each click is mapped through the session's wall map exactly as measure maps a hand wall click
(`measure.fixes.wall_map`, `spot_for`, `map_ball` with the hit's `_geometry`; measure is imported, never edited).
Metric A: of the hits marked visible on which wall_point ran, the share it found (bar 0.70), and of those scored,
the share whose found point is within wall_unc_m of the hand point on both axes (bar 0.90), reading wall_unc_m as
2.5 sd per axis, the k of bounce and shotq. Per axis (across, up) image_scale = max(1, median(|err| / sd) / 0.6745).
It writes walltest.md, walltest.json and, when a hit was scored, wall-calibration.json (wall-calibration-v1, with
`map_hash`, the map-hash-v1 of the wall_px block it used). MEASURED only when the marks and the wall_px block are a
person's clicks by mapclick's provenance (bounce's machine words, through floormap.py), PREDICTED otherwise, MOCK
for a mock session. `python -m shotq label --wall-calibration <file>` then widens the wall point's uncertainty per
axis, caps the wall labels at the calibration's label, and refuses the file once the session's wall_px changes
(SHOTQ.md, "Wall calibration").
