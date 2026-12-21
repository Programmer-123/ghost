# After the court session: from clips on the Mac to the player report (4K)

The commands to run, in order, once the 20 Dec session's clips and watch export are on the Mac. Claude runs them on
the Mac through Remote Control; aryan does the clicking on the three mapclick pages. Each command is copy-paste: the
only words to change are the session name (`2026-12-20-data1`) and the clip names (`IMG_0001.MOV`, `IMG_0002.MOV`),
plus the three tape-measured lines marked `CHECK` in session.yaml (step 1).

Rehearsed on 15 Dec 2026 (branch `feat/session-rehearsal-4k`, on main as of #149) on a **MOCK** session: two rendered
4K60 HEVC clips with sound (13 drives each, 46 s each), aryan's own swing cut out of one of his clips and pasted on
court, a MOCK Sensor Logger export, and clicks made by a script from the renderer's true points plus 1.5 px of noise.
**Every time, memory figure and result on this page is MOCK**: measured once on a shared 4-core Linux box, one thread
per step. The Mac will be faster or slower; the order and the checks are what carry over.

## Read this first

1. **At 60 fps hand speed is left out, on purpose.** `report session` needs at least 5 clean drives. Since
   `fix/handspeed-60-out`, below about 81 fps measure/body.py doesn't measure the hand speed: each drive's `flags`
   says `hand speed not measured at this frame rate (too coarse for it)`, the clip's summary.json entry says
   `"hand_speed_left_out": true`, and step 5 prints a line under each 60 fps clip. A drive missing the hand speed
   for exactly that reason can still be clean; every other number is still needed, the watch's turn rate at
   contact (`roll_rate_dps`) included, so a 60 fps clip with no watch has no clean drives. At 60 fps the watch's turn
   rate is the swing-speed number. Why: #152 fitted a 60 fps hand speed over +- 1.75 frames (29.2 ms), and on
   aryan's own 240 fps swings cut to 60 fps (`python -m measure.check_speed60`, MEASURED) that fit was off by a
   median 23.3% (90th percentile 85.2%, mean +12.9%, 128 pairs) on 2026-12-03-pilot-test and 21.7% (68.2%, mean
   -2.5%, 70 pairs) on 2026-12-04-pilot: not lower, just off, with no steady bias to correct. The model, the fix
   finder and the ghost use the features every drive has, so a 4K60 session, or a mix of 240 and 60 fps sessions,
   is fitted on the other eight features; nothing is filled in. 120 and 240 fps sessions keep the hand speed, bit for
   bit as before. The same MOCK 60 fps session on this branch: hand speed left out for 26 of 26 drives, the same 5
   drives clean as with #152 (the other 21 for wall points and shoulder turns, step 5), and the report was written
   (step 13).
   - film **4K at 120 fps** if the phone offers it with HDR off at 0.5x and you want the hand speed: the 12.5 ms
     window then holds 3 frames for every contact. MOCK, one 120 fps clip of 3 drives: hand speed 3 of 3, every
     body number 3 of 3, 3 of 3 clean.
2. **Wall points at 60 fps.** The MOCK found 12 of 26 (5 and 7 per clip), every one within 2 cm of the truth. The
   rest failed in the ball tracker ("too few frames either side of the turn", "found point too uncertain", "ball
   track too noisy"). A drive with no wall point is not clean either, so at 60 fps expect about half the drives to
   drop out for this alone. MOCK at 120 fps: 3 of 3 found.
3. **Mark one clip.** The bounce and wall marks files hold one clip each, and the two court tests score that clip.
   Mark the clip with the most drives.
4. **Keep the order.** mapclick's map comes before measure.build (the wall points need its `wall_px`), and the marks
   need measure.build's hit table and bounce's bounces.json.
5. **Time.** The two long steps scale with the length of footage. MOCK, per second of 60 fps video: measure.build
   about 2.7 s and bounce about 5 s, so 3 minutes of clips would take roughly 8 and 15 minutes here. At 120 fps each
   second of video costs about twice as much.

## 0. Every new Terminal

```
cd ~/ghost/services
```

```
source ~/ghost-env/bin/activate
```

The checkout must be main with this runbook in it (`git log --oneline -1` shows the merge of
`feat/session-rehearsal-4k` or later):

```
git log --oneline -1
```

The pose model must be there (measure.build reads it; without it no body numbers, so no clean drives):

```
ls -lh ~/ghost-models/pose_landmarker_heavy.task
```

## 1. Make the session folder

Copy, never move, out of Downloads (`~/Downloads` is never changed).

```
mkdir -p ../data/raw/sessions/2026-12-20-data1/phone ../data/raw/sessions/2026-12-20-data1/watch
```

```
cp ~/Downloads/IMG_0001.MOV ~/Downloads/IMG_0002.MOV ../data/raw/sessions/2026-12-20-data1/phone/
```

The Sensor Logger zip, unchanged, with the name Sensor Logger gave it (the date and time it started):

```
cp ~/Downloads/2026-12-20_*.zip ../data/raw/sessions/2026-12-20-data1/watch/
```

Then session.yaml. The phone numbers are the tape-measured tripod place (lens 2.20 m high, 1.20 m from the backhand
wall, 1.25 m in front of the back wall, so 8.5 m from the front wall and 5.2 m from the forehand wall). Before
pasting, change the three lines marked `CHECK` to what you taped and measured on the day: your standing height, and
the taped hitting spot (every ball speed is worked out from it). List every clip under `blocks`:

```
cat > ../data/raw/sessions/2026-12-20-data1/session.yaml <<'EOF'
session: 2026-12-20-data1
hand: right
player: player1
player_height_m: 1.75            # CHECK: your tape-measured height
feed: none
wall_points: auto
watch:
  crown: right
phone:
  spot: A
  from_front_wall_m: 8.5
  from_forehand_wall_m: 5.2
  height_m: 2.2
hitting_spot:
  from_front_wall_m: 5.8         # CHECK: the taped spot, from the front wall
  from_forehand_wall_m: 1.0      # CHECK: the taped spot, from the forehand side wall
target:
  from_forehand_wall_m: 0.8
  height_m: 1.78
blocks:
  IMG_0001: B1
  IMG_0002: B2
EOF
```

What the keys do: `feed: none` (continuous drives, no sound is a feed); `wall_points: auto` (measure.build finds the
ball on the front wall: without it no drive has a wall point, so none is clean); `phone.spot: A` (the name of the
map in pilot_eye.yaml; only A or B are accepted); `watch.crown` (the Digital Crown setting, for the forearm roll's
sign). Optional: `warmup_end: "10:12"` (local time the warm-up ended; without it the build prints "Warm-up end: not
known", which stops nothing) and `temperature_c: 12` (sound speed; 343 m/s without it).

Optional, for target practice: a `targets:` map gives each block its own box on the front wall (block name to a
target; a block with none uses `target:` above). Add it under `blocks:` in the same file, for example:

```
targets:
  B1:
    from_forehand_wall_m: 0.8
    height_m: 1.78
  B2:
    from_forehand_wall_m: 0.5
    height_m: 2.28
    half_width_m: 0.3
```

`half_width_m` (default 0.40) and `half_height_m` (default 0.50) are optional; the web page /ghost/target draws the
box on the court and writes this snippet for you (under For developers). Then check it reads the way you meant:

```
python -m targetmode check ../data/raw/sessions/2026-12-20-data1
```

It prints one line per block in plain words. MOCK (the two targets above): "Block B1: 0.80 m from the forehand side
wall, 1.78 m high (on the service line); the zone reaches 0.40 m either side and 0.50 m above and below." and the
same for B2 with "0.30 m either side ... (not shotq's standard box)". With no `targets:` the session is judged as
before, against `target:`.

## 2. Check each clip

```
ffprobe -v error -select_streams v:0 -of default=nw=1 -show_entries stream=codec_name,width,height,avg_frame_rate,pix_fmt,color_transfer:format_tags=com.apple.quicktime.creationdate ../data/raw/sessions/2026-12-20-data1/phone/IMG_0001.MOV
```

```
ffprobe -v error -select_streams v:0 -of default=nw=1 -show_entries stream=codec_name,width,height,avg_frame_rate,pix_fmt,color_transfer:format_tags=com.apple.quicktime.creationdate ../data/raw/sessions/2026-12-20-data1/phone/IMG_0002.MOV
```

Want `codec_name=hevc`, `width=3840`, `height=2160`, `avg_frame_rate` near 60 (or 120), `pix_fmt=yuv420p`,
`color_transfer` not `arib-std-b67`, and a `TAG:com.apple.quicktime.creationdate` line (the watch is put on the clip's
clock from it). `yuv420p10le` with `arib-std-b67` means HDR was on: stop and tell Claude before any clicking.
Reads the clip only. MOCK: 0.1 s each.

## 3. Check the watch export

```
python -m wrist.watch_export ../data/raw/sessions/2026-12-20-data1/watch/*
```

Want `watch sensors (motion layout)`, `100 samples a second`, a `recorded ... UTC` span that covers both clips'
creation times from step 2 (London time is UTC in December), and `no gaps`. Reads the zip only. MOCK: 0.6 s.

## 4. Click the court map (aryan clicks)

```
python -m mapclick 2026-12-20-data1 --spot A --video IMG_0001.MOV --by aryan --apply
```

It opens a page on the Mac (http://127.0.0.1:8775/, or the port it prints) and serves it until stopped. Claude: run
it in the background and wait. aryan: click the points and lines the page asks for on frame 0, press Save, then
Ctrl-C (or tell Claude to stop it). Reads the clip and session.yaml. Writes
`data/processed/mapclick/2026-12-20-data1/pilot_eye_clicks.yaml` and, with `--apply`, merges `wall_px` and
`floor_px` for spot A into `data/raw/sessions/2026-12-20-data1/pilot_eye.yaml` (a backup first if one exists).
MOCK: 3.5 s for the script's clicks, 237 MB peak.

Check the save message: `measure_wall_map` says `pilot_eye.yaml wall_px A: four hand-clicked wall points`,
`bounce_floor_map` says `clicked floor map`, and `rms_px` is small (MOCK: 1.6 px from 9 floor points).

## 5. Build the hit table

```
python -m measure.build ../data/raw/sessions/2026-12-20-data1
```

Reads the session folder (clips, session.yaml, pilot_eye.yaml, the watch zip) and the pose model. Writes
`data/processed/sessions/2026-12-20-data1/`: `hits.parquet`, `summary.json`, `sync/<clip>.json` (each clip's watch
clock) and `swings/<hit_id>.json` (each drive's skeleton). It overwrites an earlier build of the same session.
MOCK: 244 s (about 2 minutes a clip), 1.2 GB peak. It prints `[1/2] IMG_0001.MOV: ...` as each clip finishes.

Check, before going on:
- one line per clip, with `watch 2026-12-20_...zip` (not `watch none`), `body N/N` and `wall points auto F/N`
  (MOCK: `body 13/13` and `wall points auto 5/13`, `7/13`);
- under each clip, `watch: watch sensors at 100 Hz, clock K knocks matched, rms ... ms`, some `calibration pose(s)`
  and `no gaps` (MOCK: 14 knocks matched, rms 1.7 ms, 14 calibration poses, no gaps);
- under each clip, `weak turns timed by sound: on: ...` or `off: ...` (at 60 fps the wall point places a weak turn
  at the wall sound's moment once 5 clear turns check out; MOCK: on for clip 1, off for clip 2 with 3 of 5);
- at 60 fps, under each clip, `hand speed: left out at 60.0 fps, 13 hits (below about 81 fps there are too few
  frames at contact for it); swing speed comes from the watch's turn rate at contact (roll_rate_dps)` (item 1
  above), with `, and this clip has no watch clock, so its hits can't be clean` added when the watch didn't fit; at
  120 or 240 fps there is no such line;
- the hit count against the drives played, and the clean count (MOCK: 26 hits of 26 drives, 5 clean, the same 5
  as with `feat/handspeed-60`; 0 before it);
- `What stops a hit being clean (the clean rule)`: these lines, not the "Top reasons" list under them, say why a
  drive is out. MOCK at 60 fps: `wall_y_m empty: 14`, `wall_x_m empty: 14`, `src_wall_point failed: 14`,
  `shoulder_turn_deg empty: 12`, `stance_deg empty: 1`, and no `hand_speed_mps empty` line (before
  `feat/handspeed-60` there was `hand_speed_mps empty: 25`). The "Top reasons" list counts every flag; `speed uses
  the taped hitting spot` heads it and stops nothing, and at 60 fps `hand speed not measured at this frame rate (too
  coarse for it)` is in it for every drive (MOCK: 26), which stops nothing either.

## 6. Find the bounces

```
python -m bounce --session ../data/raw/sessions/2026-12-20-data1 --sheet --out ../data/processed/frontier/bounce/2026-12-20-data1
```

No `--fov`: the floor map comes from the clicks. Reads the clips, session.yaml, pilot_eye.yaml and the hit table.
Writes `bounces.json`, a summary and contact sheets into that new folder (it refuses a folder that exists).
MOCK: 463 s (about 4 minutes a clip), 2.0 GB peak at 60 fps; 3.6 GB at 120 fps. Close other apps on the Mac.

Check: `floor map: N clicked floor points from the session's pilot_eye.yaml` with a small rms, and `found F of N`
(MOCK: 8 of 26; 16 misses were "ball lost before a bounce", the ball behind the player).

## 7. Mark the bounces (aryan clicks)

```
python -m mapclick 2026-12-20-data1 --spot A --video IMG_0001.MOV --by aryan --marks bounce --bounces ../data/processed/frontier/bounce/2026-12-20-data1/bounces.json
```

A page as in step 4, one hit at a time: scrub to the first frame where the ball touches the floor and click its
centre, or `x` not visible. Optionally click the T, a service box corner and the short line's left end as held-out
floor points. Save, then Ctrl-C. Writes only `data/processed/mapclick/2026-12-20-data1/bounce_marks.yaml`.
MOCK: 2.1 s for the script's marks (a person's clicking time is not measured here).

## 8. Score the bounces

```
python -m bounce.courttest --session ../data/raw/sessions/2026-12-20-data1 --bounces ../data/processed/frontier/bounce/2026-12-20-data1/bounces.json --out ../data/processed/frontier/bounce/courttest-2026-12-20-data1
```

Reads the marks, bounces.json and the floor map. Writes `courttest.md`, `courttest.json` and `calibration.json` (the
last only when a hit was scored). MOCK: 1.5 s. Check the verdict line (MOCK: `A FAIL, B PASS`: bounce found 3 of
the 9 visible bounces in the marked clip and one of the 3 was 1.1 m off) and whether `calibration.json` is there. A
FAIL here is report only; it widens shotq's uncertainty and stops nothing.

## 9. Mark the wall impacts (aryan clicks)

```
python -m mapclick 2026-12-20-data1 --spot A --video IMG_0001.MOV --by aryan --marks wall
```

As in step 7: for each hit, the frame where the ball meets the front wall, its centre, or `x` not visible. Save,
then Ctrl-C. Writes only `data/processed/mapclick/2026-12-20-data1/wall_marks.yaml`. MOCK: 2.0 s.

## 10. Score the wall points

```
python -m mapclick.walltest --session ../data/raw/sessions/2026-12-20-data1 --out ../data/processed/frontier/mapclick/walltest/2026-12-20-data1
```

Writes `walltest.md`, `walltest.json` and `wall-calibration.json`. MOCK: 0.8 s. Check the verdict line (MOCK:
`A FAIL`: every found point was inside its error bar, 5 of 5, but only 5 of the 12 visible impacts were found) and
whether `wall-calibration.json` is there.

## 11. Label the shots

If step 8 wrote no `calibration.json`, leave `--bounce-calibration` and its path out of all three commands; if step
10 wrote no `wall-calibration.json`, leave `--wall-calibration` and its path out. With a missing file shotq stops
with "not found".

```
python -m shotq label --session ../data/raw/sessions/2026-12-20-data1 --hits ../data/processed/sessions/2026-12-20-data1/hits.parquet --bounces ../data/processed/frontier/bounce/2026-12-20-data1/bounces.json --bounce-calibration ../data/processed/frontier/bounce/courttest-2026-12-20-data1/calibration.json --wall-calibration ../data/processed/frontier/mapclick/walltest/2026-12-20-data1/wall-calibration.json --wall-hand-clicked --out ../data/processed/sessions/2026-12-20-data1/shotq
```

```
python -m shotq contrast --session ../data/raw/sessions/2026-12-20-data1 --hits ../data/processed/sessions/2026-12-20-data1/hits.parquet --bounces ../data/processed/frontier/bounce/2026-12-20-data1/bounces.json --bounce-calibration ../data/processed/frontier/bounce/courttest-2026-12-20-data1/calibration.json --wall-calibration ../data/processed/frontier/mapclick/walltest/2026-12-20-data1/wall-calibration.json --wall-hand-clicked --out ../data/processed/sessions/2026-12-20-data1/shotq
```

```
python -m shotq reel --session ../data/raw/sessions/2026-12-20-data1 --hits ../data/processed/sessions/2026-12-20-data1/hits.parquet --bounces ../data/processed/frontier/bounce/2026-12-20-data1/bounces.json --bounce-calibration ../data/processed/frontier/bounce/courttest-2026-12-20-data1/calibration.json --wall-calibration ../data/processed/frontier/mapclick/walltest/2026-12-20-data1/wall-calibration.json --wall-hand-clicked --out ../data/processed/sessions/2026-12-20-data1/shotq
```

They write `labels.json` and `.md`, `contrast.json` and `.md`, and `reel.mp4` with `reel.json` and the worst and best
shots' clips, all in the session's `shotq/` folder, where the report finds them. With a `targets:` map (step 1) the
report also runs `shotq label` once per block against that block's own box by itself in step 13, so nothing more
is needed here. `--wall-hand-clicked` because the
wall map is aryan's clicks. MOCK: label 1.2 s, contrast 1.1 s, reel 73 s (485 MB peak). Check the label line's
counts (MOCK: good 0, bad 6, uncertain 1, unlabelled 19). `contrast` exits with code 3 and "not enough data" when
too few drives are good or bad: that is expected on a first session and the report says so.

## 12. (Nothing to run) What the report needs

At least 5 clean drives in the hit table, their `swings/` files, bounces.json in the bounce folder, and the shotq
files above. If step 5 printed fewer than 5 clean drives, step 13 stops.

## 13. Write the report

```
python -m report session ../data/processed/sessions/2026-12-20-data1 --player P00 --wall-hand-clicked --video ../data/raw/sessions/2026-12-20-data1
```

`P00` is the owner code (aryan), so no consent record is needed. `--video` puts drives' contact frames on page 1.
Reads the processed session folder, bounces.json, the shotq files and the clips. Writes
`data/processed/reports/2026-12-20-data1-P00/report.html` and `report.json` (it overwrites an earlier report).
MOCK at 60 fps with `fix/handspeed-60-out` (the same 5 clean as with `feat/handspeed-60`): it ran, 24 s, 392 MB
peak, `report: MOCK, fix: no fix backed; 4 items under "could not measure"`. Hand speed is one of the 4, with no
number on the page or in report.json; every other number in report.json was the same as with `feat/handspeed-60`.
Since PR #157 the page gives the right reason: "Hand speed at contact: hand speed not measured at this frame rate
(too coarse for it)". Before `feat/handspeed-60` the report stopped in 0.6 s (0 of 26 clean).

With `targets:` in session.yaml (MOCK, main b0e6267, 36.7 s, 471 MB peak) the checklist adds `[found] targets:
session.yaml has targets: for B1, B2; each block is judged against its own` and one `[ran] shotq label, block B1:
against its own target` line per block, and page 1 gets a Target practice part per block (MOCK: B1 1 in the zone
against 5 misses, B2 1 against 6). One wording on the page is still wrong there: in "What we measured", the
distance-from-target row says it is missing on 14 shots because "speed uses the taped hitting spot" (the report fix on `fix/report-reason-miss` changes it); the real cause
is that those drives have no wall point.

Check the checklist it prints (each line `ok`, `found`, `ran`, `done`, or `skipped` with a reason), then open the
page and read the "could not measure" list against the session:

```
open ../data/processed/reports/2026-12-20-data1-P00/report.html
```

If it stops with "Only N of M drives ... are clean", the reason it names is the first of step 5's "What stops a hit
being clean" lines (summary.json's `not_clean_because`, since PR #151). Before #151 it named the most common flag,
which could be one that stops nothing.

## If a step has to run again

measure.build and the report overwrite their own outputs. bounce, the two court tests and shotq never overwrite:
move the old folder aside first, for example

```
mv ../data/processed/frontier/bounce/2026-12-20-data1 ../data/processed/frontier/bounce/2026-12-20-data1-old1
```

After a new build (step 5 again), run step 11 again. Since PR #151 the report no longer uses shotq labels or a
contrast older than hits.parquet: it runs shotq again over them into its own `<out>/shotq/`, so nothing needs moving.

A new map (step 4 again) changes `wall_px` and `floor_px`: rebuild (step 5) and run every later step again, because
shotq refuses a calibration made with another floor map.

## The MOCK rehearsal, step by step

All MOCK: two 46 s 4K60 HEVC clips with 48 kHz AAC sound, 13 drives each, on main as of #149 plus this branch.
Times on a shared 4-core Linux box, one thread; peak is the process's peak memory.

| Step | Command | Exit | Time | Peak | Result |
|---|---|---|---|---|---|
| 2 | ffprobe (each clip) | 0 | 0.1 s | 59 MB | hevc 3840x2160 60 fps yuv420p |
| 3 | wrist.watch_export | 0 | 0.6 s | 104 MB | 100 samples a second, no gaps |
| 4 | mapclick map --apply | 0 | 3.5 s | 237 MB | floor rms 1.6 px, four wall points |
| 5 | measure.build | 0 | 244 s | 1.2 GB | 26 hits, 0 clean (hand speed 1 of 26, wall points 12 of 26) |
| 6 | bounce | 0 | 463 s | 2.0 GB | found 8 of 26 |
| 7 | mapclick --marks bounce | 0 | 2.1 s | 237 MB | script's marks |
| 8 | bounce.courttest | 0 | 1.5 s | 77 MB | A FAIL, B PASS |
| 9 | mapclick --marks wall | 0 | 2.0 s | 237 MB | script's marks |
| 10 | mapclick.walltest | 0 | 0.8 s | 123 MB | A FAIL (5 of 12 found, 5 of 5 covered) |
| 11 | shotq label | 0 | 1.2 s | 182 MB | good 0, bad 6, uncertain 1, unlabelled 19 |
| 11 | shotq contrast | 3 | 1.1 s | 183 MB | not enough data (expected) |
| 11 | shotq reel | 0 | 73 s | 485 MB | 0 best, 5 worst |
| 13 | report session | 2 | 0.6 s | 150 MB | stopped: 0 of 26 clean |
| 5+13 | the same, hand-speed window cut in a scratch copy | 0 | 274 s + 28 s | 1.2 GB, 392 MB | 5 clean; report.html written |
| 5 | measure.build, `feat/handspeed-60` (+- 29.2 ms window) | 0 | 325 s | 1.3 GB | 26 hits, 5 clean (hand speed 26 of 26, wall points 12 of 26) |
| 13 | report session, `feat/handspeed-60` | 0 | 28 s | 392 MB | report.html written |
| 5+13 | the same two, with the per-row note | 0 | 277 s + 30 s | not taken | note on 26 of 26 drives, only `flags` changed, 5 clean; report.json the same |
| 5 | measure.build, `fix/handspeed-60-out` (hand speed left out) | 0 | 282 s | 1.3 GB | 26 hits, the same 5 clean (hand speed left out on 26 of 26, wall points 12 of 26) |
| 13 | report session, `fix/handspeed-60-out`, the flag's first wording | 3 | 23.5 s | 391 MB | stopped: "the page shows numbers that are not in report.json: 81, 60" (the flag said "below 81 fps (60 fps ...)") |
| 5+11+13 | the same, the flag with no digit | 0 | 269 s + 67 s + 24 s | 1.2 GB, 486 MB, 392 MB | 5 clean; report.html written; hand speed under "could not measure", every other report.json number as with `feat/handspeed-60` |
| 5 | measure.build, one 16 s 120 fps clip, 3 drives | 0 | 52 s | 1.05 GB | 3 of 3 clean, every body number |
| 1 | targetmode check, two `targets:` (main b0e6267) | 0 | 0.2 s | 27 MB | one line per block, as in step 1 |
| 13 | report session with `targets:` (main b0e6267, after #157) | 0 | 36.7 s | 471 MB | report.html written; shotq label run per block; Target practice per block; hand speed's reason right |
| 6 | bounce, the same 120 fps clip | 0 | 108 s | 3.6 GB | found 2 of 3 |

Against the renderer's truth (MOCK): racket sound time within 0.10 ms, wall sound within 0.31 ms; the 12 wall points
within 1.7 cm across and 1.5 cm up; of bounce's 8 finds, 5 were within 2 cm and 3 were 45 cm to 1.1 m off with error
bars of a few centimetres (courttest caught the one in the marked clip).

What the MOCK cannot tell:
- the real clips' decode speed: a real 10-bit HDR iPhone 4K clip decoded about 5 times slower here than the MOCK's
  8-bit one (the session's clips, with HDR off, should be 8-bit like the MOCK), nor the Mac's speed and memory;
- a real player: the MOCK body is one real swing of aryan's replayed for every drive, and the player never moves off
  the hitting spot, so the body numbers, the shoulder turn misses and the bounces lost behind the player are MOCK
  behaviour, not a forecast;
- real ball, light, lens and sound: the court, ball, sounds (343 m/s) and the watch are rendered, with the watch
  clock 0.35 s ahead and 25 ppm fast;
- the clicking: a script made the clicks from the true points, so the pages' use in a browser and the time a person
  takes were not tried;
- real iPhone files' variable frame rate and spatial audio track. Tested apart on one real 4K iPhone clip: seeking
  landed on the right frame. The sound reader is written to skip the spatial track, but no real 4K60 clip with sound
  went through the chain.
