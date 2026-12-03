# Pilot with Sensor Logger on the watch

GhostCapture films the court. The wrist normally comes from the GhostCapture watch app. If that app won't install on the watch, **Sensor Logger** records the wrist instead, and nothing else changes: the same session folder, the same command, the same hit table.

This page covers the Sensor Logger part only. Filming is in `apps/GhostCapture/README.md` ("Record"), and the session folder is in `SHOWCASE.md` ("Data layout").

## Before court (at home, 10 minutes)

1. Install Sensor Logger on the iPhone, then install its watch app from the phone.
2. Open it on the watch once and allow heart rate access.
3. Do one test: record 30 seconds on the watch (steps below), export it, and run the check command in "Check each export". If it prints `watch sensors (motion layout)` and `no gaps`, you are ready.

## Set up the watch (once)

1. Wear the watch on the hitting wrist, snug, with the Watch app's Digital Crown setting matching `watch: {crown: right}` in session.yaml.
2. On the watch, swipe left or right to **Watch Only Mode**. The watch then records by itself, so it does not depend on the phone, which is busy filming.
3. Turn on **Wrist Motion** and **Heart Rate**. Sensor Logger's help says Heart Rate has to be on for the watch to keep recording in the background.
4. Tap the gear icon on the Logger screen and set Wrist Motion to its fastest rate. The check command prints the rate you got; the measuring code expects 100 samples a second.
5. Leave "Standardise Units & Frame" as it is. The code reads both settings (it works out g or m/s² from the gravity columns).

## Record each block

One watch recording per block. The watch starts first and stops last, so it covers the whole clip.

1. On the watch, tap **Start Recording**.
2. On the phone, press **Record** in GhostCapture.
3. Hold the calibration pose for 2 seconds: forearm level, palm down, still.
4. Clap three times, in view of the camera.
5. Play the block.
6. Clap three times.
7. Hold the calibration pose for 2 seconds.
8. Stop GhostCapture.
9. On the watch, stop the recording.

The pose and the claps must be inside the clip, in its first and last 30 seconds: that is where the code looks for them. The claps put the watch on the phone's clock. The poses are the zero for forearm roll; without them `forearm_roll_deg` stays empty.

One long watch recording for the whole session also works (the build finds each clip inside it), but then a pause in the recording or a lost transfer costs the whole session instead of one block.

## Get the files to the Mac

1. Keep the phone near the watch after the session. In Watch Only Mode the recordings move to the phone in the background, and the app shows how many files are still waiting. Wait until none are.
2. On the phone, open each recording in Sensor Logger and export it as **CSV in Zip File (Recommended, Always Complete)**, then **Save to Files**.
3. Move the zips to the Mac (AirDrop from the Files app, or iCloud Drive).
4. Put them, **unchanged and with the names Sensor Logger gave them** (like `2026-12-03_10-15-00.zip`), in:

```
data/raw/sessions/2026-12-03-pilot/watch/
```

The GhostCapture clips and their `.json` sidecars go in `phone/` as usual. Don't unzip or rename the exports: the build picks the right export for each clip from the clock times. A folder works too, and macOS's `._` copies are skipped.

## Check each export

```
cd ~/ghost/services && source ~/ghost-env/bin/activate
```

```
python -m wrist.watch_export ../data/raw/sessions/2026-12-03-pilot/watch/*
```

For each export it prints what the measuring step will read. A watch export looks like this (a synthetic one, so it says MOCK):

```
2026-12-03_10-15-00: watch sensors (motion layout) MOCK
  100 samples a second, 60 s; recorded 2026-12-03 12:13:20 to 12:14:19 UTC (60 s)
  attitude: quaternion
  acceleration in g (gravity columns' median length 1.00)
  rotation rate in rad/s
  no gaps
```

Check three things:

- **`watch sensors`**. `phone sensors` means it is the phone's own recording, which gives no forearm roll.
- **The UTC times cover the block.** If they don't, that block gets no watch numbers.
- **`no gaps`**. A gap is time when Sensor Logger wrote nothing. A hit inside one gets no watch numbers, and it says so.

## Build the hit table

The build needs session.yaml. On the pilot evening, answer the court questions first (`pilot-report.md`, step 2):

```
python -m measure.pilot ask ../data/raw/sessions/2026-12-03-pilot
```

First one clip, which prints without writing anything:

```
python -m measure.build ../data/raw/sessions/2026-12-03-pilot --only <clip name>
```

Then the whole session:

```
python -m measure.build ../data/raw/sessions/2026-12-03-pilot
```

It writes `hits.parquet` and `summary.json` to `data/processed/sessions/2026-12-03-pilot/`.

The build runs the pose model on the frames around each hit, so it takes a while. It prints one line per clip as it goes, like `[3/7] IMG_0412.MOV: 15 hits, 21.4 s`, then the summary.

## What a good summary looks like

Expect `0 clean` on the pilot evening. `clean` needs the wall point, and the build doesn't measure that yet, so every hit says `wall point not measured yet`. Judge the session by the clip lines and the filled columns instead.

Each clip gets a line naming its watch export, then a `watch:` line. On a good block:

- the clip line names a watch export, not `watch none`;
- the `watch:` line says `watch sensors at 100 Hz`, a clock with knocks matched, `2 calibration pose(s)` and `no gaps`;
- the five watch columns are filled: `forearm_roll_deg`, `roll_rate_dps`, `heading_change_deg`, `peak_rot_dps` and `sync_unc_ms`;
- `sync_unc_ms` is the clock error at each hit. The target is 3 ms or less (claim C3).

Flags that mean something went wrong, and what to do:

| Flag or line | What happened | What to do |
|---|---|---|
| `no watch file: no watch export was recording at this clip's clock time` | No export in `watch/` covers the clip | Check the export is in `watch/`, and compare its UTC times from the check command with the clip's time |
| `no watch file: the session's one watch export was recording ... away from this clip's clock time` | The only export in `watch/` is from another time (another session) | Put the export from that block's time in `watch/` |
| `no watch file: no clock time for this clip to pick a watch export by` | The clip has no sidecar and no creation time | Put that block's export beside the clip, named `<clip name>_watch.zip` |
| `contact in a gap in the watch recording` | Sensor Logger wrote nothing around that hit | Nothing to fix afterwards; the block's other hits are fine |
| `no calibration pose` | No still, level, palm-down hold near the start or end | `forearm_roll_deg` stays empty for that block. Hold the pose next time |
| `no forearm roll from phone sensors` | The export is a phone's recording, not the watch's | Only the roll columns are lost; see the fallback below |
| `watch: ...` with a problem instead of a clock | The watch could not be put on the clip's clock | Check the claps are in the clip and the export covers it |

## What it gave on real data (15 Nov)

The only real Sensor Logger recording so far is from 15 Nov: a phone strapped to the forearm, not a watch, and forehand drives with no claps. Its sound was turned back into real time for this check (the slowed slow-motion sound is refused, correctly). The phone recording is called `forehandscsv.zip`, and its sound file is `IMG_3513_rt.wav`.

Command: `python -m measure.build ../data/raw/sessions/2026-11-15-fh-sl --out <folder>`, run before and after this change, on the same files.

| | Before | After |
|---|---|---|
| Export in `watch/` under Sensor Logger's name | not found: `no watch file` on all 54 hits | used: 68 hits |
| `heading_change_deg` | 0 of 54 | 66 of 68 |
| `peak_rot_dps` | 0 of 54 | 68 of 68 (median 561.5) |
| `sync_unc_ms` | 0 of 54 | 68 of 68 (median 27.2 ms) |
| `roll_rate_dps` (export beside the clip) | 68 of 68, but from the wrong phone axis | empty, flagged `no forearm roll from phone sensors` |
| The 49.8 s gap with no samples | not seen | listed in `summary.json` and by the check command |

The hit count differs because, once the clock is fitted, the sounds are labelled again with the watch's turning speed, and a swing the watch saw is kept (`SHOWCASE.md`, "Which sounds become rows").

The clock: 80 knocks matched, rms 26.6 ms. That gives 27 ms of clock error at each hit, far from the 3 ms target. That clip had no claps; the racket and feed knocks alone don't line up closely enough. **Keep the three claps at the start and end of every block.**

With two exports in `watch/` (14 Nov and 15 Nov), each clip now gets the export recorded over it. Before, neither clip got one.

## Fallback: a phone strapped to the forearm

If the watch can't record at all, strap a second phone to the forearm and record Sensor Logger's Accelerometer, Gyroscope and Orientation at 100 Hz. Put its export in `watch/` the same way. You get `heading_change_deg`, `peak_rot_dps` and `sync_unc_ms`, but no `forearm_roll_deg` or `roll_rate_dps`: those need the watch's own axes.

## On-court checklist

- [ ] Watch on the hitting wrist, snug. Watch Only Mode. Wrist Motion and Heart Rate on, fastest rate.
- [ ] Each block: watch Start, GhostCapture Record, pose 2 s, 3 claps, play, 3 claps, pose 2 s, GhostCapture stop, watch stop.
- [ ] After the session: wait until no files are waiting, export each recording as CSV in Zip, save to Files.
- [ ] On the Mac: zips unchanged into `watch/`, clips and sidecars into `phone/`.
- [ ] `python -m wrist.watch_export ../data/raw/sessions/2026-12-03-pilot/watch/*`: `watch sensors`, the right times, `no gaps`.
- [ ] `python -m measure.pilot ask ../data/raw/sessions/2026-12-03-pilot`: every question answered, so session.yaml exists.
- [ ] `python -m measure.build ../data/raw/sessions/2026-12-03-pilot`: each clip names its export, 2 calibration poses, `sync_unc_ms` filled.
