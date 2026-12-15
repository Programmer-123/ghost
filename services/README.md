# Python services (Ghost)

One Python environment for everything in this folder. Run every command from inside `services/`.

| Folder | Owner | What it does |
|---|---|---|
| `pipeline/` | Dev | Slow-mo clip in, MediaPipe pose plus racket tape tracking, skeleton JSON out. Runs the local API server. |
| `physics/` | aryan | Metrics, fault library, ghost skeleton edits, predicted ball flight. Pure functions with tests. |
| `coach/` | aryan and Dev | The Claude coach: picks one fix from the metrics, calls the physics tools, runs the retest loop. |
| `sync/` | aryan | Puts the watch on the phone's clock: matches knocks to sounds, fits offset and drift, writes `sync.json`. |
| `reference/` | aryan | Another player's swings next to yours: the reference template and comparison, the virtual watch, and a left-hander's swings, balls and hit rows mirrored into right-hand space. |
| `measure/` | aryan | The measuring step: from a session's clips and watch files to `hits.parquet` and the files each hit gets (tracking overlays and skeletons). |

Setup and run commands for Mac and Windows are in the root `CLAUDE.md`.

- The Next.js app talks to the server in `pipeline/server.py` (http://localhost:8000) through a route in `app/api/`, never with secrets in the browser.
- Request and response shapes are agreed in `docs/interfaces.md` (draft types in `lib/ghost/types.ts`).
- Clips go in `data/raw/` at the repo root. Videos are git-ignored, so never commit them.

## The coach agent (claim C5)

Claude runs a coaching turn by calling nine tools: `get_session`, `get_swing`, `get_history`, `find_smallest_fix`, `simulate`, `show`, `log_prediction`, `compare_retest` and `remember`. Code measures and predicts; Claude picks, explains and gives one spoken cue of 12 words or fewer, with no numbers. The fix finder is RULES, not learned, until the model from Prompt 10 replaces it.

- `coach/tools.py`: the tools. Every number they return carries a unit and a label (MEASURED, PREDICTED, MOCK or ASSUMED).
- `coach/session_agent.py`: the loop (the SDK's streaming tool runner) and the number checker between Claude and the screen. A sentence with a number no tool returned in that turn is never shown; Claude gets one rewrite, then the player sees an error.
- `coach/numbers.py`: the number checker. A number must match a tool's number by size, unit and direction: "84 cm further away" does not quote a gain of 84 cm closer, 0.84 m does not quote 84 cm, and ids, dates and counts never vouch for a measurement. Numbers that point a way go out with a `direction` word ("closer", "behind", "more"). `coach/tests/test_numbers_red_team.py` holds 44 made-up sentences it must stop.
- `coach/agent_api.py`: `GET /agent/status` and `POST /agent/turn` (Server-Sent Events) on the local service. The page reaches them through `app/api/[...path]`.
- `coach/hits.py`: reads the newest `data/processed/sessions/*/hits.parquet`, or the 24-hit MOCK table in `coach/tests/fixtures/` when there is none. Set `GHOST_SESSION=<folder>` to pick a session.
- `coach/trial_log.py`: predictions, a blind trial's declines and retests are appended to `data/processed/trials/predictions.jsonl`, each line chained to the last by its hash. Practice on the MOCK table writes to `data/processed/mock/` instead.
- `coach/trial_score.py`: C1's scoring rules (named the injected fault against 1 in 4, declines count as misses, the bar for any number of trials), used by `scripts/trial_report.py`.

Run it on your Mac (it needs `ANTHROPIC_API_KEY` in `.env.local` at the repo root):

```
cd services
python -m uvicorn pipeline.server:app --port 8000
```

Then `npm run dev` in another terminal and open http://localhost:3000/ghost. The agent panel is under the demo.

Every turn is saved to `public/agent-runs/<run_id>.json` with no keys or email addresses, so the page can replay it without a key, labelled RECORDED. The player id in `session.yaml` ends up in recordings, so keep it a short id such as `player1`, not a name. Commit only the runs you want on the hosted page.

Score the recordings for C5 (no API calls), or run fresh live turns first (calls the API, costs money):

```
python ../scripts/agent_eval.py
python ../scripts/agent_eval.py --live --blocks late
```

Only turns that went to the real API on a real hit table count toward C5. Runs from the tests' stub client are marked `live_api: false` and MOCK runs are reported apart. The tests (`coach/tests/test_*agent*.py`, `test_numbers*.py`, `test_hits.py`) use a stubbed client and never call the API.

C5 is the first-draft catch rate (how often the checker sent Claude's first draft back) plus a hand check. The script writes 50 shown sentences with numbers to `data/processed/agent-eval/blind_check.csv`, each with the tool numbers near its numbers. Open it in Numbers or Excel, write `right` or `wrong` in the verdict column (wrong when any number is not what the tools gave that turn, or is used for the wrong thing), save it as CSV, and run the script again. Verdicts are kept when more turns are added.

### Blind trials (claim C1)

Right after the data day is measured, and again on the trial morning, check that the data can carry the trials. It only reads: it never writes into `data/`, logs a prediction or opens the secret order.

```
python ../scripts/trial_ready.py 2026-12-08-data1 2026-12-08-data2 --trial 2026-12-09-trial
```

It lists each block's clean drives and why the rest aren't clean, with one line on what to change for each missing sensor (the feet out of frame, the watch, `wall_points: auto`, the ball's sound). It builds the baseline in memory and says whether the Normal blocks give the usual swing for the two columns the faults move. It runs the offline court's own decision on every five drives of each block named for a condition, labelled IN-SAMPLE (not a trial result). With `--trial` it adds the trial runner's preflight. With two data sessions it also checks the second is held out from Claude's own statistics tool. Exit code 1 means something blocks the trials.

On trial day, build the frozen baseline from the training sessions first (`python -m coach.baseline <session> <session>`), name the session `<date>-trial` and its blocks `T01` to `T20` (a `warmup` block is allowed). The coach then refuses any hit table whose text could name a condition, sees one trial per conversation, and picks the 5 retest drives after each prediction itself. Reload the page for each trial, which starts a new conversation, and name the trial in the first message, for example "Trial T05: coach these hits". After every trial:

```
python -m coach.trial_log anchor
```

Put the line it prints somewhere with a time stamp you don't control, for example a commit pushed to a private GitHub repo.

On each retest, keep doing the trial's fault and change only what the cue says. A trial gets one answer: the coach's first prediction or decline in the trial log is the one scored, and it can't log a second.

Once the last trial is finished, and before you score them, let the code decide every trial again with a sensor's numbers hidden (what each sensor buys, beside C1). It needs no Claude and no internet and takes a minute or two:

```
python ../scripts/sensor_replay.py
```

It saves its answers once, prints a line to keep, and waits. Running it first means no script has read the secret order when its answers are saved. If it refuses, read why, carry on with the next step and come back to it: C1 never waits for it, and its result says when it ran second. Then score the trials:

```
python ../scripts/trial_report.py
```

It checks the log's chain, reads the secret order (`data/processed/trials/order.json`, written before the trials), and writes `c1` in `docs/showcase/results.json`. The main result is how often the coach named the fault you were secretly given, against 1 in 4 by chance (8 of 16 needed). A decline on a fault trial counts as a miss, and so does a trial with balls in the hit table but no answer. The rules are in `coach/trial_score.py` and `docs/showcase/CLAIMS.md`, written before any trial.

Then run the sensor replay a second time. Nothing is decided twice: it scores the saved answers on C1's fault trials in four worlds (the ball only, the ball and the skeleton, the ball and the watch, all three), and writes `sensor_replay` in `docs/showcase/results.json`, labelled REPLAYED, only when `c1` there holds the same count:

```
python ../scripts/sensor_replay.py --svg ../docs/showcase/img/sensor_ladder.svg
```

A world is the coach's deciding code without a sensor's columns, not the session recorded without that sensor. The rule and what it can't show are in `docs/showcase/CLAIMS.md` (C1), `docs/showcase/TRIAL_RULES.md` and `sensors/score.py`, written before any trial.

Once every trial is finished, the vision eval (Prompt 14 stretch) asks Claude, one trial at a time, which instruction you were given, from the contact sheets of that trial's 5 baseline hits beside the reference and nothing else:

```
python ../scripts/vision_eval.py
```

It refuses to run until the trial log shows every trial decided and every prediction retested. It logs each answer to `data/processed/trials/vision_eval.jsonl`, hash-chained like the trial log, before it opens the secret order, and it never asks a trial twice. Then it scores right out of 20 against 1 in 5 by chance, with a Wilson interval. A refusal, an unreadable reply or a trial with no contact sheet counts as wrong. It writes `vision_eval` in `docs/showcase/results.json`, never from MOCK, and needs the reference template and `ANTHROPIC_API_KEY`. If the API stops it partway, run it again: it carries on with the trials still to ask.

## Sync: three clocks, one moment (claim C3)

The phone's audio clock is the master (48 kHz). The video frames share its container timeline. The watch (about 100 Hz) runs on its own clock, with an offset and a drift of tens of ppm. `sync/` maps watch time onto phone time:

    watch_s = offset_s + (1 + drift_ppm / 1e6) * phone_s

- `sync/watch.py`: knocks in the watch's acceleration (racket impacts with the arm turning fast, claps with it still), each timed where its rise crosses half its height, interpolated between samples.
- `sync/clocks.py`: the coarse match (slide the watch's knocks against the phone's sounds within +-3 s of the clock-time guess and count what lines up; a close runner-up is flagged as ambiguous), then a robust line (Theil-Sen, then least squares on the pairs within max(5 x MAD, 10 ms)). The drift is fitted with 8 or more pairs over 60 s or more, or with 3 or more in each end quarter of a span of 60 s or more (claps at the start and end of a block, audit M11). Otherwise it is held, not fitted, and the output says so.
- `sync/fallback.py`: no knocks (shadow swings)? The watch's turning speed is lined up with the forearm's from the video pose. Coarser, and labelled so.
- `sync/clap_check.py`: the video check. Each clap's sound, minus its travel time, against the moment the hands meet on the video, in frames.
- `sync/interp.py`: `watch_at(phone_t, fit, t_watch, values)` gives any watch quantity at any phone time, with an uncertainty that grows with the sync error and with how fast the quantity changes.
- `sync/run.py`: the command line. It writes `sync.json` (offset, drift, rms_ms, worst_ms, n_impacts, method, sound_delay_ms, and every matched and rejected pair).

```
python -m sync.run ../data/raw/<clip>.mov ../data/raw/<watch export> --distance-m 4.0 --json ../data/processed/<session>/sync.json
```

`--distance-m` (or `--geometry session.yaml`) takes the sound's travel time off each phone event, about 2.9 ms per metre. Without it the offset still includes that delay, and `sync.json` says so. The offset also includes the watch's own lag (its sensor filter and the knock's rise); the clap video check is how that is measured.

The bench number for C3 comes from `python ../scripts/sync_report.py --distance-m <phone to where you clapped>` after the bench recording is in `data/raw/bench/`. It writes `data/processed/bench/sync.json` and `c3` in `docs/showcase/results.json`, and never writes results from MOCK input. The tests (`sync/tests/`) are synthetic: 30 ppm drift, 2 ms timing noise, missing and false events on both sides.

## The hit table: `python -m measure.build` (Plan Prompt 8, part 1)

```
python -m measure.build ../data/raw/sessions/2026-12-04-pilot
python -m measure.build ../data/raw/sessions/2026-12-04-pilot --only GC_20261204-101500_A1
```

It reads the session's `session.yaml`, every clip in `phone/` with its GhostCapture sidecar, and the watch files. `measure/session.py` lists the `session.yaml` keys it adds: `player`, `players`, `blocks`, `player_height_m`, `phone.spot` and `warmup_end`. With a sidecar, the clip's own frame time stamps and frame rate are used, and a slow-motion factor is never guessed.

Each racket hit becomes one row of `data/processed/sessions/<name>/hits.parquet`, in the contract's columns plus `flags`. `summary.json` beside it counts the hits, the clean hits and the top reasons a hit isn't clean, and the same summary and the first ten rows are printed. A number it can't measure stays empty, with a reason in `flags`.

So far it measures the identity and recording columns, the contact and wall times from the sound, and the flight time and ball speed. Until the video gives the contact point and the wall point, the speed uses the taped hitting spot and the session's target, and says so in `flags`.

The watch numbers come from `measure/watch.py`. The clip's watch file (the GhostCapture `<clip>_watch` folder beside the clip, else the session's one watch export or, with several, the Sensor Logger export recorded over the clip: `docs/showcase/pilot-sensor-logger.md`) goes on the clip's clock by fitting the watch's knocks to the clip's sounds (`sync.run`), and `sync_unc_ms` says how far that clock could be off at each contact. `forearm_roll_deg` is measured from the block's calibration pose (forearm level, palm down, still for 2 s at the start and the end). When the two poses differ by more than 10 degrees about the forearm, the hit is flagged that the strap may have slipped. `roll_rate_dps`, `peak_rot_dps` and `heading_change_deg` (from the top of the backswing to contact) come from the watch too. Once the clock is fitted, the sound is labelled a second time with the watch's turning speed, so a racket sound with the arm still is flagged not swinging. A clip with no watch file, or one that can't be put on the clock, leaves the watch columns empty and says why. Each clip whose clock was fitted also gets `sync/<clip stem>.json` beside the table, in `sync.run`'s own format (the matched pairs included), and that is where `scripts/virtual_watch_check.py` looks. A clip that has no fit on a later run loses its old file, so a stale clock is never read.

The body numbers come from `measure/body.py`. Pose runs only on the frames around each contact: every frame from 150 ms before to 100 ms after, and every 4th frame for the second before that (about 120 frames a hit at 240 fps). Frames are decoded in order from the clip's start, never by seeking, and each hit gets its own pose tracker. Frames up to 1920 px wide are posed whole, shrunk to 1280 px, as they always were; on wider frames (4K) the player would be too small for the pose model at that size, so each hit is posed on a square crop around him at full resolution, found once and moved when he nears its edge (`pipeline/pose.py`, "Large frames"; `python -m pipeline.check_crop` checks it on MOCK 4K frames). `pipeline.pose.extract_raw` does the same; the web upload path (`pipeline/live.py`) still shrinks each upload to 1280 px before pose. From those frames come `elbow_deg`, `shoulder_turn_deg`, `stance_deg`, `hand_vs_front_foot_m`, `hand_speed_mps` and `contact_height_m`, scaled to `player_height_m` when session.yaml gives it (`scale_source` `height`), else to the old guessed 0.5 m torso (`assumed`). A joint seen at visibility under 0.5 counts as missing, and an empty column says why in `flags` ("elbow not seen at contact", "backswing top not in the posed second", ...). Below about 81 fps (a 4K60 clip) `hand_speed_mps` is left out on purpose, flagged "hand speed not measured at this frame rate (too coarse for it)": on aryan's 240 fps swings cut to 60 fps a 60 fps fit was off by a median 23.3% and 21.7% on two sessions, with no steady bias (`python -m measure.check_speed60`, MEASURED). Such a row can still be clean, the watch's `roll_rate_dps` is its swing-speed number, and the model and the coach use the features every row has (`coach/hit_table.py` `LEFT_OUT`). The pose model is `GHOST_POSE_MODEL` or `~/ghost-models/pose_landmarker_heavy.task`; without it every hit says "pose not run". `--no-pose` skips this step, and a sound-only clip (a `.wav`) keeps "body not measured yet".

The contact spot on the floor (`contact_x_m`, `contact_z_m`) and the wall-point numbers are still to come, and they stay empty with a "not measured yet" flag. `--only` prints some clips' rows without writing anything.

## The pilot report: `python -m measure.pilot` (Plan Prompt 7)

```
python -m measure.pilot ask ../data/raw/sessions/2026-12-04-pilot
```

asks the session's questions one at a time (phone spots A and B, hitting spot, taped cross, temperature, hand, which file is which recording) and writes `session.yaml` after every answer, with the `blocks:` and `feeds:` that `measure.build` reads. Each answer is checked as it is given. `--next` prints the next question and `--answer <value>` answers it, so the questions can be asked in a chat one per message. `--redo <key>` asks one again.

```
python -m measure.pilot numbers 2026-12-04-pilot --report ../docs/showcase/pilot-report.md --img ../docs/showcase/img
```

fills every number block in `docs/showcase/pilot-report.md` from `hits.parquet`, `summary.json`, the clips' own sound and frame times, and the hand checks in `data/raw/sessions/2026-12-04-pilot/pilot_eye.yaml`, and writes them all to `pilot_numbers.json` beside the table. Hand-written text outside the blocks is left alone. MOCK input is labelled MOCK everywhere and never written into the real report.

## Per-hit files: tracking overlays and skeletons (`measure/hit_files.py`)

`python -m measure.build` (Plan Prompts 7 and 8) calls these writers once per hit, the overlays from the measuring code's automatic values and before any hand fix; a skeleton is posed around the hit table's contact, a hand-clicked one included (`metadata.src_contact`), because the model re-measures it against the body numbers read at that contact. Both files go in `data/processed/sessions/<session>/`:

- `overlays/<hit_id>.json` (`overlay_record` and `write_overlay`), read by `coach/vision_check.py`. It holds the contact and wall frame numbers, the skeleton, racket line and ball mark in pixels, and the mapped wall point. Pass the two decoded frames and they are saved as `<hit_id>-contact.jpg` and `<hit_id>-wall.jpg` beside it, so the check never has to seek a 240 fps clip by frame number. A point that wasn't found is null.
- `swings/<hit_id>.json` (`swing_record` and `write_swing`), read by `coach/own_swing.py` and the web app. It is a Swing as in `lib/ghost/types.ts`: 0.6 s before contact to 0.4 s after, metres, hip-centred and y up like the pipeline's own swings (MediaPipe's world is y down, so its x and y change sign, and `metadata.coordinateSystem` is `"hip-centred-y-up-metres"`), a lost joint written as `[0, 0, 0]`. Each frame has `clipFrame`, its frame number in the clip, and `px`, the 33 joints in the clip's pixels (null where one wasn't found) when the pixel landmarks are given; `reference/contact_sheet.py` draws its video panels from those two. Frame times are on the phone's audio clock (`frame_times_on_audio_clock(sidecar, video_minus_audio_s)`, from the phone's own frame time stamps), and `contactFrame` is the frame nearest the moment of contact: the hit's `t_contact_s` (when the racket's sound reached the phone) less that sound's travel to the phone, which `metadata` keeps as `sound_travel_s` beside `t_contact_s` and `t_hit_s` (`measure/timing.py`; a reader holding the hit table's `t_contact_s` uses `moment_of_contact`).
- `measure.build` writes `swings/<hit_id>.json` for every hit it posed (not with `--no-pose`, nor `--only` without `--out`), from the frames it posed for the body numbers plus a follow-through: every frame from 150 ms before contact to 100 ms after, every 4th frame outside that, so use each frame's own `t` (`metadata.full_rate_frames` gives the run of consecutive frames around contact). Joints are scaled like the body numbers (`metadata.scale`, `scale_source`), each frame keeps the pose model's `visibility`, and a hand-clicked contact shows as `metadata.src_contact` `"hand"`. A rebuild removes the files an earlier build wrote for hits it no longer has one for (names exactly `<session>-<number>.json`); other files are left alone. For one hit outside a session build (the capture route): `measure_take(..., skeletons=True)`, then `build.skeleton_record(session, row, row.pop("_skeleton"))` once the row has its `hit_id`, then `hit_files.write_swing`.

```
python -m measure.hit_files check 2026-12-05-data1
```

reads every file back the way the coach does (through `vision_check.load_overlay` and `own_swing.align` when there is a `hits.parquet`), checks each skeleton's contact against `t_contact_s`, and lists hits with no file. It exits 1 when a file has a problem.

## The bench: what do the watch and the phone really give? (Plan Prompt 2)

```
python ../scripts/bench_report.py ../data/raw/bench --distance-m 1.5 [--light-hz 100]
```

It reads every clip and Sensor Logger export in the folder and writes `docs/showcase/bench-report.md`, with its plots in `docs/showcase/img/bench-*.png`. It never writes into `data/`, and MOCK input makes the whole report MOCK. It ends with the yes or no lines: watch sample rate, whether the turn rate flat-tops in fast swings, original 240 fps, real-time 48 kHz sound, how well the claps line up, the GhostCapture check, the attitude lag and the shutter readout.

- `wrist/watch_export.py`: reads a Sensor Logger export in the watch layout (one `WristMotion.csv`, or split `WatchAccelerometer` / `WatchGyroscope` / `WatchOrientation` files, columns with or without a `wristMotion_` prefix). Acceleration units come from the gravity columns' length (about 1 is g, about 9.8 is m/s²). `wrist.load.load_recording` reads the watch when an export holds both, unless `device="phone"`. `python -m wrist.watch_export <exports...>` prints what the measuring step will read from each export: watch or phone, rate, clock times, units and gaps (stretches with no samples, which the hit table never quotes from).
- `wrist/stream_lag.py` (audit H4): how far the watch's attitude lags its turn rate, from the fast swings.
- `capture/readout.py` (audit M10): the camera's rolling-shutter readout from a clip of a flickering light (`python -m capture.readout <clip> --light-hz 100`). `row_delay_s` turns a spot's height in the frame into its delay.

## Left-handed reference players (a bonus)

A left-hander's forehand drive goes down the other wall, filmed from the same fixed phone. `reference/` puts their swings, balls and hit rows into right-hand space, so they overlay yours. Nothing in the right-hand path imports it, and a right-hander's data comes back from it unchanged. The one exception is the measuring step, which reads the hand rules (`reference.hands` and `reference.watch`) from inside its functions to measure a left-hander's blocks with the left-hander's geometry and watch wear.

On the day:

- Film them in your own session, in blocks named `REF-L1`, `REF-L2` and so on, and name those blocks in session.yaml:

```
hand: right          # you
hands:
  REF-L1: left
  REF-L2: left
watch:
  crown: right       # the Watch app's Digital Crown setting: leave it as it is
```

- Give their rows their own `player_id` (a short id, never a name). The loaders keep one player's rows, so their swings never enter your range, folds or notebook.
- Move the watch to their left wrist without changing anything in the Watch app. Strap it so the crown points to their hand, and the face still reads the right way up. Forearm roll then keeps its sign (`reference/watch.py`). A watch set to crown "left" is refused until someone checks its sign.
- Run the pipeline on their clips with `--hand L`, so it doesn't have to guess.
- From spot A (back wall centre) a left-hander looks like a mirrored right-hander. Spot B (the back corner on your hitting side) sees them from their backhand side, so their hitting arm can be hidden behind their body.

Afterwards:

```
python -m reference.mirror ../data/processed/<session>/<swing>.json --out ../data/processed/<session>/mirrored
```

writes a right-hand copy of each left-handed swing for the 3D view, with an id ending in `-mirrored` and the label MIRRORED. In code:

- `reference.hands.geometry_for(geo, hand)`: the geometry a block is measured with. The phone and the taped cross stay put, and the hitting spot and the target move to the left-hander's forehand side. Speeds are solved in the real court, and only results are mirrored.
- `reference.mirror.right_hand_row(row, hand)`: changes the sign of `launch_dir_deg` and `heading_change_deg` and keeps every other column. `MIRROR_RULES` gives the reason for each column.
- `reference.mirror.mirror_ball_path(path)`: a predicted ball path across the court's centre line, with its left and right wall bounces renamed.
- `reference.watch.pronation_sign(wrist, crown)`: what to multiply the watch's turn about its x axis by, so that pronation counts as +.

## The reference template and comparison (Prompt 14)

A reference player hits in blocks named `REF-1`, `REF-2` (`REF-L1` for a left-hander) in your session, with their own `player_id`. Their rows go into the same hit table and never into yours. `reference/` builds what their clean hits look like and lays yours beside it. Every number comes from the measuring code that already exists; reference numbers are MEASURED and shown as REFERENCE. With no session on file, the MOCK reference set in `reference/tests/fixtures/` stands in.

After a session with reference blocks (Prompt 15):

```
python -m reference.template 2026-12-05-data1
```
```
python ../scripts/virtual_watch_check.py 2026-12-05-data1 --block Normal --n 10
```
```
python -m reference.speed_split 2026-12-05-data1 --you-block Normal --write
```

- `reference.template` writes `data/processed/sessions/<session>/reference/template-<player>.json`: for each feature the median and the 10th to 90th percentile band, and the reference skeleton in phase time. It refuses fewer than 15 clean reference hits; `--min N` lowers that and the template records the override. Add `--player ID` when the session has two reference players.
- `scripts/virtual_watch_check.py` works out what a watch on each hit's skeleton would have read and checks it against the real watch on the phone's clock. It writes `c3.virtual_watch` to `docs/showcase/results.json`: the median correlation, the median peak-time difference and the number of hits. Below a median correlation of 0.7 the comparison marks the video's arm angles not trusted. It needs each hit's skeleton in `data/processed/sessions/<session>/swings/<hit_id>.json` and its clip's `sync.json` in `.../sync/`.
- `reference.speed_split` splits ln(mean ball speed, reference over you) into ln(mean peak forearm turn rate) and the rest, each with an 80% range, leaving out flat-topped watch readings and counting them. `--write` sets `reference.speed_split` in results.json, real data only.

In code:

- `reference.rows.exclude_reference(table)`: a hit table without the reference rows, as the same kind of table (pandas, pyarrow or a list of rows). Anything that reads `hits.parquet` without `coach.hits.load_table` must call it first.
- `reference.normalise.normalise(swing, hand=, t_contact_s=)`: right-handed, the court's axes, the mid-hip at the origin, time zero at the hit's sound (`contact_rule="peak_speed"` beside PRO SHAPE), and phase time through PRO SHAPE's marks (top 0, forward 1, contact 2, finish 3).
- `reference.compare.compare(you_rows, template, feature=None)`: your median, the reference median and band, the difference with an 80% range and whether it is clear of zero, or CANNOT MEASURE with the reason. `toward_reference(fix, you_rows, template)` says whether a fix moves you toward the band; it is shown only and never changes which fix is picked.
- `reference.template.template_swing(template, your_swing)`: the reference drawn with your bone lengths at each of your frames' phase times, labelled REFERENCE.

### The coach's reference tools and watch-both (Prompt 14, part 2)

The coach agent gets five more tools when a reference template is on file (`coach/reference_tools.py`, the only module outside `reference/` that imports it apart from the measuring step's hand rules, and itself imported only when the tools are on):

- `list_references()`: whose clean hits the template holds, from which session and date.
- `compare_to_reference(hit_ids, feature=None)`: `reference.compare` for these hits, every number with its unit, label and direction word, so the number checker can vouch for a quote.
- `get_contact_sheet(hit_id, ref_hit_id=None)`: the player's hit at five phases (backswing, top, forward, contact, finish; orange) above the reference hit whose launch speed is nearest the reference median (violet), sent to Claude as an image block. The only words on it are the phase names. A panel shows the video frame when the swing file's frames carry `px` (33 MediaPipe joints as [x, y] pixels) and `clipFrame` and the clip is on disk; otherwise the skeleton alone, drawn as the phone sees it. Sheets are saved in `data/processed/sessions/<session>/reference/sheets/` (MOCK: `data/processed/mock/reference/sheets/`), git-ignored.
- `zoom(sheet_id, panel, box=None)`: one panel enlarged up to 2x.
- `check_difference(feature, phase, direction, against="reference", hit_ids=None)`: a difference Claude saw, measured on the same hits: SUPPORTED when the difference's whole 80% range is on the side claimed, NOT SUPPORTED when it includes zero or goes the other way, CANNOT MEASURE when the code has no trusted number for it at that phase (`reference/difference.py`). Directions: more, less, earlier, later, more_open, more_closed, further_forward, further_back.

Each `find_smallest_fix` candidate then carries `toward_reference` (toward, away or neither), added after the pick is made: it never changes which fix is picked, in a blind trial or out of one. With PRO SHAPE's template on file (`data/processed/pro_shape/pro_template.json`; since 3 Dec the hand-checked one, whose results carry `status`, the words to show with it), its three tools come too; their group is the player's "compare me with" setting (`pro_group` on `/agent/turn`), and `compare_to_pro_shape` takes a hit id, never a file path. `check_difference(..., against="pro")` compares a posture feature with the pros' 10-90% range and answers CANNOT MEASURE for one the template can't measure (shown as not measured).

`GHOST_REFERENCE=0` turns the tools off. On the MOCK table they are off in the coaching chat unless `GHOST_REFERENCE=1`. `GHOST_REFERENCE_SESSION` and `GHOST_REFERENCE_PLAYER` pick the reference; otherwise the newest session with a template.

Watch-both (`coach/watch_both.py`) is one look per conversation: Claude gets the contact sheet, names at most three differences as `check_difference` calls, explains only the SUPPORTED ones and ends with one cue of at most twelve words with no numbers (none when nothing was supported). Every sentence passes the number checker first. Each look is logged to `watch_both.jsonl` in the session's folder and recorded in `public/agent-runs/watch-both/`, apart from the coaching runs C5 scores.

```
python -m coach.watch_both run <hit_id>
```
```
python -m coach.watch_both tally --write
```

The tally counts only live looks at real hits and writes `c5.vision` to results.json (`scripts/agent_eval.py` keeps it when it rewrites `c5`). The routes: `POST /agent/watch_both` (`{"hit_id": "...", "hit_ids": [...], "ref_hit_id": null, "pro_group": "all"}`, a text/event-stream like `/agent/turn`) and `GET /agent/reference/sheets/<sheet_id>` (the sheet's PNG).

### In the Ghost page (Prompt 14, part 3)

Three more routes on the local service, for `/ghost` (through `app/api/[...path]`):

- `GET /reference/swing/<id>`: the reference drawn beside a swing in the catalogue (`coach.reference_tools.reference_swing_for`): `{"label": "REFERENCE", "shown_as": "REFERENCE · MEASURED" or "REFERENCE · MOCK", "player_id", "session", "clean_hits", "held_frames", "swing": {...}}`, the swing in that file's own axes with its frames' times. 404 with the reason when no template is on file (the MOCK set only with `GHOST_REFERENCE=1`) or `GHOST_REFERENCE=0`; 422 for a swing labelled a backhand.
- `GET /pro_shape/<id>?group=all|men|women`: PRO SHAPE's pose at each phase mark on that swing (`proshape.overlay.overlay`), placed on the swing's hips at the mark's frame, with `group_note` when the group fell back to all pros, and the template's sources (https links only). It uses `data/processed/pro_shape/pro_template.json`, or without it a `compare.json` made for that swing. It carries the template's `status` ("hand-checked, 32 pro swings, not independently validated", or null), which the page shows under the PRO SHAPE key. The swing file can be y down or y up (the pipeline's): PRO SHAPE reads it the right way up and the pose comes back in the file's own axes. 404 without either, or when the pose doesn't stand the way the player stands (upside down, or facing the other way: a `compare.json` made from another copy of the swing); 422 for a backhand or a group that isn't all, men or women.
- `GET /agent/hits`: the player's hits for the page's pickers: `hit_id`, `block` and `clean`, never a measurement and never a reference row.

The show tool's front-wall panel also carries the reference's clean hits (`display.wall.reference`: their measured wall points, from the forehand side wall) when the reference tools are on.

### The what-if slider (`model/whatif.py`)

Two read-only routes for the slider beside the front wall on `/ghost` (through `app/api/[...path]`). They never log a prediction, never write the trial log and never change the fix finder's search or its pick.

- `GET /whatif/options` (`?block=<name>` or `?hit_id=<id>&hit_id=<id>`, else the table's last block): the hits the slider works on and, for every fix, its column, the room left inside the player's own range, or why it can't be explored.
- `POST /whatif` with `{"fix": "...", "share": 0.5}` (a share of that room, above 0 and at most 1) or `{"fix": "...", "size": 4.0}` (the column change), plus `"block"` or `"hit_ids"`: the hits' MEASURED mean wall point (MOCK on the MOCK table), the PREDICTED point after the fix, its range (10th, 50th and 90th percentile), the gain in cm with the finder's own range (learned: the same percentiles; RULES: the lowest of its three mean gains, the median and the 90th percentile, as `coach/rules_fix.py` judges a change), and `basis`: `learned`, or `RULES, not learned`, decided as the coach decides it (`model/agent.py`). The numbers come from the finder's own functions (`model/fix.py`, `coach/rules_fix.py`), so they equal what the finder computes for that fix at that size; `model/tests/test_whatif.py` checks it.

Refusals come back as `{"detail": {"refused": true, "kind", "why"}}`: 403 for a blind or trial session, 404 for hits that aren't in the table, 422 for a fix with no room or a size outside the player's own range (nothing is extrapolated).
