# Ghost showcase brief

Submission: Thu 10 Dec 2026, 20:00 London time. The plan with dates and gates is "Ghost showcase plan v3" (1 Dec 2026).

## What Ghost is now

Ghost shows you a squash swing you haven't played yet, then checks on court that it was right.

- One iPhone films at 240 fps with 48 kHz sound.
- One Apple Watch Series 4 on the racket wrist records about 100 samples a second of motion (watchOS 10.6.2; the 800 Hz mode needs Series 8 or later, so it is not available).
- Code measures the swing and the real ball.
- A model trained on the player's own hits predicts what a change would do.
- A Claude agent with tools picks the smallest fix, shows it as the ghost, and logs its prediction. The next swing tests it.

## Scope

Forehand straight drive only. One player. One court.

## Claims and targets

These are targets set before the data exists, not results. A miss is reported as a miss. The status of each claim is in `CLAIMS.md`, and every number lives in `results.json`.

- **C1 The ghost was right.** 20 blind trials on court, four each of late contact, early contact, open face, closed face and play normally. The agent names the injected fault in 8 or more of the 16 fault trials (picking at random gets there 2.7% of the time), and a decline counts as a miss. The miss-shrank count and the mean absolute error against the naive guess are reported beside it, never instead of it.
- **C2 Measured, not assumed.** Ball speed and wall point come from each hit's own sound and video. Sound and video flight times agree within one frame. A taped cross on the wall maps within 5 cm. Speed uncertainty under 5%.
- **C3 Three sensors, one moment.** Watch-to-phone timing error of 3 ms or less, and prediction error shown with and without the watch.
- **C4 It learned from my swings.** Train on Sat 5 Dec, test on Sun 6 Dec. Beats predict-the-average and the hackathon's assumed physics. 80% ranges cover about 80%.
- **C5 Claude runs the session.** Over 20 or more recorded agent turns, a hand check of 50 shown sentences with numbers finds no wrong number, reported with how often the number checker sent the first draft back. The agent declines unless a 5-ball retest could see the predicted gain.
- **C6 It works every time.** 36 of 40 consecutive clips complete within 60 s of the phone stopping the recording, or better, failures included. Plain "complete" is reported beside it (the hackathon live test was 18 of 43).

## Data layout (all git-ignored)

```
data/raw/bench/                               bench tests
data/raw/audio/                               old hackathon audio
data/raw/sessions/<date>-<role>/session.yaml  court facts for that session
data/raw/sessions/<date>-<role>/phone/        .mov files and their .json sidecars
data/raw/sessions/<date>-<role>/watch/        watch exports
data/processed/sessions/<date>-<role>/hits.parquet
data/processed/sessions/<date>-<role>/summary.json  what measure.build found: hits, clean hits, top reasons
data/processed/sessions/<date>-<role>/overlays/  each hit's tracking overlay (measure/hit_files.py)
data/processed/sessions/<date>-<role>/swings/    each hit's skeleton (measure/hit_files.py)
```

`<date>` is a real date, `YYYY-MM-DD`. `<role>` is `pilot`, `data` or `trial`, and it may be followed by up to two digits and then one short lowercase suffix after a hyphen: `2026-12-03-pilot`, `2026-12-05-data1`, `2026-12-06-data2`, `2026-12-09-trial`, `2026-12-03-pilot-home`. The exact rule is in `services/measure/session_name.py`. The capture route, `measure.pilot ask`, `scripts/rehearsal_report.py --init` and a real `scripts/blind_trial.py` run (role `trial`) refuse a name that breaks it and say what to name the folder; `measure.build` still measures an older folder named otherwise and warns about it in its summary and in `summary.json`.

If the GhostCapture watch app won't install, Sensor Logger records the wrist: its exports go in `watch/` unchanged, and `pilot-sensor-logger.md` has the steps and an on-court checklist.

One session folder holds the day's recordings, mine and any reference player's. A reference player's blocks are filmed into my folder (REF-1, REF-2, and REF-L1, REF-L2 for a left-hander), never into a folder of their own: the coach loads the alphabetically last processed session that has a `hits.parquet` (`services/coach/hits.newest_session`, unless `GHOST_SESSION` names one), so a folder of their own could take the place of mine. In session.yaml, `hand` (`right` or `left`) is mine, `hands:` names the blocks or clips hit with the other hand, the way `feeds:` names one block's feed, and `watch: {crown: right}` is the Watch app's Digital Crown setting. Only `services/reference/` reads `hands:` and `watch:`; `services/acoustic/geometry.py` ignores both. The left-hander's steps for the day are in `services/README.md`.

session.yaml's `played:` maps a block or clip to the hits played in it, matched the way `feeds:` and `hands:` are, for example `played: {B01: 12}`. It is a count a person gives, a whole number from 1 to 500, and it may be added after the upload, because `scripts/reliability_count.py` reads it when it counts. Claim C6 counts a clip as complete only when its row count equals that count (`services/measure/coverage.py`). With "Send to Mac after Stop" on, the phone asks for the count after Stop and sends it as the upload's `played` query parameter, which comes first. With "Send without a count", or from the Upload to Mac button, no count is sent, and for C6 the count goes here.

## Hit table contract

`hits.parquet` has one row per hit. The measuring code writes these columns, and the model, the agent and the web page read them. A column that cannot be measured stays in the table, empty, with its flag saying why. Changing a column means changing this list in the same pull request.

| Group | Columns |
|---|---|
| identity | `hit_id`, `session`, `player_id`, `block`, `hit_no`, `event`, `clip`, `contact_frame` |
| recording | `fps_real`, `cam_spot`, `feed`, `scale_source`, `minutes_since_warmup` |
| timing | `t_contact_s`, `t_wall_s`, `flight_time_s` |
| ball | `speed_launch_mps`, `speed_launch_unc_mps`, `speed_wall_mps`, `wall_x_m` (from the side wall on my forehand side), `wall_y_m` (above the floor), `wall_unc_m`, `miss_m`, `launch_elev_deg`, `launch_dir_deg` |
| body at contact | `elbow_deg`, `shoulder_turn_deg`, `stance_deg`, `hand_vs_front_foot_m`, `hand_speed_mps`, `contact_height_m`, `contact_x_m` (from the side wall on my forehand side), `contact_z_m` (from the front wall) |
| watch at contact | `forearm_roll_deg`, `roll_rate_dps`, `heading_change_deg`, `peak_rot_dps`, `sync_unc_ms` |
| quality | `src_contact`, `src_wall_time`, `src_wall_point` (each one of `auto`, `hand`, `failed`), `side_wall_first`, and `clean` (true only when everything the model needs is present) |

What some of them mean:

- `player_id` is a short id, never a name (`player1` is me). Every loader keeps one player's rows (`services/coach/hits.py` reads only the session's player and refuses a table with none), so a reference player's swings never enter my range, my test folds or my notebook. A reference player's blocks are named `REF-1`, `REF-L1` and so on, and their rows carry that player's own id. A `REF` block is never `player1`'s, even when a row there says `player1` by mistake. Everything that reads the hit table, Prompt 10's model included, reads it through `hits.load_table`, so none of it trains on or quotes a reference swing.
- `hit_no` counts drives only, in time order. Feeds and other sounds never take a number. `event` is `drive` for a racket hit on a real ball, or `shadow` for a swing with no ball (home rehearsals), timed by the watch or the video.
- `feed` is how the ball reached me for that hit: `tap`, `drop`, or `none` (continuous drives, shadow swings). It comes from session.yaml, one per block.
- `fps_real` is the clip's real capture rate, from its frame timestamps or the GhostCapture sidecar, not the container's nominal rate (an exported slow-motion clip says 30). Frame times come from those timestamps, never from frame number divided by frame rate: one dropped frame would shift every later contact.
- `t_contact_s` and `t_wall_s` are when the racket's sound and the front wall's sound reached the phone, in seconds on the clip's audio clock. The flight time is their gap less the difference in the two sounds' travel to the phone. Each sound was made earlier than the phone heard it, by its travel time: about 15 ms for the racket and 29 ms for the front wall from spot A, 3.5 and 7 frames at 240 fps. So `contact_frame` is the frame at the moment of contact (`t_contact_s` less the racket sound's travel), and the body and watch numbers are read at that moment, not when the sound arrived (`services/measure/timing.py`).
- `cam_spot` is the phone's spot from session.yaml (`A` back wall centre, `B` back corner on my hitting side). Spot B sees a left-handed reference player from their backhand side, so their hitting arm can be hidden behind their body.
- `scale_source` is what set the skeleton's size: `height` (my tape-measured height in session.yaml), `court` (court markings in the frame) or `assumed` (the old guessed 0.5 m torso).
- `minutes_since_warmup` runs from the end of the warm-up to contact, so warm-up and tiredness can be told apart from the block conditions.
- `contact_x_m` and `contact_z_m` place each contact on the floor from video (front foot plus hand), and that hit's speed uses them. The taped hitting spot is only the fallback, and a hit that uses it says so.
- `launch_dir_deg` is the ball's direction across the court as it leaves the racket: 0 is straight at the front wall and + is towards the right wall, whoever hit it (`services/acoustic/flight.py`). A left-hander's drive down their own forehand wall comes out negative.
- `heading_change_deg` is the change in the watch's heading from the top of the backswing to contact. A Series 4 has no compass, so its absolute heading starts from an arbitrary zero in each recording, drifts, and would act as a hidden block label. Its sign: + is anticlockwise seen from above, the way a right-hander's forehand turns, so a left-hander's forehand comes out negative.
- `forearm_roll_deg` is zeroed on the block's calibration pose: forearm level, palm down, held for 2 seconds at the start and at the end of every block. The end pose catches a strap that slipped. A block with no pose leaves it empty. It grows with pronation (the palm turning down, which closes a forehand face) on either wrist, with the crown setting on right. The measuring code takes the wrist from session.yaml (`hand`, or the block's entry in `hands:`) and multiplies the turn about the watch's x axis by `reference.watch.pronation_sign(wrist, crown)`, which refuses a crown-left watch until its sign has been checked on this watch. `services/coach/rules_fix.py` relies on this sign. `roll_rate_dps` is the rate of `forearm_roll_deg` at contact, with the same sign.
- `hand_vs_front_foot_m` is the hitting wrist minus the front ankle at contact, along the floor towards the front wall, in metres, + = in front (`physics.metrics.hand_vs_front_foot`). The front foot is the ankle nearer the front wall; ankles level within 1 cm count as the foot opposite the hitting hand.
- `peak_rot_dps` is a lower bound: at 100 samples a second a short peak can fall between samples.
- The other body numbers come from pose at the frame nearest contact (`services/measure/body.py`, on MediaPipe's world landmarks, so from the camera's view of the player). `elbow_deg` is the inside angle of the hitting elbow, 180 = straight (`physics.metrics.elbow_angle`). `shoulder_turn_deg` is how far the shoulder line turns from the top of the backswing to contact (`physics.metrics.shoulder_coil`), empty when the top is earlier than the posed second. `stance_deg` is the angle between the feet line and the hand's direction at contact, 0 = side-on and 90 = square (`physics.metrics.stance_angle`). `hand_speed_mps` is the hitting wrist's speed relative to the hips, fitted over the frames within 12.5 ms of contact (at least 3 frames: 120 and 240 fps). Below about 81 fps (every 4K60 clip) it is left out: empty, with the flag "hand speed not measured at this frame rate (too coarse for it)", and the clip's summary.json entry says `"hand_speed_left_out": true`. A wider 60 fps fit was tried (#152) and is not a measurement of the same thing: on aryan's own 240 fps swings cut to 60 fps (`python -m measure.check_speed60`, MEASURED) it was off by a median 23.3% (90th percentile 85.2%, mean +12.9%, 128 pairs) on 2026-12-03-pilot-test and 21.7% (68.2%, -2.5%, 70 pairs) on 2026-12-04-pilot, with no steady bias to correct. At 60 fps the swing-speed number is the watch's turn rate at contact (`roll_rate_dps`), which stays required; a row left out for exactly that reason can still be `clean`, and the model, the fix finder and the ghost use the features every row has (`coach/hit_table.py` `LEFT_OUT`), never a filled-in hand speed. `contact_height_m` is the hitting wrist's height above the lowest foot point: the racket isn't tracked, so it is the hand's height, not the ball's.
- `flags` is written by the measuring step beside these columns (`EXTRA_COLUMNS` in `services/coach/hit_table.py`; the loaders don't require it). It says why a hit isn't clean, as short reasons separated by "; ", the same words every time, so a session's summary can count them: "no wall sound", "possible feed", "watch not measured yet".
- `row_source` and `ready_utc` are written beside `flags` too (`EXTRA_COLUMNS`; the loaders accept a table with or without them). `row_source` is `build` for a row `python -m measure.build` wrote, or `live` for a row PUT /capture added as soon as its clip was measured (`services/measure/live_rows.py`). `ready_utc` is when a live row's clip had its rows ready (ISO 8601, UTC), empty for build rows. A clip's live rows replace every row of that clip already in the table, so a clip sent again is never counted twice. A live row's `hit_id` is `<session>-<clip stem>-NNN`, numbered within its clip, and its `hit_no` carries on after the table's highest, so live rows stand in arrival order. A full `measure.build` numbers every hit in time order again and replaces the live rows, and their ids, with build rows.
- `side_wall_first` is true when the ball reached the side wall before the front wall (two impact sounds within about 60 ms after contact, or a track that bends). The hit keeps its front-wall point as the outcome, but is left out of speed and launch-angle solving.
- A left-hander's row mirrored into right-hand space (`services/reference/mirror.py`, for display and comparison) changes the sign of two columns only: `launch_dir_deg` and `heading_change_deg`. `wall_x_m` and `contact_x_m` are already measured from the player's own forehand side wall, `forearm_roll_deg` and `roll_rate_dps` are anatomical, and the rest have no side. A mirrored row is never written to `hits.parquet`.

The same list is in code at `services/coach/hit_table.py` (`HIT_TABLE_COLUMNS`, with the allowed values in `ALLOWED_VALUES`). A test checks that this table and that list agree, and the loader refuses a table with a missing column or a value the contract does not allow.

Which sounds become rows: only racket hits. A tapped feed makes three sounds before the drive: the tap, the fed ball on the front wall and its floor bounce. The sound analysis (`services/acoustic/events.py`) labels the tap `feed` and the other two `wall` and `floor`, and none of them gets a row. They go in their own list (`feeds` in the sound analysis's output) with their numbers, so they can be checked. session.yaml's `feed:` (and `feeds:` for one block or clip) says whether a session is fed by taps, drops or not at all; with `none` no sound is ever a feed. In a tap or drop session, from the sound alone, a racket sound with no wall sound and nothing feeding it (no feed, or no bounce, just before it) is not a hit (`not_fed`): picking the ball up off a wall, a clap. A hit the sound alone flags as a possible feed, or one the watch says had no swing (`not_swinging`), is never `clean`. A sound with the arm still, no wall sound and no swing after it is not a hit at all. Once the clocks are fitted, the measuring step labels the sounds with the watch's turning speed (`label_events(..., watch_turn_dps=turn_dps_at(fit, recording))` from `services/sync/interp.py`). The feed rule only relabels sounds, so it never removes a swing the watch found.

## Conventions

- SI units everywhere. Column names end in their unit (`_s`, `_m`, `_mps`, `_deg`, `_dps`, `_ms`).
- The phone's audio clock is the master clock.
- Court constants come from `services/physics/ball.py`.
- Sound speed is 343 m/s unless `session.yaml` gives a temperature.
- A ball number is MEASURED only when the measurement code produced it for that hit. Simulated numbers are PREDICTED. Made-up numbers are MOCK.
