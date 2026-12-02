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

- **C1 The ghost was right.** 20 blind trials on court. Direction correct in 14 or more. Report the mean absolute error.
- **C2 Measured, not assumed.** Ball speed and wall point come from each hit's own sound and video. Sound and video flight times agree within one frame. A taped cross on the wall maps within 5 cm. Speed uncertainty under 5%.
- **C3 Three sensors, one moment.** Watch-to-phone timing error of 3 ms or less, and prediction error shown with and without the watch.
- **C4 It learned from my swings.** Train on Sat 5 Dec, test on Sun 6 Dec. Beats predict-the-average and the hackathon's assumed physics. 80% ranges cover about 80%.
- **C5 Claude runs the session.** 0 unsourced numbers over 20 or more recorded agent turns. The agent declines when the range includes zero.
- **C6 It works every time.** 36 of 40 consecutive clips or better (the hackathon live test was 18 of 43).

## Data layout (all git-ignored)

```
data/raw/bench/                               bench tests
data/raw/audio/                               old hackathon audio
data/raw/sessions/<date>-<name>/session.yaml  court facts for that session
data/raw/sessions/<date>-<name>/phone/        .mov files and their .json sidecars
data/raw/sessions/<date>-<name>/watch/        watch exports
data/processed/sessions/<date>-<name>/hits.parquet
```

`<date>` is `YYYY-MM-DD`, for example `data/raw/sessions/2026-12-03-pilot/`.

## Hit table contract

`hits.parquet` has one row per hit. The measuring code writes these columns, and the model, the agent and the web page read them. A column that cannot be measured stays in the table, empty, with its flag saying why. Changing a column means changing this list in the same pull request.

| Group | Columns |
|---|---|
| identity | `hit_id`, `session`, `block`, `hit_no`, `clip`, `contact_frame` |
| timing | `t_contact_s`, `t_wall_s`, `flight_time_s` |
| ball | `speed_launch_mps`, `speed_launch_unc_mps`, `speed_wall_mps`, `wall_x_m` (from the side wall on my forehand side), `wall_y_m` (above the floor), `wall_unc_m`, `miss_m`, `launch_elev_deg`, `launch_dir_deg` |
| body at contact | `elbow_deg`, `shoulder_turn_deg`, `stance_deg`, `hand_vs_front_foot_m`, `hand_speed_mps`, `contact_height_m` |
| watch at contact | `forearm_roll_deg`, `roll_rate_dps`, `heading_deg`, `peak_rot_dps`, `sync_unc_ms` |
| quality | `src_contact`, `src_wall_time`, `src_wall_point` (each one of `auto`, `hand`, `failed`), and `clean` (true only when everything the model needs is present) |

The same list is in code at `services/coach/hit_table.py` (`HIT_TABLE_COLUMNS`). A test checks that this table and that list agree.

Which sounds become rows: only racket hits. The tap-ups before a drive and the fed ball's bounces are labelled `feed` by the sound analysis (`services/acoustic/events.py`) and get no row. A hit the sound alone flags as a possible feed, or one the watch says had no swing (`not_swinging`), is never `clean`. Once the clocks are fitted, the measuring step labels the sounds with the watch's turning speed (`label_events(..., watch_turn_dps=turn_dps_at(fit, recording))` from `services/sync/interp.py`). The feed rule only relabels sounds, so it never removes a swing the watch found.

## Conventions

- SI units everywhere. Column names end in their unit (`_s`, `_m`, `_mps`, `_deg`, `_dps`, `_ms`).
- The phone's audio clock is the master clock.
- Court constants come from `services/physics/ball.py`.
- Sound speed is 343 m/s unless `session.yaml` gives a temperature.
- A ball number is MEASURED only when the measurement code produced it for that hit. Simulated numbers are PREDICTED. Made-up numbers are MOCK.
