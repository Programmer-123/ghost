# Watch fault check: one practice session

_Written by `scripts/watch_fault_check.py` from the session's clips and Sensor Logger watch exports. Edit the script, not this file._

Session `2026-12-11-data1-ipad` (and `2026-12-11-data1-back`). One player, one practice session, not a blind trial. The player knew which block was which.

## What was measured

The watch export holds only the accelerometer, so the forearm's roll is not measured. Each swing's number is the largest |a| in the 150 ms before each watch impact (accelerometer, not a roll angle). MEASURED.

| Block | Swings | Median | Range | Below the threshold | Threshold set on it |
|---|---|---|---|---|---|
| normal1 | 21 | 31.0 g | 28.3 to 37.7 g | 0 of 21 | yes |
| fault-roll | 17 | 15.4 g | 8.9 to 21.0 g | 17 of 17 | yes |
| normal2 | 14 | 33.9 g | 25.9 to 38.0 g | 0 of 14 | no |

The threshold, 23.2 g, is halfway between the normal1 and fault-roll medians. It was chosen after looking at those two blocks, so their counts are post hoc. Only normal2 tests it.

![Peak wrist acceleration per swing and sync residual per clip](img/watch-fault-check.png)

## Sync

Each watch impact is matched to a sound onset in the clip after the clock fit (`wrist/accel_check.py`, `sync/clocks.py`). Claps are left out of the fit and checked against it afterwards.

| Clip | Block | Pairs | rms | Worst | Drift | Claps (residual) |
|---|---|---|---|---|---|---|
| IMG_5380 | normal1 | 20 | 3.4 ms | 8.0 ms | -20 ppm (± 25) | -5.2 ms at 10.5 s |
| IMG_5381 | fault-roll | 17 | 6.6 ms | 15.6 ms | -45 ppm (± 71) | -11.6 ms at 71.8 s, -12.0 ms at 74.9 s |
| IMG_5382 | normal2 | 14 | 3.4 ms | 7.2 ms | +65 ppm (± 42) | none |
| IMG_2557 | normal1 | 20 | 3.8 ms | 7.9 ms | -17 ppm (± 28) | -2.6 ms at 18.6 s |

The watch samples at 99.4 Hz, so one sample is 10 ms; a residual can't get much below a third of that.

IMG_5380 and IMG_2557 share a watch recording. Lined up by their own sounds they agree to 2.2 ms rms over 20 pairs, and the offset between them differs from the one the two watch fits give by -0.2 ms.

## Limits

- One player, one session, the player knew the blocks. A fault played on purpose may not look like one that turns up by itself.
- The threshold was chosen after looking at the data. Only the block it was not set on tests it.
- Acceleration, not roll: with no gyroscope, the forearm's roll and roll rate are not measured.
- The positions are ESTIMATED (tape uncertainty 0.5 m). They move each clip's sound delay, which shifts all of a clip's pairs together and so never changes a residual.
- The watch's rated range is ±32 g. No axis sits flat at the limit, but a single sample near it can't be ruled clipped; clipping would only lower the normal swings' peaks.
