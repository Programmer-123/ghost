# Baseball hitting (Driveline OpenBiomechanics)

Written by `python -m strokebank.obp --discipline hitting`. Do not edit by hand.

**RESEARCH USE ONLY.** Data CC BY-NC-SA 4.0 (Driveline Baseball R&D). Marker motion capture, not phone pose, so these numbers never mix with Ghost's MediaPipe features.

677 swings, 98 athletes (high_school 12, college 74, independent 4, milb 8).
Outcome: `bat_speed_mph_max_x` (mph).

## 1. High school vs pro (MiLB + independent), clear differences

| Feature | High school | Pro | g [95%] | q |
|---|---:|---:|---|---:|
| none clear | 12 athletes | 12 athletes | groups too small to separate | |

Forces, moments and energy flows (names with grf, moment, transfer, generation, absorption) are divided by body mass, so they are per kg. Angle signs follow OBP's own conventions (see its data dictionary).
Hand and arm speeds sit next to bat speed in the chain, so their link to it is partly built in.


## 2. Across athletes: features that go with the outcome (top 15, Spearman)

| Feature | rho | q | athletes |
|---|---:|---:|---:|
| hand_speed_blast_bat_mph_max_x | +0.54 | 0.014 | 98 |
| hand_speed_mag_swing_max_velo_x | +0.44 | 0.014 | 98 |
| hand_speed_mag_max_x | +0.42 | 0.014 | 98 |
| hand_speed_mag_seq_max_x | +0.42 | 0.014 | 98 |
| upper_arm_speed_mag_max_x | +0.34 | 0.041 | 98 |
| upper_arm_speed_mag_seq_max_x | +0.34 | 0.038 | 98 |
| upper_arm_speed_mag_swing_max_velo_x | +0.34 | 0.038 | 98 |
| torso_angular_velocity_seq_max_x | +0.27 | 0.140 | 98 |
| torso_angular_velocity_swing_max_x | +0.27 | 0.122 | 98 |
| attack_angle_contact_x | +0.21 | 0.379 | 98 |
| max_cog_velo_x | +0.18 | 0.671 | 98 |
| torso_swing_max_y | +0.17 | 0.671 | 98 |
| pelvis_angular_velocity_fp_x | +0.17 | 0.671 | 98 |
| torso_angular_velocity_maxhss_x | +0.17 | 0.671 | 98 |
| bat_torso_angle_ds_z | +0.16 | 0.671 | 98 |

## 3. Within an athlete: on their own faster ones (top 15)

Correlation of each feature's deviation from the athlete's own mean with their outcome deviation. This is the closest to a coachable tweak, and still only a correlation.

| Feature | r within | athletes | trials |
|---|---:|---:|---:|
| hand_speed_blast_bat_mph_max_x | +0.47 | 98 | 677 |
| torso_pelvis_swing_max_x | -0.29 | 98 | 677 |
| pelvis_swing_max_z | +0.26 | 98 | 677 |
| torso_pelvis_launchpos_x | -0.25 | 98 | 677 |
| x_factor_fp_z | -0.25 | 98 | 677 |
| torso_pelvis_stride_max_z | -0.25 | 98 | 677 |
| hand_speed_mag_max_x | +0.19 | 98 | 677 |
| hand_speed_mag_seq_max_x | +0.19 | 98 | 677 |
| hand_speed_mag_swing_max_velo_x | +0.18 | 98 | 677 |
| attack_angle_contact_x | +0.17 | 98 | 677 |
| torso_angle_fp_x | +0.15 | 98 | 677 |
| torso_launchpos_x | -0.15 | 98 | 677 |
| rear_shoulder_stride_max_y | +0.14 | 98 | 677 |
| max_cog_velo_x | +0.14 | 98 | 677 |
| lead_knee_launchpos_x | +0.13 | 98 | 677 |
