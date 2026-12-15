# Baseball pitching (Driveline OpenBiomechanics)

Written by `python -m strokebank.obp --discipline pitching`. Do not edit by hand.

**RESEARCH USE ONLY.** Data CC BY-NC-SA 4.0 (Driveline Baseball R&D). Marker motion capture, not phone pose, so these numbers never mix with Ghost's MediaPipe features.

411 fastballs, 100 athletes (high_school 7, college 75, independent 12, milb 6).
Outcome: `pitch_speed_mph` (mph).

## 1. High school vs pro (MiLB + independent), clear differences

| Feature | High school | Pro | g [95%] | q |
|---|---:|---:|---|---:|
| none clear | 7 athletes | 18 athletes | groups too small to separate | |

Forces, moments and energy flows (names with grf, moment, transfer, generation, absorption) are divided by body mass, so they are per kg. Angle signs follow OBP's own conventions (see its data dictionary).


## 2. Across athletes: features that go with the outcome (top 15, Spearman)

| Feature | rho | q | athletes |
|---|---:|---:|---:|
| elbow_transfer_fp_br | +0.71 | 0.008 | 100 |
| shoulder_transfer_fp_br | +0.67 | 0.008 | 100 |
| thorax_distal_transfer_fp_br | +0.65 | 0.008 | 100 |
| shoulder_internal_rotation_moment | +0.45 | 0.008 | 100 |
| elbow_varus_moment | +0.40 | 0.008 | 100 |
| shoulder_horizontal_abduction_fp | +0.35 | 0.013 | 100 |
| shoulder_generation_fp_br | +0.33 | 0.016 | 100 |
| rotation_hip_shoulder_separation_fp | +0.32 | 0.017 | 100 |
| lead_grf_mag_max | +0.31 | 0.017 | 100 |
| max_shoulder_horizontal_abduction | +0.30 | 0.028 | 100 |
| max_rotation_hip_shoulder_separation | +0.29 | 0.021 | 100 |
| lead_grf_z_max | +0.29 | 0.021 | 100 |
| max_shoulder_external_rotation | +0.29 | 0.035 | 100 |
| stride_angle | -0.28 | 0.029 | 100 |
| max_shoulder_internal_rotational_velo | +0.28 | 0.036 | 100 |

## 3. Within an athlete: on their own faster ones (top 15)

Correlation of each feature's deviation from the athlete's own mean with their outcome deviation. This is the closest to a coachable tweak, and still only a correlation.

| Feature | r within | athletes | trials |
|---|---:|---:|---:|
| thorax_distal_transfer_fp_br | +0.24 | 68 | 324 |
| elbow_transfer_fp_br | +0.23 | 68 | 324 |
| shoulder_transfer_fp_br | +0.21 | 68 | 324 |
| elbow_varus_moment | +0.16 | 68 | 324 |
| max_torso_rotational_velo | +0.16 | 68 | 324 |
| glove_shoulder_external_rotation_fp | +0.15 | 68 | 324 |
| shoulder_internal_rotation_moment | +0.14 | 68 | 324 |
| torso_lateral_tilt_mer | +0.12 | 68 | 324 |
| max_elbow_flexion | +0.12 | 68 | 324 |
| elbow_flexion_mer | +0.12 | 68 | 324 |
| max_pelvis_rotational_velo | +0.12 | 68 | 324 |
| glove_shoulder_horizontal_abduction_fp | +0.11 | 68 | 324 |
| glove_shoulder_abduction_fp | -0.11 | 68 | 324 |
| pelvis_anterior_tilt_fp | +0.10 | 68 | 324 |
| elbow_pronation_fp | -0.10 | 68 | 324 |
