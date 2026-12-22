# Stroke bank: expert vs beginner

Written by `python -m strokebank.analysis skill`. Do not edit by hand.

**RESEARCH USE ONLY.** thetis (none stated (README asks for citation only), commercial use NOT allowed)

Rows: 1980 strokes, 1980 usable, 55 people. Unit of comparison: one mean per person.
Peak frame = the hitting wrist's peak speed, a contact proxy (no ball in these clips).

## Tweak candidates

Clear in two or more strokes of a family, same direction (|g| >= 0.5, 95% interval clear of 0, BH q < 0.1).
These separate the groups. They are not yet shown to improve anyone's result.

| Sport | Family | Feature | Direction | Median g | Strokes clear |
|---|---|---|---|---:|---|
| tennis | backhand | hip_turn_range | expert higher | +1.35 | 3/3: backhand_one_hand, backhand_slice, backhand_two_hand |
| tennis | backhand | elbow_angle_at_peak | expert lower | -1.08 | 3/3: backhand_one_hand, backhand_slice, backhand_two_hand |
| tennis | forehand | arm_reach_at_peak | expert lower | -1.00 | 2/3: forehand_flat, forehand_open_stance |
| tennis | forehand | wrist_height_at_peak | expert higher | +0.84 | 2/3: forehand_flat, forehand_open_stance |
| tennis | backhand | wrist_speed_peak | expert higher | +0.76 | 2/3: backhand_one_hand, backhand_slice |
| tennis | serve | trunk_lean_at_peak | expert higher | +0.75 | 2/3: serve_flat, serve_kick |
| tennis | forehand | hip_turn_range | expert higher | +0.74 | 2/3: forehand_flat, forehand_slice |
| tennis | forehand | wrist_speed_peak | expert higher | +0.73 | 2/3: forehand_flat, forehand_open_stance |

## Every clear difference

| Stroke | Feature | beginner | expert | g [95%] | q |
|---|---|---:|---:|---|---:|
| backhand_one_hand | hip_turn_range | 55.5 (n=31) | 96.9 (n=24) | +1.35 [+0.82, +1.98] | 0.008 |
| backhand_one_hand | arm_reach_at_peak | 0.271 (n=31) | 0.22 (n=24) | -1.03 [-1.69, -0.53] | 0.005 |
| backhand_one_hand | knee_flex_at_peak | 39.4 (n=31) | 28.9 (n=24) | -0.87 [-1.48, -0.37] | 0.016 |
| backhand_one_hand | elbow_angle_at_peak | 146 (n=31) | 130 (n=24) | -0.85 [-1.46, -0.30] | 0.020 |
| backhand_one_hand | wrist_height_at_peak | -0.204 (n=31) | -0.136 (n=24) | +0.84 [+0.31, +1.49] | 0.023 |
| backhand_one_hand | wrist_speed_peak | 2.13 (n=31) | 2.6 (n=24) | +0.73 [+0.22, +1.35] | 0.065 |
| backhand_slice | hip_turn_range | 51.4 (n=31) | 89.4 (n=24) | +1.47 [+0.94, +2.19] | 0.005 |
| backhand_slice | elbow_angle_at_peak | 143 (n=31) | 123 (n=24) | -1.31 [-1.96, -0.83] | 0.005 |
| backhand_slice | shoulder_turn_range | 54.3 (n=31) | 82.8 (n=24) | +1.15 [+0.66, +1.74] | 0.005 |
| backhand_slice | wrist_speed_peak | 1.73 (n=31) | 2.16 (n=24) | +0.80 [+0.22, +1.52] | 0.042 |
| backhand_two_hand | hip_turn_range | 78.9 (n=31) | 115 (n=24) | +1.17 [+0.65, +1.78] | 0.005 |
| backhand_two_hand | elbow_angle_at_peak | 128 (n=31) | 103 (n=24) | -1.08 [-1.80, -0.59] | 0.005 |
| backhand_volley | hip_turn_range | 60.2 (n=31) | 83.7 (n=24) | +0.83 [+0.34, +1.48] | 0.015 |
| backhand_volley | shoulder_turn_range | 56 (n=31) | 72.3 (n=24) | +0.67 [+0.15, +1.31] | 0.091 |
| forehand_flat | arm_reach_at_peak | 0.248 (n=31) | 0.208 (n=24) | -0.97 [-1.57, -0.50] | 0.010 |
| forehand_flat | hip_turn_range | 58.2 (n=31) | 83.6 (n=24) | +0.83 [+0.33, +1.32] | 0.027 |
| forehand_flat | wrist_height_at_peak | -0.169 (n=31) | -0.124 (n=24) | +0.72 [+0.23, +1.25] | 0.078 |
| forehand_flat | shoulder_turn_range | 93.7 (n=31) | 124 (n=24) | +0.71 [+0.23, +1.25] | 0.082 |
| forehand_flat | wrist_speed_peak | 2.3 (n=31) | 2.67 (n=24) | +0.65 [+0.15, +1.23] | 0.091 |
| forehand_open_stance | arm_reach_at_peak | 0.25 (n=31) | 0.203 (n=24) | -1.03 [-1.58, -0.56] | 0.005 |
| forehand_open_stance | wrist_height_at_peak | -0.174 (n=31) | -0.11 (n=24) | +0.96 [+0.47, +1.53] | 0.008 |
| forehand_open_stance | wrist_speed_peak | 2.4 (n=31) | 2.85 (n=24) | +0.80 [+0.26, +1.52] | 0.029 |
| forehand_open_stance | stance_width_at_peak | 0.292 (n=31) | 0.346 (n=24) | +0.73 [+0.24, +1.32] | 0.064 |
| forehand_slice | hip_turn_range | 39.9 (n=31) | 49.5 (n=24) | +0.65 [+0.15, +1.24] | 0.099 |
| serve_flat | stance_width_at_peak | 0.306 (n=31) | 0.261 (n=24) | -0.71 [-1.33, -0.19] | 0.065 |
| serve_flat | trunk_lean_at_peak | 13.3 (n=31) | 18.2 (n=24) | +0.68 [+0.16, +1.31] | 0.091 |
| serve_kick | knee_flex_range | 26.2 (n=31) | 39.7 (n=24) | +1.27 [+0.67, +2.12] | 0.005 |
| serve_kick | trunk_lean_at_peak | 12.8 (n=31) | 19.7 (n=24) | +0.83 [+0.32, +1.39] | 0.030 |
| serve_slice | wrist_height_at_peak | -0.0607 (n=31) | -3.16e-06 (n=24) | +1.03 [+0.57, +1.58] | 0.008 |
| serve_slice | sequence_in_order | 0.28 (n=31) | 0.597 (n=24) | +0.91 [+0.35, +1.68] | 0.016 |
| serve_slice | hip_turn_range | 67.2 (n=31) | 83.4 (n=24) | +0.65 [+0.12, +1.27] | 0.091 |
| smash | sequence_in_order | 0.215 (n=31) | 0.472 (n=24) | +0.96 [+0.43, +1.65] | 0.010 |
| smash | stance_width_at_peak | 0.288 (n=31) | 0.247 (n=24) | -0.72 [-1.35, -0.20] | 0.065 |

## Repeatability (peak wrist speed, median spread over own repeats)

| Stroke | beginner CV | expert CV |
|---|---:|---:|
| backhand_one_hand | 0.132 | 0.101 |
| backhand_slice | 0.144 | 0.104 |
| backhand_two_hand | 0.094 | 0.082 |
| forehand_flat | 0.127 | 0.104 |
| forehand_open_stance | 0.086 | 0.074 |
| forehand_slice | 0.148 | 0.091 |
| smash | 0.083 | 0.069 |
| serve_flat | 0.074 | 0.055 |
| serve_kick | 0.101 | 0.104 |
| serve_slice | 0.112 | 0.091 |
| backhand_volley | 0.108 | 0.105 |
| forehand_volley | 0.142 | 0.130 |

168 tests in all; the full table is in skill_compare.json.
