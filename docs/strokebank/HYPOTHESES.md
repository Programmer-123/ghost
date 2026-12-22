# Coaching hypotheses from open research data

Written by `python -m strokebank.hypotheses`. Do not edit by hand.

**FROM RESEARCH, TO BE TESTED ON COURT.** None of these is advice. Each one is a question for a cued test on Ghost's own consented players. The research data behind them is research use only and never ships; a hypothesis carries words and a direction, never a number fitted to that data. Coaching text is Claude-written.

| Id | For | Change to test | Evidence | fixpolicy today | Status |
|---|---|---|---|---|---|
| H-tennis-backhand-hip_turn_range | beginner | turn your hips more through the stroke | thetis: g +1.35, 3 strokes | no column yet (hip turn) (not in the table) | untested |
| H-tennis-backhand-elbow_angle_at_peak | beginner | keep a little more bend in the hitting elbow through the fastest part | thetis: g -1.08, 3 strokes | arm_shape (style) | untested |
| H-tennis-forehand-arm_reach_at_peak | beginner | keep the racket hand closer to the body through the fastest part | thetis: g -1.00, 2 strokes | arm_shape (style) | untested |
| H-tennis-forehand-wrist_height_at_peak | beginner | let the hand travel higher through the fastest part | thetis: g +0.84, 2 strokes | no column yet (not in the table) | untested |
| H-tennis-backhand-wrist_speed_peak | beginner | swing the hand faster | thetis: g +0.76, 2 strokes | swing_speed (style) | untested |
| H-tennis-serve-trunk_lean_at_peak | beginner | lean the trunk more into the shot | thetis: g +0.75, 2 strokes | no column yet (not in the table) | untested |
| H-tennis-forehand-hip_turn_range | beginner | turn your hips more through the stroke | thetis: g +0.74, 2 strokes | no column yet (hip turn) (not in the table) | untested |
| H-tennis-forehand-wrist_speed_peak | beginner | swing the hand faster | thetis: g +0.73, 2 strokes | swing_speed (style) | untested |
| H-baseball-pitching-elbow_transfer_fp_br | any level | a question for the serve and smash, the closest Ghost strokes to a pitch: does more `elbow_transfer_fp_br` go with a faster pitch_speed_mph? | obp_pitching: rho +0.71 | none (lab mocap, no phone measure yet) (not in the table) | untested |
| H-baseball-pitching-shoulder_transfer_fp_br | any level | a question for the serve and smash, the closest Ghost strokes to a pitch: does more `shoulder_transfer_fp_br` go with a faster pitch_speed_mph? | obp_pitching: rho +0.67 | none (lab mocap, no phone measure yet) (not in the table) | untested |
| H-baseball-pitching-thorax_distal_transfer_fp_br | any level | a question for the serve and smash, the closest Ghost strokes to a pitch: does more `thorax_distal_transfer_fp_br` go with a faster pitch_speed_mph? | obp_pitching: rho +0.65 | none (lab mocap, no phone measure yet) (not in the table) | untested |

## How a hypothesis becomes advice

1. Ghost measures the feature on the phone for that sport (a hit-table column exists).
2. Cued A/B blocks on consented players, order randomised by code, measured ball result.
3. fixpolicy experiment mode scores it against the player's own baseline; a later session confirms.
4. Only then may it enter the fix logic, justified by Ghost's own data, citing the paper as the idea's source.

Style measures stay style: a supported hypothesis adds a cued option for recreational players, it never prescribes toward a population norm.
