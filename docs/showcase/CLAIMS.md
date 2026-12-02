# Claims

Six claims, each one a number a script prints into `docs/showcase/results.json`. Targets were set on 29 Nov 2026, before any showcase data existed. None of them is a result yet. A miss is reported as a miss.

## C1 The ghost was right

- Target: 20 blind trials on court on Wed 9 Dec. Predicted direction correct in 14 of 20 or more. Report the mean absolute error of the predicted change in cm and km/h.
- Script: `scripts/trial_report.py` (Prompt 12), reading `data/processed/trials/predictions.jsonl`. Writes `c1` in `results.json`.
- Result: not measured yet

## C2 Measured, not assumed

- Target: ball speed and wall point come from each hit's own sound and video. Sound and video flight times agree within one frame (4.2 ms at 240 fps). A taped cross on the front wall maps within 5 cm. Speed uncertainty under 5%.
- Script: `services/acoustic` (`python -m acoustic.run`, Prompt 3) for flight time and speed, then the pilot report and `python -m measure.build` (Prompts 7 and 8) for the video check and wall mapping. Writes `c2` in `results.json`.
- Result: not measured yet

## C3 Three sensors, one moment

- Target: watch-to-phone timing error of 3 ms or less. Prediction error shown with and without the watch.
- Script: `services/sync` with `scripts/sync_report.py` (Prompt 4) for the timing error: the rms and worst gap between the watch's knocks and the phone's sounds over the bench test's ten claps, written as `c3.sync_rms_ms_bench`. `services/model` ablation (Prompt 10) gives the with/without number. Both write into `c3` in `results.json`.
- Result: not measured yet

## C4 It learned from my swings

- Target: train on Sat 5 Dec, test on Sun 6 Dec. Beats predict-the-average and the hackathon's assumed physics on the held-out day. 80% ranges hold about 80% of real results.
- Script: `services/model` with `scripts/model_report.py` (Prompt 10). Writes `c4` in `results.json`.
- Result: not measured yet

## C5 Claude runs the session

- Target: 0 unsourced numbers over 20 or more recorded agent turns. The agent says it has no fix it can back when every candidate's range includes no change.
- Script: `scripts/agent_eval.py` (Prompt 9). Writes `c5` in `results.json`. It re-checks each recorded turn from the recording alone, and counts only turns that went to the real API on a real hit table (not the MOCK table, not the tests' stub).
- Result: not measured yet

## C6 It works every time

- Target: 36 of 40 consecutive clips or better, failures included. The hackathon live test on 15 Nov was 18 of 43.
- Script: `scripts/reliability_count.py` (updated in Prompt 11), reading `data/processed/reliability.jsonl`. Writes `c6` in `results.json`.
- Result: not measured yet
