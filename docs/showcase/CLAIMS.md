# Claims

Six claims, each one a number a script prints into `docs/showcase/results.json`. Targets were set on 29 Nov 2026, before any showcase data existed. None of them is a result yet. A miss is reported as a miss.

Every claim is about one player's self-fed forehand straight drives, on one court. The model never sees a rally ball (audit L2).

## C1 The ghost was right

- The test: 20 blind trials of self-fed straight drives on court on Wed 9 Dec. There are four each of late contact, early contact, open face, closed face and "play normally", in a random order the agent never sees. The four "play normally" trials are the no-fault controls. The order is drawn before the trial day, and its commitment hash is committed to git before the data day (`docs/showcase/TRIAL_RULES.md`). In each trial I hit 5 balls with the secret condition. The agent then names one fix and logs its prediction, or declines, and I hit 5 more.
- Main result: named the injected fault. On a fault trial the agent is right when the fix it logs is one of that fault's fixes in the map written before the trials (`services/coach/trial_design.py`):
  - late contact: `contact_forward`
  - early contact: `contact_back`
  - open face: `close_face`
  - closed face: `open_face` or `firm_wrist`
- Target: 8 or more of the 16 fault trials. Picking at random names the fault 1 time in 4, and reaches 8 of 16 only 2.7% of the time.
- A decline on a fault trial counts as a miss, and so does a trial I played that has no answer. A trial gets one answer: its first prediction or decline in the trial log is the one scored, and the coach can't log a second.
- On the retest I keep doing the injected fault and change only what the cue says. Then the measured change is the cue's effect, not my return to normal.
- Reported beside the main result, never instead of it:
  - Miss shrank: fault trials where the agent named a fix and my 5 retest balls missed by less on average than the 5 before. With the fault kept, a cue that does nothing manages this half the time, so the bar is 12 of 16. Declines count as misses.
  - Error: the mean absolute error of the predicted change in miss distance, in cm. It sits next to the naive guess "the miss returns to my usual swing's average". Both guesses are written in the trial log before the retest, and the error is claimed only if it beats the naive guess. Speed is scored in km/h only if the model predicts it, and RULES predicts no change in speed.
  - Play normally: declining is the right answer, and a fix offered there is a false alarm.
- All trials come first. Results on compliant trials only (my retest swing moved toward the ghost) come second, because they are picked after the result is known.
- All 20 trials are run unless time runs out. They are never stopped early because the count looks good. If fewer are run, the bar is the one in this table for the number of fault trials played: the fewest right answers chance reaches less than 5% of the time.

| Fault trials played | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| Named the fault (chance 1 in 4) | 5 | 5 | 6 | 6 | 7 | 7 | 7 | 8 | 8 |
| Miss shrank (chance 1 in 2) | 7 | 8 | 9 | 9 | 10 | 10 | 11 | 12 | 12 |

- If no learned model passes the gate on the held-out day (C4) by Sun 6 Dec 21:30, the trials still run, on RULES, and C1 is labelled "RULES baseline". The video then leads with C2, C3 and C5 (audit H8). A learned fallback, such as the nearest of my own swings, replaces RULES only if it passes the same held-out test. The gate (fixed on 3 Dec 2026, before any counted data): wall height and wall sideways are tested separately, each must beat predict-the-average with shuffle p < 0.025, both must pass, and only unseen real swings count (`TRIAL_RULES.md`).
- Changed on 2 Dec 2026, before any trial (audit C2). The old target was "predicted direction correct in 14 of 20". A coach that does nothing useful could pass it: every logged prediction says the miss will shrink, and the miss shrinks whenever I stop doing the fault. 14 of 20 also happens by luck 5.8% of the time.
- Changed on 3 Dec 2026, before any counted data: two of the RULES coach's own rules, which decide the answer C1 scores when the coach is on RULES. The exact rules are in `TRIAL_RULES.md` ("Two RULES rules changed on 3 Dec") and `services/coach/rules_fix.py`.
  - The low end of a predicted gain. RULES predicts each change three times: with its model's slope, and with the slope at each end of its range. The low end is now the lowest of the three mean gains over my baseline balls, and never above the middle gain. It was the 10th percentile of every single ball's gain. A change is backed only when its low end beats what a 5-ball retest can tell from the scatter of the balls. One ball's gain strays with that ball's own scatter, so the old low end counted the scatter twice, and the coach would decline on a fault trial whose mean gain the retest could see. A decline on a fault trial is a miss.
  - Two changes with the same predicted gain. When two backed changes have the same low end to 0.1 cm, the one whose own body number sits further from my usual swing now goes first. Before, the order the rules are written in decided, and the shoulder turn is written before the contact point. The aim rule sizes a shoulder change and a contact change to cancel the same aim error, so the two always tied, and a late or early contact could be answered with a shoulder fix, which names no fault in the map above.
  - What it costs: the new low end backs more changes, on the play-normally trials too. A fix offered there is still a false alarm, reported beside the main result.
- Beside C1: eyes against instruments. Added on 3 Dec 2026, before any trial, as a control for "code measures, Claude decides". `scripts/vision_eval.py` asks Claude to name each trial's instruction from contact sheets alone, with no numbers. On the fault trials C1 counts, the eyes are right when that answer is the trial's own condition; "play normally", a refusal and no answer are misses, the way a decline is a miss for the coach. The eyes are held to C1's own bar, 8 of 16. They pick from five answers, so an even guess is right 1 time in 5 and a guess that never says "play normally" 1 time in 4; the bar uses 1 in 4, the harder of the two, and the chance of guessing as well is reported at both. The two counts go side by side as `eyes_vs_instruments` in `results.json`, with the paired table (both right, only the instruments, only the eyes, both wrong) and an exact two-sided McNemar p. It is reported beside C1, never instead of it. The honest reading: if the eyes reach the bar too, Ghost says the eyes alone named the fault. The exact scoring is in `TRIAL_RULES.md` and `services/coach/eyes_score.py`.
- Script: `scripts/trial_report.py`, with the rules in `services/coach/trial_score.py`. It checks the trial log's chain, reads the secret order and `data/processed/trials/predictions.jsonl`, counts every trial with balls in the hit table, and writes `c1` in `results.json`. Prompt 12 adds the scatter and the intervals.
- Result: not measured yet

## C2 Measured, not assumed

- Target: ball speed and wall point come from each self-fed straight drive's own sound and video. Sound and video flight times agree within one frame (4.2 ms at 240 fps). A taped cross on the front wall maps within 5 cm. Speed uncertainty under 5%.
- Script: `services/acoustic` (`python -m acoustic.run`, Prompt 3) for flight time and speed, then the pilot report and `python -m measure.build` (Prompts 7 and 8) for the video check and wall mapping. Writes `c2` in `results.json`.
- Assumed against measured: two of the hackathon's numbers are still assumed, a forehand's 12 degree launch angle (`services/physics/compare.py`) and the RULES height model's slope, each degree the forearm rolls over at contact lowers the launch 0.3 degrees (`services/coach/rules_fix.py`). `scripts/physics_check.py` sets my clean drives beside both and writes `physics_check` in `results.json`. Both are reported only. Changed later on 3 Dec 2026, before any counted data: a rule fixed earlier that day let the fitted slope replace -0.3 at Sunday's lock, and it is dropped. The script fits the slope of launch angle on forearm roll within blocks, on the data days (Sat 5 and Sun 6 Dec) only, never trial data, with an 80% interval from a block bootstrap (10,000 draws, seed 20261206), and reports it only with 60 or more clean drives in 6 or more blocks. It says whether that interval includes -0.3, is wholly steeper, is wholly shallower, reaches zero, or has the other sign. The RULES height model keeps -0.3, varied by half either way, through the blind trials whatever the fit says, for two reasons. Noise in the watch's roll pulls a fitted slope towards zero by an amount this data can't measure. And the fit is how launch and roll move together from one hit to the next, which is not what a deliberate change in roll does. Measured data can replace RULES only through the model gate (C4), which has a held-out test. The launch angle is reported only: the showcase coach flies every hit from its own measured launch angle, and the 12 degrees stays where it is, in the /ghost page's demo comparison and as C4's hackathon-physics comparator.
- Result: not measured yet

## C3 Three sensors, one moment

- Target: watch-to-phone timing error of 3 ms or less. Prediction error shown with and without the watch.
- Script: `services/sync` with `scripts/sync_report.py` (Prompt 4) for the timing error: the rms and worst gap between the watch's knocks and the phone's sounds over the bench test's ten claps, written as `c3.sync_rms_ms_bench`. `services/model` ablation (Prompt 10) gives the with/without number. Both write into `c3` in `results.json`.
- Result: not measured yet

## C4 It learned from my swings

- Target: train on Saturday 5 Dec's self-fed straight drives, test on Sunday 6 Dec's. Beats predict-the-average and the hackathon's assumed physics on the held-out day. 80% ranges hold about 80% of real results.
- Beating predict-the-average counts for an outcome only when its held-out error is lower and the 1,000-shuffle test gives p < 0.025, each outcome on its own. The held-out rows are unseen real swings: Sunday's MEASURED drives, which the stored model never trained on. Leave one block out on Saturday is reported too, but it is not the C4 test. Changed on 3 Dec 2026, before any counted data: the code's shuffle bar was p < 0.05 (`TRIAL_RULES.md`).
- Script: `services/model` with `scripts/model_report.py` (Prompt 10). Writes `c4` in `results.json`.
- Result: not measured yet

## C5 Claude runs the session

- Target: over 20 or more recorded agent turns, a hand check of 50 shown sentences with numbers finds no wrong number (one no tool gave that turn, or the right number in another unit, with the wrong sign or direction, or used for the wrong thing). The first-draft catch rate, how often the number checker sent Claude's first draft back, is reported with it. The agent says it has no fix it can back unless a change's predicted gain is one a 5-ball retest could see. Under RULES that means the low end of the gain, the lowest of its three mean gains, beats the retest's noise (changed on 3 Dec 2026, before any counted data: C1 and `TRIAL_RULES.md`).
- Changed on 2 Dec 2026, before any recorded turn: the old target, 0 unsourced numbers shown, could not fail, because the live checker never shows a number it can't match (audit H6).
- Script: `scripts/agent_eval.py` (Prompt 9). Writes `c5` in `results.json`. It scores each recorded turn from the recording alone, counts only turns that went to the real API on a real hit table (not the MOCK table, not the tests' stub), and writes the 50 sentences to `data/processed/agent-eval/blind_check.csv` for the hand check.
- Result: not measured yet

## C6 It works every time

- Target: 36 of 40 consecutive real session clips or better complete within 60 s of the phone stopping the recording, failures included. Plain complete, at any time, is reported beside it. A clip is complete when every stage ran, it gave at least one hit row, every row has its contact, wall and body numbers (plus its watch numbers when session.yaml has a `watch:` entry), and its row count equals the hits played, a count a person gives with the upload or in session.yaml's `played:`. A clip with no count is not complete. The hackathon live test on 15 Nov was 18 of 43.
- Changed on 3 Dec 2026, before any counted clip: the old target counted a clip as complete when no stage failed and timing was only reported beside it, so a clip could count with hits missing their wall point or some of their body numbers, or with hits dropped or added. Log lines written before this change (`ghost-reliability/1`) can't show each hit's numbers, so they are left out of the count. Until the wall point from video is switched on (`wall_points: auto` in session.yaml, after the pilot check), no clip can be complete.
- Script: `scripts/reliability_count.py` (updated in Prompt 11, and for the complete-clip rule on 3 Dec), reading `data/processed/reliability.jsonl` and each session's session.yaml for `played:`. Which numbers each hit needs is in `services/measure/coverage.py`. Writes `c6` in `results.json`.
- Result: not measured yet
