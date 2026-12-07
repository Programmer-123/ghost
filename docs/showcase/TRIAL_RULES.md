# Trial and claim rules

These rules were fixed on **3 Dec 2026, before any counted data**. aryan approved them at 05:25 London time that day. Each rule says which code carries it out. Where this file and the code disagree, the code is wrong and gets fixed, not this file.

## The trial

Claim C1, "The ghost was right", is tested by 20 blind trials on court on Wed 9 Dec (`services/coach/trial_design.py`).

- There are 20 trials, named T01 to T20 and played in that order (`TRIALS`, `trial_run.TRIAL_IDS`).
- Each trial has one secret condition. There are four trials of each condition (`TRIALS_PER_CONDITION`):
  - late contact;
  - early contact;
  - open face;
  - closed face;
  - play normally.
- The four play-normally trials are the **no-fault controls**. On them, declining to name a fix is the right answer.
- Each trial runs like this (`services/coach/trial_run.py`, driven by `scripts/blind_trial.py run`):
  1. **Instruction.** The trial screen shows the trial and its condition in large type. aryan sets GhostCapture's block to the trial's name (for example T07).
  2. **Baseline.** aryan hits 5 balls with the secret condition (`BASELINE_BALLS`). The routine waits until the hit table has the trial's 5 baseline drives.
  3. **The agent's turn.** The coach gets a new conversation that is blind and pinned to this one trial. It is told only the trial's name and gets the measurements through its tools. It names one fix and logs its prediction, or it declines.
  4. **Cue.** The screen shows the fix in cyan, labelled PREDICTED, and the cue is spoken.
  5. **Retest.** aryan hits 5 more balls (`RETEST_BALLS`). He **keeps the condition** and changes only what the cue says, so the measured change is the cue's effect, not a return to his normal swing. The code picks the retest balls: the next 5 drives with a measured wall point after the last hit that was in the hit table when the prediction was logged (`compare_retest`). After a decline, aryan still hits 5 balls, and they are not scored.
- A trial session is blind (`coach/tools.py`). Its blocks must be named T01 to T99 (or warmup), no text in its hit table may hold a condition word, and a frozen baseline built from other sessions must exist. Otherwise the coach refuses the session before Claude sees it. Every tool result is scanned for the five condition words and withheld if one appears.
- All 20 trials are run unless time runs out. They are never stopped early because the count looks good (`CLAIMS.md`, C1).
- `--offline` (no internet on court): the code's top fix is logged as the trial's answer, before the retest. Claude's turn on the same baseline balls is run later with `replay` and labelled REPLAYED. It is reported beside C1, never in it.

### Two RULES rules changed on 3 Dec

When the fix finder is RULES (see "The model gate"), `services/coach/rules_fix.py` lists the single changes the coach may name, the backed ones first. `--offline` logs the first backed change in that list. `log_prediction` refuses a change whose low end does not beat the bar below, whoever asks for it. Two of the rules behind that list were changed on **3 Dec 2026, before any counted data**. Each is one constant in `rules_fix.py`, and `services/coach/tests/test_backing_rule.py` checks both settings.

- **The low end of a predicted gain** (`GAIN_LOW_END`, `low_end_of_gain`).
  - RULES predicts each change on every baseline ball three times: with its model's slope, and with the slope at each end of its range. For an assumed slope the ends are half of it and one and a half times it (`AIM_K_SPREAD`).
  - The gain is how many cm closer to the target the ball lands. The low end is the lowest of the three mean gains over the baseline balls, one mean for each slope. It is never above the middle gain, which is the median at the model's slope.
  - A change is backed only when that low end is above twice the standard error of the retest: the difference between the baseline balls' mean and the 5 retest balls' mean, from one ball's miss spread in the frozen baseline (`judge`, `baseline.DETECT_SE`).
  - Before: the low end was the 10th percentile of every single ball's gain at every slope.
  - Why: one ball's gain strays with that ball's own scatter, and the standard error it is held against is that same scatter. The old rule counted it twice. The retest compares two means, so the mean gain is the number the bar is for. The learned finder already takes the low end of the mean gain (`services/model/fix.py`).
- **Two changes with the same predicted gain** (`TIES_BY_USUAL_SWING`, `_rank`).
  - The order is as before: backed changes first, among them a change back to the usual swing, then the highest low end.
  - New: when two low ends are the same to 0.1 cm (`TIE_DECIMALS`), the change whose own body number sits further from the usual swing goes first. Further is measured in spreads of the usual swing, on the side the change moves the number back from, so a change that would move a number away from usual goes last. A body number with no usual value in the frozen baseline counts as not moved. When nothing tells two changes apart, the order the rules list them in stands.
  - Before: the listed order decided every tie, and the shoulder turn is listed before the contact point.
  - Why: the aim rule sizes its shoulder change and its contact change to cancel the same aim error, so the two predict the same gain whenever neither is cut short by the player's own range. A late or early contact could then be answered with a shoulder fix, which names no fault in the scoring map. C1 asks the coach to name what changed, so the measured body decides.
- What it costs: the new low end backs more changes, on play-normally trials too. A fix offered there is a false alarm (see "Scoring").
- `python -m coach.contact_aim_check <sessions>` sets the aim rule's ASSUMED 60 degrees a metre beside the slope the hits themselves show. It is report only: it prints, writes no file, never reads a trial session, and no rule lets it change the coach.

## The secret order

The order says which trial has which condition. It is drawn **before the trial day**, and its commitment hash is committed to git before the data day.

### How it is drawn

- `trial_run.make_order` lists four of each condition and shuffles them with Python's `secrets.SystemRandom`, the operating system's cryptographic random source. Nobody picks a seed. (A seed is allowed only for a dry run.)
- `trial_run.create_order` stores the order and makes a random salt of 32 hex characters (`secrets.token_hex(16)`).
- The commitment is the SHA-256 of the order (sorted, compact JSON), a newline, and the salt (`trial_run.commitment`).
- The salt is why the hash gives nothing away. There are only about 305 billion possible orders, few enough to try them all against a hash without a salt.
- `create_order` refuses when an order already exists. It also refuses when the trial log already holds trials for the session but the order file is gone. An order is never drawn twice.

### Where it is kept

- `data/processed/trials/order.json` holds the order and `data/processed/trials/order.salt` holds the salt. Both are on aryan's Mac only, are git-ignored, and are created readable by the owner only. They are never overwritten.
- The commitment is written to the trial log, `data/processed/trials/predictions.jsonl`, as an `order_commitment` line naming the session, before any trial. Every later line in that log is chained to it by hash (`coach/trial_log.py`).
- The same hash is in `docs/showcase/trial-commitment.txt`, committed and pushed to GitHub before the data day (see below).

### Who may see it

- **Nobody opens the order before the trials are over.** `draw` and `run` both say so when they make it.
- **The coach never sees it.** The coach's only inputs are the trial's name and its tools. No tool reads the order file.
- **aryan sees one condition at a time.** The routine reads the order only to show the current trial's condition on the trial screen while that trial runs, because he has to play it. (A dry run's made-up court also reads the dry run's own order, never the real one.)
- The scorer (`scripts/trial_report.py`) reads it after the trials. `scripts/vision_eval.py` opens it only once the trial log shows all 20 trials decided and every prediction retested.
- `results.json` lists only the trials played, so the conditions of trials not yet played stay secret.

### How it is revealed

- After the trials, `scripts/trial_report.py` reads the order and the salt and recomputes the hash (`trial_run.check_commitment`). If it does not match the session's commitment in the trial log, it refuses to score anything. If the salt file or the commitment line is missing, it scores but says so in `order_commitment`.
- When it matches, it writes `c1` in `results.json` with each played trial's condition and `order_commitment`: the status (`verified`), the committed hash and when it was written.
- The committed hash in `results.json` must equal the `sha256` line in `docs/showcase/trial-commitment.txt` on GitHub.
- Anyone holding `order.json` and `order.salt` can recompute the hash. From `services/`:

  ```
  python -c "import json; from coach.trial_run import commitment; print(commitment(json.load(open('../data/processed/trials/order.json')), open('../data/processed/trials/order.salt').read().strip()))"
  ```

  The salt stays on the Mac. Publishing it after the trials lets anyone check the hash themselves.

### Before Saturday: draw the order and commit its hash

aryan does this once, on his Mac, before Sat 5 Dec. Use exactly the session name the trial day will use. It starts with the date and the role word `trial`. `run` refuses any other session name, because the commitment covers only the session it was drawn for (`trial_run.preflight`).

```
git checkout main
```
```
git pull
```
```
git checkout -b feat/trial-commitment
```
```
source ~/ghost-env/bin/activate
```
```
cd services
```
```
python ../scripts/blind_trial.py draw --session 2026-12-09-trial
```

`draw` makes the order without starting a trial. It writes the commitment line to the trial log, prints the commitment, and writes the same text to `docs/showcase/trial-commitment.txt`. That text has the session, the hash, the time and the trial log line's own hash. It never holds the order or the salt. `draw` refuses when an order exists, or when that file already holds a commitment.

```
cd ..
```
```
git add docs/showcase/trial-commitment.txt
```
```
git commit -m "Commit to the blind trials' secret order"
```
```
git push -u origin feat/trial-commitment
```

Then open https://github.com/Programmer-123/ghost/compare/main...feat/trial-commitment, paste the `sha256:` line into the pull request's description, and merge it before Sat 5 Dec.

Why this is tamper-evident: GitHub records when the push arrived and when the pull request was merged, on clocks aryan doesn't control. Changing the hash later would need a new commit, which shows in the history, or a force-push, which the git rules forbid and which GitHub shows on the pull request. If `draw` is forgotten, `run` still makes the order on the day, but then no commitment exists from before the data day.

After every trial, the routine prints the trial log's last hash (`python -m coach.trial_log anchor` prints it too). Put each one somewhere off the Mac with a time stamp aryan doesn't control, the same way.

## Scoring

The rules are in `services/coach/trial_score.py` and `CLAIMS.md` (C1). `scripts/trial_report.py` applies them and writes `c1`.

### C1's main result: named the injected fault

- A fault trial is right when its decision is a prediction whose fix is one of that fault's fixes in `trial_design.FAULT_FIXES`, written down before any trial:

  | Condition | Fixes that name it |
  |---|---|
  | late contact | `contact_forward` |
  | early contact | `contact_back` |
  | open face | `close_face` |
  | closed face | `open_face` or `firm_wrist` |
  | play normally | none |

- **A trial gets one decision:** its first prediction or decline in the trial log. `log_prediction` refuses a second one.
- **A decline on a fault trial counts as a miss.** So does a fault trial that was played with no answer logged. A trial counts as played when its block has drives in the trial session's hit table, so a trial played with no answer is a miss, never a gap.
- Target: 8 or more of the 16 fault trials. Picking at random names the fault 1 time in 4 (`CHANCE_NAMED`), and reaches 8 of 16 only 2.7% of the time.
- If fewer trials are run, the bar is the fewest right answers that chance reaches less than 5% of the time (`trial_score.bar`, tabled in `CLAIMS.md`).

### The play-normally controls

- Declining is the right answer. A fix offered on a play-normally trial is a false alarm.
- They are reported beside the main result (`play_normally`: declined, false alarms, no answer). They are not part of the 16.

### Beside the main result, never instead of it

- **Miss shrank:** fault trials where the agent named a fix and the 5 retest balls missed by less on average than the 5 before. With the fault kept, a cue that does nothing manages this half the time, so the bar is 12 of 16. Declines, no answer and no retest count as misses.
- **Prediction error against the naive guess:** the mean absolute error, in cm, of the predicted change in miss distance. It is set beside the naive guess, "the miss returns to the usual swing's average".
  - The naive guess's predicted change is the baseline balls' mean miss minus the usual miss: the frozen baseline's `normal_miss_m`, the mean miss of the training days' Normal blocks (`coach/tools.py`).
  - Both guesses are written into the prediction line before the retest.
  - The two errors are compared on the same trials. The error is **claimed only if it beats the naive guess's**.
  - A 95% bootstrap interval (10,000 resamples, fixed seed) is reported with it.
- **Predicted direction:** C1's old target. It has no bar now.
- **All trials come first.** Results on compliant trials only (the retest swing moved toward the ghost) come second, because they are picked after the result is known.
- **Eyes against instruments** (added 3 Dec 2026, before any trial; `services/coach/eyes_score.py`): the fault trials scored twice, as a control for "code measures, Claude decides". `scripts/vision_eval.py` writes it as `eyes_vs_instruments` in `results.json`.
  - The trials are C1's own: the fault trials played, from `trial_score.trial_records`. The instruments are the coach, right on each trial exactly as C1 scores it (`named_fault`), so its count is C1's.
  - The eyes are Claude in `scripts/vision_eval.py`, shown only the trial's contact sheets. They are right on a fault trial when the answer logged for it is the trial's own condition. "Play normally", a refusal, a cut-off or unreadable reply and a trial with no contact sheet are each a miss.
  - The bar for both is C1's, `trial_score.bar(n)` at chance 1 in 4: 8 of 16. The eyes pick from five answers, so an even guess is right 1 time in 5 on a fault trial, and a guess that never says "play normally" 1 time in 4, which no blind guess beats. The bar uses 1 in 4, the harder of the two for the eyes. The chance of guessing at least as well is reported at both, with the 95% Wilson interval.
  - The paired table counts the same trials four ways: both right, only the instruments right, only the eyes right, both wrong. Its p is the exact two-sided McNemar test: a binomial test at 1 in 2 on the trials only one of them got right, and 1 when there are none. Below 0.05 the two differ by more than chance on these trials; otherwise these trials can't tell them apart, which doesn't show they are equal.
  - It is written only when all 20 trials are finished, every vision answer was logged before the order was read, the order was checked against its commitment the way `scripts/trial_report.py` checks it (`trial_run.check_commitment`, refused on a mismatch), and `c1` in `results.json` holds the same count. It is never written from MOCK or a dry run. So `scripts/trial_report.py` runs first, then `scripts/vision_eval.py`.
  - The honest reading: if the eyes reach the bar too, Ghost says the eyes alone named the fault.
- **What each sensor buys** (added 3 Dec 2026, before any trial and any counted data; `services/sensors/replay.py` and `services/sensors/score.py`): the trials decided again by the coach's own code with a sensor's numbers hidden, one sensor's or both. `scripts/sensor_replay.py` writes it as `sensor_replay` in `results.json`, labelled REPLAYED.
  - The four worlds: the ball only (the skeleton's and the watch's numbers hidden), the ball and the skeleton (the watch's hidden), the ball and the watch (the skeleton's hidden), and all three, which is the control. The skeleton's columns are the hit table's body columns and the watch's are its watch columns (`coach/hit_table.py`, `BODY` and `WATCH`). The ball's and the timing columns stay in every world.
  - In a world the hidden columns are empty in three places: the trial session's table cut at the trial's last baseline ball (no retest ball), the frozen baseline, built again by `coach/baseline.py` from the same training sessions, and the copies of the training days' tables the agreement rule reads. The table is the one on disk when the script runs: a row measured again since the trial carries its new values, and the answers keep the table's hash so that shows. The result says whether the all-three baseline came out the same as the frozen one.
  - A world is the deciding code without a sensor's columns. It is not the session recorded without that sensor: the session is not measured again. Which sounds count as hits, every ball number and each hit's `clean` mark stay as they were set with all three running. The `clean` mark needs the swing's feature numbers, the watch's and the skeleton's alike, and it picks the drives behind the baseline in every world.
  - The answer is the code's top backed fix on the trial's baseline balls, exactly as an offline court logs it (`trial_run.CodeAgent`), or a decline. No Claude, no internet and no random draw. The fix finder is RULES in every world, whatever the trials used. A learned model that never saw a sensor would be a new model with no held-out test, and what the learned model gains from the watch is C3's with-and-without number.
  - A hidden sensor takes its safeguards with it. The own-range cap, the near-swings check and the agreement rule work from numbers of the swing, and the agreement rule is on wherever it can run. Each runs only on the numbers a world has left: on the watch's alone in the ball-and-watch world, and not at all in the ball-only world. A check that can't run holds no fix back. So a world with fewer sensors is more permissive, and a sensor can come out as naming fewer faults because it adds a veto.
  - Known before any trial, from the code: without the skeleton's numbers the aim rule's shoulder change and its contact change predict the same ball, nothing says which of the two moved, and the tie goes to the order the rules list them in, shoulder first. So the ball-only and the ball-and-watch worlds are expected to name no late or early contact, which leaves them the face faults: a zero there is the code's rule order, not a finding.
  - The trials are C1's own: the fault trials played, from `trial_score.trial_records`. A world is right when its fix is one of the fault's fixes in the map (`trial_design.named_fault`). A decline, no answer and a trial with no baseline step in the trial log are each a miss. Each world is held to C1's bar, `trial_score.bar(n)` at chance 1 in 4: 8 of 16, with the 95% Wilson interval.
  - The main comparison, named before the trials, is all three against the ball and the skeleton: what the watch adds to one phone. Three more are reported with it, and none is corrected for the others: what the skeleton adds to the ball and the watch, and what each adds to the ball alone. Each counts the same trials four ways (both right, only with the sensor, only without it, both wrong), and its p is the exact two-sided McNemar test. Below 0.05 the sensor changed how many faults were named by more than chance on these trials. Otherwise these trials can't tell the two worlds apart, which doesn't show the sensor adds nothing: a sensor has to turn the answer from wrong to right, or from right to wrong, on at least 6 trials, all the same way, before these trials can tell it from chance.
  - What keeps the answers honest. The deciding code must be committed: the script refuses when a tracked file under `services/`, or the script itself, differs from its commit, and it saves the commit with the answers. The result says whether that commit is dated before the first trial step. That code draws nothing at random and reads nothing that holds the secret order: the trial log's step lines never name a condition, and the hit table goes through the blind trial's own check. Every answer is decided in one go and saved, with a hash of the whole record, before the script opens the secret order. The file is written once and never written over, so the first answers stand, and the script prints the hash to keep. `--answers` scores a copy kept somewhere else and never writes `results.json`.
  - The order to run things in: `scripts/sensor_replay.py` first (it decides, saves and waits for `c1`), then `scripts/trial_report.py`, then `scripts/sensor_replay.py` again, which scores the saved answers and decides nothing. If `scripts/trial_report.py` was run first, a script had read the order before the answers were saved, and the result says so (`c1_scored_when_decided`).
  - The script refuses until every one of T01 to T20 has its `done` step in the trial log, unless `--trials-over` says the trial day ran out of time. A trial that gets its baseline balls after the answers were saved has no answer and none is added: the script then scores and writes nothing.
  - It is written only after the order was checked against its commitment the way `scripts/trial_report.py` checks it (`trial_run.check_commitment`, refused on a mismatch), and only when `c1` in `results.json` holds the same count. It is never written from a dry run, and it never writes the trial log. The ladder figure is drawn only from numbers that are in `results.json`, or from a dry run, and then the figure says so.
  - C1's count on court stands beside the four worlds and is never changed by them. The all-three world is the control for the other three, not a copy of the trial: the coach on court may have been Claude, may have used a learned model and may have run with the agreement rule off. How often the control gave the court's answer is reported.
  - The honest readings, worded before the trials: if the ball alone reaches the bar, Ghost says the ball's flight alone named the fault. If all three and the ball and the skeleton are right and wrong on the same trials, Ghost says the watch changed nothing in naming the fault on these trials. If neither of them named any fault at all, Ghost says these trials say nothing about what the watch adds.

### Labels

- If every decision came from RULES, C1 is labelled "RULES baseline". RULES predicts no change in speed, so speed is not scored.
- Offline answers are counted, and the entry says how many came from the code. REPLAYED turns are reported beside C1, never in it.
- A trial log whose lines say `dry_run` is never written into `results.json`.

## The C6 definition

Claim C6 is "It works every time". `scripts/reliability_count.py` counts it. The definition below is the one aryan approved. Its code is in `services/measure/coverage.py`, `services/pipeline/capture_route.py` and `scripts/reliability_count.py` (pull request #58, built at the same time as this file).

- A clip is **complete** when all of these hold:
  - every stage ran;
  - it gave at least one hit row;
  - every row has its contact numbers, its wall numbers and its body numbers, plus its watch numbers when session.yaml has a `watch:` entry;
  - its row count equals the hits played in it.
- **Hits played** is a count a person gives. It is either the `played` query parameter on the clip's upload, or session.yaml's `played:` entry for the clip's block or clip. The `played:` entry is matched the way `feeds:` and `hands:` are, and it may be added after the upload, because `scripts/reliability_count.py` reads it when it counts.
- A clip with no count anywhere is **not complete for C6** (reason: hits played not given).
- **C6's headline** is how many of the last 40 consecutive real session clips were complete within 60 s of the phone stopping the recording (the sidecar's clock against the laptop's). The target is 36 of 40, failures included. Plain "complete" (at any time) is reported beside it.
- The wall numbers include the wall point (`wall_x_m`, `wall_y_m`). The wall point is OFF until aryan checks it on pilot footage and sets `wall_points: auto` in session.yaml. Until he switches it on, no clip can be complete, and the reply says so in plain words.
- **PUT /capture answers 422 for every clip until `wall_points: auto` is switched on.** The phone's Upload to Mac button shows "The Mac answered 422", and with "Send to Mac after Stop" the phone shows the clip as measured but not complete, with the reason. Either way the clip is still saved and measured, and the reply gives the reason: the wall point is off for this session.
- **The phone asks for the count after Stop.** With "Send to Mac after Stop" on (GhostCapture, 3 Dec 2026), the phone asks how many hits were played and sends that count as the upload's `played`, which comes first, as above. "Send without a count" and the Upload to Mac button send none; then for C6 the count goes in session.yaml's `played:`, for example `played: {B01: 12}`, before or after the upload.
- **C6 counting starts only once the wall point is switched on after the pilot check.** Clips sent before that are not among the 40. The code does not find that day by itself, so the count is run with `--since` set to it:

  ```
  python3 scripts/reliability_count.py --since YYYY-MM-DD
  ```

## The model gate

The coach's fix finder is either the learned model or the hand-written rules, marked "RULES, not learned". The gate decides which, in `services/model/store.py` (`decide`, `verdicts`, `unseen_real`).

- **Wall height** (`wall_y_m`) and **wall sideways** (`wall_x_m`) are tested **separately**. Each one passes only when both of these hold:
  - the Gaussian process's held-out mean absolute error is below predict-the-average's;
  - the 1,000-shuffle test (`evaluate.SHUFFLES`) gives **p < 0.025** (`store.ALPHA`). The test shuffles the outcomes over every row used and refits the whole procedure each time. p is the share of shuffles that score as well as the real outcomes or better, counting the real one: (1 + that count) / 1,001.
- 0.025 is the usual 5% bar shared between the two outcomes, so each outcome's verdict can be quoted on its own.
- **Both must pass** for the coach to use the learned finder, because the miss distance on the front wall is made of both. If one passes and the other fails, the coach stays on RULES.
- The gate reads **unseen real swings only** (next section). A test on anything else never opens it.
- Each outcome's verdict is reported separately:
  - in the gate's reason (`store.decide`), which `results.json` keeps as `c4.fix_finder_why`;
  - in the model report's model block (`docs/showcase/model-report.md`);
  - in `results.json` as `c4.fix_finder_gate`.
- Ball speed never opens the gate.
- The decision is made again from the stored held-out numbers every time the coach asks. It is never written down as a yes or no. `scripts/model_report.py` uses the same bar (`P_BAR = store.ALPHA`) when it says whether an outcome beats the average, for the report and for C4.
- **The showcase stands without the model.** When the gate fails, the coach stays RULES and the trials still run. C1 is then labelled "RULES baseline", and the video leads with C2, C3 and C5 (`CLAIMS.md`, C1). C1's main result, "named the injected fault", is scored the same way either way.
- `CLAIMS.md` sets the deadline: a learned model must pass on the held-out day by Sun 6 Dec 21:30. A learned fallback, such as the nearest of aryan's own swings, replaces RULES only if it passes the same test.
- In a blind trial, the learned finder is used only if the model never trained on the trial's own session (`services/model/agent.py`).
- **No number in RULES is fitted.** The RULES height model assumes each degree of forearm roll lowers the launch 0.3 degrees, and it keeps that number through the trials. `python ../scripts/physics_check.py <data sessions>` fits the slope within blocks on the data days and reports it beside the assumed one. Nothing reads it back into the coach: there is no `--lock`, and a lock file left on disk changes no prediction. Changed later on 3 Dec 2026, before any counted data (the rule fixed earlier that day let the fit replace -0.3). The full wording is in `CLAIMS.md`, C2.

## What "unseen real swings" means

A held-out row counts for the gate only when all three hold. `store.unseen_real` checks the first two. The third holds by how the code is built.

1. **The stored model never trained on it.**
   - The stored model is fitted on the training session's rows only (`store.build`).
   - The store keeps every held-out row's (session, hit_id), and the gate refuses if any of them is among the stored model's training rows (`seen_in_training` must be 0).
   - So only a test on another session opens the gate: train on Saturday's data session, test on Sunday's.

     ```
     python ../scripts/model_report.py 2026-12-05-data1 --test 2026-12-06-data2
     ```

   - Leave one block out on Saturday alone is still reported, but it never opens the gate. Each fold holds a block out, and then the stored model is refitted on every block.
   - Giving the training session as its own test fails the same check.
2. **It is real (MEASURED, not MOCK, not a dry run).**
   - The held-out result must be labelled `MEASURED`: clean drives (`clean` true, `event` drive, every feature and outcome a finite number) from real hit tables (`services/model/data.py`).
   - A MOCK table, made-up data, a dry run on old recordings (`--any-row`) or a mix of labels never opens the gate.
   - Every table is read through `coach.hits.load_table`, so only aryan's own rows arrive, never a reference player's.
   - `scripts/model_report.py` writes the real stored model only from MEASURED clean drives in sessions dated 2026-12-05 or later.
3. **It was not used to choose the model's features or settings.**
   - The features are a fixed list of nine numbers measured at contact (`coach/hit_table.py` `FEATURE_COLUMNS`). `--features` is allowed only with `--any-row`, which makes a dry run that never drives the coach.
   - The learned model is the Gaussian process, chosen in advance (`evaluate.LEARNED`), not picked by held-out score.
   - Its two settings, the length scale and the noise, come from a fixed grid in `learners.py`. They are picked by the likelihood of each fit's own training rows; the held-out rows never enter that choice. Ridge's penalty is picked by leave-one-out inside the training rows too. The shuffle test redoes these choices on every shuffle.
   - A test checks this: scrambling the held-out outcomes leaves every held-out prediction unchanged (`services/model/tests/test_model.py`).
   - The held-out day's rows are kept out of Claude's own statistics tool (`coach/analysis.py`, `run_analysis`) until aryan marks the held-out test as run (`python -m coach.analysis heldout --test-run`). With no setting, sessions dated 2026-12-06 are the ones held out.

## When the rules were fixed

- **3 Dec 2026, before any counted data.** aryan approved them at 05:25 London time (`DECISIONS.md`).
- Counted data starts with Sat 5 Dec's data session. The model and C4 count sessions dated 2026-12-05 or later. C6 counts from when the wall point is switched on. C1 counts the trial session on Wed 9 Dec.
- The pilot on Fri 4 Dec (moved from Thu 3 Dec, because the courts were busy) is not counted. Its session is dated 2026-12-04, before counted data starts.
- Later on 3 Dec 2026, still before any counted data, two of the RULES coach's rules were changed: the low end of a predicted gain, and the order of two changes with the same predicted gain ("Two RULES rules changed on 3 Dec", `DECISIONS.md`).
- Later on 3 Dec 2026, still before any counted data and any trial, "what each sensor buys" was added beside C1 (see "Beside the main result, never instead of it" above, and `DECISIONS.md`). It changes nothing in how C1 is scored.

## What the code does not check

- The deadline. The coach reads whatever stored model is on disk when it is asked, so the stored model on trial day must be the one from the held-out day's run.
- That `draw` ran before the data day. Only the commit on GitHub shows that.
- The day the wall point was switched on. C6's count is given it with `--since`.
- That aryan kept the condition on each retest. That rests on him.
