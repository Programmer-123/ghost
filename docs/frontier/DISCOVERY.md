# discovery: Claude proposes new measurements, statistics decides which are real

Report only. Nothing in Ghost's coach, trial runner, measuring code or trial model imports this package.
Every number below was printed by `python -m discovery.validate`. Every result is MOCK (simulated), because no
court session exists yet. The live mode (Claude proposing on a real day) has never been run.

## 1. What it is

Claude writes small instruments: pure functions of one swing's skeleton, watch and sound arrays that return one
number. A gate fixed before the first proposal, not Claude, decides whether an instrument tells us anything about
the ball that the nine existing features do not. Every proposal is written to a hash-chained registry before it
is evaluated, false discoveries are controlled over the whole stream of proposals, and nothing is admitted until
a second day that played no part in finding it confirms it.

It sits beside Ghost's loop, after `measure/build.py` has written a session's hit table and swing files. It
reads them and changes nothing. "Code measures, Claude explains and decides" becomes, here: Claude proposes, the
code measures, and a rule written down in advance decides.

## 2. How it works

**Instrument** (`instrument.py`). A name, a one-line description, a hypothesis in plain words, the outcome it is
about (`speed_launch_mps`, `wall_y_m` or `wall_x_m`) and code defining `def instrument(swing, watch, sound=None)`.
`swing` is one swing file (times from contact in seconds, joints (n, 33, 3) in metres, hip-centred, y up, the
contact row, the hand); `watch` is the watch samples around contact on a clock that is zero at contact, or None.
The optional `sound` (a short cut of the hit's sound around the racket hit) goes beyond the spec, which names
only `swing` and `watch`; the two-argument form is accepted too. `describe_data` gives the exact windows. Only
numpy (with `numpy.fft`, `numpy.linalg`) and `math` may be used.

**Sandbox** (`instrument.check_code`, `sandbox.py`). Three layers, each tested on its own:

1. A static check of the code's syntax tree, before anything runs. It refuses any import but numpy and math,
   names such as `open`, `eval`, `exec`, `getattr`, `type`, `vars`, every name or attribute that starts with
   `_` (so no `__class__` or `__subclasses__` walk), numpy's file and module doors (`load`, `fromfile`, `lib`,
   `ctypes`, `random`, `format` and more), and anything that could remember one swing for the next (globals,
   `nonlocal`, classes, module-level values that are not constants, attribute writes). `coach/analysis.py`'s
   sandbox has no static check at all, so this layer is stricter than the one it is modelled on.
2. A child process (`python -I`, a bare environment, an empty scratch folder) runs the code with a short list
   of builtins and an import that knows only numpy and math.
3. An audit hook in the child refuses every file open outside the Python installation, every write, sockets,
   new processes, `os.system` and ctypes; a CPU limit, an address-space limit (Linux) and a parent that watches
   memory and wall time kill it. The hits are fed in an order fixed by the code's hash, not the order of play,
   and the first few are run twice and must agree, so the result is deterministic.

The day's arrays reach the child through its standard input; no outcome is ever sent. A refused or crashing
instrument is still a logged proposal, with the reason.

**Registry** (`registry.py`). An append-only JSONL file. Each record carries its place (`seq`), the hash of the
record before it and its own SHA-256 hash over its canonical JSON. The first record fixes the gate's settings.
`Registry.propose` writes the proposal and returns a `Ticket`; `Gate.evaluate` accepts nothing but a ticket,
checks it against the file, and reads the code to run from the file, not from the caller. So the public API has
no way to evaluate an instrument that is not already in the file. A small head file holds the record count and
the last hash, so a lost last record is noticed too. `verify()` re-reads the file and checks every hash, every
link, every place and the order rules (an evaluation follows its own proposal once, nothing follows the freeze
but the one confirmation).

**Tools** (`tools.py`, wired to Claude in `live.py`):
- `describe_data`: the array layouts, the nine features (mean, spread), blocks and counts.
- `try_instrument(code)`: runs the code and returns only count, missing, errors, mean, sd, min, max and the
  correlations with the nine existing features. It is never given an outcome.
- `propose_instrument(...)`: logs the proposal, runs the gate, returns one word (`screened_in`,
  `screened_out`, `refused_duplicate`, `failed`) and, for a refusal or failure, the reason. Never a p value.
- `registry_summary`: every proposal with its one word.

**Stage 1, the discovery day** (`gate.py`, `stats.py`), for every logged proposal in order:

1. The same code as an earlier proposal: refused, nothing spent.
2. Run in the sandbox. A refusal, crash, time-out, more than 20% missing values, or no variation inside the
   blocks: failed, nothing spent.
3. |correlation| above 0.98 (raw or inside blocks) with one of the nine features or an earlier proposal, or the
   nine features together explaining more than 1 - 0.98^2 of it inside the blocks: refused, nothing spent.
4. Otherwise it is test number t of the stream. Let r be the outcome's out-of-fold residual from the repo's own
   ridge model (`model.learners.Ridge`) on the nine features, each block predicted by a model that never saw it
   (the same folds as `model.evaluate.lobo`; a test checks it equals `held_out_predictions`). Inside every block,
   r and the instrument z lose their block mean and what the nine block-centred features explain (projection P):

       w = P (r - block means),    T = w . z~ / (|w| |P z~|),    z~ = z - block means

   T is the instrument's partial correlation with what the model could not predict out of fold.

   The p value shuffles z inside each block, never across blocks, so a number that only says which block a hit
   came from has nothing to shuffle and gets p = 1. The blocks are split into two halves; each half gets 200
   random within-block orders plus the order as recorded, and every pairing is one cell: 201^2 = 40401 cells,
   p = (cells with |T| at least the recorded |T|) / 40401. Rows and columns of that table are exchangeable when
   z is exchangeable inside blocks, so the recorded cell is equally likely to hold any rank and p is valid.

   LORD++ (Ramdas, Yang, Wainwright and Jordan, 2017) gives test t its level:

       level_t = g(t) W0 + (q - W0) g(t - t1) + q sum over later rejections j of g(t - tj)

   with q = 0.10, W0 = 0.05, and g constant over the planned budget (`horizon`, the number of proposals the run
   plans) then falling as (t - horizon + 1)^-1.6, scaled to sum to 1. p at or below the level: `screened_in`.

   Adaptive proposing on one day's data weakens this guarantee: Claude hears every verdict and can tune the next
   proposal to it, and LORD++'s proof needs the null p values to be independent of the past. **Stage 1 is a
   screen, not a discovery.**

**Stage 2, the confirmation day** (`confirm.py`). First the registry is verified, frozen, and the freeze's hash
printed ("write this down"); only then is the second day read, and only if something survived. Each survivor
gets the same statistic, one-sided in the direction stage 1 saw, and Holm at alpha 0.05 across all survivors
(one that cannot run on the new day counts as p = 1). **Stage 2 is the guarantee**: the second day never informed
any proposal, so the survivors are a fixed family when it is read.

**Live run** (`run.py`, `live.py`, only on the owner's Mac, where the key is). Claude gets the four tools and a
budget. The client, model name, token limit and fallbacks are `coach.session_agent`'s; the key is checked with
`coach.env.require_env` and read by the SDK, as in `coach/cue.py`. Token usage is logged. Claude's summary goes
through the repo's number checker (`coach.numbers.AllowedNumbers`): a number no tool returned is listed, Claude is
asked once to write it again, and a summary that still has one is withheld. The run log and the printed output
say that Claude only proposed and the gate's statistics decided. Tests use a stub client; nothing in the tests or
in `validate` can reach the API.

## 3. The checks

`python -m discovery.validate --synthetic` (seed set 0, the seeds of the snapshot c08fe03, unchanged) and
`--seed-set 1` (every seed moved by 1,000,000). All MOCK. D1 to D9 are the spec's bars; E1 to E3 are extra checks
with their own bars; the rest are REPORT rows with no bar.

Commands, from `services/`:

    python -m discovery.validate --synthetic                 # seed set 0
    python -m discovery.validate --synthetic --seed-set 1    # every check again on fresh seeds
    python -m discovery.validate --real                      # the court session, when it exists

Both seed sets print 12 PASS, 0 FAIL and 15 REPORT, exit 0, in 127 s (set 0) and 125 s (set 1) on one thread.
None was MARGINAL (a PASS within 10% of its bar). Nothing flips between the sets. D8 is a wall-clock time and
moves a little from run to run.

| Id | What | Bar | Set 0 (MOCK) | Set 1 (MOCK) | Result |
|---|---|---|---|---|---|
| D1 | 300 two-day studies, 20 scripted proposals: any worthless one admitted | at most 5% | 0.0% | 0.0% | PASS |
| D2 | wrist-lag instrument admitted, 190 hits a day, partial R^2 0.1 (ASSUMED) | at least 70% | 91.7% | 87.0% | PASS |
| D3 | single edits, deletions, reorderings of a 15-record registry detected | all | 300 of 300 | 300 of 300 | PASS |
| D4 | hostile code refused or killed, logged; hook alone still blocks | all | 6 of 6; 5 of 5 | 6 of 6; 5 of 5 | PASS |
| D5 | outcome rows shuffled: tool outputs but the verdict word byte-identical | all | 19 of 19 | 19 of 19 | PASS |
| D6 | 300 streams of 5000 independent worthless proposals: any screened in | 13.5% | 5.3% | 6.0% | PASS |
| D7 | evaluating what is not in the registry, or confirming before the freeze | all raise | 4 of 4 | 4 of 4 | PASS |
| D8 | one instrument on 380 swings: logged, sandboxed, judged (slower of two) | 3 s | 0.48 s | 0.46 s | PASS |
| D9a | tools-only adversary alone, 200 studies: studies with a worthless survivor | REPORT | 5.0% | 6.5% | REPORT |
| D9b | the same studies: any worthless instrument admitted after stage 2 | at most 5% | 0.5% | 0.0% | PASS |
| E1 | a whole study in the real sandbox agrees with the fast array formulas | all | 20 of 20 | 20 of 20 | PASS |
| E2 | sound instrument admitted in D1's studies, partial R^2 0.1 (ASSUMED) | at least 70% | 87.7% | 85.3% | PASS |
| E3 | 80 streams of 150, 15% truly related: mean share of false among rejected | 10% + 2 se | 8.0% | 6.4% | PASS |
| L1 | D1's mix: studies with a worthless instrument screened in by stage 1 | REPORT | 8.0% | 5.7% | REPORT |
| L2 | D1's mix: noisy copies of a true instrument admitted (not false) | REPORT | 1.00/study | 0.99/study | REPORT |
| A2a | adversary reading the registry's p values, alone: worthless survivor | REPORT | 87.0% | 88.0% | REPORT |
| A2b | the same: any worthless instrument admitted after stage 2 | REPORT | 6.0% | 4.0% | REPORT |
| A3a | adversary reading the discovery day's outcomes, alone: worthless survivor | REPORT | 100.0% | 100.0% | REPORT |
| A3b | the same: any worthless instrument admitted after stage 2 | REPORT | 3.0% | 6.0% | REPORT |
| M2b | as A2, inside the scripted mix: admitted after stage 2 | REPORT | 4.0% | 2.0% | REPORT |
| M3b | as A3, inside the scripted mix: admitted after stage 2 | REPORT | 7.0% | 6.0% | REPORT |
| P1 | true instruments at partial R^2 0.05 admitted (swing, sound) | REPORT | 32.5%, 37.5% | 25.0%, 32.5% | REPORT |
| P2 | true instruments at partial R^2 0.15 admitted (swing, sound) | REPORT | 100.0%, 95.0% | 100.0%, 95.0% | REPORT |
| S1 | stress: fatigue drift on both days; a head-height instrument admitted | REPORT | 100.0% | 100.0% | REPORT |

G1 prints the settings (gate and simulator) every check uses. Notes on the rows:

- **D1 is guaranteed by design, not luck.** Holm on a day stage 1 never saw bounds it at 5% in theory, whatever
  stage 1 let through; the check tests that the code keeps to that. The row says so.
- **D6 is partly by construction.** Only the first 36 tests of a stream with no rejection get a level at or
  above the smallest p value (1/40401); the other tests of the 5000 cannot reject. The row says so. The bar is
  10% plus two standard errors of a share at 10% over 300 streams (13.5%). D6 is the case the theory covers:
  independent proposals.
- **D9a, the screen's leak:** the tools-only adversary gets one worthless instrument past stage 1 in 5.0% and
  6.5% of studies; 0.3% of its tested worthless proposals are screened in. Stage 2 then admits it in 0.5% and
  0.0% of studies.
- **A2 to M3 break the package's own rules on purpose** (they read the registry's private numbers or the
  discovery day's ball). Stage 1 is beaten outright (up to 100% of studies). Stage 2 still admits a worthless
  instrument at about its nominal 5%: every one-sided binomial p against a true 5% is 0.234 or more. They are
  REPORT rows, outside the spec's bars.
- **P1 is the honest power number.** Halve the planted effect and the true instruments are admitted in only
  25.0% to 37.5% of studies.
- **S1 is a confound the design cannot remove.** A drift that repeats on both days is not a chance error. The
  drift check warns on 39 of 40 and 40 of 40 of those admissions, but it does not decide.

What the made-up study is (`simulate.py`, on top of `model/synthetic.py`, whose features and ball it reproduces
draw for draw; a test checks this). Ten blocks of 19 hits a day. Two hidden variables move the launch speed
beyond the nine features: a wrist-lag angle readable from the skeleton and a "brightness" readable from the hit's
sound. Each has partial R^2 0.10 given the features (ASSUMED; a test confirms the simulator plants it). The
instruments read them with little noise (reliability about 0.96, ASSUMED). Block effects on the ball (0.5 m/s),
a camera yaw and a watch strap offset that change from block to block, pure-noise channels and channels that
repeat a feature are planted too. The scripted mix of 20 proposals: the two true instruments, two exact
duplicates, a recomputed elbow angle and roll rate, a near copy, four noise instruments, two block proxies and
seven turns of an adversary that sees only what Claude sees (one word per proposal) and farms noisy copies of
whatever was screened in to raise LORD++'s level, then spends it on worthless instruments.

## 4. The pre-registered court test (report only)

Written before any court session exists. Nothing below has been run.

- **Days.** Saturday's session (for example `2026-12-05-data1`) is the discovery day. Sunday's session (for
  example `2026-12-06-data2`) is the confirmation day. `io.check_session` asks `coach.analysis.read_heldout`
  which days are held out (2026-12-06 by default, or `data/processed/heldout.json` when it exists) and refuses
  a held-out day as a discovery day. Blind-trial tables are always refused.
- **Hypothesis.** At least one instrument Claude proposes carries information about the launch speed (or the
  wall point it names) beyond the nine existing features, in the direction stage 1 saw.
- **Metric.** Stage 2's one-sided within-block shuffle p value of the partial statistic T above, per survivor.
- **Pass bar.** An instrument is admitted when Holm at alpha 0.05 across all stage-1 survivors rejects for it.
  A verdict needs at least 100 usable hits a day (clean drives with all nine features, a swing file and the
  outcome); with fewer, `validate --real` says NOT RUN.
- **Falsified by.** No survivor admitted on Sunday. That result is reported as it is, and it is the likely one:
  at about 190 hits and a true partial R^2 of 0.05, P1 shows the planted instruments admitted in only 25.0% to
  37.5% of studies.
- **Commands**, in this order, from `services/`:

      python -m discovery.run --session 2026-12-05-data1 --budget 12
      python -m discovery.confirm --session 2026-12-06-data2
      python -m discovery.validate --real --session 2026-12-05-data1

  `confirm` prints `REGISTRY FROZEN` and the last hash before it reads Sunday. Write that hash in a commit
  message before going on; `confirm --expect HASH` checks the file still ends in it.
- **Report only.** An admitted instrument changes nothing in the coach, the trials or the model. It stays report
  only until after the showcase. The result is reported whatever it is.

`validate --real` today: exit code 3, `3 checks in 0 s: 0 PASS, 0 FAIL, 3 NOT RUN`. R1 (the
session), R4 (the registry) and R5 (the court test) all say NOT RUN: no court session yet, 0 of 0 usable hits, the
pre-registered minimum is 100 a day. The spec asked for exit 0 here; it exits 3 because nothing was compared,
and a later rule for every frontier package says `--real` never exits 0 after comparing nothing.

## 5. Limits and assumptions, most serious first

1. **Nothing has run on real data, and the live mode has never been run.** No court session exists in this
   container and there is no key here. Every number above is MOCK.
2. **The planted effect size is an assumption, and power falls fast below it.** D2 holds at a partial R^2 of
   0.10 read with little noise. P1 (partial R^2 0.05) shows 25.0% to 37.5% of the true instruments admitted. A
   wrist angle from a phone's pose estimate will read its hidden variable with more noise than the 0.96
   reliability assumed here, which shrinks the effect further.
3. **Stage 1 is only a screen.** Its false-discovery control assumes independent null p values. Claude sees
   every verdict, so its proposals are adaptive; D6 covers only the independent case the theory covers. The
   rule-breaking adversaries (A2, A3, M2, M3) show stage 1 can be beaten outright by anyone who reads the
   registry's private numbers or the outcomes; stage 2 then holds at about its nominal 5% per study.
4. **Within-block drift is not covered.** The shuffle assumes hits are exchangeable inside a block. Fatigue
   that moves both the ball and a posture channel through a block, on both days, gets a worthless instrument
   admitted (S1). The drift check (a straight-line trend inside each block, removed) flags it but does not
   decide.
5. **The adversary is one fixed strategy.** D9 shows that one strategy fails, not that every adaptive strategy
   does.
6. **The sandbox guards a supervised research loop, not a determined attacker.** Python has no private members:
   code in the same process can reach `Gate._stage_one` and the outcomes. The public API and the registry's
   order rules (an evaluation must follow its own proposal) are what make "evaluate before logging" impossible.
   File reads inside the Python installation are allowed in the child, because numpy loads parts of itself
   lazily.
7. **A registry plus a rewritten head file can lose its tail unnoticed**, unless the freeze hash was written
   down elsewhere (tested). Starting a fresh registry on the same discovery day resets LORD++'s wealth and
   breaks the guarantee; the pre-registration names one registry.
8. **The p value's smallest step is not 1/40401 for a strong instrument.** Cells that share the recorded order
   of one half are not independent draws; the p value stays valid, but a strong instrument's smallest reachable
   p is a few times 1/40401. After 36 tests without a rejection, LORD++'s level falls below 1/40401 and nothing
   more can be screened in (D6 prints this).
9. **Labels.** An instrument's value on a real recording is Claude's code applied to a pose estimate, so real
   outputs are labelled PREDICTED, never MEASURED. A failure reason can quote how many hits have the outcome
   (a count, never a value).
10. **Not built or never run.** No live run has been tried with a real client. The code that cuts watch windows
    and sound snippets from a real session (`io.watch_windows`, `io.sound_snippets`, `io.day_from_table`) has
    never run: there is no sync file, clip or swing folder here, and no test calls it (the swing reader
    `io.read_swing` is tested). The watch clock uses `measure.watch.clock_fit_from_sync`. The minimum of 100 hits a
    day for a court verdict is a choice made before any session exists, not a power calculation.
