# EQUIPLAB: kit A against kit B, in blocks

Owner: aryan.

Report only. Nothing in measure, the coach, the trial runner or any other package imports `services/equiplab`.
No real session has been through it yet. Every rate below was printed by `python -m equiplab.validate` on
made-up players, so every one is MOCK. Every threshold that decides something was set by hand before any data
and is ASSUMED. Kits are always ASSUMED: they are what you typed, and Ghost measures nothing about them.

## 1. What it is

A fair test of two set-ups (two string tensions, two frames, two string types) on your own shots. You write a
plan before you play. The plan fixes the order of the blocks, the analysis rule, the smallest effect worth
calling and the number of shots that needs, and seals all of it with a SHA-256. You play the blocks, Ghost
measures the ball as it always does, and the lab scores the session against the sealed plan. The answer is
always one of four sentences:

- "B is better"
- "A is better"
- "no difference bigger than <noise floor>"
- "not enough shots yet (need about N)"

and it says "first session only" until a later session played to the same plan agrees.

What it reads, per sport:

| Goal | Squash forehand drive | Tennis serve |
|---|---|---|
| pace | `speed_launch_mps`: speed off the racket | `ball_speed_proxy_mps`: average speed to the bounce |
| zone | in shotq's box around the target | in the called target's zone (serve's rule) |
| depth | first bounce from the front wall | landing depth beyond the net, serves in |
| consistency | spread of the front-wall point | spread of the landing |

For tennis, pace is not the speed off the racket: it is the average from your feet to the bounce, so spin and
where the serve lands change it too. Squash zone and depth come from shotq's labels (depth needs bounces).
"Too close to call" (a shot that could flip within its own measurement uncertainty) is never counted in the
zone: it counts as not in. Damp-ball tennis serves are left out. Only clean squash drives count.

## 2. How to run a session

1. Make the plan, before you hit a ball (the commands are in section 3). Say what each kit is in plain words.
   The plan prints the order of the blocks and the lines to put in your session.yaml.
2. Warm up fully first, a few minutes with each kit, with the ball or balls you will use for every block. A
   cold ball and a cold body make the first blocks slower, whichever kit they use.
3. Play the blocks in the plan's order: 8 blocks of 18 shots by default, 4 with each kit, 144 shots in all.
   Film each block as its own clip, and name each clip's block in session.yaml (the plan prints the lines).
4. Keep everything but the kit the same: the same ball (squash) or the same can of balls (tennis), the same
   target, the same feed or the same serve, the same court.
5. Swap the kit only between blocks, never inside one, and take the same short rest at every swap, so the
   rest does not belong to one kit.
6. Score it. Then play the same plan again on another day: one session is only ever "first session only".

Why blocks, and why this order. Shots in a row are not independent: you warm up, tire, groove in, and the ball
goes flat. So the test compares blocks, not shots. The blocks come in pairs, one of each kit, and the plan's
seed draws which kit starts each pair, with as many pairs starting with A as with B. A steady drift over the
session then falls equally on both kits.

Why 18 shots a block. The plan's smallest effect worth calling is half your own shot-to-shot spread (d = 0.5,
ASSUMED). fixpolicy's gate says that takes ceil(15.7 / 0.5^2) = 63 shots per kit. 4 blocks of 16 would just make
it with no shot lost; the plan allows a tenth of the shots to have no measurement (ASSUMED), so 18. Asked for 15
a block (60 a kit), the plan says so: it is below the gate, and "no difference" can then never be said.

## 3. The commands (from `services/`)

```
python -m equiplab plan --a "Frame X, strung at 25 lb" --b "Frame X, strung at 28 lb" --sport squash --shot drive
```
```
python -m equiplab score <plan.json> <session folder> [<session folder> ...]
```
```
python -m equiplab mock --sport squash --case faster
```
```
python -m equiplab validate
```

- `plan` options: `--goal pace|zone|depth|consistency` (default pace), `--blocks 8` (even, 8 to 40),
  `--per-block N` (default: enough for the gate), `--min-d 0.5`, `--seed 0`, `--out <file>`. It writes
  `data/processed/frontier/equiplab/plans/plan-<seal>.json` and never overwrites a plan.
- `score` takes a squash processed session folder (measure.build's `hits.parquet`, with `shotq/labels.json` in
  it for zone and depth), a MOCK hit-table `.json`, or a tennis folder of serve tables (one `table.json` per
  block, from `python -m serve table`, each in a folder named after its block or named in session.yaml
  `blocks:`). It writes `equiplab_score.json` and `equiplab_report.html` into
  `data/processed/frontier/equiplab/<seal>/` unless `--out` says otherwise.
- `mock` writes a made-up plan and two made-up sessions (section 6) and prints the score command.
- Nothing is ever written under `data/raw`, `docs/showcase` or `data/processed/trials`, or inside a session
  folder being read. Exit 0 written, 2 refused.

`score` refuses: a plan changed after it was sealed; MOCK and real data mixed (rows, tables or sessions); a
block the plan does not name; a block split into two runs; blocks played out of the plan's order (squash, where
the hit table has the clock); two serve tables for one block; a session dated before the plan; the same session
twice; sessions of two players.

## 4. How it decides

- **A block's score** is the mean of the goal over its shots with the goal measured. A block counts when at least
  two thirds of its planned shots have it (12 of 18).
- **The test** is the B blocks' mean less the A blocks' mean, with a two-sided permutation test over blocks,
  never over shots: every way of naming 4 of the 8 blocks B (70 ways), the p being twice the smaller one-sided
  share. With 4 and 4 blocks the smallest p possible is 2 / 70 = 0.029, so a kit is only ever called when every
  one of its blocks beat every block of the other kit.
- **A call** ("B is better" or "A is better") needs p at most 0.05, at least 4 blocks of each kit, and enough
  shots for the d actually seen (fixpolicy's gate, ceil(15.7 / d^2) per kit). With p at most 0.05 but too few
  shots for the d seen, the verdict is "not enough shots yet (need about N)" with N from the gate.
- **No difference** needs no call and the plan's shots (63 per kit for d = 0.5). It names the noise floor.
- **The noise floor** is the smallest difference between the kits that this plan's block test would call 4 times
  in 5 (80% power), given your own block-to-block spread in that session. It is worked out by simulation of the
  block test itself (`stats.floor_multiplier`), because a test over 4 and 4 blocks is much coarser than the usual
  normal formula: the floor is 2.89 block SDs for 4 and 4 blocks where the normal formula says 1.98. Your block
  spread is never taken below what your shot spread alone makes. It is PREDICTED, and validate row V10 checks it.
- **The other goals** are shown beside the plan's goal, described and never called. To test one, make a plan
  with that goal.
- **The checks** never change the verdict; they say when the order could explain it:
  - order: the gap allowing for a steady drift through the session (least squares on kit and position);
  - fatigue: your second half against your first (the same block test), and the gap allowing for halves;
  - warm-up: the gap without the first pair of blocks, and the minutes after the warm-up at the first shot
    (under 5, ASSUMED, says warm up longer).
  The report says "the order could explain the gap" when allowing for it leaves less than half the gap
  (ASSUMED) or turns it round.
- **Confirmation**: sessions are taken in the order of the date in their name. "Not enough shots yet" decides
  nothing. The latest deciding session's verdict is "confirmed in a later session" when the deciding session
  before it said the same, and "did not hold in the later session" when it said something else (then neither
  is confirmed).

Every number on the report goes through one ledger with its label: MEASURED (or MOCK) for what the code computed
from the shots, PREDICTED for the noise floor, ASSUMED for the plan's thresholds and the kits, COUNT for counts.
The page is refused if any numeral on it has no ledger entry (report.check, the session report's own check).

## 5. The report

One page in the session report's look. The verdict in one sentence, then what it rests on, the status
("first session only" and so on) and the noise floor in plain words; those sentences are tagged Ghost's
coaching text. Then the kits as you stated them (ASSUMED), and one strip chart per goal: a row per session and
kit, orange dots for your shots (one per block for the zone, where a share per shot means nothing), a white tick
for the kit's median (its share for the zone, its spread for consistency) with its 95% interval, and a cyan box
and tick on the kit the plan's rule called better, only when it called one. A table gives every goal in every
session; then the order checks; then what is not measured.

What it does not measure, and says so on the page: spin; feel and comfort; the kit itself (string tension,
string type, frame weight, balance, stiffness: as you stated them, and strings settle as you play); for tennis,
the speed off the racket; and why the ball changed (your swing may have changed with the kit).

## 6. The MOCK cases

`equiplab.mock` makes up a player in each sport and two cases, each played twice to the same plan:

- squash drives: 40 m/s, shot SD 2 m/s, block drift SD 0.4 m/s; "faster": kit B adds 2.0 m/s (one shot SD).
- tennis first serves: 30 m/s to the bounce, shot SD 1.5 m/s, block drift SD 0.3 m/s; "faster": kit B adds
  1.5 m/s. The landing is drawn around the wide zone, with serve's landing uncertainty.
- "same": the kits do not differ at all. The kits are made-up text ("MOCK frame, strung at 25 lb (made up)").

Squash sessions are written as measure.build writes them and labelled by `python -m shotq label` in its own
process; tennis sessions are serve tables in serve's shape. The sessions' seeds (5 and 6) were picked so that
each case shows its true answer, which is not true of every seed: the rates in section 7 are the honest ones.
The verdicts, from `python -m equiplab score` on each:

| Case | Session 1 (2026-12-17) | Session 2 (2026-12-19) | Overall |
|---|---|---|---|
| squash, B faster | B is better | B is better | B is better, confirmed |
| squash, the same | no difference bigger than 2.2 m/s | no difference bigger than 1.8 m/s | the second, confirmed |
| tennis, B faster | B is better | B is better | B is better, confirmed |
| tennis, the same | no difference bigger than 1.5 m/s | no difference bigger than 1.2 m/s | the second, confirmed |

"Confirmed" is the status's short form: "confirmed in a later session". The overall verdict is the latest
session's.

## 7. The checks

`python -m equiplab.validate` (1000 made-up players per row; 72 s here). Each player is a whole
MOCK session played to a MOCK plan and scored by the same code as `score`. Printed output, unedited:

```
equiplab.validate: made-up players (equiplab.mock), every rate MOCK; the rule's thresholds ASSUMED.
Noise floor for 4 and 4 blocks: 2.89 block SDs by simulating the block test; the normal formula says 1.98.
V1 no difference, squash pace: false calls 6/1000 = 0.6% (95% 0.3 to 1.3%) [PASS] MOCK
V1   verdicts: B 2, A 4, no difference 980, not enough shots 14 of 1000 [REPORT] MOCK
V1   mean noise floor 1.79 m/s (PREDICTED) [REPORT] MOCK
V2 no difference, tennis pace: false calls 15/1000 = 1.5% (95% 0.9 to 2.5%) [PASS] MOCK
V2   verdicts: B 10, A 5, no difference 974, not enough shots 11 of 1000 [REPORT] MOCK
V2   mean noise floor 1.36 m/s (PREDICTED) [REPORT] MOCK
V3 no difference, squash pace, tiring 0.15 m/s a block: false calls 5/1000 = 0.5% (95% 0.2 to 1.2%) [PASS] MOCK
V3   verdicts: B 2, A 3, no difference 986, not enough shots 9 of 1000 [REPORT] MOCK
V3   mean noise floor 2.05 m/s (PREDICTED) [REPORT] MOCK
V3   order said to explain the gap 0/1000 = 0.0% (95% 0.0 to 0.4%) [REPORT] MOCK
V4 no difference, squash pace, block drift SD 1.0 m/s: false calls 24/1000 = 2.4% (95% 1.6 to 3.5%) [PASS] MOCK
V4   verdicts: B 8, A 16, no difference 974, not enough shots 2 of 1000 [REPORT] MOCK
V4   mean noise floor 3.07 m/s (PREDICTED) [REPORT] MOCK
V5 no difference, tennis zone rate: false calls 4/1000 = 0.4% (95% 0.2 to 1.0%) [PASS] MOCK
V5   verdicts: B 2, A 2, no difference 986, not enough shots 10 of 1000 [REPORT] MOCK
V5   mean noise floor 36.15 percentage points (PREDICTED) [REPORT] MOCK
V6 no difference, squash consistency: false calls 6/1000 = 0.6% (95% 0.3 to 1.3%) [PASS] MOCK
V6   verdicts: B 3, A 3, no difference 974, not enough shots 20 of 1000 [REPORT] MOCK
V6   mean noise floor 14.41 cm (PREDICTED) [REPORT] MOCK
V7 B faster by 1 shot SD, squash pace: A called 0/1000 = 0.0% (95% 0.0 to 0.4%) [PASS] MOCK
V7   B called 861/1000 = 86.1% (95% 83.8 to 88.1%) [REPORT] MOCK
V7   verdicts: B 861, A 0, no difference 136, not enough shots 3 of 1000 [REPORT] MOCK
V7 B faster by 1 shot SD, tennis pace: A called 0/1000 = 0.0% (95% 0.0 to 0.4%) [PASS] MOCK
V7   B called 886/1000 = 88.6% (95% 86.5 to 90.4%) [REPORT] MOCK
V8 B faster by 0.5 shot SD, squash pace, 8 blocks of 18: B called 267/1000 = 26.7% (95% 24.1 to 29.5%) [REPORT] MOCK
V8   verdicts: B 267, A 0, no difference 700, not enough shots 33 of 1000 [REPORT] MOCK
V9 no difference, squash pace, 12 blocks of 12: false calls 14/1000 = 1.4% (95% 0.8 to 2.3%) [PASS] MOCK
V9 B faster by 0.5 shot SD, 12 blocks of 12: B called 491/1000 = 49.1% (95% 46.0 to 52.2%) [REPORT] MOCK
V9   verdicts: B 491, A 0, no difference 409, not enough shots 100 of 1000 [REPORT] MOCK
V10 B faster by the true noise floor, squash pace (1.79 m/s): B called 788/1000 = 78.8% (95% 76.2 to 81.2%) [PASS] MOCK
V10   mean noise floor the players' own sessions gave 1.77 m/s (PREDICTED) [REPORT] MOCK
V10 B faster by the true noise floor, tennis pace (1.34 m/s): B called 795/1000 = 79.5% (95% 76.9 to 81.9%) [PASS] MOCK
V10   mean noise floor the players' own sessions gave 1.35 m/s (PREDICTED) [REPORT] MOCK
ALL PASS (72 s, 1000 players per row)
```

Read plainly:

- With no real difference, the lab called a kit in 0.4% to 2.4% of made-up players, under the 5% bar, also when
  the player tires through the session (V3) and when blocks drift a lot (V4). The rule is conservative: with 4
  and 4 blocks only a full separation can be called.
- It never called the wrong kit when B was really one shot SD faster (V7), and called B in 86% and 89%.
- At the plan's smallest effect worth calling, half a shot SD, 8 blocks call B about 1 time in 4 (V8). The
  gate's 80% is for a test over shots; a test over blocks is coarser. 12 blocks of 12 (the same 144 shots) call
  it about half the time (V9). That is why "no difference" always names its noise floor, and V10 checks the
  floor means what it says.
- The noise floor means what it says: with B faster by exactly the floor, B was called in about 79% of players
  (V10, the bar 70% to 90%).
- The zone rate is a blunt goal: its noise floor is about 36 percentage points with 8 blocks of 18 (V5).

## 8. Limits and assumptions, most serious first

1. No real session yet. Everything above is MOCK.
2. 8 blocks is coarse (section 7). If a small difference matters, plan more blocks (`--blocks 12` or 16) with
   fewer shots each; the order stays balanced.
3. d's 95% interval on the page treats every shot as independent, so it is narrower than the block test
   allows. The verdict rests on the block test, never on d's interval.
4. Tennis order is not checked: a serve table has no clock across clips, so the blocks are taken in the plan's
   order, and the report says so.
5. The squash zone is shotq's standard box around the session's one target; with a target per block
   (targetmode), the lab still judges against the session target in the labels.
6. The kit is never measured. Two kits that differ in more than one way (frame and strings) test the pair.
7. Feel, spin and comfort are not scored. A kit that adds spin and loses pace looks only slower here.

## 9. Files

- `services/equiplab/plan.py`: the sealed plan, its order, the gate and the session.yaml lines.
- `services/equiplab/data.py`: reading squash hit tables (with shotq's labels) and tennis serve tables.
- `services/equiplab/analysis.py`: each goal per kit, the verdict, the checks, confirmation.
- `services/equiplab/stats.py`: fixpolicy's statistics, copied word for word (a test checks the copy), and the
  two-sided test, the noise floor and the intervals.
- `services/equiplab/servezone.py`: serve's zone rule, copied (a test checks the text, and runs serve's own MOCK
  to check the counts).
- `services/equiplab/numbers.py` and `page.py`: the ledger and the HTML report.
- `services/equiplab/mock.py` and `validate.py`: the made-up players and the checks.
- `services/equiplab/__main__.py`: the commands.
