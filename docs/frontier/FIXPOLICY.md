# fixpolicy: how Ghost picks a fix

Report only. Nothing in Ghost imports this package yet; the session report (`services/report`) will read its
`fixpolicy.json` in a later change. Every rate below was printed by `python -m fixpolicy.validate` on simulated
players, so every one is MOCK. Every threshold that decides something was set by hand before any data and is
ASSUMED. No real session has been through it: the only real-shaped run is the coach's 24-drive MOCK table
(section 3).

## 1. What it is

aryan's question: how does Ghost suggest real technical improvements without reverting a player to "textbook"
technique, when good players with non-textbook swings play well and even top players make small adjustments?
This package is the answer written as code:

1. **Shared rules versus style.** A few things are physics every good player obeys (meet the ball in front,
   at a repeatable height, at a repeatable time, with a repeatable face). Those can be prescribed, but only when
   the rule is clearly broken AND the player's own misses track it. Everything else (how much they turn, their
   stance, their arm shape, backswing size, swing speed, wrist) is style: Ghost never prescribes it against the
   player's own data and never towards a population or pro norm. The package holds no norm values for style.
2. **A shot-count gate.** Nothing is advised until there are enough drives to tell the difference from chance.
3. **Level.** Recreational and club players get one fix, a shared rule first. Advanced players get no automatic
   technical fix: they get experiment mode, and tactics (not built).
4. **Experiment mode.** Tweaks read off the player's own shot-to-shot variation, tested by an A/B block plan
   whose analysis rule is written and sealed before the session is played.

It sits after `measure.build` (or on the coach's MOCK table) and before the report. It changes nothing.

## 2. How it works

### The table (`rules.py`)

One explicit table, one line of reason per entry, mapped to the hit table's real columns (`coach/hit_table.py`).

| Measure | Kind | Column | How a drive is read | Clearly broken (ASSUMED) |
|---|---|---|---|---|
| contact in front | shared rule | `hand_vs_front_foot_m` | its value, higher better | median below 0.0 m |
| height repeatable | shared rule | `contact_height_m` | distance from the block median | block sd above 0.10 m |
| timing consistent | shared rule | `hand_vs_front_foot_m` | distance from the block median | block sd above 0.10 m |
| racket face repeatable | shared rule | `forearm_roll_deg` | distance from the block median | block sd above 15 deg |
| shoulder turn | style | `shoulder_turn_deg` | its value | never |
| stance angle | style | `stance_deg` | its value | never |
| arm shape | style | `elbow_deg` | its value | never |
| swing speed | style | `hand_speed_mps` | its value | never |
| backswing size | style | `heading_change_deg` | its value | never |
| wrist release | style | `roll_rate_dps` | its value | never |
| contact height (level) | style | `contact_height_m` | its value | never |

The face's level cannot be judged: the watch's roll is zeroed on each block's calibration pose, so only its
repeatability is a rule. Timing has no column of its own; it is read as the contact point moving forward and back.

**No column yet** (listed in `rules.NO_COLUMN` and in every `fixpolicy.json`): kinetic chain order (hips, trunk,
arm, wrist; the mechanics package times it from skeletons, but the hit table holds no column), a still head and
the base under the body (balance at contact), grip, stance width, follow-through, and backswing shape beyond its
size. `peak_rot_dps`, `contact_x_m`, `contact_z_m` and `sync_unc_ms` are left out on purpose, with the reason in
`rules.LEFT_OUT`. A test checks every body and watch column of the contract is accounted for.

### Candidates (`policy.py`)

Only clean drives count. `pick` ranks drives by distance from the target on the front wall (`miss_m`). Within
each block of each session, the drives are split at that block's median into a better half and a worse half, and
each measure is centred on that block. So an instructed block ("hit late") or a good day cannot fake a
difference: only shot-to-shot variation inside a block counts. This matters on the coach's MOCK table, whose
"late" block turns the shoulders less and misses more: a first version split whole sessions and called shoulder
turn a fix on 23 drives for that reason alone. Within blocks it is "no clear difference" (section 3).

For each measure: d = (mean of the better half less mean of the worse half) / pooled sd, its 95% interval
(normal approximation), and a Welch t-test p value. A difference is significant when p <= 0.05 / m, m the
number of measures compared (Bonferroni).

- A **shared-rule** candidate is allowed when the rule is clearly broken, the better half differs in the rule's
  own direction, the difference is significant, and the gate passes.
- A **style** candidate is allowed when the better half already does it differently (significant, gate passed).
  The proposed change always points from the player's typical drive towards their own better half.
- **Rank**: the PREDICTED gain, the slope of the outcome on the measure across the player's own drives times the
  move to their better half's mean, in cm closer to the target. It is correlational, not a tested change; the
  next session tests it.

### The shot-count gate (`stats.py`)

    shots per group  n = ceil(15.7 / d^2),   drives needed  M = 2 n

15.7 = 2 (z_0.975 + z_0.80)^2: 80% power at 5% two-sided for a standardised difference d (the script prints
15.698 unrounded). Each candidate says "enough" or "not enough shots yet: N of about M drives". Sessions of the
same player are pooled with `--also` (refused for another player, the same session twice, or MOCK with real).
Below the gate nothing is advised.

One thing the formula hides, and the validation shows: d here is the observed d, so "n >= 15.7 / d^2" is the
same as |d| / SE >= sqrt(15.7 / 2) = 2.80 (printed by the script). The gate therefore works as a significance
bar of about p < 0.005, not as a promise of 80% power. For a true d of 0.3 it is passed about half the time at
the gate's own 350 drives (V3 below), which is what "gated until about 350" means in practice.

### Level

Stated by the player (`--level`), then checked. The data say advanced when the within-block sd of
`hand_vs_front_foot_m` and of `contact_height_m` are both at most 0.05 m AND no compared difference is clearly
bigger than |d| = 0.30 (the near end of its 95% interval, |d| less 1.96 SE, is at most 0.30), on at least 60
drives. 0.05 m, 0.30 and 60 are ASSUMED. The first version said "every |d| at most 0.30"; in a development run
on simulated advanced players it called only a small share of them advanced at 100 drives (the largest of 11
noisy d's is often above 0.30), so it was changed to the interval form before the validation below was printed.

- Data say advanced: treated as advanced, whatever was stated.
- Stated advanced, data disagree: treated as club, and the page says why.
- Data cannot check (too few drives or a missing column): the stated level, else club (ASSUMED).

Recreational and club: one fix, a shared rule first. Advanced: no automatic technical fix; any allowed candidate
is shown as a lead to test, with the experiment command; tactics are not built.

### Experiment mode (`experiment.py`)

`python -m fixpolicy experiment --goal pace|margin|timing|depth <session> [...]` judges every level measure as a
tweak for one goal: pace is ball speed; margin is clearance over the tin (`wall_y_m` less 0.48 m, ASSUMED tin
top); timing is the side error on the front wall (an ASSUMED proxy: early or late contact sends the ball wide or
in); depth is the first bounce's distance from the front wall, read only from the session's `shotq/labels.json`
and refused when absent. A tweak qualifies when its better-goal half differs by |d| >= 0.20 (ASSUMED); its
target is the player's own 75th percentile in that direction (25th going down; ASSUMED), so never outside their
observed range; at least 10 of their drives (ASSUMED) already reach it; and those drives did better on the goal
than the rest. Up to 3 are proposed. There is no gate here: the A/B session is the test.

The plan (`experiment_plan.json`, sealed with a SHA-256 of its content and its time): 4 blocks of 15 drives as
usual (A) alternating with 4 blocks of 15 with the tweak (B), the starting arm drawn by the seed. The analysis
rule is in the plan before any data: the B blocks' mean goal score less the A blocks' must beat chance by a
one-sided permutation test over blocks (all 70 ways of naming 4 of 8 blocks B, exactly), p <= 0.05, and must
hold again in a later session. The coach's retest rule (the gain beats `coach.baseline.DETECT_SE` = 2 standard
errors of the two groups' means) is printed beside it, not deciding.

`feasible` is not imported: its own isolation test forbids any importer. A feasible report can be passed with
`--feasible <json>` and is read as data; otherwise the plan says feasible was not asked, and that this matters
less here because every target is inside the player's own observed range.

`python -m fixpolicy experiment-score --plan <plan.json> <session> [--earlier <score.json>] [--by-order]` scores a
finished session. Blocks are found by name (name them as the plan says in session.yaml), or with `--by-order` in
runs of 15 in hit order. A block needs 10 drives with the goal measured; with fewer than 4 good blocks of each arm
it says "cannot score yet". It also reports whether the tweak's own column moved the planned way. It refuses a
session the plan was made from, a changed plan, a MOCK plan on real data (or the reverse), another player, and an
`--earlier` score that is not of this plan or not from an earlier session. Verdicts: "beat chance; confirm it in a
later session", "did not beat chance", "confirmed: beat chance in two sessions", "did not hold in the later
session".

### Commands (from `services/`)

```
python -m fixpolicy pick ../data/processed/sessions/<session> --level club
```
```
python -m fixpolicy pick ../data/processed/sessions/<s1> --also ../data/processed/sessions/<s2>
```
```
python -m fixpolicy experiment --goal pace ../data/processed/sessions/<session>
```
```
python -m fixpolicy experiment-score --plan <experiment_plan.json> ../data/processed/sessions/<ab session>
```
```
python -m fixpolicy.validate
```

`mock` in place of a session folder reads the coach's MOCK table. Outputs go to
`data/processed/frontier/fixpolicy/<session>/` unless `--out` says otherwise; never under `docs/showcase`,
`data/raw` or inside a session folder it reads. Exit 0 written, 2 bad input.

## 3. The checks

`python -m fixpolicy.validate` (500 simulated players per row, A/B rows 2000 sessions; about 86 s on one
thread). Each player's columns are drawn from made-up normals (`simulate.BASE`); one column may carry a planted
effect of size d between the better and worse halves. Printed output, unedited:

```
fixpolicy.validate: simulated players, every rate MOCK; thresholds in rules.py and policy.py ASSUMED.
Gate constant: 15.7 written, 2 (z_0.975 + z_0.80)^2 = 15.698.
With the observed d the gate is |d| / SE >= sqrt(15.7 / 2) = 2.80.
V1 big break, 40 drives: called 276/500 = 55.2% (95% 50.8 to 59.5%) [REPORT] MOCK
V1 big break, 80 drives: called 466/500 = 93.2% (95% 90.6 to 95.1%) [PASS] MOCK
V1 big break, 120 drives: called 497/500 = 99.4% (95% 98.3 to 99.8%) [REPORT] MOCK
V2 unusual style, 80 drives: pushed to turn more 0/500 = 0.0% (95% 0.0 to 0.8%) [PASS] MOCK
V2 unusual style, 80 drives: told to turn less 370/500 = 74.0% (95% 70.0 to 77.7%) [REPORT] MOCK
V2 unusual style, 200 drives: pushed to turn more 0/500 = 0.0% (95% 0.0 to 0.8%) [PASS] MOCK
V2 unusual style, 200 drives: told to turn less 500/500 = 100.0% (95% 99.2 to 100.0%) [REPORT] MOCK
V3 subtle d=0.3, 100 drives: called 34/500 = 6.8% (95% 4.9 to 9.4%) [REPORT] MOCK
V3 subtle d=0.3, 200 drives: called 122/500 = 24.4% (95% 20.8 to 28.4%) [PASS] MOCK
V3 subtle d=0.3, 350 drives: called 226/500 = 45.2% (95% 40.9 to 49.6%) [PASS] MOCK
V3 subtle d=0.3, 500 drives: called 364/500 = 72.8% (95% 68.7 to 76.5%) [REPORT] MOCK
V4 no effect, 80 drives: any fix 13/500 = 2.6% (95% 1.5 to 4.4%) [PASS] MOCK
V4 no effect, 200 drives: any fix 15/500 = 3.0% (95% 1.8 to 4.9%) [PASS] MOCK
V4 no effect, 350 drives: any fix 18/500 = 3.6% (95% 2.3 to 5.6%) [PASS] MOCK
V5 advanced player, 100 drives: treated advanced 498/500 = 99.6% (95% 98.6 to 99.9%) [PASS] MOCK
V5 says advanced, big break, 100: treated club 500/500 = 100.0% (95% 99.2 to 100.0%) [PASS] MOCK
V6 A/B, no effect, 8 blocks of 15: passed 94/2000 = 4.7% (95% 3.9 to 5.7%) [PASS] MOCK
V6 A/B, effect 0.5 sd: passed 1497/2000 = 74.9% (95% 72.9 to 76.7%) [REPORT] MOCK
ALL PASS (86 s, 500 players per row)
```

What the rows say, all MOCK:

- **V1, a big shared-rule break** (contact behind the front foot, planted d = 1.0): called at 80 drives in 93.2%
  of players, at 40 drives in 55.2%.
- **V2, an unusual style** (very little shoulder turn, best drives turn even less): never pushed towards more
  turn, the way a norm would point (0 of 500 at 80 and at 200 drives); told to turn less, as their own best drives
  do, in 74.0% at 80 drives.
- **V3, a subtle d = 0.3 personal effect**: 6.8% at 100 drives, 24.4% at 200, 45.2% at 350, 72.8% at 500. Gated
  until about 350, in the sense of the gate's own size; it is not a hard wall (see the note on the gate).
- **V4, no effect**: any fix at all in 2.6% to 3.6% of players, below the 5% bar at every size tried.
- **V5, level**: simulated advanced players are recognised (99.6% at 100 drives); a stated "advanced" with a big
  break is treated as club (100%).
- **V6, the A/B test**: false pass 4.7% with no effect; 74.9% power for a 0.5 sd shift in the B blocks.

**On the coach's MOCK table** (printed by `python -m fixpolicy pick mock`, 24 drives, 23 clean, all MOCK): nothing is
advised. The closest candidate is contact height (style): "not enough shots yet: 22 of about 64 drives". Shoulder
turn passes the gate (d = +1.27 within blocks, about 20 drives needed) but not the significance bar (p = 0.008
against 0.05 / 11 = 0.0045), so it is "no clear difference". No shared rule is broken. Experiment mode finds no
tweak for pace, margin or timing (23 drives cannot put 10 at a 75th percentile) and refuses depth (no bounces).

Tests: `python -m pytest fixpolicy -q` (23 tests): the table maps to real columns and accounts for every body and
watch column; the gate's constant and sizes; the exact block permutation; halves split within blocks; the policy
on seeded simulated players (a break is called, a rule that holds is never prescribed, style never points away
from the player's own better half, the level rules); every command end to end on MOCK tables, including an A/B
session that beats chance, is confirmed by a later one, and every refusal; isolation and the text rules.

## 4. The court test (not run)

No real session has been through this package. The first one should be read against these, before looking:

- `pick` on aryan's first data session with at least 100 clean drives. Hypothesis: no shared rule is clearly
  broken for him (a club player who has played for years), so any fix it gives is style from his own better half.
- An experiment plan written from that session, then played as its 8 blocks in a later session, and scored.
  It counts only if a third session confirms it.

## 5. Limits and assumptions, most serious first

1. **The simulated players are kind to the method.** One planted effect, normal columns, independent drives, no
   fatigue, no instructed blocks, one block per session. Real drives drift within a block and measures are
   correlated (contact height, contact point and the face move together), which would raise V4's false-advice
   rate. The 5% bar is met with room on these players, not proven on real ones.
2. **A correlation inside a block is not a cause.** "Your better drives turn further" can mean the better feeds
   let you turn further. The policy only prescribes what the player already does on their better drives, and
   prints the gain as PREDICTED, but the retest (report section 3d, or experiment-score) is what can show a cause.
3. **Every threshold is ASSUMED**: the four "clearly broken" lines, the level rule's 0.05 m, 0.30 and 60 drives,
   the experiment's 0.20, 75th percentile and 10 drives, the 0.48 m tin, and the timing proxy. None is measured.
4. **The gate is a significance bar in disguise** (section 2). It controls false advice but does not promise 80%
   power, and a subtle effect is missed half the time at its own drive count. The "about M drives" it prints uses
   the observed d, which is noisy at small N (on the MOCK table one candidate says 64 drives and another 13762).
5. **The shared rules Ghost cannot see yet are the important ones.** Kinetic chain order and balance at contact
   have no hit-table column, so they are never checked. The face rule relies on the watch.
6. **Pooling ignores who changed between sessions.** `--also` pools sessions of the same player id; it cannot tell
   whether the player changed their swing in between, beyond centring each block.
7. **A/B blocks alternate rather than being fully randomised**, so the permutation test assumes the blocks are
   exchangeable under no effect. Alternation cancels a steady trend (fatigue) mostly, not fully.
8. **Tactics are not built.** An advanced player is told so; nothing models which shot wins points.
9. **Nothing reads `fixpolicy.json` yet.** Wiring it into the report is a later change, and the report's own fix
   finder (`coach.tools.find_smallest_fix`) still picks the report's fix today.
