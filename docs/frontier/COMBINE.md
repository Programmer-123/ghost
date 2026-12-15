# COMBINE: the phone scouting combine for every Ghost sport

Report only. Nothing in the coach, the trial runner, the measuring code or the web app imports `services/combine`,
and the combine imports no other Ghost package (it reads their tables as files). Every number in section 7 was
printed by `python -m combine demo` (40 players a sport, seed 0) and is MOCK: made-up players from made-up
parameters, never a benchmark.

## 1. What it is

A player films a set drill on one phone (sometimes with the watch or a device they already own), and the combine
scores it the same way for everyone. Scouts and coaches see a board per drill: every player's score with a 95%
interval, tiers, and percentiles once the pool is big enough. A player sees their own card.

It is built to be fair before it is impressive:

- Only the first reps of a run count, in the order played, so nobody can film 60 and keep their best 20.
- Every counted run is pooled, not a player's best run.
- A measure ranks players only once a retest shows it gives the same answer twice (section 5).
- Numbers typed in from a radar, launch monitor or bat sensor are marked and do not rank unless the board says so.
- Players appear by code only, and only with consent to be shown to others.
- It never says what a player will become, and never scores injury risk.

The idea came from a friend's suggestion of an aiScout-style phone combine for tennis and cricket; aryan asked for
it across every Ghost sport (15 Dec 2026). Nothing here copies aiScout's code, drills or design.

## 2. A run

One drill, one player, one day, one unedited take. A run is a JSON file (schema `combine-run-v1`):

```
python -m combine template squash.drive_box --player P07
```

prints an empty run to fill in by hand. It is MOCK unless `--label MEASURED` says it is a real session. The fields:

- `player` a code (P07), never a name; `run` 1, 2, 3 ... per player and drill; `date` the day it was filmed.
- `adult_checked_by` who checked the player is 18 or over (adults only, see section 6).
- `capture`: `fps`, `single_take` (true: an edited or joined clip never counts), `placement` (GO or MOVE from the
  placement page, or null), `kit`, `conditions` (the drill's `split_by` fields, such as a cricket feed type),
  `source`.
- `cue`: null, or the one cue a coach gave before the after-cue reps.
- `reps`: each with `rep`, `t_s`, `block` (`test` or `before` count; `after` reps follow the cue and feed only the
  coachability score) and `values`, one per measure (null when not seen; a missing value stays missing).

`python -m combine check RUN.json` says whether a run counts and why not. A run does not count when it has fewer
reps than the drill asks, a frame rate below the drill's or a measure's floor, an edited take, a MOVE placement,
missing conditions, a PREDICTED label, no adult check, a run number given twice, or reps over the day cap across
the day's runs. Gaps in run numbers are noted, because a skipped run can hide a bad one.

## 3. The drills

Fourteen drills on ten sports, one JSON card per sport in `services/combine/cards/` (schema `combine-drill-v1`).
Status says where the numbers come from today: **ready** (a reader turns a Ghost table into a run), **needs_merge**
(the measuring code is in an open pull request), **needs_build** (MOCK runs, or numbers typed in by hand). Every
drill films on one phone; badminton, pickleball, baseball batting and boxing also read the watch, and a starred
measure needs the device it names (radar, launch monitor or bat sensor).

| Drill | Status | Reps a run (day cap) | Main measure | Other measures (* typed in from a device) |
|---|---|---|---|---|
| `squash.drive_box` | ready | 20 drives (80) | in_box | dist_to_target_m, height_spread_m, speed_top3_mps |
| `squash.ghost_6pt` | needs_build | 20 visits (80) | visit_s | visit_spread_s |
| `tennis.serve_box` | ready | 20 serves (60) | in_rate | dist_to_target_m, pace_proxy_top3_mps, radar_top3_mps* |
| `tennis.fh_depth` | needs_build | 20 forehands (80) | deep_rate | depth_spread_m |
| `badminton.clear_depth` | needs_build | 20 clears (80) | deep_rate | turn_top3_dps |
| `padel.bandeja_depth` | needs_build | 20 overheads (60) | deep_rate | depth_spread_m |
| `pickleball.dink_kitchen` | needs_build | 30 dinks (120) | in_kitchen_rate | clearance_spread_m, wrist_flick_deg |
| `table_tennis.fh_topspin` | needs_build | 30 forehands (150) | on_target_rate | landing_spread_m |
| `golf.seven_iron_start` | needs_build | 15 balls (60) | start_line_deg | start_spread_deg, carry_m* |
| `cricket.bowling_spell` | ready | 24 deliveries (42) | on_target_rate | radar_top3_mps* |
| `cricket.batting_feed` | needs_build | 20 balls faced (120) | middled_rate | commit_s |
| `baseball.pitch_zone` | needs_build | 20 pitches (40) | strike_rate | radar_top3_mps* |
| `baseball.tee_line` | needs_build | 20 swings (100) | line_drive_rate | bat_speed_top3_mps* |
| `boxing.shadow_jab_cross` | needs_build | 30 pairs (120) | jab_return_s | jab_speed_top3_mps, guard_up_rate |

`python -m combine drills` prints each card in plain words (what to do, how to film it, its safety lines). A
measure is one of four kinds: a rate (share of reps that hit), a median, the mean of the best three (top3), or a
spread (standard deviation). Split conditions keep unlike runs apart: a cricket batter facing a sidearm feed is
never ranked against one facing a bowling machine, nor a golfer with range balls against one with premium balls.

The three ready readers:

- `from-hits` turns a squash hit table (hits.parquet, a csv of it, or the coach's JSON fixture) into a
  `squash.drive_box` run: clean rows only, reference blocks never, in contact order. The box sits on the front
  wall, by default 0.75 m from the forehand side wall and 2.0 m high, 0.80 m wide and 1.0 m tall, cut 0.15 m above
  the tin and at the out line (`--box X,Y[,HALF_WIDTH,HALF_HEIGHT]` moves it).
- `from-serves` turns a serve table (`python -m serve table`) into a `tennis.serve_box` run: damp-ball serves
  never count, in is 1, out and net are 0, anything else is missing. Radar readings come only from a csv the player
  typed (`--radar radar.csv`, columns serve_id,mps).

- `from-bowling` turns one block of the bowling target report (`python -m bowltarget report`: its
  target_practice.json and deliveries.json) into a `cricket.bowling_spell` run. The block must be aimed at the
  combine's zone, a good length on the off-stump channel (the target page's presets: 6.00 to 8.00 m from the
  batter's stumps, 0.10 to 0.40 m to the off side), so every bowler is judged on the same zone; a good length is
  also where the camera behind the bowler resolves length best. In the zone is 1 and a miss is 0, as the report
  judged them; a full toss is 0 (it did not pitch in the zone); too close to call and not seen are missing.
  `--ball` (hard, tennis ...) is required. The radar speed is the typed pace over 3.6.

None of the three imports the package whose table it reads; a test checks their table formats and the bowling
presets in those packages' text instead, and one runs the bowling report's own MOCK session end to end.

## 4. Commands

Run from `services/`. Outputs go to `data/processed/combine/` (git-ignored) unless `--out` says otherwise, and a
file is never overwritten: the new one gets a -2, -3 ... suffix. Exit codes: 0 done, 1 a run did not count
(check and the three from- commands), 2 a bad request.

```
python -m combine drills --sport cricket
```
```
python -m combine from-hits ../data/processed/<session>/hits.parquet --player P00 --run 1 \
  --date 2026-12-20 --adult-checked-by aryan --label MEASURED
```
```
python -m combine from-serves ../data/processed/<day>/serve_table.json --player P00 --run 1 \
  --date 2026-12-20 --adult-checked-by aryan
```
```
python -m combine from-bowling ../data/processed/frontier/bowltarget/<day>/target_practice.json \
  ../data/processed/frontier/bowltarget/<day>/deliveries.json --block <block> --ball hard --player P00 --run 1 \
  --date 2026-12-20 --adult-checked-by aryan
```
```
python -m combine check ../data/processed/combine/runs/*.json
```
```
python -m combine board ../data/processed/combine/runs --consent <consent folder>
```
```
python -m combine card ../data/processed/combine/runs --player P07 --consent <consent folder>
```
```
python -m combine demo
```

`board` takes `--drill ID` (repeatable), `--owner P00` (owner codes need no consent record), `--allow-untested`
and `--include-entered`; when either of the last two is used the board says so at the top.

## 5. How the board scores and ranks

- **Score.** A player's counted reps from every run are pooled. A rate gets a Wilson interval; a median, top3 or
  spread gets a seeded percentile bootstrap (2000 resamples). Fewer reps than a measure's floor (10 for a rate, 5
  otherwise) means "not enough reps", never a guess.
- **Repeatable?** From players with two runs: ICC(A,1) between run 1 and run 2 (absolute agreement, McGraw and
  Wong), its interval (bootstrap over players), the SEM and the MDC95 (the smallest change bigger than noise).
  Fewer than 20 players retested: **untested**. ICC 0.75 or more ("good", Koo and Li 2016) with the interval's low
  end at 0.5 or more: **scout grade**. Anything else: **not repeatable enough to rank**, with an ASSUMED estimate
  of how many reps a run might need (Spearman-Brown, true only if rep noise is what holds it back).
- **Ranked.** Only scout-grade measures rank. An untested one ranks only with `--allow-untested`, and the board
  says so. A measure shown not repeatable never ranks. Numbers typed in from a device rank only with
  `--include-entered`.
- **Tiers.** Players whose intervals overlap the tier leader's share a tier. A new tier starts only where a
  player's interval clears the leader's, so two players a whisker apart are never ordered as if the gap were real.
- **Percentiles** (ties count half) only with at least 30 players in the pool; below that the board says how many
  more it needs.
- **Coachability (EXPERIMENTAL).** When a run has after-cue reps, the change in the main measure from the counted
  reps to the after-cue reps, with a bootstrap interval. It is "beyond noise" only when the interval leaves zero and
  the change is at least the MDC95. It never ranks anyone, and nothing yet shows it predicts how a player develops.

MEASURED and MOCK runs never share a board or a card.

## 6. Guards and consent

The guards live in code (`combine/guards.py`), not in the cards, so editing a card can't remove one.

- **Words.** Every drill card, board section and card is checked against its sport's banned phrases (the sport
  pack specs, section 8 "Forbidden advice") and the combine's own ("future pro", "talent score", "injury risk
  score" and others). A hit stops the page being written.
- **Cricket.** No elbow number is taken, shown or stored, and no measure id may hold "elbow": the 15 degree law is
  a lab-only test and pose is out by up to 18 degrees. The words legal, illegal, legality, chucking and throwing
  never appear for cricket. The bowling day cap is 42 deliveries.
- **Boxing.** Shadow boxing or bag work only; no sparring, no head contact.
- **Adults only.** Every run says who checked the player is 18 or over. The consent kit is for adults; juniors need
  a parental-consent and safeguarding kit first, which does not exist yet.
- **Consent.** The record is the session report's `ghost-consent-v1` (docs/frontier/REPORT.md), copied because the
  combine imports no other Ghost package; a test reads `report/consent.py` to check the copies still match. A
  player appears on a board only when their latest record ticks `show_others`; their own card needs `report`.
  Players who did not agree are left off the board and out of everyone's tiers and percentiles, and the board lists
  their codes so nobody wonders where they went.

## 7. The MOCK demo

`python -m combine demo` makes 40 MOCK players a sport (each sport has its own codes), 30 of them retested, a third
of each coachable drill's players with after-cue reps, two broken runs (an edited take, a short run) and two players
without `show_others`, then writes the board, the runs, the consent records and a card for the first player of each
sport with a ready drill. It runs in about 3 seconds. What the MOCK board shows (MOCK, from parameters Ghost made
up, so it says nothing about real players):

| Drill | Measure | ICC (95% interval) | On the MOCK board |
|---|---|---|---|
| squash.drive_box | in_box (main) | 0.731 (0.523 to 0.85) | not ranked; about 23 reps a run (ASSUMED) |
| squash.drive_box | dist_to_target_m | 0.799 (0.54 to 0.915) | ranked |
| squash.drive_box | speed_top3_mps | 0.927 (0.837 to 0.967) | ranked |
| tennis.serve_box | in_rate (main) | 0.807 (0.659 to 0.9) | ranked |
| tennis.serve_box | radar_top3_mps | 0.955 (0.919 to 0.972) | typed in from a device: not ranked |
| cricket.bowling_spell | on_target_rate (main) | 0.835 (0.698 to 0.907) | ranked |
| boxing.shadow_jab_cross | guard_up_rate | 0.679 (0.447 to 0.82) | not ranked; about 43 reps a run (ASSUMED) |

The point of the demo is the shape, not the numbers: a hit rate over 20 reps is often too noisy to rank on, which
is exactly the kind of thing the retest gate exists to catch before a scout sees an ordering.

## 8. Limits

- Every MOCK parameter is Ghost's own guess. Real repeatability is unknown until 20 real players run a drill twice.
- The top3 bootstrap interval is approximate (a maximum-type statistic bootstraps poorly); treat its interval as a
  rough guide.
- Cherry-picking whole runs is only flagged (gaps in run numbers); a player who films five days and submits one can
  still do it. Only a supervised session (a coach or Ghost's court unit) closes that.
- Eleven of fourteen drills have no Ghost measuring code yet: they run on MOCK or typed-in numbers.
- The bowling reader takes the report's judgement as it is, so a ball clicked in the air reads too full there and
  here alike (BOWLTARGET.md section 6).
- Scouts already have results data (ratings and rankings in tennis, pathway squads in cricket). A combine adds a
  skill number filmed the same way for everyone; it does not replace results, and nothing here has been shown to a
  scout yet.
- Adults only, for now.

## 9. Next

1. A first real retest: aryan and a few adult club players run `squash.drive_box` twice on different days, so the
   board's first real ICC replaces a MOCK one.
2. Readers for the needs_build drills as the sport packs land (tennis forehand, badminton clear, golf start line).
3. A board page in the web app, after the format settles.
4. A junior kit (parental consent and safeguarding) before any under-18 runs a drill.
