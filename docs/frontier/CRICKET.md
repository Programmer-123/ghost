# CRICKET: the fast bowling and batting packs, and their reports

Owner: aryan.

Report only. Nothing in measure, the coach, the pipeline or the trial code imports `services/cricketpack` or
the two cricket packs, and a test checks that. Ghost gets no new measuring code here: the reports read a session
file and run the pack's guards, kit tiers and rules over it. No real session has been through it yet. Every
number below was printed by `python -m cricketpack report` on a made-up session, so every one is MOCK, except
the pack's own settings (ASSUMED) and counts (COUNT).

## 1. What it is

Two v2 sport packs, ported from the spec seeds (`cricket_bowling.md`, `cricket_batting.md`), and a small
package that turns one session into one page.

- `services/strike/packs_v2/cricket_fast_bowling.json`: the fast seam delivery. Its events are foot strikes
  (back foot, front foot) and a release. There is no impact.
- `services/strike/packs_v2/cricket_batting.json`: the front-foot drive (build first) and shot selection.
- `services/cricketpack/`: `python -m cricketpack mock` makes a MOCK session, and `python -m cricketpack report`
  writes the page and its json.

Both packs lint clean with the engine core's `lint_v2`. Every cue is LORE and signed off by nobody, so none is
ever shown as advice. The cricket specs list no candidate rules and no values marked (T).

## 2. Safety first: the gates and the words Ghost never says

**The workload gate.** The ECB fast-bowling limits (Dec 2025) are a hard gate in the bowling pack: most overs
in a spell and in a day, by age. 11 and under 4 and 8; 12 to 13 5 and 10; 14 to 15 5 and 12; 16 to 17 6 and
15; 18 to 19 7 and 18. A second gate carries the older rule of at most 4 days in 7 and 2 in a row. The engine
core's load ledger counts every delivery and is asked before each one, as the retest loop would ask it. When
it says stop, no more deliveries are asked for. With no age it stops and asks for the age. A coach's written
plan can only stop it sooner. Every delivery counts, extras too, so it stops sooner, never later. The days rule
applies at every age, which is the careful reading.

**The 15 degree elbow rule: no verdict.** The ICC rule is tested only in a lab, and a phone's pose estimate is
off at the elbow by about as much as the tolerance itself. So Ghost never judges a bowling action, never calls
anyone a chucker, and has no elbow measure at all. `legality.verdict()` always says NO VERDICT, whatever it is
given. The research's neutral "a coach may want to review" note exists but is off by default, and nothing in
Ghost can turn it on.

**Forbidden words.** The bowling pack blocks "legal", "illegal", "legality", any form of "chuck" and "throw",
"suspect action", "elbow extension", "straighten your elbow" or arm, any number next to the word elbow, and
any mention of the 15 degree limit or the ICC tolerance. The batting pack blocks advice to take the helmet off
and to straighten the backlift. The engine core runs this check on every sentence the report writes for the
player; one hit and the page is not written. There is a test per phrase and a list of accusing sentences that
must all be blocked.

**Helmets.** A batting session with a hard ball shows the ECB reminder: a helmet with a faceguard, in practice
too, required under 18.

## 3. The bowling report

```
python -m cricketpack mock --sport bowling --out <folder>
```
```
python -m cricketpack report <folder>/session.json --out <folder> --bowltarget <target_practice.json>
```

It shows three things.

1. **The load ledger.** Overs and deliveries per spell and for the day against the gate for your age, the week,
   the days in 7 and in a row, any delivery bowled after the ledger said stop, and the status in one line: hard
   stop, spell over, ask the age, or within every gate. The MOCK day is a 15-year-old's three spells of 30, 30
   and 12 deliveries after two earlier days that week. It printed "Hard stop: no more fast bowling today", with
   72 deliveries, 12 overs, against the day limit of 12 overs for ages 14 to 15.
2. **Release consistency.** The median and SD of each measure the session has, over the day and per spell,
   with a dot per delivery. Spread is described, never judged. The MOCK has a planted drift through the day,
   and the front knee's spell medians fall across the spells.
3. **Line and length**, when the bowling target practice report (`docs/frontier/BOWLTARGET.md`) has a
   `target_practice.json` for the session: per block, in the zone of those judged. Too close to call is judged
   and never counted in, as that report says. On its MOCK file the page said 23 of 48 judged deliveries pitched
   in the zone you set (48%). That package keeps importers out, so cricketpack reads its files only, and a test
   checks its source still writes the keys read here. With `--deliveries` its `deliveries.json` also gives
   release height, front knee angle and radar pace, joined by delivery id.

## 4. The batting report

```
python -m cricketpack mock --sport batting --out <folder>
```
```
python -m cricketpack report <folder>/session.json --out <folder>
```

**Feed matching.** Batters time a machine, a sidearm and a bowler differently, so deliveries are compared only
with deliveries from a matching feed: the same type and ball, and a typed speed within 5 km/h (ASSUMED). Each
feed gets its own section and nothing is pooled. The MOCK has a machine at a typed 110 km/h (60 deliveries) and
throw-downs (20), reported apart. A retest must use the same feed.

**Shot selection by zone.** Each delivery's length band (yorker, full, good, short) and line band (leg, stumps,
off, wide) come from its bounce point, or from a band typed for a machine setting. The edges are ASSUMED,
written before any session and close to the target practice presets. For each band and shot the page shows
how many, how many scored, how many were safe (no false shot, not out) and runs a ball. Against each length it
names the shot that went best only when the shot gate passes; otherwise it says how many of each a gap that
size would need.

**What your good outcomes did differently.** Within one feed and one shot, each measure your kit covers is
compared between the good outcomes (safe and scored) and the rest.

**The shot gate.** A gap is called only when each group has at least 15.7 / d squared deliveries (80% power at
5% two-sided for the d seen, fixpolicy's rule, copied with a test on the constant), and never fewer than 8. With
the observed d it also works as a strict significance bar, so a called gap is a lead to try, not a proven cause.
On the MOCK machine feed it called one gap, the planted one: good front-foot drives had the front foot 0.39 m
from the pitch of the ball against 0.59 m on the rest (d -1.94). Head offset and early commit were not called.

The mock's seed (2) was picked so the planted gap is the only one called. Across seeds 0 to 299 the gate called
a gap that is not there 5 times for head offset and 3 times for early commit, out of 300 each. A test checks the
rate stays under 5% over 100 seeds.

## 5. Not measured

A measure the player's kit doesn't cover is NOT MEASURED, through the engine core's kit tiers, even when a
number is in the file:

- release speed needs a radar gun;
- bat speed and impact location need a bat sensor;
- the watch's front-foot shock needs the watch.

Beyond the kit, Ghost has **no cricket measuring code** at all. No code finds the foot strikes or the release
in a clip, or measures hip and shoulder separation, side-bend, stride to the pitch or head offset for cricket.
Every value in a session comes from the file: made up by the mock, or from other tools (the target practice
report's clicks, a radar). Alignment from one camera behind the arm is low confidence even when it is
measured. Swing, seam, bounce and bat path are not modelled.

## 6. The page

The page has equiplab's look: pure black, orange #FF8A3D for what the player did, cyan #5BE7F0 for the target
or the limit (the gate's cap, the zone, a shot the gate called), and amber for MOCK with a banner. Every number
goes through a labelled ledger (the session report's, with cricket's units). Before anything is written the
page runs the number check: a numeral with no ledger entry refuses the page. Files are only ever new, never
overwritten. Writing under data/raw, data/processed/trials or docs/showcase is refused.

## 7. Files and tests

`services/cricketpack/`: `packs.py` (load, lint, the forbidden check), `session.py` (the session file),
`mock.py`, `bowling.py`, `batting.py`, `gate.py`, `legality.py`, `targetfiles.py`, `numbers.py`, `page.py`,
`io.py`, `cli.py`.

```
cd services
```
```
python -m pytest -q cricketpack strike/tests/test_engine_pack_v2.py strike/tests/test_engine_guards.py
```

## 8. Open questions for aryan

- The batting pack's feed type was a measure in the seed (kit "manual"). No kit tier is manual, so it is a
  style input here, beside the shot and the ball.
- The days rule (4 in 7, 2 in a row) comes from older directives and is applied at every age.
- The target practice table's front knee angle is taken as this pack's front knee at release; its trunk tilt is
  not mapped to side-bend, because the words differ.
