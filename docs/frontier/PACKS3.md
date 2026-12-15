# PACKS 3: the golf 7-iron and boxing

Owner: aryan.

Report only. These are items 6 and 9 (boxing only, not table tennis) of the sports engines build order: two more
sport packs on the engine core (see ENGINE_CORE.md), with reports in packdemo the way PACKS2.md describes. Nothing
in measure, the coach, the pipeline or the trial code imports them, and a test checks that. Every session the demo
reports is made up and labelled MOCK. Every pack number is ASSUMED unless it says otherwise.

## 1. What was built

- `services/strike/packs_v2/golf_7iron.json`: the full 7-iron swing as a v2 pack.
- `services/strike/packs_v2/boxing.json`: the jab and the cross, with defence, as a v2 pack.
- `services/packdemo/golf.py` and `services/packdemo/boxing.py`: each pack's own report parts.
  `python -m packdemo mock --pack golf_7iron` (or `boxing`) makes a MOCK session, and `report` turns it into a page.

Both packs lint clean and are listed in `strike/packs_v2/__init__.py`, so the engine core's own tests check them too.
Every cue is LORE and unsigned, so none is shown as advice. Neither spec lists a candidate rule.

## 2. The golf 7-iron

**The launch-monitor tier.** Face angle, club path and club speed come only from a launch monitor: golf.md says a
phone cannot measure them, and the research says not to the 1 degree a fix needs. These numbers are their own kit
tier. In the ledger each carries `tier: launch_monitor`; on the page it carries a LAUNCH MONITOR tag beside its
MEASURED (or MOCK) label. With no launch monitor in the kit they are NOT MEASURED, even when the file holds a number.
The start line and the curve seen on video only infer the face; they carry the phone tier and are never turned into
a face number. The strike point needs impact tape (`phone+tape`).

**Outcome.** How far off the target line the ball started, either side. A good swing starts within 2 deg
(ASSUMED, about 5 m at 150 m). The curve's direction is a word (left, straight, right): it is counted, never given a
median or put through the gate.

**Style picks rules.** Hand, grip, plane and stock shot. The stock shot picks how the curve is read (a fade's curve
to the right is your pattern, not a fault); a left hand picks the mirror rule. No rule has a target. The published
tempo (3 to 1, a 0.31 s downswing) and the face's 75% share of the start are reference only.

**No flight.** golf.md gives the ball's mass and size (Rules of Golf bounds), a (T) iron spin, and lift and drag
only as "published curves" with no numbers; research/golf.md says they were not sourced. The pack leaves `drag_cd`
and `lift_cl` empty, so the strike solver refuses to fly a golf ball, and the page says so and why. A flight would
also need launch data (ball speed, launch angle, spin), which only a launch monitor measures.

**What is never said.** golf.md's two: "bigger X-factor" and "more hip-shoulder separation". golf.md bans the second
for recreational players; the core check has no levels, so the pack bans it at every level. Two patterns come from
research/golf.md section 9 and need aryan's sign-off: any push toward a larger X-factor, and "more side-bend".

**Load.** golf.md names ball count per session, with no limit. The ledger counts swings and never stops.

## 3. Boxing

**Shadow and bag work only.** This is the hard gate. A session whose mode is not shadow or bag (the pack's
`capture.modes`) is refused before anything in it is read, and so is any rep that names a head, chin, jaw, temple or
face as its target: Ghost never tracks or scores head contact. A shadow rep has a `none` event and a bag rep an
impact event, and nothing else. In bag work the watch is taken out of the kit (it is never worn under a wrap or
glove), so fist speed and return time are NOT MEASURED. Force comes only from a bag or glove sensor; it carries a BAG
SENSOR tag and is never estimated from video.

**Per punch, and defence.** The jab and the cross are read apart, each with its own outcome (peak fist speed from the
watch, higher is better), its own good half (the faster half of that punch, ASSUMED: there is no landing to score)
and its own shot gate. Defence is the guard and the return on every punch (research/boxing.md section 1): the rear
hand on the jab, the lead hand on the cross and the time back to guard, summed up in their own section. The lead-hand
rule comes from research S3, not boxing.md, and a Philly shell guard does not pick it (that guard protects with the
shoulder by design).

**No flight.** Boxing has no ball; the solver is not used and no fist path is drawn. The pack's only coefficients are
the published jab speeds (Liu et al. 2022), reference only, never a target.

**What is never said.** boxing.md's six: spar, sparring, head shot, knock, damage, hurt (whole words, so "spare" is
fine). The pack adds patterns that are Ghost's own and need aryan's sign-off:

- other forms of spar and knock (sparred, knockout, knockdown);
- any head, chin, jaw, temple or face as a target ("aim the cross at his chin");
- any judgement of safety ("you're safe", "safe to keep going"): Ghost never judges a boxer's safety;
- medical words and advice: concussion, diagnosis, "through the pain", "ice your wrist", painkillers.

Lint checks that no cue, drill or rule trips the list, and the tests check that the whole visible page does not.

**Load.** boxing.md names rounds per session as the load and gives no limit, and no head-contact limit. Because Ghost
never tracks head contact, there is nothing for a head-contact gate to count. The ledger counts jabs and crosses and
never stops; the page shows the rounds. A zero limit (no sparring at all) can't be a ledger gate (lint wants limits
above zero), so it lives in the session check instead.

## 4. The reports

Same look and rules as PACKS2.md: orange for what the player did, cyan for the own best and a called gap, amber for
MOCK. Every page (all four packs now) has the MOCK banner, ends with **the number ledger** (every entry with its label,
kit tier and, where it holds no numeral of its own, its source), and states **the shot gate**: a gap is called only
when each group has at least 15.7 / d squared strikes, and never fewer than 8.

**How often it is fooled.** Over 200 seeds at the default kit:

- golf (one planted gap: straighter starts move the pelvis less toward the ball) called the planted gap 199 times,
  and a gap that was not there 2 times in 400 measure-sessions;
- boxing (two planted gaps: faster jabs drop the rear hand, faster crosses turn the trunk more) called the planted
  gaps 397 times in 400, and a gap that was not there 13 times in 1,200 measure-sessions.

With a launch monitor in the kit the golf gate also calls the face angle on most seeds. That gap is real in the mock
(the start follows the face, as the D-plane says), not a false call. The default seed (5) calls only the planted gaps
in both mocks at the default kit.

## 5. How to try it

```
cd services
```
```
python -m packdemo mock --pack golf_7iron --out /tmp/packdemo/golf
```
```
python -m packdemo report /tmp/packdemo/golf/session.json --out /tmp/packdemo/golf
```

Add `--kit phone,watch,tape,launch_monitor` to the mock to see the launch-monitor tier. Use `--pack boxing` for the
boxing page. The tests:

```
python -m pytest -q packdemo strike/tests/test_engine_pack_v2.py strike/tests/test_engine_guards.py
```

## 6. What changed outside the new files

- `strike/packs_v2/__init__.py` lists the two packs.
- `strike/tests/test_engine_pack_v2.py` adds golf_7iron and boxing to the packs whose spec lists no candidate rules.
- packdemo: `analysis.py` now reads any pack's outcome (golf's start line, boxing's fist speed, higher is better),
  takes the watch out in boxing bag work, and counts load per skill; `page.py` adds the kit-tier tag and the number
  ledger section to every page; `session.py` checks the boxing mode, skills and head targets, and that a golf curve is
  -1, 0 or 1; `numbers.py` adds units; `mock.py` and `cli.py` add the two mocks and `--kit`.
- `packdemo/tests/test_isolation.py` checks PACKS3.md and the two new pack files too.

## 7. Not done, and open

- The packs are not wired into measure, the coach or the trial runner, and Ghost has no golf or boxing measuring code.
- Every forbidden entry beyond golf.md's two and boxing.md's six needs aryan's sign-off (sections 2 and 3).
- The boxing lead-hand measure and rule (research S3) and the Philly-shell style rule are not in boxing.md.
- No golf flight until a source gives drag and lift numbers (and a launch monitor gives launch data).
- No load limits: neither spec gives one. If aryan wants a rounds limit, it is one line in the pack's load gate.
- Iron spin is marked (T) and stays ASSUMED with a note; check it before it becomes a default.
- Bag mode reads force only from a bag sensor; the mock is shadow work, so the bag page is tested, not shown.
