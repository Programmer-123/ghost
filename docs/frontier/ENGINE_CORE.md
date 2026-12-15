# ENGINE CORE: pack v2, the labelled solver and the guards

Owner: aryan.

Report only. This is Phase 0 of the sports engines spec (items 1, 3 and 4 of its build order). Nothing in
measure, the coach, the pipeline, the trial runner or the rest of `services/strike` imports any of it, and a
test checks that. The two ported packs prove the schema; they are not wired into the product. Every number the
tests make is MOCK. Every pack number is ASSUMED unless it says otherwise.

## 1. What it is

One engine, many sports. The core never names a sport (the strike kernel's word check covers the new files
too). A sport is a pack: a JSON file in eight parts (skills, measures, rules, faults, physics, capture, levels,
guards) plus the player's style inputs. The core reads the pack, checks it, and gives four things:

- a **lint** that says, in plain words, what a pack is missing
- a **physics solver** whose every output is PREDICTED and shows each coefficient's label and source
- **guards**: a forbidden-advice check on every coach message, and a load ledger with hard gates
- **kit tiers**: a measure the player's kit can't see is "NOT MEASURED", never guessed

## 2. The files

All in `services/strike/kernel/` unless said.

| File | What it does |
|---|---|
| `labels.py` | the six labels, and a coefficient's basis (SPEC, PUBLISHED, DERIVED, PHYSICS and more) |
| `pack_v2.py` | the v2 schema and the reader for a pack's JSON |
| `adapt_v1.py` | a v1 pack as a v2 pack; the v1 pack rides along so the v1 kernel keeps working |
| `lint_v2.py` | the v2 lint (labels, guards, kit tiers, cues, candidates); v1-adapted packs run the v1 lint too |
| `flight.py` | the solver: gravity, drag, lift (Magnus), bounces off flat planes |
| `guards.py` | the forbidden-advice check |
| `ledger.py` | the load ledger and its hard gates |
| `style.py` | style inputs pick rules; own-best targets |
| `kit.py` | kit tiers per measure |
| `contact.py` | event types only (impact, release, foot_strike, external_reference, none) |
| `services/strike/packs_v2/` | `squash_forehand_drive.json`, `tennis_serve.json` and a small loader |

Contact fusion (sound, watch shock and video agreeing on a contact time) is left out on purpose: another part of
the project owns it. `contact.py` only defines the events it would hand over.

## 3. Labels

Every number says where it came from. A pack coefficient is MEASURED, CALIBRATED, ASSUMED or MOCK, and also
gives its basis and its source. A spec value (the ball's mass) is ASSUMED with basis SPEC: Ghost did not weigh
your ball. A value the spec marks (T), not re-checked against its source, must stay ASSUMED and carry a note;
lint refuses anything else. CALIBRATED only comes from a calibration step. A coefficient with no number yet (a
court restitution that needs a drop test, or the court type you pick) has an empty value, and the solver refuses
to run on it rather than fill it in.

## 4. The solver

`fly()` integrates the ball with a fixed-step Runge-Kutta method. Forces: gravity, drag (Cd), and lift (Cl)
along the spin axis crossed with the velocity. A plane (a floor, a front plane, a side) has a restitution for the
speed into it and a share of the speed along it that is kept. The contact time inside a step is found by
bisection. It is simple on purpose: spin stays constant, Cd and Cl don't change with speed, and a bounce does not
change spin.

The tests check it against answers you can work out by hand:

- no drag: the path is the textbook parabola, and the range on flat ground is v^2 sin(2a) / g
- a drop with drag: speed follows v_t tanh(g t / v_t) and reaches the terminal speed
- lift alone, no gravity: the ball goes round a circle of radius 2m / (rho Cl A) at constant speed
- a bounce keeps cor^2 of the energy, so the ball comes back to cor^2 of the drop height
- the squash pack's derived floor restitution (0.50 to 0.55 warm, about 0.35 cold) is the square root of the
  WSF rebound spec (0.25 to 0.30, and at least 0.12)

## 5. Guards

**Forbidden advice.** Each pack lists phrases (and, where a phrase can't say it, patterns with an example) that
the coach may never output: "bigger backswing" for squash, "more layback" for the tennis serve. `screen()` runs
on a message before it is shown; one hit blocks it, and nothing of it is shown. Phrases match whole words, so a
ban on "spar" never blocks "spare". There is a test per phrase, and lint checks that no cue, drill or rule of a
pack trips its own list.

**Load ledger.** Reps per spell, session, day and week, labelled COUNT. Hard gates stop the retest loop. The test
writes the ECB fast-bowling gate (overs per spell and per day by age) and the 4-days-in-7, 2-in-a-row rule as
v2 gates and checks the loop stops at each limit. When a gate depends on age and no age is given, it stops and
asks. A coach's plan below the gate stops the loop sooner; a plan above it does not lift the gate.

**Cues.** A fault's cue is shown only once a coach signs it off. Every cue in the ported packs is LORE or a
paraphrase, unsigned, so none is shown as advice. Candidate rules (from research) carry the tag
FROM RESEARCH, TO BE TESTED ON COURT and a hypothesis id (pending until the stroke-bank file is pushed), and are
never advice.

**Style.** Style inputs (grip, stance, hand, backhand type) pick which rules apply, for example the
one-handed-backhand wrist rule. They never set a target. A style target is the median over your own best
strikes by outcome, and has no value when there are too few.

**Kit tiers.** phone, phone+watch, phone+tape, second_camera, launch_monitor, radar, bat_sensor, bag_sensor,
marked_ball (and "other" for a v1 sensor the adapter could not place). A measure your kit doesn't cover comes out
NOT MEASURED with no value, even if a number was handed in.

## 6. v1 packs

Nothing in the v1 kernel changed. `from_v1()` maps each v1 feature and outcome to a v2 measure and each v1 gate
to a quality guard that passes exactly the same values. The caller must say the event type (a v1 pack does not
name one). The test adapts all eight v1 packs and checks they lint clean under both lints.

## 7. How to try it

```
cd services
```
```
python -m pytest -q strike/tests/test_engine_flight.py strike/tests/test_engine_pack_v2.py
```
```
python -m pytest -q strike/tests/test_engine_guards.py strike/tests/test_engine_isolation.py
```

## 8. Not done, and open

- Contact fusion (item 2 of the build order) is not here.
- The packs are not wired into measure, the coach or the trial runner.
- The squash front plane and floor friction still need the on-court drop test; the tennis court restitution
  is the user's input. The solver refuses to run on them until then.
- Air density and gravity were added in the port (the seeds don't have them); both ASSUMED.
- When a coach's written plan allows more than a hard gate, the gate still stops the loop. The spec says the
  ledger never overrides a coach's plan; this reading keeps juniors safe but needs aryan's call.
