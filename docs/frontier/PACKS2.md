# PACKS 2: the tennis forehand and the badminton clear

Owner: aryan.

Report only. These are items 3 and 4 of the sports engines build order: two more sport packs on the engine core
(see ENGINE_CORE.md). Nothing in measure, the coach, the pipeline or the trial code imports them, and a test
checks that. Every session the demo reports is made up and labelled MOCK. Every pack number is ASSUMED unless it
says otherwise, and every flight is PREDICTED.

## 1. What was built

- `services/strike/packs_v2/tennis_forehand.json`: the tennis forehand drive as a v2 pack.
- `services/strike/packs_v2/badminton_clear.json`: the badminton overhead clear as a v2 pack.
- `services/packdemo/`: one small package for both. `python -m packdemo mock` makes a MOCK session and
  `python -m packdemo report` turns it into a page and a json file.

Both packs lint clean. Both are listed in `strike/packs_v2/__init__.py`, so the engine core's own tests check them
too (they load, every cue is unsigned, every coefficient has a label, every forbidden entry blocks a message).

## 2. The tennis forehand

The kernel carries over from the squash forehand drive: contact in front, the racket face, a braced base, a
still head, the chain from hips to racket, and repeatable contact. Tennis adds what the research says changes
between players.

**Style picks rules, never targets.** The player gives a grip (Eastern, semi-Western, Western), a stance (open,
semi-open, square, closed) and a stock spin (flat or topspin). Each picks which rules read the strike. An Eastern
grip picks "meet the ball lower, near the hip" and "a straighter elbow"; a Western grip picks "meet it higher" and
"a more bent elbow". An open stance picks "load the outside leg"; a square one "step in with a flexed knee". No
rule has a number to aim for. The target for every measure is the player's own best: the middle value over their
best quarter of strikes by where the ball landed.

**What is never said.** The serve's three bans from tennis.md (more layback, more external rotation, force
pronation), the squash kernel's two (bigger backswing, bigger follow-through), and three from the research: never
tell someone to switch grip or stance (they are style), and never ask for the arm's internal rotation to peak
before contact (on the forehand it often peaks after). The last three are not in tennis.md's list and need
aryan's sign-off.

**Candidate rules.** The two forehand ones from the spec (less reach at peak; a higher wrist) carry the tag
FROM RESEARCH, TO BE TESTED ON COURT and are never shown as advice.

**Values not re-checked (T).** The ball's rebound on concrete and the court restitution it implies, pro topspin
rates, the recreational racket speed and the ball's time on the strings. Each stays ASSUMED with a note, and lint
refuses anything else.

## 3. The badminton clear

**The shuttle.** A shuttle is not a ball. It is a light cone with huge drag that flies cork first. Its drag is set
by one length, the aerodynamic length L (6.5 m feather, 7.0 m plastic, from Cohen and colleagues). The pack holds
L, the shuttle's mass and size (from the BWF Laws, marked (T)), air density and gravity. The code works out the
drag coefficient from them, so the strike solver's top falling speed is always the square root of g times L:
about 8 m/s, the value badminton.md lists.

The tests check the solver against answers worked out by hand:

- the derived drag gives back L and the top speed, at either end of the mass and size ranges
- a shuttle dropped from rest speeds up as the top speed times tanh(g t / top speed), and reaches it
- with gravity off, a shuttle hit flat travels L times ln(1 + speed times time / L), and its speed falls by a
  factor e every L metres
- a clear hit at 40 m/s and 48 degrees falls at more than 80 degrees, lands near the top speed, travels less than
  a tenth of the drag-free distance, and covers little ground after its highest point (the steep "wall" at the
  end of a clear)
- with the drag set to zero, the solver gives the textbook parabola's distance

**The flip.** The shuttle leaves the strings skirt first, turns over in about 0.02 s and wobbles until about
0.2 s. The path itself does not change through the flip (drag stays along the direction of travel, the model the
research says matches real paths). What changes is what video can be trusted for: the code names the phase at any
time, and a launch is fitted only after the wobble has settled. On the page the first part of each predicted path
is dotted.

**Watch-first timing.** The racket-wrist watch is the main sensor (badminton.md). Each strike's contact time
comes from the watch first; sound and video only confirm it. A source agrees when it is within one watch sample
(10 ms at 100 Hz, ASSUMED). With no watch time the strike falls back to sound, then video, and the page says how
many did. The watch's two measures (the roll-rate peak and the start of pronation before contact) are timing, not
peak rates: one sample is 10 ms.

**What is never said.** badminton.md lists no forbidden advice and no candidate rules. The pack bans three things
from its own style rules and the research's style list: a bigger backswing, jumping higher, and a bigger scissor
kick. These also need aryan's sign-off.

## 4. The report

`python -m packdemo report` writes one self-contained page in equiplab's look: pure black, orange for what the
player did, cyan for the target (the own-best value, the own-best clear, a gap the gate called). It shows:

- which rules the player's style picked
- each measure: the player's middle value, their own best, every strike as a dot, and good strikes against the
  rest through the shot gate
- for badminton, the watch-first timing and two predicted clears (the session's middle launch and the own-best
  launch) beside the drag-free path from the same launch
- every measure the kit does not make, as NOT MEASURED, even when the file holds a number for it
- the load ledger's count (neither spec gives a limit, so it only counts), the unsigned faults and the candidates

Every numeral on the page comes from the page's ledger with its label. The page is not written if any numeral has
no ledger entry, or if any sentence written for the player trips the pack's forbidden list.

**The shot gate.** A gap between good strikes and the rest is called only when each group has at least
15.7 / d squared strikes, and never fewer than 8. The rule and the 15.7 are copied from fixpolicy, and a test
checks that fixpolicy still says 15.7.

**How often it is fooled.** Each mock plants one real gap (good strikes meet the ball further in front). Over 200
seeds the gate called the planted gap 142 times for tennis and 115 times for badminton. It called a gap that was
not there once in 1,400 measure-sessions for tennis and twice in 1,200 for badminton. The command line's default
seed (5) was picked so the planted gap is the only one called in both mocks.

## 5. How to try it

```
cd services
```
```
python -m packdemo mock --pack tennis_forehand --out /tmp/packdemo
```
```
python -m packdemo report /tmp/packdemo/session.json --out /tmp/packdemo
```

Use `--pack badminton_clear` for the badminton page. The tests:

```
python -m pytest -q packdemo strike/tests/test_engine_pack_v2.py strike/tests/test_engine_guards.py
```

## 6. What changed outside the new files

- `strike/packs_v2/__init__.py` lists the two packs.
- `strike/checks.py` (check K5c) and `strike/tests/test_engine_isolation.py` add packdemo to the report-only
  readers allowed to import the engine core, the way cricketpack was added.
- `strike/tests/test_engine_pack_v2.py` adds badminton_clear to the packs whose spec lists no candidate rules.

## 7. Not done, and open

- The packs are not wired into measure, the coach or the trial runner, and Ghost has no tennis or badminton
  measuring code: the session file carries every measure.
- The forbidden entries that do not come from the specs (section 2 and 3) need aryan's sign-off.
- No load limit: neither spec gives one, so the ledger only counts forehands and overheads.
- The shuttle's mass, size and the half-court length are from the BWF Laws as remembered, marked (T); check them
  before any becomes a default.
- Topspin is not used in a tennis flight here; the tennis serve pack's solver test already covers lift.
- The flip changes no path in this model; a skirt-first drag would need a published value.
