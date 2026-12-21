# coachkit: the coach's ball speed box (report only)

Owner: aryan. Started 21 Dec 2026. Every number here is **MOCK** (simulated), **PREDICTED** (arithmetic on published
figures) or **ASSUMED** (chosen, no measurement behind it) unless it says otherwise. **Nothing in this package has met
a real radar or a real ball.** Every file it writes says `"report_only": true`.

## 1. What it is

A small radar box stands on the ground behind the player. It hears each hit, reads the radar, and shows the ball's
speed on the coach's phone within a second or two. The coach taps "In target" or "Missed" for each ball. Before the
lesson counts as one run of balls, after it as another, and the page says whether the rise is more than luck and
whether the speed held. A second phone behind the far end can film where the balls land; `rallytrack` reads that film
and this package joins the two.

It answers one question a coach can charge for: **did more balls go in at the same speed after the coaching?**

It works from a fixed spot with fed balls (a hand feed, a basket, a machine). It does not follow a player round the
court: the beam is about 20 degrees wide, so 0.6 m to the side of the usual spot already loses many balls.

## 2. How it works

**The box** (`box.py`): a 24 GHz Doppler radar board (OmniPreSense OPS243-A), a small Raspberry Pi, a USB microphone and
a power bank. `trigger.py` hears the crack of the strings; `ops243.py` then asks the board for its last 205 ms of raw
samples (4,096 pairs at 20,000 a second); `speed.py` turns them into a speed; `store.py` writes the shot and its raw
samples to the card before anything else; `page.py` serves the coach's page on the box's own Wi-Fi.

**The speed** (`speed.py`). A speed gun gives the fastest thing it saw along its own line of sight. That is wrong three
ways here: the ball does not fly straight at the radar, it slows by about a tenth in the first 100 ms, and early on
the racket head is louder than the ball. The reader cuts the samples into 19 ms pieces, scores every speed in each
piece, and looks for one flight (speed off the strings, how far off the line, when it was hit) that explains all the
pieces together, slowing the way a tennis ball slows. No piece counts for more than a fixed amount, so one loud racket
echo cannot win. It gives the speed at the strings with a spread, or no number and the reason in words. **It never
gives an old or a doubtful number.**

**The UK radio rule** (`parts.py`, `ops243.py`). Ofcom's IR 2030 (23 Oct 2026) lets a plain Doppler radar use 24.150 to
24.250 GHz. The board powers up at 24.125 GHz, outside that, and the setting is not one it can save. So the box turns
the transmitter off first, sets the frequency, waits for it to settle, asks the board what frequency it is on, and
only transmits if the answer is inside the band. The moment between plugging in and that first command is not covered:
the design doc has the box switch the board's power itself, and the maker has to be asked for a UK start-up setting.

**The join** (`join.py`). The box and the filming phone have separate clocks. Hits come at uneven gaps, so the two
lists of hit times fit together in only one way, and `match` finds it. If they fit in two ways (a ball machine firing
evenly), it refuses and says to set both clocks or leave one odd gap.

**The report** (`report.py`). Balls in the target before against after, with Fisher's exact test at 5%, the coach
page's own "more than luck". The film judges a ball where it saw it land; the coach's mark judges it otherwise,
because a ball in the net never lands. More in at a lower speed is reported as "more in, but hit slower", not as
better. More than one ball in five judged by neither: no verdict.

## 3. The simulated world

`scene.py` makes the raw samples a board would give: the ball (drag, lift, a real 3D flight), the racket head coming
through, the player's arms and body, the net and fences standing still, the board's own noise, its coarse
converter, and the uneven gains of its two channels. Three worlds: **tidy** (what the bars use), **messy** (more drag
spread, a worse trigger, louder racket and body, someone moving behind) and **golf bay** (a net at 3 m).

How loud the ball is decides everything, and nobody has published it for a felt ball at 24 GHz that could be read here.
`mie.py` works it out from a rubber shell and felt with ASSUMED electrical properties: **a tennis ball returns about
-35 dB (of one square metre; -43 to -25 across the assumed range), a golf ball about -23.** That is less than a tenth
of the golf ball's echo. The maker's own two range claims for the board (a car at 100 m, a person at 25 m) are 14 dB apart as well.
So whether this board reads a tennis ball at all is **not known until it is tried**, and a pass on golf balls beside a
Trackman says nothing about tennis. `python -m coachkit visible` prints the arithmetic.

## 4. Pass marks, written down on 21 Dec 2026 before the first run on validate seeds

The first kit's real bar is ball speed within 3% of a Trackman on 45 of 50 balls (90%), so the simulated bars use the
same line. A hit the box gave no number for counts as a miss.

| Bar | What | Pass |
|---|---|---|
| T1 | tennis, tidy world: read within 3% / all hits | at least 90% |
| T2 | tennis, tidy world: wrong by more than 3% / hits read | at most 2% |
| T3 | tennis, tidy world: truth within 2 SD of the reading / hits read | at least 90% |
| T4 | tennis, tidy world: a speed given for a swing with no ball / swings | at most 2% |
| G1 | golf bay with a net at 3 m: read within 3% / all hits | at least 90% |
| M1 | tennis, messy world: read within 3% / all hits | at least 90% |
| M2 | tennis, messy world: wrong by more than 3% / hits read | at most 5% |
| J1 | matching, hand-fed rhythm: right pairs / pairs there to find | at least 95% |
| J2 | matching, both rhythms: wrong pairs / pairs made | at most 1% |
| R1 | report: BETTER said when nothing changed / sessions | at most 5% |

On development seeds M1 came out near 60%, so **it is expected to fail**. It stays, because a windy court with people
about is where the box will be used.

Report rows with no bar: the board going by its maker's worse claim, four ball loudnesses, five distances, three
side offsets, a 10.587 GHz board, and how often a real improvement shows up with 20, 40 and 80 balls.

## 5. Results of the registered run (seed set 0, 21 Dec 2026, run once, 22 seconds)

**9 of 10 bars pass. M1, the messy court, fails, as expected.** All MOCK.

| Bar | Status | Result | Pass | Count |
|---|---|---|---|---|
| T1 | PASS | 93.3% | at least 90% | 300 |
| T2 | PASS | 0.0% | at most 2% | 280 |
| T3 | PASS | 100.0% | at least 90% | 280 |
| T4 | PASS | 0.0% | at most 2% | 200 |
| G1 | PASS | 99.5% | at least 90% | 200 |
| M1 | **FAIL** | 59.0% | at least 90% | 300 |
| M2 | PASS | 4.8% | at most 5% | 186 |
| J1 | PASS | 100.0% | at least 95% | 2032 |
| J2 | PASS | 0.0% | at most 1% | 4015 |
| R1 | PASS | 2.5% | at most 5% | 1000 |

What the failure means: when the wind, the trigger, the racket and a neighbour are all bad at once, the box reads about
six balls in ten instead of nine. Most of the rest are honest "no read"s, but about one shown speed in twenty is wrong by
more than 3%. M2 passes with almost nothing to spare.

### Report rows (100 shots each unless the bar says otherwise)

"A plain speed gun" is the fastest line in the same samples, which is what a hand-held gun shows.

| Setting | Read | Within 3% | Wrong, of reads | A plain speed gun within 3% |
|---|---|---|---|---|
| tennis, tidy world, the board as its car claim says, middle ball | 93% | 93% | 0.0% | 75% |
| golf bay, the board as its person claim says | 88% | 88% | 0.0% | 79% |
| tennis, the board as its person claim says, middle ball | 0% | 0% | 0.0% | 0% |
| tennis, car claim, a ball of -25 dB | 98% | 98% | 0.0% | 73% |
| tennis, car claim, a ball of -31 dB | 98% | 98% | 0.0% | 78% |
| tennis, car claim, a ball of -39 dB | 61% | 61% | 0.0% | 53% |
| tennis, car claim, a ball of -43 dB | 10% | 10% | 0.0% | 7% |
| tennis, car claim, middle ball, box 1.5 m behind | 93% | 93% | 0.0% | 65% |
| tennis, car claim, middle ball, box 2.0 m behind | 94% | 94% | 0.0% | 66% |
| tennis, car claim, middle ball, box 3.0 m behind | 84% | 84% | 0.0% | 75% |
| tennis, car claim, middle ball, box 3.5 m behind | 78% | 78% | 0.0% | 73% |
| tennis, car claim, middle ball, box 4.5 m behind | 25% | 25% | 0.0% | 24% |
| tennis, car claim, middle ball, box 0.3 m to the side of the hit | 87% | 87% | 0.0% | 63% |
| tennis, car claim, middle ball, box 0.6 m to the side of the hit | 62% | 62% | 0.0% | 28% |
| tennis, car claim, middle ball, box 1.0 m to the side of the hit | 22% | 22% | 0.0% | 1% |
| tennis, a 10.587 GHz board, a dim ball there (-28 dB) | 99% | 99% | 0.0% | 82% |
| tennis, messy world, a 10.587 GHz board, a dim ball there (-28 dB) | 89% | 87% | 2.2% | 53% |

What to take from it:

- **The ball's echo and the board's true sensitivity decide everything.** Between the maker's two claims the box goes from
  93% of tennis balls to none. No software closes that gap; one evening with a real board and a real ball does.
- **Golf nearly passes even on the worse claim** (88%), where not one tennis ball is read. So a good golf result must not
  be read as a tennis result.
- **The box belongs 1.5 to 2.5 m behind the hit, straight behind it.** 0.6 m to the side costs a third of the balls, 1 m
  costs most of them. A cone for the player and one for the box is part of the kit.
- **A 10.6 GHz board would be the better tennis radar** (99% tidy, 87% messy) because the ball is brighter there and the
  beam wider. No UK shop was found with one in stock.
- The matching refused 1 of 80 sessions rather than guess.

### How often a real improvement shows up (PREDICTED, exact sums)

| True change in balls on target | 20 balls each | 40 balls each | 80 balls each |
|---|---|---|---|
| 35 to 55% | 23% | 46% | 77% |
| 35 to 65% | 45% | 80% | 98% |

So with 20 balls before and 20 after, a real improvement is missed more often than it is shown. Forty each is the least
to ask for, and a coach has to be told that "not shown" is not "didn't work".

## 6. What is not known

1. Whether this board sees a tennis ball far enough. Test one, before anything else is built.
2. Everything about the real board in use: start-up, trigger delay, overload when a racket swings close to it.
3. The landing side. The phone's 1x lens, 5.5 m behind the baseline, cuts off the deep corners nearest it. The 0.5x lens
   sees the whole landing end, and in 4K at 60 frames a second the ball is as big as in 1080p on the 1x lens (PREDICTED,
   `python -m rallytrack place --lens 0.5x --frame 3840x2160 --aim-y 8`), but the simulated figures below are for the 1x
   lens. `rallytrack` has no real result yet. In its simulation the half nearest the phone is about 96% within
   30 cm with a clean picture and 78% with a poor one; the far half drops to 37%. So the phone goes behind the end where
   the balls **land**. Until that is proven on film, the coach's own marks carry the report.
4. Padel. By arithmetic (24 GHz through a flat sheet, ASSUMED glass) a 10 to 12 mm glass wall takes 4 to 5 dB there and
   back, about what separates 93% of balls from 60%, and its reflections are not simulated. Tennis first.
5. The case. The same arithmetic gives about 2 dB lost through a 2 mm plastic lid, so the lid needs an opening with a thin
   film over it.
6. The sound trigger on a real court, and the sound card's own delay (ASSUMED 6 ms, `trigger.CARD_S`).
7. The setup files in `services/coachkit/setup/` have never run on a Raspberry Pi.

## 7. Try it

From `services/` with the Python environment on:

```
python -m coachkit run --mock                 # the whole box with a pretend radar: http://localhost:8080
```
```
python -m coachkit visible                    # can this radar see this ball? (PREDICTED)
```
```
python -m coachkit validate --synthetic       # the bars above, about 25 seconds
```
```
python -m coachkit report --radar shots.jsonl --phone run.json --target deep
```

`report` also takes the spreadsheet a ready-made radar saves (`--time-col`, `--speed-col`, `--units`), so the report can
be tried on court before any box is built.

## 8. The first tests with a real board, in order

1. **Bench, 10 minutes.** Plug it into a laptop: does it answer, and does `?F` say 24.150 to 24.250 GHz after `T=2`? If not,
   it stays off until the maker has a setting that does.
2. **Can it see the ball? One evening.** Roll and throw a tennis ball away from it from 1, 2, 3, 4 and 5 m, twenty times
   each. It has to hold the ball to at least 4.5 m. If it can't, stop: try a 10.6 GHz board or a ready-made radar.
3. **Is the speed right?** 50 golf balls and 50 tennis balls beside a Trackman or another trusted radar. Both need 45 of 50
   within 3%. Tennis is the one that counts.
4. **Court, an hour.** 40 balls from a cone. At least 36 read, and the coach sets it up in under 3 minutes.
