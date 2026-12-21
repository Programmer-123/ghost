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

## 5. Results

Not run yet.
