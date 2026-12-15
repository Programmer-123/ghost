# TACTICS: match and tactics mode, what won you points in a practice set

Owner: aryan.

Report only. Nothing in measure, the coach, the pipeline or the trial code imports `services/tactics` (a test
checks). It has never seen a real match: everything below was run on its own MOCK practice match. It gives no
technique advice. It says what happened in this set's points, never what will happen.

## 1. What it is

You film a practice set (rallytrack follows the ball, the watch says who hit) and type the score as you go, one
line per point. tactics puts the two together and answers three questions:

- **Which patterns won you points?** The share of points won (the "expected value" of a pattern in this set) by
  your first serve's placement, your return's depth, the rally length, and your last shot before the point ended
  (its direction and its depth).
- **What happens on pressure points?** Break points, deuce, set points and 30-30, against all other points: did
  you win more or fewer, and did you change direction, depth or how many first serves you made?
- **What works best for you?** The patterns with the highest share of points won that are big enough to trust
  (section 4). Nothing is compared with a textbook: the only yardstick is your own other points.

Every finding reads "In this set, X won Y of Z points". A pattern that won more points is a lead to test in the
next set, not a promise and not a cause.

## 2. How to run it

From `services/`, with the Python environment active. To try it on made-up data:

```
python -m tactics mock --out ../data/processed/frontier/tactics/mock
```

```
python -m tactics report --rallytrack ../data/processed/frontier/tactics/mock/rallytrack_mock.json --points ../data/processed/frontier/tactics/mock/points.yaml --out ../data/processed/frontier/tactics/mock
```

On a real set: run rallytrack on the session (docs/frontier/RALLYTRACK.md, section 8), type `points.yaml`, check
it, then report:

```
python -m tactics check points.yaml
```

```
python -m tactics report --rallytrack <rallytrack run JSON> --points points.yaml --out <folder>
```

Add `--svimport <folder>` to include a SwingVision import that svimport wrote (it needs `points.csv`, which only a
Pro export has). It becomes a section of its own, labelled IMPORTED, never pooled with rallytrack's rows.

The report writes `tactics_report.html` and `tactics_report.json` (new names each run, never an overwrite).
tactics refuses (exit 2) with a plain message: a points sheet with problems (every one is listed), a file that is
not rallytrack's report-only table, a MOCK sheet with a real table or the other way round, and any `--out` under
data/raw, data/processed/trials or docs/showcase.

## 3. The points sheet (typed by hand, COUNT)

rallytrack has no scoring, so the score is typed by hand. Every count that comes only from the sheet is labelled
COUNT (typed by hand); on the MOCK it is MOCK.

```
kind: tactics_points
mock: false
format: {best_of: 1, games_to: 6, tiebreak_at: 6, tiebreak_to: 7, no_ad: false}
first_server: wearer
points:
  - {rally: "court2:r0", server: wearer, winner: wearer, how: winner, serve: first}
  - {rally: "court2:r1", server: wearer, winner: other, how: unforced error, serve: second}
  - {rally: null, server: wearer, winner: other, how: double fault}
```

- `wearer` is you (the player with the watch), `other` your opponent, as in rallytrack's hitter column.
- `rally` is the rally's key in rallytrack's table: the start of its shot_id, `<session>:r<rally_id>`. With one
  session the bare rally_id works too. `null` for a point with no rally (a double fault) or not filmed.
- `how` (optional): winner, forced error, unforced error or double fault. `serve` (optional): the serve that
  started the rally, first or second. First-serve placement needs `serve: first`.

`check` rebuilds the score and refuses the sheet when the server you typed is not the server the score says,
when a double fault is won by the server, when a rally is named twice, or when points follow the end of the match.
The rules: a game at 4 points and 2 clear (`no_ad`: the point at 40-40 decides); a set at `games_to` and 2 clear, or
a tiebreak at `tiebreak_at` games all, won at `tiebreak_to` and 2 clear (`tiebreak_at: null` plays an advantage
set); serve changes each game; in a tiebreak the player whose turn it is serves one point, then two each. A match
tiebreak in place of a final set is not supported yet.

## 4. When a pattern is called

- **Wilson 95% interval** on every share.
- **The shot gate**, copied word for word from fixpolicy (a test reads fixpolicy's file and checks the copy):
  points per group `ceil(15.7 / h^2)`, h being Cohen's h, the standardised gap between two shares. A pattern is
  compared with the rest of its kind only when both hold at least that many points (and at least 8). Below the
  gate a pattern is **described** (its own Y of Z) and never compared.
- **Many patterns at once.** One report makes many comparisons (97 on the MOCK). Look at that many and some will
  stand out by luck alone. So every comparison gets a Fisher exact p, and all of them are corrected together by
  Benjamini-Hochberg (false discovery rate 5%). A pattern is **called** only when it passes the gate and its
  corrected q is at most 5%. Every comparison the report could make counts, those below the gate included, so the
  correction is on the strict side.

## 5. The patterns and their edges (ASSUMED, set before any session)

- First serve: T within a third of the box's width (1.37 m) of the centre line, wide beyond two thirds (2.74 m),
  body between (rallytrack's `landing_side_m`).
- Depth beyond the net: short inside the service line (6.40 m), deep beyond 9.0 m, mid between; missed when the
  shot went out or into the net.
- Rally length: rallytrack's shot rows in the rally (a double fault is 0): 0 to 4, 5 to 8, 9 or more.
- Direction of your last shot: rallytrack gives no hit position, so the bounce of the ball you hit stands in for
  where you hit it (ASSUMED). Cross-court when your bounce is on the other side of the centre line from there,
  down the line when on the same side, the middle when either is within 1.0 m of the centre line.
- Who hit: shots alternate from the typed server. A rally where the watch's hitter disagrees, or whose first shot
  rallytrack does not mark as a serve, gives no shot patterns; both are counted on the page.

## 6. Labels and classes, never pooled

Each pattern carries the class of the rallytrack rows it uses: MEASURED only when every row is MEASURED, PREDICTED
when any is (rallytrack's `why_predicted` says why). On MOCK rows the class follows the rule a real row would meet:
a bounce seen on both sides (`bounce_method` cusp) is MOCK, any other PREDICTED (MOCK). Patterns from the sheet or
a count of rows (first or second serve, rally length) are COUNT. A SwingVision import is IMPORTED. Each class is
counted and compared only within itself. Every number on the page is a ledger entry with its unit, label and source,
and the page is not written if a numeral has none (report.check, as on the session report). Each finding is
screened: it must begin "In this set" (or "In these sets"), give Y of Z, and hold no technique word and no promise.

## 7. On the MOCK

`python -m tactics mock` (seed 6) plays a made-up best-of-three practice match: 211 points, 1768 shot rows, sets
0-6, 6-2, 5-7 from the wearer's side. It plants three things: a last shot cross-court and deep wins far more often;
under pressure the wearer goes down the line more, deep less and makes fewer first serves; wide first serves go
unreturned more often. The seed was picked so the first plant shows (seeds 1 to 8 were tried; shorter matches
called less or nothing). On it, as printed (all MOCK):

- Called, the best pattern: last shot cross-court and deep, 22 of 25 points won (88%), against 55 of 146 (38%) on
  the other last shots; q below 0.001. Also called: deep last shots 45 of 62 (73%) and cross-court last shots 41
  of 63 (65%).
- Pressure: 31 of 70 pressure points won (44%), 68 of 141 others (48%); too few to compare (the gate needs 2512
  of each for a gap that small).
- Under pressure the last shot went down the line on 18 of 57 points (32%), against 20 of 114 (18%) otherwise.
  The plant is there, but this match is too short to call it: the gate needs 145 points of each.

That last line is the honest lesson for a real practice set: one set is about 60 points, so only a large gap in a
common pattern can pass the gate. Most findings on a single set will be described, not called.

## 8. Not known yet

- No real set has been through it. rallytrack's far-half landings are its weakest (RALLYTRACK.md), so many real
  rows may be PREDICTED and counted apart.
- The hit position stands in from the previous bounce; a ball that kicks sideways after the bounce can turn a
  cross-court into the middle.
- The SwingVision path is tested on a small hand-made table only; svimport's Points sheet values are unverified
  in public (SVIMPORT.md).
