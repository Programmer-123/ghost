# report: the Ghost session report (the first thing Ghost sells)

## 1. What it is

`services/report` turns one filmed session into a one-page "Ghost session report" for the player: a single
self-contained `report.html` (inline CSS, the repo's own fonts inlined, the skeleton figure as inline SVG, no
external requests) that prints to A4 from a browser in at most two pages, plus `report.json`, which lists every
number on the page with its value, unit, label and source.

The offer it is built for (to be demand-tested from Mon 4 Jan 2027 with club players and two or three club
coaches): after a session filmed with a phone (and a watch, if worn), the player gets the report within 24 hours.
aryan runs the pipeline by hand at first. Prices to test, guesses and not researched: about £15 a report, or a
coach plan around £30 a month.

Sections:

- **Header**: the player's code (never a name), the session date, squash, forehand straight drive, how many shots
  were analysed of how many filmed, and a MOCK banner when the data is MOCK.
- **Your one fix**: the coach's fix finder (`coach.tools.CoachTools.find_smallest_fix`, RULES or the learned
  model, decided exactly as the coach decides it), run on the session's worst half of clean straight drives by
  distance from target. Its change, its predicted gain with range, the shots it rests on and what a five-ball
  retest can tell from chance, all PREDICTED, and a plain cue with no numbers. When no change is backed the page
  says "No fix this time" and why. A saved coach turn (`--coach-run public/agent-runs/<run>.json`) adds the
  coach's own words; any sentence quoting a number that is not in report.json is left out.
- **Your swing at contact**: the typical shot (median distance from target) in orange, the ghost of the fix in
  cyan (`physics.ghost.apply_fix` on that swing, PREDICTED), and the best shot, drawn from `swings/<hit>.json`.
- **What we measured**: ball speed, distance from target, front-wall height, contact point against the front foot,
  shoulder turn, elbow angle, hand speed and the watch's forearm roll: the session's median against the player's
  own best shots, each with how many shots it rests on.
- **Best shots against worst shots**: only when shotq's labels are in the folder, with shotq's own verdict on
  whether any body number separates them ("a lead to test on court, not a cause").
- **What we could not measure this time, and why**: every measure that is empty, with the reason the measuring
  code wrote in the hit's flags (for example "wall point not measured yet"), the bounce when no bounce tracking
  ran, front-wall points shotq counts as PREDICTED, shots left out and why, fault checks the hit table can't run,
  and spin.
- **Next session: try this**: one block (5 drives as usual, then 10 with the cue), plus setup advice for what
  was not measured (phone placement for the wall corners, the watch, the whole body in frame, the floor in view).
- **Footer**: how the numbers were made and the labels legend.

`python -m report coach` puts several sessions on one page for a club coach: each pupil's one fix, its predicted
gain, and the change in median distance from target since the pupil's previous session in the list.

## 2. Commands (Mac, from `services/`)

The MOCK demo (the coach's 24-hit MOCK table, MOCK shotq labels, MOCK skeletons):

```
python -m report build mock --player P01 --out ../data/processed/reports/mock-P01
```

A real session (after `measure.build`):

```
python -m report build ../data/processed/sessions/<session> --player P07 --out ../data/processed/reports/<session>-P07
```

A coach page across pupils (codes in the same order as the folders):

```
python -m report coach ../data/processed/sessions/<s1> ../data/processed/sessions/<s2> --players P07,P08 --out ../data/processed/reports/coach-<date>
```

The tests:

```
python -m pytest report -q
```

Options: `--player-id` picks whose rows to read when the session holds more than one player (default: the
session's player from session.yaml); `--fix-on all` or `--fix-on block:<name>` changes which drives the fix
finder looks at (default `worst`); `--coach-run` adds a saved coach turn. Exit codes: 0 written, 2 bad input,
3 the page failed its own number check or would make an external request (nothing is written then).

## 3. Making one for a paying player

1. Film the session as usual into `data/raw/sessions/<date>-<role>/` with its `session.yaml`. Give the player a
   short code (P07), never their name; the code goes on the report and in file names.
2. Measure it:

```
python -m measure.build ../data/raw/sessions/<session>
```

3. Optional, for the best-against-worst section: shotq's labels and contrast, written into the processed session
   folder's `shotq/` (the report reads `shotq/labels.json` and `shotq/contrast.json` there):

```
python -m shotq label --session ../data/raw/sessions/<session> --hits ../data/processed/sessions/<session>/hits.parquet --out ../data/processed/sessions/<session>/shotq
```

```
python -m shotq contrast --session ../data/raw/sessions/<session> --hits ../data/processed/sessions/<session>/hits.parquet --out ../data/processed/sessions/<session>/shotq
```

4. Build the report (command above), open `report.html` in Safari or Chrome and read it through. Check the "could
   not measure" list against what you remember of the session.
5. Print to PDF: File, Print, "Save as PDF", with "Print backgrounds" (Safari) or "Background graphics" (Chrome)
   switched on so the black page and the colours print. Send the PDF. Keep `report.json` with it: it is the
   record of where every number came from.

Everything under `data/processed/` is git-ignored: never commit a player's report.

## 4. What is tested only on MOCK data

Everything. No real session has been through the report yet. The tests and the demo use the coach's MOCK hit
table (`services/coach/tests/fixtures/mock_hits.json`), shotq labels made once from it
(`services/report/tests/fixtures/mock_shotq_*.json`) and made-up skeletons from
`services/physics/tests/swing_factory.py`. A MOCK report is bannered MOCK and every number in it is labelled
MOCK or PREDICTED (MOCK). Not yet tried: a real `hits.parquet` with its `swings/` folder, real shotq output,
`bounces.json` (only noted as present or absent; bounce numbers are not shown yet), and a real saved coach turn.
The two-page limit is checked by a text budget in the tests and by printing the MOCK report from Chrome (two
pages), not on every browser.

## 5. Honesty rules

- Code measures; the report only quotes numbers the code computed. Nothing is typed in by hand, and no AI
  writes a number: the only Claude text is an optional saved coach turn, and its sentences pass the same number
  check as the page.
- Every number on the page is the `shown` text of one entry in report.json, with its label beside it: MEASURED
  (the measuring code, this session), PREDICTED (the fix finder), MOCK (made-up), ASSUMED (a set value), COUNT
  (shots or balls). Before writing, the builder scans the page's visible text for numerals (dates and ids set
  aside) and refuses to write a page with any numeral report.json does not hold.
- Anything not measured is listed with the reason the code recorded, never hidden. A fix the finder can't back
  is reported as no fix.
- The ghost and the predicted gain are predictions until the next session tests them, and the page says so.
- MOCK data carries a MOCK banner and MOCK labels everywhere.
- Orange is what the player did, cyan the ghost or the fix.
- No external requests: no web fonts, scripts or images from elsewhere.
