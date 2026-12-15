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

The one command for a measured session (checks the folder, runs shotq if needed, builds, prints a checklist;
section 3):

```
python -m report session ../data/processed/sessions/<session> --player P00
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

## 3a. On the night of your session

From `services/`, with `~/ghost-env` active. Each step is an existing command; only the last one is new.

1. Copy the clips and the watch export into `data/raw/sessions/<date>-<role>/` with its `session.yaml`, as for
   every session (`docs/showcase/SHOWCASE.md`).
2. If the phone spot has no clicked court map yet, click it (MAPCLICK.md section 2; the spot is `session.yaml`'s
   `phone: spot:`). Press Save in the browser, then Ctrl+C:

```
python -m mapclick <session> --spot A --video <clip> --by aryan --apply
```

3. Measure the session (writes `data/processed/sessions/<session>/hits.parquet`, `summary.json` and `swings/`):

```
python -m measure.build ../data/raw/sessions/<session>
```

4. Optional, for the bounce: find the bounces (BOUNCE.md section 4, step 2). The report finds `bounces.json` in
   this folder by itself:

```
python -m bounce --session ../data/raw/sessions/<session> --out ../data/processed/frontier/bounce/<session>
```

5. The report, in one go (add `--wall-hand-clicked` only if you clicked this session's front wall in step 2 or
   before; it is passed to shotq, which can't check it):

```
python -m report session ../data/processed/sessions/<session> --player P00
```

It prints a checklist: consent, the hit table (drives, clean drives), skeletons, bounce, shotq label and contrast
(ran, found from an earlier run, or skipped and why), and the path of `report.html` (default
`data/processed/reports/<session>-<player>/`, with shotq's files in its `shotq/`). It never runs measure, the
pipeline, bounce or mapclick, and writes nothing into the session folder or the raw folder.

It stops, with one sentence saying what to do next, when: there is no `hits.parquet` (run step 3); fewer than 5
drives are clean (it names the most common reason in the flags, often the front-wall corners or the watch: fix
it and run step 3 again, or film again); no clean drive has a skeleton file (run step 3 without `--no-pose`, or
add `--no-skeleton` to make the page without the figure, which then says why); `--out` is inside the session
folder; or the player is not an owner code and there is no consent record. Exit 0 written, 2 stopped or bad
input, 3 the page failed its own number check.

Other options: `--raw <folder>` when the raw session folder is not `data/raw/sessions/<session>`, `--bounces
<bounces.json>`, `--no-shotq`, `--owner P00,P01` (codes that need no record), and the `build` options
`--player-id`, `--fix-on` and `--coach-run`.

## 3b. Consent: reports about anyone but you

`report session` makes a report about the owner (P00, or the codes given with `--owner`) with no more checks.
Any other code needs `--consent <file>`: a consent record, written after taking consent with the startup consent
and privacy kit (TEACHLOOP.md, "Consent and ethics"; the kit itself is not in this repository). One JSON object,
one per player and session, kept outside the session folders and never committed:

```
{"schema": "ghost-consent-v1", "player": "P07", "date": "2026-12-20", "tiers": ["report", "keep_data"],
 "taken_by": "aryan"}
```

- `player`: the code on the report, P and two or three digits; it must match `--player`. Never a name: the
  code-to-name list stays on paper or where the kit says.
- `date`: the day consent was taken, YYYY-MM-DD.
- `tiers`: the boxes the player ticked. `report` (make a report from the filmed session and send it to me) is
  required; the others are `keep_data` (keep the session's data after the report is sent), `improve_ghost` (use
  the anonymised numbers to improve Ghost) and `show_others` (show the report or skeleton, without a name, to
  other people), plus the consent kit's tiers 2 and 3: `research` (research use and publication) and `commercial` (commercial reuse, including robotics companies).
- `taken_by`: who took the consent. Optional: `kit_version`, which version of the kit's form was used.

Any other field (a name, an email, a phone number) is refused, as are an unknown tier, a wrong code and a bad
date. The record, without anything else, is copied into `report.json` under `consent`.

## 3c. Sending a friend their report

1. Consent first: take it with the kit, then write the consent record (section 3b). No record, no report.
2. Give them a code (P01, P02, ...) and keep the code-to-name list off the laptop's session folders.
3. Run `python -m report session ../data/processed/sessions/<session> --player P01 --consent <record.json>`.
4. Check the page: open `report.html`, read every section, check the "could not measure" list against what
   you remember, check there is no name anywhere on it, and that a MOCK banner shows only if the data is MOCK.
5. Send `report.html` as it is (one self-contained file, no external requests), or print it to PDF (section 3,
   step 5) and send the PDF. Keep `report.json` and the consent record together.
6. If they did not tick `keep_data`, delete their session's raw and processed folders once the report is sent.

## 4. What is tested only on MOCK data

Everything. No real session has been through the report yet. The tests and the demo use the coach's MOCK hit
table (`services/coach/tests/fixtures/mock_hits.json`), shotq labels made once from it
(`services/report/tests/fixtures/mock_shotq_*.json`) and made-up skeletons from
`services/physics/tests/swing_factory.py`. A MOCK report is bannered MOCK and every number in it is labelled
MOCK or PREDICTED (MOCK). `report session` is tested end to end on a synthetic session folder in measure.build's shape (the MOCK table
as `hits.parquet` with `summary.json`, skeleton files written by `measure.hit_files`, a raw `session.yaml`), with
shotq run for real on it, and on a half-empty one (no wall points, no skeletons) that must stop or say why
(`report/tests/test_session.py`). Not yet tried: a real `hits.parquet` with its `swings/` folder, real shotq output,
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
