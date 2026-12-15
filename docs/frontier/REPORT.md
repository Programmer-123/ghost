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

The page leads with the outcome (aryan, 15 Dec: "for any player they want an outcome ... if I'm a player I want
the key improvement, how to fix it and to be able to see the improvement in myself"). Page 1 is for the player,
with few numbers and plain words; page 2 keeps all the detail. A forced page break puts page 1 on its own sheet.

**Page 1, "Your session"**:

- **Header**: the player's code (never a name), the session date, squash, forehand straight drive, how many shots
  were analysed of how many filmed, and a MOCK banner when the data is MOCK.
- **Last time's fix, tested** (follow-up reports only, section 3d): the zone count last time beside today's with
  the cue (and as usual), then the retest's verdict in plain words.
- **The key improvement**, in outcome terms (`report/outcome.py`): "4 of your 24 drives hit your target zone on
  the front wall". The zone is shotq's (SHOTQ.md): a drive is in it when shotq's height and aim components both
  pass; a drive with an unsure component is "too close to call", never counted in. Then the typical drive's
  distance from target, where most misses went (shotq's fault words in plain words: "wide of your target, out
  towards the middle of the court" for aim "out from the target"), your best drives against all of them on the
  fix's own measure, and length: from shotq's own length component when shotq ran with bounces.json, else from
  bounces.json judged with the margins shotq writes into labels.json's `rule` (short line plus its margin, the
  court's length) against bounce's stated uncertainty, else "Length isn't measured yet" with the reason. Every
  count is a COUNT in report.json with `of_label` beside it: the worst label of what it counts (MOCK, PREDICTED or
  MEASURED). shotq labels a front-wall point PREDICTED unless a person is known to have clicked the wall map, so
  on real data today the zone count usually carries PREDICTED. With no shotq labels the page says so and gives
  the median distance from target instead.
- **The cause and how to fix it**: one sentence linking the fix finder's change to the ball (the coach's fix
  finder, `coach.tools.CoachTools.find_smallest_fix`, RULES or the learned model, run on the worst half of clean
  straight drives by distance from target): "Turn your shoulders further by 8.0° and the 11 shots furthest from
  your target should land about 65 cm closer to it (likely 34 cm to 93 cm)", PREDICTED. Then one cue to feel
  (`build.FIX_TEXT`, or a saved coach turn's cue) and one drill with reps (`build.DRILLS`, one per fix id, tagged
  "Ghost's coaching text, not measured": the coach package has cues but no drills). The reps are the next
  session's drives with the cue. The page does not turn the gain into "N more drives in 10 in the zone": the fix
  finder predicts the mean distance from target, while the zone is a box judged with each ball's own uncertainty,
  so that conversion would need a model of the miss spread around the target that the finder does not have. The
  gain stays in centimetres.
- **See it in yourself**: the figure from #143 (the fix, where it is visible, and your best shot), and, with
  `--video`, the contact frame of your typical drive and your best drive cut from your own clip
  (`report/frames.py`), side by side as small JPEG data URIs captioned "your typical drive" and "your best drive".
  The frame is the hit table's `contact_frame` in the hit's `clip`; the clip is decoded in order and never seeks,
  as shotq and synthview read clips. `--video` is one clip or the folder of the session's clips (or its `phone/`).
  A drive in another clip, or past the clip's end, is named with the reason. The JPEGs live only in report.html,
  never in report.json. Without `--video` the page has only the skeletons.
- **Next session**, in one line: film from the same spot, 5 as usual, then 10 with the cue.
- One line naming what wasn't measured (the reasons are on page 2), and the labels' key.

**Page 2, "The detail (for coaches and the curious)"**:

- **Last time's fix: the numbers** (follow-up only): the sealed prediction, the measured change, bigger than chance.
- **Your one fix, in numbers**: the change, its predicted gain with range and the shots it rests on, what a
  five-ball retest can tell from chance, the finder, and a saved coach turn's words (any sentence quoting a number
  not in report.json is left out).
- **What we measured, best shots against worst shots**: ball speed, distance from target, front-wall height,
  contact point against the front foot, shoulder turn, elbow angle, hand speed and the watch's forearm roll: the
  session's median, the best shots' and (with shotq's labels) the worst shots', each with how many shots it rests
  on, and shotq's own verdict on whether any body number separates them ("a lead to test on court, not a cause").
- **What we could not measure this time, and why**: every measure that is empty, with the reason the measuring
  code wrote in the hit's flags, length when it was not judged, front-wall points shotq counts as PREDICTED, shots
  left out and why, fault checks the hit table can't run, and spin.
- **Next session: try this**: the block (5 as usual, then 10 with the cue) and setup advice for what was not
  measured.
- **Footer**: how the numbers were made and the labels legend.

`python -m report coach` puts several sessions on one page for a club coach. Each pupil's row leads with the
outcome: drives in the target zone this session, and last session's count beside it; then the one fix, its
predicted gain, and the change in median distance from target since the pupil's previous session in the list.

## 2. Commands (Mac, from `services/`)

The MOCK demo (the coach's 24-hit MOCK table, MOCK shotq labels, MOCK skeletons):

```
python -m report build mock --player P01 --out ../data/processed/reports/mock-P01
```

A real session (after `measure.build`):

```
python -m report build ../data/processed/sessions/<session> --player P07 --out ../data/processed/reports/<session>-P07
```

Add `--video <clip or folder of clips>` (to `build` or `session`) to put the typical and best drives' contact
frames from the player's own clip on page 1.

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

## 3d. The follow-up report: was last time's fix right?

Every report predicts one fix and plans the next session: drives as usual first, then drives with the cue. The
follow-up report says whether that prediction held. Run `report session` on the new session with last time's
`report.json`:

```
python -m report session ../data/processed/sessions/<new session> --player P07 --consent <record.json> --previous ../data/processed/reports/<last session>-P07/report.json --cue-from <hit_id>
```

`--cue-from` is the hit_id of the first drive played with the cue (look it up in the new session's hit table,
or count from the clip: drives are in hit order). The hit table contract names no "as usual" or "with the cue"
block, so the code never guesses: every drive before that hit counts as played as usual, every drive from it on
as played with the cue. `--usual-from <hit_id>` leaves out warm-up drives before the first drive as usual. Only
drives with a measured front-wall point count; the rest are listed as left out.

Page 1 then opens with "Last time's fix, tested": the outcome before and after ("Last time 4 of 24 hit your
target zone; today, with the cue, 9 of 12", with today's drives as usual beside it), counted by
`report/outcome.py` on the retest's own two groups of drives, and the verdict in plain words. The zone counts are
COUNTs with their label (`retest.zone_*`); last time's comes from the previous report.json's `outcome.zone_*`, and
an older report without them is said to have counted none. The verdict is still judged on distance from target,
by the rule below, and the page says so. Page 2 has last time's fix and cue, its PREDICTED gain and range as
sealed in that report, the distance from target as usual and with the cue (MEASURED, or MOCK on MOCK data), the
change, and whether it is bigger than chance.

The retest rule is the coach's own. The change is the mean distance from target as usual less the mean with the
cue, and its standard error comes from the two groups' own spread, exactly as the coach's `compare_retest`
measures a retest. The coach backs a fix only when its gain beats two standard errors (`coach.baseline`'s
`DETECT_SE`, the "what a five-ball retest can tell from chance" line on every report), and the same bar decides:

- **Worked**: the ball landed closer by more than two standard errors, so more than chance. The page also says
  whether that is inside, below or above the predicted range.
- **Didn't work**: the change falls short of the prediction's low end by more than two standard errors. No
  change at all, and getting worse, both land here.
- **Can't tell yet**: fewer than 5 drives as usual or 5 with the cue (the page says how many more of each), or a
  change too close to chance either way. Then it says about how many more drives, a third as usual and the rest
  with the cue, would settle it if they spread like these (the standard error shrinks with the square root of the
  number of drives).

It refuses, with one sentence saying why: a previous report for another player code; a MOCK previous report on a
real session, or a real one on MOCK data; the same session, or a previous report from a later session; a
previous report that backed no fix; and a report.json whose prediction was edited. Every report.json now carries
`prediction_seal` (a SHA-256 of the player, session, MOCK flag, the fix and its `fix.*` numbers, and, from
`report session`, `written_at`); an older report with no seal is taken as written and the checklist says so.
Every number in the section is in report.json with its label and source (`retest.*`).

**The research record.** When the change was measured, the command also writes `retest_episode.jsonl` into the
report folder: one teach-episode-v1 record (TEACHLOOP.md section 3), two hash-chained lines. The seal line holds
last report's forecast (the fix as the instruction, the predicted gain and range, sealed at the time that report
was written, from its `written_at` or else its file time); the result line holds this session's measured gain,
its chance band, the shot counts and the verdict. It is the same record the teachloop simulation writes, so real
retests pile up as research data in one format. The code that writes it is copied from `teachloop/episode.py`,
with credit, because nothing outside teachloop may import it; the file is kept only after teachloop's own
checker passes it (`python -m teachloop check`, run in its own process). It is written only for an owner code or
when the consent record has the `research` tier, and not when the previous report was written after the new
session was played (its forecast would not have been sealed before the attempt). Like every report file it stays
under `data/processed/`, never committed.

## 4. What is tested only on MOCK data

Everything. No real session has been through the report yet. The tests and the demo use the coach's MOCK hit
table (`services/coach/tests/fixtures/mock_hits.json`), shotq labels made once from it
(`services/report/tests/fixtures/mock_shotq_*.json`) and made-up skeletons from
`services/physics/tests/swing_factory.py`. A MOCK report is bannered MOCK and every number in it is labelled
MOCK or PREDICTED (MOCK). `report session` is tested end to end on a synthetic session folder in measure.build's shape (the MOCK table
as `hits.parquet` with `summary.json`, skeleton files written by `measure.hit_files`, a raw `session.yaml`), with
shotq run for real on it, and on a half-empty one (no wall points, no skeletons) that must stop or say why
(`report/tests/test_session.py`). The follow-up report is tested on the MOCK demo report as the previous report
and MOCK sessions where the fix clearly worked, clearly did not, and had too few drives, plus every refusal and
teachloop's checker on the episode record (`report/tests/test_retest.py`). Not yet tried: a real `hits.parquet` with its `swings/` folder, real shotq output,
a real `bounces.json` (length is tested on made-up bounces and a made-up full-rule labels file), a real clip
for `--video` (tested on small made-up clips written with OpenCV), and a real saved coach turn. The outcome page
is tested in `report/tests/test_outcome.py`. The two-page limit is checked by a text budget in the tests (page 1
alone too) and by printing from Chromium (Playwright): the MOCK demo, the MOCK demo with frames, and a MOCK
follow-up with skeletons and frames each print on two A4 pages, page 1 on its own sheet. Not on every browser.

## 5. Honesty rules

- Code measures; the report only quotes numbers the code computed. Nothing is typed in by hand, and no AI
  writes a number: the only Claude text is an optional saved coach turn, and its sentences pass the same number
  check as the page.
- Every number on the page is the `shown` text of one entry in report.json, with its label beside it: MEASURED
  (the measuring code, this session), PREDICTED (the fix finder), MOCK (made-up), ASSUMED (a set value), COUNT
  (shots or balls). Before writing, the builder scans the page's visible text for numerals (dates and ids set
  aside) and refuses to write a page with any numeral report.json does not hold.
- Anything not measured is listed with the reason the code recorded, never hidden. A fix the finder can't back
  is reported as no fix. An outcome the code did not measure (length without bounces.json, the zone without
  shotq's labels) is said to be not measured, never filled in.
- The cue and the drill are Ghost's coaching text, written by hand for the report: not measured, and tagged so.
- The ghost and the predicted gain are predictions until the next session tests them, and the page says so.
- MOCK data carries a MOCK banner and MOCK labels everywhere.
- Orange is what the player did, cyan the ghost or the fix.
- No external requests: no web fonts, scripts or images from elsewhere.
