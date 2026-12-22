# GROUNDTARGET: tennis groundstroke target practice

Report only. Nothing in the coach, the trial runner, the measuring code, the pipeline or the trial model imports
`services/groundtarget` (a test checks). Every number below was printed by `python -m groundtarget report --mock`
or `python -m groundtarget check` on the MOCK session, and carries its label: MOCK (the made-up session), PREDICTED
(a bounce rallytrack placed by sound or its flight model), ASSUMED (a setting: your target, or a rule written down
before any session), MEASURED (only ever on a real session).

## 1. What it is

The squash target mode (`/ghost/target`), the serve's (`/ghost/target/serve`) and the bowler's
(`/ghost/target/bowling`) brought to tennis rallies. Before each block of groundstrokes you pick a target in the
half court beyond the net: forehand or backhand, cross-court or down the line, deep or a short angle, or a
rectangle of your own. A phone or iPad propped up on court shows it big while you play. Afterwards the ball comes
from `services/rallytrack` (one phone behind your baseline, your Apple Watch on the hitting wrist), and the report
says, per block:

- how many of your shots landed in the zone, with a 95% interval;
- a depth and side scatter of where they landed, the zone drawn in cyan, your shots in orange (hollow when too
  close to call, an open diamond when PREDICTED);
- where the misses went: long, short, wide, inside, into the net, and how many rallytrack called out;
- what your in-zone shots did differently, on rallytrack's own fields, only when fixpolicy's shot gate lets it;
- a plain verdict sentence.

Code measures and judges. Sentences that read the numbers for you are tagged "Ghost's coaching text", and every
number on the page is an entry in the report's ledger: the page refuses to be written if any numeral is not.

## 2. Set the targets

Open `/ghost/target/groundstrokes` on the phone or iPad you will prop up on court.

1. Name the block, and name the block's clip the same (`fh-cross.mov`): the report finds a block's shots by the
   clip they came from. A block can list several clips instead (`clips:` in the snippet).
2. Say forehand or backhand, and which hand you play with: cross-court for a right-hander's forehand is to the
   left, for the backhand to the right, and the other way round for a left-hander.
3. Pick a direction (cross-court or down the line) and a length: Deep (past the service line), Deep band (the last
   3 m before the baseline) or Short angle. Or tap or drag on the court, or type the four edges, for your own
   rectangle. Arrow keys move it too.
4. "Show it on court" fills the screen with the block's name, "Aim here" and the court with the zone, and asks the
   browser to keep the screen on (if it can't, set Auto-Lock to Never). Done or Escape goes back.
5. Copy the `groundstrokes:` snippet into the session's `session.yaml` and check it:

```
python -m groundtarget check ../data/raw/sessions/<day>
```

On the MOCK session it printed:

```
Right-handed: cross-court with the forehand is to your left.
Block fh-cross (clips: fh-cross): forehand cross-court, deep (past the service line): from the left sideline to
  0.50 m left of the centre line, and from the service line to the baseline.
Block bh-line (clips: bh-line): backhand down the line, deep (the last 3 m): from the left sideline to 0.50 m left
  of the centre line, and from 8.88 m beyond the net to the baseline.
Block fh-short (clips: fh-short): forehand cross-court, short angle: from the left sideline to 2.00 m left of the
  centre line, and from 1.50 m beyond the net to 5.00 m beyond the net.
Every number here is your setting: ASSUMED, not measured.
```

(lines wrapped here). With rallytrack's file it also says how many of your shots each block holds, and names any
clip no block claims.

The snippet:

```
groundstrokes:
  hand: right
  rallytrack: run-day.json     # optional: rallytrack's JSON (or give --rallytrack)
  blocks:
    fh-cross:
      stroke: forehand
      aim: cross               # cross or line
      length: deep             # deep, back or short
    bh-line:
      stroke: backhand
      aim: line
      length: deep
      depth_from_m: 8.0        # optional, both or neither: your own depth band
      depth_to_m: 11.885
    middle-deep:
      stroke: forehand
      side_from_m: -1.0        # your own rectangle: all four numbers
      side_to_m: 1.0
      depth_from_m: 9.0
      depth_to_m: 11.885
```

Numbers are in your frame: side from the centre line, plus to your right as you face the net, and depth beyond
the net (service line 6.40 m, baseline 11.885 m). A zone is cut off at the singles lines (lines are in), so a shot
in the zone is always in.

The presets are ASSUMED, written down before any session from common coaching words, not fitted to anyone's data:
deep 6.40 to 11.885 m beyond the net, the deep band 8.885 to 11.885 m, short 1.50 to 5.00 m; deep and the deep
band run from 0.50 m off the centre line to the sideline on the aimed side, short from 2.00 m. A test checks that
the web page's presets, words and snippet are the Python's.

**Sizing the zone.** rallytrack's landing SD is about 2 to 6 cm in the near half and 6 to 23 cm in the far half
(RALLYTRACK.md, on its MOCK). A shot counts in only when it is 2 SDs inside every edge, so a zone narrower than
4 x 0.23 = 0.92 m along either axis can hardly call a far-half shot in: `check` and the page warn below that, and a
zone under 0.30 m either way is refused.

## 3. Film and track the session

Film as rallytrack asks (docs/frontier/RALLYTRACK.md): one phone behind a baseline, sound on, the watch on your
hitting wrist, one clip per block named after it. Then:

```
python -m rallytrack run <day>
```

It writes its JSON under `data/processed/frontier/rallytrack/`. groundtarget reads only that file, never
rallytrack's code (a test forbids the import).

## 4. The report

```
python -m groundtarget report --config ../data/raw/sessions/<day> --rallytrack <rallytrack's json>
python -m groundtarget report --mock
python -m groundtarget mock --out <new folder>
```

`--rallytrack` (or `rallytrack:` in the snippet) is found as given, else beside session.yaml, else under
`data/processed/frontier/rallytrack/`. The report writes `target_practice.html` and `target_practice.json` under
`data/processed/frontier/groundtarget/<session>/` (or `--out`), each a new file, never an overwrite; it refuses to
write under data/raw, data/processed/trials or docs/showcase, and never opens anything under data/processed/trials.
Exit codes: 0 done, 2 bad input.

**Whose shots.** Only yours: rows rallytrack gives to the wearer (`hitter: wearer`, the watch felt the hit). The
other player's shots and shots rallytrack could give to nobody are counted and left out. Which stroke you hit is
what you said for the block: rallytrack does not see forehand or backhand.

**MEASURED and PREDICTED, never pooled.** A row rallytrack labels MEASURED goes in the measured pool, which alone
makes the block's share and its verdict. A row it labels PREDICTED (a bounce placed by sound or its flight model,
or a court map that is not a person's clicks; the reason is in `why_predicted`) is judged the same way and counted
apart on its own line. On MOCK data every row says MOCK, so the pool follows rallytrack's own rule for the bounce:
seen on both sides (`bounce_method: cusp`) is the measured pool, anything else the predicted one, shown as
PREDICTED (MOCK). Today no real rallytrack row has ever been MEASURED (RALLYTRACK.md), so on a real session the
measured pool may well be empty: the page then says so and gives no verdict.

**Judging (zone.py).** serve's rule, copied with a test that checks the text against `services/serve/zone.py`.
Your landing is turned into your frame (serve's box frame turned to face whichever end you hit from), and along
each axis the margin to the zone's nearer edge is compared with 2 of the landing's own SDs: in when both pass, a
miss when either fails (and which way), otherwise too close to call, which is never counted in. A ball rallytrack
calls into the net is a miss; a shot with no bounce is not judged.

**The share** is in / judged (judged = in, misses and too close to call), with Wilson's 95% interval. The verdict:
"more often than not" when the whole interval is above 50%, "missed more often than you hit" when it is all below,
otherwise "too few shots yet to say".

**What your in-zone shots did differently** uses rallytrack's fields only: the time from your hit to its bounce,
the time from the other player's hit to yours, the time from the incoming ball's bounce to your hit, and where the
incoming ball bounced in your half (how far inside your baseline, how far to your forehand side). A measure that
leans on the incoming ball is used only when that ball is in the measured pool. Each is compared, in-zone shots
against misses in the measured pool, with Cohen's d behind fixpolicy's shot gate, copied with a text-check test:
a gap is said only when both groups have at least ceil(15.7 / d squared) shots, and at least 8. The gate is not
corrected for testing five measures, so a gap that passes is a lead to try, not a proven cause.

On the MOCK session (three blocks, a right-hander at the near end against a feeder), the command line printed:

```
Groundstroke target practice (MOCK, report only):
  fh-cross: 57 of 85 measured in the zone, 67% (95% interval 57% to 76%); 20 predicted, counted apart
  bh-line: 11 of 34 measured in the zone, 32% (95% interval 19% to 49%); 7 predicted, counted apart
  fh-short: 16 of 28 measured in the zone, 57% (95% interval 39% to 73%); 10 predicted, counted apart
```

The page said, among other things (all MOCK; the page's bracketed labels are left out here):

- fh-cross: "You hit this target more often than not." and "Your in-zone shots had more time from the incoming
  ball's bounce to your hit: 0.64 s against 0.48 s on your misses (d +1.27; the gate needs 10 each, this block had
  51 and 14). A lead to try, not a proven cause: rallytrack sees the ball, not your swing." The mock planted that
  difference on purpose (mock.py), and no other measure passed the gate in any block.
- bh-line: "You missed this target more often than you hit it." and "No gap passes the shot gate yet. The biggest,
  time from your hit to its bounce (d +0.42), needs 90 in-zone shots and as many misses; this block had 11 and 13."
- fh-short: "Too few shots yet to say whether you hit it more often than not (the interval spans 50%)." and "Not
  enough shots to tell what your in-zone shots did differently: the gate needs at least 8 in the zone and as many
  misses, and this block had 16 and 5 measured."
- rallytrack gave 372 shots: 184 yours, 186 the other player's and 2 it could give to nobody.
- A landing's median one-SD uncertainty: 0.04 m across and 0.18 m along for fh-cross, 0.02 m and 0.10 m for the
  short angles (the MOCK's planted sizes, nearer the net is tighter).

## 5. What it can't do (yet)

- No real session exists. Everything above is MOCK, and rallytrack's own bars on its MOCK fail on the far half's
  lines (RALLYTRACK.md): a far-half landing's tail errors are larger than its SDs claim, so "too close to call" may be
  too narrow there.
- rallytrack does not see the stroke. A block's stroke is your word for it; a backhand slipped into a forehand
  block is judged as a forehand.
- A shot's block comes from its clip's name. Several blocks in one clip are not split.
- The measures are ball and timing fields only. Swing measures (pose, the watch's rotation) are not joined here.
- With today's labels a real session's rows are all PREDICTED, so the measured pool, the share and the verdict
  stay empty until rallytrack has a person's court clicks and bounces seen on both sides.

## 6. Files

`services/groundtarget/`: `targets.py` (the `groundstrokes:` map, presets and words), `court.py` (serve's sizes and
frame, copied), `zone.py` (serve's 2 SD rule, copied), `shots.py` (reading rallytrack's rows: whose, which block,
which pool, the measures), `gate.py` (fixpolicy's shot gate, copied, and Wilson's interval), `ledger.py` (the
report's numbers, on `report.ledger`), `report.py` (the page and its JSON), `io.py`, `mock.py`, `cli.py`. The web
page is `app/ghost/target/groundstrokes/` (it reuses `on-court.tsx`'s remembering, wake lock, on-court view and
snippet panel); `app/ghost/target/sport-switch.tsx` gained a Groundstrokes link.

Tests: `python -m pytest -q groundtarget` from `services/`, and the page's logic from the repo root with

```
JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register \
    --test app/ghost/target/groundstrokes/ground.test.ts
```
