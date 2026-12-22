# Small curated YouTube set: plan only (nothing run)

**Status: a plan. Nothing has been fetched.** It runs on aryan's Mac only, and only after
aryan says go. Downloading from YouTube breaks YouTube's terms of service even when only
skeletons are kept; aryan accepted that risk for PRO SHAPE on 2 Dec. This set inherits the
same rules and stays **research only**: it is never used in, or to train, anything Ghost sells.

## Why a small set, and what kind

Tens of thousands of match videos would show bodies without outcomes and without the fix.
The few hundred clips worth having are the ones where **a coach names a fix on camera**:

| Kind | What it gives | Target clips |
|---|---|---:|
| A. Lesson before/after ("I told her to... now watch") | a real tweak, said by a coach, and the after | 120 |
| B. Swing review of a viewer's or student's swing | a recreational swing plus the coach's named fault | 80 |
| C. Slow-motion pro reference, solo, side or behind | the elite end of the scale (as PRO SHAPE) | 50 |

Per sport (tennis, golf, cricket batting and bowling, boxing jab and cross, squash): about 40
clips, so about 250 in all. Golf swing reviews (kind B) are the richest source by far; boxing
pad-work corrections are the closest thing in boxing.

## The label is the coach's own words

For kinds A and B, a person (aryan, or Claude from the auto-captions aryan exports on his Mac)
writes one coach-tweak-v1 row per fix (docs/strokebank/COACH_ASK.md), with
`coach_verdict` taken from what the coach says on camera and `measured_result` left empty.
The coach is named in the source link only, as credit; no clip is ever re-shown.

## How it runs (when aryan says go)

1. Claude drafts `services/strokebank/youtube_clips.json` in the PRO SHAPE clips.json format,
   with start and end times so only the stroke is fetched, from web searches, and every row
   checked by hand on the video page first (one person in frame, the stroke visible, the fix
   spoken).
2. On the Mac, the existing fetcher downloads only those rows (no search, no crawl):
   `python -m proshape.fetch --manifest strokebank/youtube_clips.json` (`--manifest` already
   exists; `--dry-run` prints the commands first).
3. `python -m proshape.extract --manifest strokebank/youtube_clips.json --purge-video` makes skeletons with Ghost's pose code and
   deletes each video once its skeleton is saved.
4. `python -m strokebank.youtube rows` (not built yet) turns them into stroke-row-v1 rows with
   source `youtube_curated`, licence "YouTube standard licence; research use only",
   `commercial_ok = false`.

## Cost and risk

- Mac time: about 250 clips x 10 s at 30-60 fps, roughly 1 to 2 hours of pose on the Mac.
- Legal: YouTube's terms, plus each channel's copyright. Kept to skeletons, research use, no
  re-showing, credit by link. A buyer's due diligence would still ask, which is why none of it
  goes into the product.
- What it can't give: a measured ball result. Only the coach pairs (COACH_ASK.md) and Ghost's
  own court sessions can.
