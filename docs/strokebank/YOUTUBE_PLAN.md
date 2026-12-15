# Small curated YouTube set: plan only (nothing run)

**Status: a plan. Nothing has been fetched.** It runs on aryan's Mac only, and only after
aryan says go. Downloading from YouTube breaks YouTube's terms of service even when only
skeletons are kept; aryan accepted that risk for PRO SHAPE on 2 Dec. This set inherits the
same rules and stays **research only**: it is never used in, or to train, anything Ghost sells.

## Update 15 Dec 2026: built, at scale, proof of concept

aryan, 15 Dec 15:42-15:44: "scrape the internet, YouTube ... for coaching advice tied to clips ... I just want
proof of concept" and "build it properly using literally 10000s of clips/coaching cues from all these sports ...
we'll figure out the legalities later". So the small curated set below is replaced by `strokebank.youtube`:

- 282 searches (7 sports, 47 strokes x 6 lesson-style phrasings), up to 40 results each, 30 s to 30 min long.
- English captions only, then sentences that name a body or stroke part AND give a directive become advice moments.
- Only the ~10 s around each moment is downloaded (<= 720p), posed at about 15 frames a second with Ghost's own
  pose code, then the video is deleted. Up to 6 windows a video.
- Every row: source youtube_poc, commercial_ok false, label "RESEARCH / PROOF OF CONCEPT ONLY". Nothing from it
  (rows, skeletons, transcripts, or a model trained on them) ships. A lawyer's answer comes before any product use.

Rough scale (ESTIMATE, not measured): ~6,000-9,000 unique videos found, ~60-70% with English captions, 2-4 advice
moments each -> 10,000-25,000 labelled clips. Pose at 15 fps on a MacBook Air: ~1-3 s per clip, so a day or two of
Mac time; caption fetching is limited by YouTube's rate limits (1 s sleep between requests, may need pauses).

The label is an auto-caption sentence, not checked by a person. Expect noise: a cue may describe a different
moment from the one on screen, or the person on screen may be the coach demonstrating the right way.

## The full pipeline (15 Dec, aryan: "an optimal data pipeline to extract coaching cues/footage/pro clips")

1. `strokebank.youtube`: search -> subs -> moments -> clips (skeleton + 4 small stills, video deleted) -> labels.
2. `strokebank.cuejudge run`: Claude (Sonnet 5.5, vision) reads each caption + stills and says whether the
   sentence is coaching, whether the stills show it, who is on screen (coach demo / student / pro), whether they
   show the fault or the fix, the stroke, body part and phase, and rewrites the cue as one plain instruction.
   `cuejudge audit --n 200` re-judges a sample with Opus 5.5 and prints agreement, so we know how far to trust it.
   Claude only sorts and words; it measures nothing.
3. `strokebank.proclips`: elite footage (named pros x strokes, "slow motion" searches, surname must be in the
   title), posed, cut into single strokes at hand-speed peaks -> pro-stroke-v1 rows.
4. `strokebank.cueset build`: usable cue clips + pro strokes -> cueset.jsonl, split train/val/test by video.

All of it: youtube_poc, commercial_ok false, never ships.

## Why a small set, and what kind (original plan)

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
