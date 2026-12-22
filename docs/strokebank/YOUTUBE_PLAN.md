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

## How it runs now (21 Dec)

**What it may be used for** (aryan, 21 Dec 22:33: "feel free to make them used in the product in terms of
coaching/improving our coaching model just dont use them in the product like showing those videos"). What is learned
from the clips may improve Ghost's coaching and its coaching model. No video, still, link or channel name is shown in
the product. Every row carries `derived_from: youtube_poc` and `product_use: coaching_model_only_no_media`, so
anything built on it can be found and taken out. This replaces every "research only, never ships" below.

1. `strokebank.youtube`: search, captions, advice moments, clips (skeleton + 4 small stills, video deleted), labels.
2. `strokebank.cuejudge`: is the sentence coaching, do the stills show it, who is on screen, fault or fix, which shot,
   when it applies, and the instruction in plain words. `run` is the first pass (Sonnet, API credit). `plan` is Opus
   5.6 on every clip through the signed-in Claude plan, no API credit; its answer wins and `agreed` records whether
   both models called the clip usable. On 200 clips the two agreed on usable for 79% and on fault or fix for 73%.
3. `strokebank.proclips`: elite slow-motion footage cut into single strokes at hand-speed peaks.
4. `strokebank.cuelibrary`: the usable cues grouped into cards: fault, fix, which shot, when, and how many separate
   channels say it. Claude sorts and words; code does all the counting. A card's words are shown to a player only
   after a person approves that exact wording (`cuelibrary approve`); until then a card may only guide what to look
   for, which drill to offer, or what to ask a coach. `audit` checks the grouping blind.
5. `strokebank.cueset build`: usable cues + pro strokes in one training file, split by video.

6. `strokebank.learners`: a second search for videos with a real learner on screen (lessons, swing reviews, viewer
   submissions). Of the first run's usable cues only 169 showed a learner and 75 of those a clear fault or fix; the
   rest are mostly coaches acting it out. It checks three moments spread over each video, Claude says who is on
   screen, and only videos with a learner are mined deeper (20 moments). It stops at 1,000 learner clips that show a
   fault or fix. Rows carry `lane: learner`. Videos whose titles say they are about children are left out. "Learner
   on screen" is Claude's reading of four stills, so a person checks a sample before it is called a test on real
   players.

7. `strokebank.blind`: is "fault or fix" in the picture, or only in the coach's words? A text-only model guesses that
   label almost as well as one that also sees the movement, and the checker reads the caption while it decides. So
   Claude is asked again with only the stills and two neutral descriptions in coin-flip order: 300 comparison clips,
   half labelled fault and half fix, plus every clip with a learner on screen. A control repeats it with another
   clip's stills. Answers go to judged_blind.jsonl; no existing label is changed.

8. `strokebank.tweakpairs`: before and after from one video. Coaches show "not like this, like this" with the same body,
   camera and stroke, so two such clips differ mostly by the tweak. Claude sees both clips' stills in coin-flip order
   with two neutral descriptions and no caption. A pair counts only when it is one person, one stroke, and each clip
   matches its own description. A control asks the same about two clips with the same label: the share that comes back
   verified there is the false-alarm rate. Rows are `tweak-pair-v1` in tweak_pairs.jsonl.

9. `strokebank.cloudsync`: the Claude steps (4, 5, 7, 8 and the checking in 3) need only the text files and the stills,
   so they run in the cloud. `pack` on the Mac makes small checked parts, most needed first; `unpack` in the cloud
   checks them and joins the answers of both machines. The full captions and the professional labels come too. Search,
   download and pose stay on the Mac.

10. `strokebank.insidepairs`: the fault and the fix inside one clip ("not like this, like this" in ten seconds). Claude
    says still by still which neutral description the body matches. It counts only when it is one person, not two bodies
    in one picture, and both descriptions are seen. The control uses another video's stills. Rows are `inside-pair-v1`.

11. `strokebank.regroove`: the cards in the short form a coach picks from on the Regroove page (fault, cue, shot, when,
    how many coaches). Only cards from two or more channels. Two readings that see only the entry judge it as a coach
    would; one "wrong" or two objections take it out. The coach who picks an entry, and may edit it, approves its words.
    `coaches` counts only channels whose own words ask for exactly that change, because a card also holds near misses (a
    blind audit of 150 pairs from the same card: 57% the same change, 43% related, none different). `body` names the
    swing check number the cue should move. `drills` adds the drill and writes drills-<sport>.json for the practice
    plan. `checked` keeps a person's answers in docs/strokebank/regroove_checked.json: what they approve or reword goes
    out in exactly those words, what they call wrong never comes back.

12. `strokebank.manyasks`: many "this fault or this fix?" questions about each clip, taken from other channels' cues for
    the same shot, for the coaching model. On the first 200 clips 204 of 1,339 answers were clear; asked again with the
    two sides swapped, 40 of 40 clear answers were the same.

What the blind check said (22 Dec, all 1,697 fault and fix clips whose stills could be asked about): four stills settle
it in 734 (43%). There, the label made with the caption in view was right 87% of the time (45% with the wrong stills,
which is chance). "Fix" labels held in 465 of 504, "fault" labels in 171 of 230: coaches often talk about a mistake
while showing the right movement. So `cueset` rows carry `body_shows` (the stills' answer where it is clear, else the
label) and `body_shows_weight`.

Fault and fix by the same person: 24 confirmed pairs from two clips of one video (1 false alarm in 79 shuffled pairs)
and 105 inside one clip. Both sides of a pair belong in the same split.

13. `strokebank.drills`: the drills coaches really teach, so a player's fix comes with one that has a source. The
    clips above only used the sentences around an advice moment. Here Claude (Opus 5.6, on the plan) reads the whole
    caption file of each video, squash first, and writes down in our own words the drills the coach sets and the cues
    they give.
    - `read` checks each answer in code: a time inside the video, no 8 words in a row copied, no number the coach did
      not say. What fails is reworded once, then dropped. -> drills_read.jsonl
    - `build` puts the same drill from several coaches on one card and counts its channels in code ->
      drillbook_all.json, drillbook.json (2 or more channels), DRILLBOOK.md. Each card has a version of 200
      characters or less (`short`) and `page_ok`: it fits the coach page and can be done alone or with a simple feed.
      `easier`, `harder` and `target` (what makes one try good) are one coach's own note with how many channels say the
      same, and empty when no coach on the card gives one. Joining from long lists is too generous, so every joined card
      is looked at once more and drills that are not the same exercise come off it.
    - `footwork` and `footwork_main` on a card say which moving to and from the ball it trains (split step, getting to
      the ball, lunge, recovery, ghosting) and whether that is what the drill is mostly for. Coaches file these drills
      under any stroke or none, so DRILLBOOK.md lists them first for each sport.
    - No text on a card may sound as if it came from a video (`strokebank.drillwords`: video, clip, channel, on screen and
      the like, whatever they mean there). Code finds them, Claude rewords them, code checks the answer.
    - `link` names the drills that train each cue card's fix, or none -> cue_drills.json.
    - `audit` (strokebank.drillcheck) asks blind whether a drill is in the captions it came from (half the time it is
      not), whether two drills on one card are the same exercise (mixed with pairs from two cards), and whether a linked
      drill beats a random one for the same stroke. The judge is also Claude, so a person still has to read a sample.
    - `cues-out` writes the cues from the captions in the clip judgements' shape -> cues_text.jsonl. The cue library
      counts them like the clip cues, minus moments already judged as a clip. They have no clip, so `cueset` and
      `manyasks` do not use them.

    No drill wording reaches a player until a person approves that exact text (`drills approve`, listed in
    drill_approvals.json); any change of words needs a new approval. Titles about children, fitness work, injuries and
    drills where the player is meant to be hit are left out.

## The wide search (22 Dec evening)

aryan, 22 Dec 19:27: "trawl through 100000s of youtube clips for stuff on golf, tennis, squash and all the sports we are
looking at". The first 5,000 videos held about 37,000 advice moments, so 100,000 moments is about 13,500 videos.
`strokebank.wide` goes for captions first, for every sport, day and night: 3,000 more searches, the upload lists of
channels that proved useful, then captions, the most promising video first and spread over many coaches. The limit is
YouTube's own: about 300 videos an hour for a visitor who is not signed in, from one address. It asks for one every 18 s,
about 200 an hour or 4,500 in a full day (ESTIMATE until the first day is in). Clips are cut later, where the words are
worth it.

Being polite to YouTube (22 Dec): overnight on 21 Dec, with two jobs at once, YouTube asked the Mac to prove it is not
a bot, and dropped connections left good videos marked as having no captions. Now only one job talks to YouTube at a
time, with 4 to 10 s between downloads. A request to slow down means waits of 1, 2, 4 and 8 hours and then stopping; no
cookies, no other address. A dropped connection means waiting five minutes and asking again, never marking the video.

First run, finished 21 Dec: 4,995 videos, 37,190 advice moments, 12,730 clips, 12,860 pro strokes. Opus has checked
all the clips: 7,649 usable cues. The second run uses 564 searches; captions come first for squash, whose library is
thin, because captions alone are enough for drills and more cards.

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
