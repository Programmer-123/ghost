# Pro shape: posture from public pro clips

`services/proshape/` turns a curated list of public pro clips into a **PRO SHAPE** template: the median posture of pro **forehand drives** at four phase marks, with a 10–90% range for each feature. Then it compares any of your swings with that template. The swings are picked as straight drives, but the shape can't tell a straight drive from a crosscourt one (a crosscourt drive scored among them on the 3 Dec check), so it is called a forehand drive shape.

It sits beside the reference player layer (Prompt 14), not instead of it:

| Layer | Source | Gives | Colour |
|---|---|---|---|
| You | your iPhone + watch | everything, measured | orange `#FF8A3D` |
| Ghost | the learned model | the fix, predicted | cyan `#5BE7F0` |
| Reference player | same iPhone + watch, Sat 5 Dec | shape, speed, timing, ball, measured | violet `#9C86F2`, solid |
| PRO SHAPE | public pro clips | **posture only** | violet `#9C86F2`, dashed |

Rules this code keeps:

- **Same ruler.** Pro clips go through the same MediaPipe model and settings, the same smooth curve for low frame rates, the same phase-mark rule and the same feature code as your swings. Contact is peak hand speed for everyone in a pro comparison, never the sound.
- **Shape only.** No speed, timing or ball flight is ever taken from a pro clip. Each number has a frame-rate band, and a feature that is not shape-safe at a clip's real frame rate is left out (table below).
- **Forehand or backhand, from the swing itself.** One racket hand per player from the clip list, and a classifier trained on this Mac reads the backswing and contact. A swing it is not sure about stays unknown and out of the template (section below).
- **The shot actually played.** Pros hit every kind of shot in a match. Only swings known to be straight forehand drives go into the template: from the clip list, from the next ball in match play, or from your own labels. Everything else is measured and left out.
- **Footage stays on your Mac.** Clips go to `data/raw/pro_clips/`, everything derived to `data/processed/pro_shape/`. Both are git-ignored. Only derived skeletons, numbers and source links are shown. Nothing rehosts, uploads or commits a clip. The review reel and kept sheet contain video frames: look at them on your Mac, then delete them.
- **It informs, never decides.** The smallest fix still comes from your own hits. The coach may quote PRO SHAPE numbers to explain a fix, labelled SHAPE ONLY.

> Remaining risk, in one line: downloading from YouTube breaks YouTube's terms of service even though only skeletons are kept. You chose to accept that (2 Dec 2026). Keep clips off the repo, the video and the internet.

## Why not just slow the clips down?

Slow-motion software invents the frames between real ones, so it cannot show what the camera missed. The part that helps, a smooth path between real frames, is done on the skeleton instead (`dense.py`): a cubic curve per joint through the real frames, sampled 240 times a second, so a phase mark can fall between two real frames. It runs for every clip under 100 real frames per second, pro or yours.

The other half is volume. Frame timing is random from swing to swing, so with many swings the median settles even when each swing alone is too uncertain. `template.py` uses that ("many swings" rule) only for features whose calibrated timing error averages out, and narrows the 10–90% range by the known timing spread so it describes the pros, not the cameras.

Measured on your 120 fps forehand, cut down to TV frame rates at 24 different frame offsets (counting a feature as right only if it is also right at every faster tested rate):

| At 25 fps (TV) | Posture numbers usable (of 44) |
|---|---|
| Before the curve, one swing | 17 |
| With the curve, one swing | 23 |
| With the curve, 30 or more swings | 30 |

One clean swing with no motion blur: real TV footage will do worse. The arm at the top of the backswing still needs real slow motion, and the forearm-to-hand angle at contact is never usable.

## Run it on your Mac

From `services/`, with the venv active. Once:

```
pip install yt-dlp matplotlib
```

1. Fetch every clip in the list (only the listed rows; match rows fetch 20 minutes each):

```
python -m proshape.fetch
```

2. For each match clip (shots = `mixed` in `clips.json`), click the court corners once. A window opens on a frame: click front-left, front-right, then where the short line meets the left wall and the right wall (more points if they are in view), then Enter. Press n for another frame if this one is not the main camera.

```
python -m proshape.court farag-momen-worlds-2021
```

3. Pose, swings, shot labels and template for everything:

```
python -m proshape.run --skip-fetch
```

A hand-checked template on file (the live one since 3 Dec, below) is kept as it is: the run then writes `swings.json` and `report.md` only. `--replace-hand-checked` writes an automatic template over it.

4. Check it with your own eyes (next section), then label about 150 swings forehand or backhand on the label page (10 to 15 minutes), and retrain the stroke classifier with them:

```
python -m proshape.review farag-momen-worlds-2021
python -m proshape.labelpage
python -m proshape.labelpage --score
python -m proshape.strokes --train
```

5. Run step 3 again so your labels count, then compare one of your swings (optionally with men's or women's pros only):

```
python -m proshape.run --skip-fetch --player ../data/processed/<your swing>.json --group women
```

Then open `data/processed/pro_shape/report.md` and `compare.png`.

If yt-dlp says YouTube needs a JavaScript runtime, run `brew install deno` and try again. `--download-sections` needs ffmpeg (`brew install ffmpeg`).

Time: two-player pose ran at about 8 frames a second on 4 cloud CPUs. A 20-minute match section at 25–30 fps is about 36,000 frames, so roughly 1 to 1.5 hours each; the 10 match rows are an overnight run. Solo clips take 2 to 4 minutes per 2 minutes of clip (my estimate).

## Check it yourself

`python -m proshape.review <id>` writes `review/<id>_reel.mp4` (40 swings in time order, so you can follow the rallies) and `review/<id>_kept.png` (every swing that went into the template, at contact); `--out review-strokes` writes them to another folder, to compare with an earlier reel. In the reel, P1 is violet and P2 white, each hit gets a label (player, L for a left-hander, forehand or backhand with how sure the classifier is, or STROKE ? when it is not sure enough to say, the shot the rule says was played, KEPT or why not), and a court map shows where the hitter stood and where the next ball was hit. What to check:

1. P1 and P2 stay on the same person through each rally (a swap now and then is fine; constant swaps are not).
2. A HIT label appears every time a player hits the ball, and never when nobody hits.
3. FOREHAND or BACKHAND at each hit matches what you see (STROKE ? is allowed: the classifier was not sure).
4. The shot named at each hit matches what you see: straight drive, crosscourt, drop, boast or lob.
5. KEPT appears only on forehand straight drives hit from behind the short line.
6. The court map dots sit where the players' feet are.
7. Replays, close-ups and crowd shots say NOT MAIN CAMERA and get no labels.
8. In the kept sheet, every picture is a forehand at contact, not a backhand, a lob or a wrong person.

Then label strokes on the label page (`python -m proshape.labelpage`, next section but one). The older terminal tool for the shot played is still there: `python -m proshape.label --n 50` plays 50 forehands (60% that the rule called straight drives) with an orange box on the hitter and asks you which shot it was: s straight drive, c crosscourt, l lob, d straight drop, b boast or cross drop, v other, x can't tell, q stop. `--score` says how often you agreed with the rule on its straight drives. The bar is 80% on at least 20 of them; below it, `report.md` says the template is not trusted yet. Your labels also count as the shot played on the next run, and `--unknown` lets you label forehands from clips whose shots nobody knows (most of the slow-motion clips), which is how those clips get into the template.

## The shot actually played

Ghost coaches one shot, the straight forehand drive, so the template only uses those. A swing's shot comes from, in order of trust:

1. **Your label** (`label.py`).
2. **The clip list**: `shots = straight-drive` when every forehand in the clip is one (for example a drill).
3. **The next ball** (`rally.py`), for match play (`shots = mixed`). In squash the players hit alternately, so the next hit is the opponent's, and where they stand when they hit it says where the ball went (swings by the player waiting at the T are left out first: see "Who hit it"):

| Next hit | Same side as the hitter | Other side |
|---|---|---|
| At the back (beyond 6.5 m from the front wall) | straight drive (lob if it took over 1.9 s) | crosscourt (lob if slow) |
| At the front (inside 4.5 m) | straight drop | boast or crosscourt drop |

Unknown, and left out, when there is no next hit within 3 s, the next swing is by the same player (a hit was missed), the camera cut in between, a player is within 0.5 m of the middle line, or the opponent took the ball in mid-court. Only straight drives hit from behind the short line count from match play. The distances and the 1.9 s are first guesses from court geometry; the hand-label score is what tests them.

Shots stay `unknown` for the 24 starter clips until you mark them or label their swings: they are mostly slow-motion montages without the next ball. `--intent any` builds the old every-forehand template, for comparison only.

## Forehand or backhand

The first version got this badly wrong, and aryan's review of the reels caught it (2 Dec 2026): backhands labelled FOREHAND all through, on every match. Two causes, both measured:

- **The racket hand was guessed swing by swing**, as the faster wrist. In a backhand the free arm often moves faster, so it was taken for the racket arm.
- **The rule read the wrist at contact** against the hip line. Seen from behind, a backhand is played side-on, so at contact the wrist sits on the "forehand" side of the hips.

Measured against court-corner calls on the 8 matches between right-handers (a swing from a deep or front corner, within 2.1 m of a side wall, is a forehand on the racket side and a backhand on the other; swings from the middle get no call), the shipped labels agreed 38% of the time and called 7% of the backhand-corner swings backhands.

What it does now:

1. **One racket hand per player**, from `hand` in `clips.json`: `R`, `L`, `R+L` for a right-hander against a left-hander, or `auto` (one hand for the whole clip by a vote over its swings, flagged when the vote is close). Never per swing. Elhammamy v Aitken (Aitken plays left-handed) and Sobhy v El Hammamy (Amanda Sobhy plays left-handed, from public knowledge, not checked against the video) are `R+L`; the matches between right-handers and the named right-handed pros are `R`.
2. **Who is hitting, in an `R+L` match** (`players.py`): the pose cannot tell a right-hander from a left-hander at broadcast size (the higher-wrist cue picked the right hand in 55 to 58% of swings), but shirts can. The torso colour of each tracked player is read twice a second (numbers only, never a frame) and split into two colours, and the label page asks you once which colour is the left-hander. Each swing then takes the hand of the shirt nearest in time on its own slot, within the same camera shot. Until you answer, those swings get no stroke.
3. **The stroke from the swing itself** (`strokes.py`): the pose from 0.4 s before contact to 0.3 s after, in a frame where one direction is always the player's racket side (image right for a camera behind, image left for one in front, left-handers mirrored), hip-centred and in torso lengths. A gradient-boosting classifier, trained on this Mac, gives P(forehand). Without a trained model, a rule decides: the racket wrist's side of the hips 0.12 s before contact plus at contact. A call needs P(forehand) of 0.85 or more either way; the rest is `unknown` and stays out of the template.
4. **Training data**, in order of trust: your labels of pro swings from the label page (weight 3), your own labelled swings (IMG_2115 forehands, IMG_2116 backhands and the shadow session from behind and in front, capped at a quarter of the pro weight so the model is not tuned to one player), and the court-corner calls (weight 1). `python -m proshape.strokes --train` writes `stroke_model.pkl` and `stroke_report.md`. Every number in the report is leave-one-out: each match, and each of your own sources, is predicted by a model trained without it.

Results (3 Dec 2026), against court-corner calls on the 8 matches between right-handers:

| | Corner swings | Called | Agree when called | Backhands called backhand | Forehands called forehand |
|---|---|---|---|---|---|
| Shipped labels (2 Dec) | 719 | 100% | 38% | 7% | 85% |
| Side rule | 625 | 72% | 85% | 59% | 65% |
| Classifier, each match predicted without it | 1,186 | 92% | 91% | 89% | 75% |

The first two rows count swings that passed the quality checks; the classifier row counts every swing with a corner call, the flagged ones too, so it is the harder test. The classifier agrees 91 to 99% per match except Elsherbini v El Hammamy (66%, and 39% of its forehands), whose floor positions spread wider than the court (perhaps a zoom change after the corners were clicked), so its corner calls are probably off there too; without that match it calls 85% of the forehands forehand. On your own swings, each source predicted without it: forehands (IMG_2115) 99% right when called, backhands (IMG_2116) 91%, shadow swings from in front 100%. The shadow swings from behind are mostly left unknown (5 of 44 called), because the racket arm is rarely tracked from behind.

Agreement with corner calls cannot tell a model that reads the stroke from one that reads where the player stands. On mid-court swings, which get no corner call, the classifier is just as sure (it calls 84% of them) and agrees with the side rule on 76% of those both call. Which of the two is right there is what your labels will show: that is what the label page is for.

**Against aryan's labels (3 Dec, 150 swings on the label page).** The fair test is the 39 random picks where aryan saw a real shot, the boxed player hitting it and the contact in the right place:

| On those 39 swings | Called | Right when called | Backhands caught |
|---|---|---|---|
| Shipped labels (2 Dec) | 38 | 63% | 0 of 12 |
| Side rule | 28 | 64% | 6 of 12 |
| Classifier, match never seen in training | 34 | 85% | 11 of 12 |
| Classifier, every clip of both players left out of training | 33 | 85% | 11 of 12 |
| The same, with aryan's labels from the other clips in training | 35 | 86% | 10 of 12 |

In the match footage it made no wrong calls (17 of 17 right, 9 left unknown). All 5 wrong calls were forehands called backhand, in slow-motion clips read at normal speed (their slow-motion factor is still `auto`) or in coaching clips whose camera side is `unknown` (a camera in front, read as behind, mirrors the stroke). Training on the labels moved the result by one swing, so they are kept as the test set. The same random picks measure the swing finder: of 75, 22 were not a shot, 9 boxed the opponent instead of the hitter (always the other player on court, never the crowd), and in 10 the contact was far from the marked time. Shot type: when the next-ball rule names a shot it matched aryan's 9 of 9, but it named only 9 of the 54 shot types aryan gave. The scoring separates labels by aryan's comments ("wrong player tracked", "no shot", "shot happens way earlier"), so it is a reading of free text, checked by eye.

**Who hit it.** Every swing the pose found used to count as a hit, so the player waiting at the T, moving the racket while the other hits, was boxed as the hitter or broke the chain of hits the shot type is read from. aryan's "no shot" swings stand a median 0.35 m from the middle line and the swings that boxed the opponent 0.58 m, against 1.22 m for real hits; the racket hand's speed does not separate them. The middle line alone misses a waiting player who stands a little off it, so `rally.mark_hits` also looks at the other player: the hitter is usually the one pulled out of position, and the one nearer the T is usually waiting. Each swing gets a hit score in metres: its distance from the middle line minus 0.5 m, plus a quarter of how much farther the swinger stands from the waiting spot than the other player does (at most 2 m counted). The waiting spot is on the middle line 6.5 m from the front wall, measured without labels: in every frame with both players on the court map, the one nearer the middle line stands a median 6.54 m from the front wall (6.25 to 6.79 per match). A score of 0 or less is not a hit, and of swings closer together than 0.35 s only the highest score is (`"hit": false` with the reason, for example "0.31 m from the middle line, 1.8 m nearer the T than the other player"; nothing is deleted). A player not tracked at contact takes their nearest tracked position within 0.5 s; with nobody to compare, the score is the middle-line rule alone. The quarter, the 2 m and the 0.5 s are guesses.

| aryan's match labels | Middle line only | With the other player |
|---|---|---|
| Pose the labels were made on: boxed-the-opponent swings dropped, of 16 | 7 | 10 |
| "No shot" swings dropped, of 46 | 33 | 37 |
| Real hits kept, of 36 | 27 | 29 |
| Shot types named, of 37 (right) | 13 (12) | 10 (9) |
| 3 Dec pose rerun, the 67 labels found again: boxed-the-opponent dropped, of 10 | 4 | 5 |
| "No shot" swings dropped, of 28 | 19 | 21 |
| Real hits kept, of 29 | 23 | 24 |
| Shot types named, of 37 (right) | 8 (7) | 8 (7) |

On the old pose 10 labels went right and 1 went wrong (a real hit dropped; sign test p = 0.012): 4 of the 8 labelled matches gained, 1 lost a swing and 3 did not change. On the rerun 4 went right and none wrong. Choosing the two guesses leave-one-match-out (weight 0, 1/8, 1/4 or 1/2; window 0.25, 0.5 or 1 s) gives the same 10, 36 and 29 on the old pose, and every fold picked the quarter. On the old pose it names 3 fewer shot types: one was a boxed-the-opponent swing named right by luck, one is now a lob because the real next hit came 1.90 s later, just past the 1.9 s lob threshold, and in one a second detection of the same swing 0.72 s later now counts as the next hit. The other player is often not tracked: on the old pose they are on the court map at contact for 9 of the 16 boxed-the-opponent labels, 34 of 46 "no shot" and 28 of 36 real hits (13, 43 and 31 within 0.5 s), and in the 2013 Massaro match both players are on the map together in 176 frames of 30000 on the rerun pose (6 on the old one), so there it is mostly the middle-line rule. Tried and not kept, because none beat this on the labels: making hits alternate between the players, the player's own move back to the T or the opponent's reaction after contact, which way the player faces, swing shape and racket speed, and a longer gap before the same player can hit again. The stroke classifier was trained before either rule and still learns from every corner swing.

### The label page

```
python -m proshape.labelpage            # http://127.0.0.1:8765, about 150 swings, 10 to 15 minutes
python -m proshape.labelpage --score
python -m proshape.labelpage --template # only the swings the template would use
```

Each swing loops in slow motion, cropped around the hitter (orange box until contact), with the whole frame at contact beside it. Keys: f forehand, b backhand, x can't tell or not a swing; 1 to 8 an optional shot type (straight drive, crosscourt drive, drop, lob, boast, volley, kill, other); u undo; space pause; s speed. There is an optional comment box, a progress bar, and the current call is never shown. Half the queue is random, spread across the clips, and only those count towards the headline score; the other half is the swings the classifier is least sure about, which teach it most. For an `R+L` match it first asks which shirt is the left-hander.

`--template` queues only the swings the PRO SHAPE template would use (straight forehand drives that pass every check), tagged so they never count towards the random headline. Check them before trusting a rebuilt template: press F, B or X as usual and 1 for a straight drive, then `--score` says how many of the labelled template swings you called a forehand straight drive.

**The 3 Dec check and the hand-checked template (live).** aryan checked all 53 swings the automatic template used. 40 were forehand straight drives: 78% of the 51 labelled (75% of all 53), under the 80% bar. 8 of those 40 had contact before the label. So the automatic route missed its bar, and its template is not used. The live template (`pro_template.json` and the men's and women's files) is built only from the 32 confirmed drives (men 22, women 10), with the live settings. aryan made it live on 3 Dec; its build and check are kept in `data/processed/pro_shape/template-handchecked-2026-12-03/`. It carries a `hand_checked` record, so everything that shows it also says `hand-checked, 32 pro swings, not independently validated`: the page, under the PRO SHAPE key; the coach's tools; and `compare.py`'s table. 27 of its 44 rows are measurable (the automatic one had 30); the other 17 show as not measured. On a leave-one-clip-out check, unseen confirmed drives sit closer to it than the rejects: AUC 0.83, and the rejects' median is further in 6 of 6 clips. That check scored 22 confirmed drives, not 32. It uses `compare.py`'s rows, which skip a value the swing's frame rate makes uncertain, and the 10 confirmed drives from the two 25 fps broadcast clips (elhammamy-aitken and elshorbagy-elias-toc-2019) have none left. Reading every value, it scores all 32 against 19 rejects: AUC 0.81, and 7 of 7 clips. The crosscourt drive sat among the confirmed drives, which is why the template is called a forehand drive shape. Its README.txt has the numbers and how it was built. Your labels chose its swings, so they can no longer test it, and nothing else has: it is not independently validated.

The page listens on 127.0.0.1 only. Frames are cut from the clips on this Mac as you go, held in memory, and never saved or sent. Labels go to `stroke_labels.jsonl`. Then retrain (`python -m proshape.strokes --train`) and run again (`python -m proshape.run --skip-fetch`). After training on your labels, quote the leave-one-out "label page" rows of `stroke_report.md`, not `--score`, which compares with calls that have then seen your labels.

Not done yet: the shot type (straight drive, crosscourt, drop) still comes from the next ball (below); the page records your shot types so that rule can be measured first. The on-court tracking gate (only people whose feet map onto the court become players, so the tracker no longer locks onto the crowd after a cut) takes effect the next time pose runs.

## Match footage

- **Court map** (`court.py`): four clicked floor points give a homography from image pixels to floor metres (x across from the left wall, y from the front wall; 6.4 × 9.75 m, short line 5.44 m). A player's position is where their heels and toes meet the floor.
- **Main camera only** (`pose2.py`): the clicked frame is saved as the reference view. At each cut the new shot is compared with it (and with a running copy that follows slow light or zoom changes). Close-ups, crowd shots, other angles and graphics get no pose at all.
- **A crop per player**: in a broadcast view the players are small and the pose model, which looks at the whole frame shrunk to a small square, misses them. Each player gets their own landmarker fed a square crop that follows them. Players are found in overlapping strips of the frame and given to the empty slot by shirt colour (left to right the first time). In a smoke test (the same real person twice side by side, 0.8 s apart, with a fake cut) each was tracked in over 99% of main-camera frames with no identity swaps; the first version without crops managed about half.
- **Replays** from the main camera are dropped when a swing matches an earlier one in floor position and pose.

## What a pro clip can and cannot tell you

Lowest real frame rate at which each feature is shape-safe for one swing (band ≤ 5° or ≤ 0.05), and where it differs, the rate from which 30 or more swings make it usable. Calibrated on your 120 fps forehand (`swing_2115_fh.json`) resampled to 60, 50, 30 and 25 fps at 24 offsets and sent through the low-rate path. "120" means it needs real slow motion. Broadcast is 25–30 fps (some 50); a phone in slow motion is 120–240.

| Feature | Top | Forward | Contact | Finish |
|---|---|---|---|---|
| Racket elbow angle | 120 | 25 | 50 · 25 with many | 25 |
| Forearm to hand angle | 120 | 120 | never | 120 |
| Shoulders turned past hips | 120 · 25 with many | 120 | 25 | 25 |
| Trunk forward lean | 25 | 25 | 25 | 25 |
| Shoulder tilt | 25 | 120 | 25 | 25 |
| Racket-side knee angle | 25 | 25 | 25 | 25 |
| Other knee angle | 120 · 25 with many | 25 | 25 | 25 |
| Stance width | 25 | 25 | 25 | 30 · 25 with many |
| Hand height | 120 | 120 | 30 · 25 with many | 50 |
| Arm reach | 120 | 25 | 30 · 25 with many | 25 |
| Hand ahead of hips | 120 | 120 | 30 · 25 with many | 60 · 50 with many |

In words: many TV swings give knees, trunk, stance, the arm at contact (except the hand) and most of the follow-through. The arm at the top of the backswing needs real slow motion. The calibration comes from one swing with clean tracking; re-run it on more of your 240 fps hits once the pilot data exists:

```
python -m proshape.sensitivity ../data/processed/<a 240 fps swing>.json
```

## How it works

1. **`fetch.py`** fetches only the clips listed in `clips.json` (no search, no crawl). Video only, up to 1080p, highest frame rate first, H.264 preferred. Rows without times fetch the first 120 s. It keeps title, channel, licence and frame rate in `<id>.source.json` for credits.
2. **`court.py`** (match rows) maps the floor and saves the main-camera reference.
3. **`extract.py`** runs pose: one player with `pipeline.pose.extract_raw`, or both players, main camera only, with `pose2.py`. It counts frames that really differ (`video_check.py`), because re-uploads often repeat frames. Bands use distinct frames per real second.
4. **`swings.py`** finds swings with the pipeline's own `find_swings` on the racket wrist (with hand `auto`, on both wrists first, and one hand for the whole clip by a vote), then for each swing: the smooth curve under 100 fps (`dense.py`), forehand or backhand (`strokes.py`), tracking quality, a check that tracking did not jump to the other player, a check that the face and body frame agree (catches left/right swaps from behind), a clear backswing and follow-through, and a slow-motion factor (from `clips.json`, or guessed and applied only when it is clearly 3× or more).
5. **`match.py`** and **`rally.py`** (match rows): floor positions, the shot played, replays.
6. **`phases.py`** marks top (hand furthest from where it will be at contact), forward start (15% of the way from top to contact), contact (peak hand speed) and finish (hand furthest from contact within 0.4 s).
7. **`shape.py`** measures 11 features at each mark in the body frame (hips, facing, torso length), after mirroring left-handers.
8. **`template.py`** keeps straight forehand drives and takes medians and 10–90% ranges: "each swing" (at least 3 shape-safe swings) or "many swings" (at least 30 swings whose frame rate leaves the feature unbiased, range narrowed by the timing spread). Once for all pros and once per group. A template built from hand-checked swings carries a `hand_checked` record, and `template.status()` gives the words shown with it.
9. **`compare.py`** marks and measures your swing the same way and gives a verdict per feature: INSIDE PRO RANGE, ABOVE, BELOW, PROS NOT MEASURED or YOUR CLIP TOO SLOW. It also returns the pro pose placed on your hips at each phase, in MediaPipe axes, for the 3D view (`marks` are frame indices of the track it measured, which is the 240-per-second curve when your clip was under 100 fps; `marks_t` are real seconds). Your swing file can be y down (MediaPipe) or y up (the pipeline's): `skeleton.from_swing_json` reads it the right way up either way, deciding by the nose against the ankles, and `swing_axes` in the result says which (for a y-up file, the pose times `skeleton.Y_UP_FILE` is in the file's own axes).

**Is it a real shot?** (`hits.py`, 3 Dec 2026.) The swing finder takes any fast racket-hand movement, so after `rally.mark_hits` 20 of the 68 random label-page picks it kept were not a shot. `hits.py` reads the pose around each candidate (the shape of the racket hand's speed curve, the free hand, how far the hand travels, hips and shoulders, and the stroke classifier's pose window), and a gradient-boosting model gives P(shot). It learns from match footage only, with labels the code makes itself: a swing with the opponent's swings 0.35 to 3 s either side is a shot, a swing by the player waiting at the T is not. aryan's labels are never used, so they stay the test. Below the threshold (it keeps 90% of those shots, each match predicted by a model trained without it) a swing gets `real_shot: false` with `not_real_why`; it stays in `swings.json` but is left out of the template and the label page. `python -m proshape.hits --train` writes `hit_model.pkl` and `hit_report.md` (never committed); then run step 3 again. Without a model nothing is flagged. On aryan's 150 labels (pose from before the 3 Dec rerun, match swings judged by a model trained without their match, solo clips never in training), against `mark_hits` alone: every clean swing it kept is still kept (42 of 42; 37 of 37 random picks), not-a-shot swings kept fall from 36 to 22 (solo clips: 23 to 17), the opponent boxed from 12 to 6, contact far from the mark from 10 to 8. It takes 6 of the 61 swings out of the template, none of them labelled, so check a rebuilt template with `labelpage --template`. Not fixed: most "shot happens way earlier" labels are one stroke found twice (its follow-through 0.5 to 0.9 s later became a second candidate); keeping only the likelier of the two fixed 2 but dropped 3 clean swings.

## Men's and women's pros

Men's and women's forehands differ, so the player chooses who to be compared with: **men's pros, women's pros or all pros**. The features are already scaled by each player's own torso and leg length, so the gap is smaller than it would be for speed, but it is still worth keeping the groups apart.

- Each clip in `clips.json` has a `group`: `men`, `women` or `unknown`. It is the tour the player plays on, taken from the source. Never guess it from a name; leave `unknown` when unsure. A match clip is always two players from the same tour.
- `run.py` writes three templates: `pro_template.json` (all pros, including `unknown`), `pro_template_men.json` and `pro_template_women.json`.
- `template.choose()` gives the group asked for, or falls back to all pros when that group has fewer than 6 accepted swings. The fallback is never silent: the result carries a note, e.g. "Only 4 women's pro swings so far (need 6), so this compares with all 30 pro swings."
- `report.md` shows the count per group.
- The list has 13 men's clips, 7 women's clips and 14 unknown. Five of the women's clips are 20-minute match sections, which should give the women's template plenty of swings.

## Outputs

`data/processed/pro_shape/`:

- `pro_template.json` (all pros), `pro_template_men.json`, `pro_template_women.json`: `group`, `intent`, `phases.<phase>.pose` (33 joints, body coordinates: right, up, forward, in torso lengths), `phases.<phase>.features.<name>` (`median`, `p10`, `p90`, `n`, `measurable`, `basis`), `sources` (url, credit, channel, licence), and on a hand-checked template `hand_checked` (who checked it, the rule, how many swings were labelled).
- `swings.json`: every swing found, with its shot label and the reasons for each rejection.
- `report.md`: the curation report, including the shot played per usable forehand, why shots stayed unknown, and the hand-label score. Read it before trusting the template.
- `court/<id>.json`: the clicked court points. `labels.csv`, `label_score.json`: your shot-played labels and the score.
- `stroke_model.pkl`, `stroke_report.md`, `stroke_report.json`: the stroke classifier trained on this Mac and its leave-one-out report. `stroke_labels.jsonl`, `stroke_label_score.json`: your label-page labels and their score. `players.json`, `players/<id>.npz`: which shirt colour is the left-hander, and the shirt colours read from a mixed-hand match (numbers only, no frames). `own_sources.json`: where your own labelled swings are (pose files and contact times). None of these is ever committed.
- `review/`: the reel and kept sheet (contain video frames; delete after checking).
- `compare.json`, `compare.png`: with `--player`.

## For the coach (Prompt 14)

Register `proshape.tools.TOOL_SPECS` and dispatch with `ProShapeTools(...).run(name, args)`:

- `list_pro_sources(group?)`
- `get_pro_shape(phase, group?)`
- `compare_to_pro_shape(swing_path, group?)` (paths outside the processed swings folder are refused)

`group` is `all`, `men` or `women`, from the player's setting; it defaults to `all`. Pass the all-pros template path to `ProShapeTools`; the group files are found next to it. Every result carries the `PRO SHAPE · shape only` label and says which group it used. A hand-checked template's results also carry `status` (`hand-checked, 32 pro swings, not independently validated`), which the coach should say with them, and a feature the pros' clips can't measure comes back as not measured. When it fell back to all pros, `note` says so and the coach should say it too. In watch-both mode, `check_difference` should answer CANNOT MEASURE for a pro comparison whose feature is not measured in the template.

## For the 3D view

Draw `compare.json` → `overlay_mediapipe_axes.<phase>` as a dashed violet skeleton labelled `PRO SHAPE · SHAPE ONLY`, with a toggle, and the source links underneath. Built (Prompt 14): the page asks the service for `GET /pro_shape/<swing id>?group=` (`overlay.py`), which uses the template when it is on file and `compare.json` otherwise, turns the pose into the swing file's own axes and stands it on your hips at each phase mark, and refuses a pose that doesn't stand the way you stand. Add a setting "Compare me with: men's pros / women's pros / all pros", remember it, and show `group_note` under the label when the choice fell back to all pros. Never draw over a YouTube player, and never show pro footage.

## Adding clips

Add an object to `services/proshape/clips.json` (its fields are documented in `manifest.py`; every value is a string, "" when empty; the list is JSON because the repo never commits CSV files). Set `start_s`/`end_s` to the useful part, `slowdown` when you know it, `hand` when you know it, `group` from the tour, and `shots`. Prefer the main camera behind the court for matches, and genuine high-frame-rate slow motion for solo clips. The list was found by title on 2 Dec 2026 and nobody has watched it: the report and the review reel tell you which clips gave usable straight drives.

## Tested

- `python -m pytest proshape -q`: 84 tests on synthetic swings and fake files (no clips, no network, no trained model), including the curve, the many-swings rule, the court map, every shot label, two synthetic players hitting alternately, replays, colour identity, the view gate, the label score, the men's/women's choice, the stroke features (a left-hander reads exactly like the mirrored right-hander, a camera in front swaps image sides), the stroke rule and a fake model, the classifier's leave-one-out report, a right-hander against a left-hander with shirt colours, and the label page served on 127.0.0.1 with labels, undo and the score.
- Two-player smoke test in the cloud on a real phone clip of one person, shown twice side by side 0.8 s apart with a fake 1 s cut: over 99% of main-camera frames tracked for both, no identity swaps, the cut excluded, then swings, shot labels (meaningless here: it is not squash), the report and the review reel all ran. It also showed the swing finder misses some of the second copy's swings, which would leave more shots unknown in a real match: check item 2 in the reel.
- Single-player end to end on a 48 s, 30 fps phone clip (not a pro): pose, 32 candidate swings, 4 accepted after the quality checks, template, compare and drawing.
- Not tested: fetching from YouTube (blocked from the cloud), any real pro clip, and the court map, main-camera gate and shot labels on real broadcast footage. The review reel and your labels on the label page are how you test them.
