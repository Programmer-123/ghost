# Pro shape: posture from public pro clips

`services/proshape/` turns a curated list of public pro clips into a **PRO SHAPE** template: the median posture of pro **straight forehand drives** at four phase marks, with a 10–90% range for each feature. Then it compares any of your swings with that template.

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

4. Check it with your own eyes (next section), then label 50 swings:

```
python -m proshape.review farag-momen-worlds-2021
python -m proshape.label --n 50
python -m proshape.label --score
```

5. Run step 3 again so your labels count, then compare one of your swings (optionally with men's or women's pros only):

```
python -m proshape.run --skip-fetch --player ../data/processed/<your swing>.json --group women
```

Then open `data/processed/pro_shape/report.md` and `compare.png`.

If yt-dlp says YouTube needs a JavaScript runtime, run `brew install deno` and try again. `--download-sections` needs ffmpeg (`brew install ffmpeg`).

Time: two-player pose ran at about 8 frames a second on 4 cloud CPUs. A 20-minute match section at 25–30 fps is about 36,000 frames, so roughly 1 to 1.5 hours each; the 10 match rows are an overnight run. Solo clips take 2 to 4 minutes per 2 minutes of clip (my estimate).

## Check it yourself

`python -m proshape.review <id>` writes `review/<id>_reel.mp4` (40 swings in time order, so you can follow the rallies) and `review/<id>_kept.png` (every swing that went into the template, at contact). In the reel, P1 is violet and P2 white, each hit gets a label (player, forehand or backhand, the shot the rule says was played, KEPT or why not), and a court map shows where the hitter stood and where the next ball was hit. What to check:

1. P1 and P2 stay on the same person through each rally (a swap now and then is fine; constant swaps are not).
2. A HIT label appears every time a player hits the ball, and never when nobody hits.
3. The shot named at each hit matches what you see: straight drive, crosscourt, drop, boast or lob.
4. KEPT appears only on forehand straight drives hit from behind the short line.
5. The court map dots sit where the players' feet are.
6. Replays, close-ups and crowd shots say NOT MAIN CAMERA and get no labels.
7. In the kept sheet, every picture is a forehand at contact, not a backhand, a lob or a wrong person.

Then `python -m proshape.label --n 50` plays 50 forehands (60% that the rule called straight drives) with an orange box on the hitter and asks you which shot it was: s straight drive, c crosscourt, l lob, d straight drop, b boast or cross drop, v other, x can't tell, q stop. `--score` says how often you agreed with the rule on its straight drives. The bar is 80% on at least 20 of them; below it, `report.md` says the template is not trusted yet. Your labels also count as the shot played on the next run, and `--unknown` lets you label forehands from clips whose shots nobody knows (most of the slow-motion clips), which is how those clips get into the template.

## The shot actually played

Ghost coaches one shot, the straight forehand drive, so the template only uses those. A swing's shot comes from, in order of trust:

1. **Your label** (`label.py`).
2. **The clip list**: `shots = straight-drive` when every forehand in the clip is one (for example a drill).
3. **The next ball** (`rally.py`), for match play (`shots = mixed`). In squash the players hit alternately, so the next swing is the opponent's, and where they stand when they hit it says where the ball went:

| Next hit | Same side as the hitter | Other side |
|---|---|---|
| At the back (beyond 6.5 m from the front wall) | straight drive (lob if it took over 1.9 s) | crosscourt (lob if slow) |
| At the front (inside 4.5 m) | straight drop | boast or crosscourt drop |

Unknown, and left out, when there is no next hit within 3 s, the next swing is by the same player (a hit was missed), the camera cut in between, a player is within 0.5 m of the middle line, or the opponent took the ball in mid-court. Only straight drives hit from behind the short line count from match play. The distances and the 1.9 s are first guesses from court geometry; the hand-label score is what tests them.

Shots stay `unknown` for the 24 starter clips until you mark them or label their swings: they are mostly slow-motion montages without the next ball. `--intent any` builds the old every-forehand template, for comparison only.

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
4. **`swings.py`** finds swings with the pipeline's own `find_swings`, for both wrists when the hand is `auto`, then for each swing: the smooth curve under 100 fps (`dense.py`), forehand or backhand, tracking quality, a check that tracking did not jump to the other player, a check that the face and body frame agree (catches left/right swaps from behind), a clear backswing and follow-through, and a slow-motion factor (from `clips.json`, or guessed and applied only when it is clearly 3× or more).
5. **`match.py`** and **`rally.py`** (match rows): floor positions, the shot played, replays.
6. **`phases.py`** marks top (hand furthest from where it will be at contact), forward start (15% of the way from top to contact), contact (peak hand speed) and finish (hand furthest from contact within 0.4 s).
7. **`shape.py`** measures 11 features at each mark in the body frame (hips, facing, torso length), after mirroring left-handers.
8. **`template.py`** keeps straight forehand drives and takes medians and 10–90% ranges: "each swing" (at least 3 shape-safe swings) or "many swings" (at least 30 swings whose frame rate leaves the feature unbiased, range narrowed by the timing spread). Once for all pros and once per group.
9. **`compare.py`** marks and measures your swing the same way and gives a verdict per feature: INSIDE PRO RANGE, ABOVE, BELOW, PROS NOT MEASURABLE or YOUR CLIP TOO SLOW. It also returns the pro pose placed on your hips at each phase, in MediaPipe axes, for the 3D view (`marks` are frame indices of the track it measured, which is the 240-per-second curve when your clip was under 100 fps; `marks_t` are real seconds). Your swing file can be y down (MediaPipe) or y up (the pipeline's): `skeleton.from_swing_json` reads it the right way up either way, deciding by the nose against the ankles, and `swing_axes` in the result says which (for a y-up file, the pose times `skeleton.Y_UP_FILE` is in the file's own axes).

## Men's and women's pros

Men's and women's forehands differ, so the player chooses who to be compared with: **men's pros, women's pros or all pros**. The features are already scaled by each player's own torso and leg length, so the gap is smaller than it would be for speed, but it is still worth keeping the groups apart.

- Each clip in `clips.json` has a `group`: `men`, `women` or `unknown`. It is the tour the player plays on, taken from the source. Never guess it from a name; leave `unknown` when unsure. A match clip is always two players from the same tour.
- `run.py` writes three templates: `pro_template.json` (all pros, including `unknown`), `pro_template_men.json` and `pro_template_women.json`.
- `template.choose()` gives the group asked for, or falls back to all pros when that group has fewer than 6 accepted swings. The fallback is never silent: the result carries a note, e.g. "Only 4 women's pro swings so far (need 6), so this compares with all 30 pro swings."
- `report.md` shows the count per group.
- The list has 13 men's clips, 7 women's clips and 14 unknown. Five of the women's clips are 20-minute match sections, which should give the women's template plenty of swings.

## Outputs

`data/processed/pro_shape/`:

- `pro_template.json` (all pros), `pro_template_men.json`, `pro_template_women.json`: `group`, `intent`, `phases.<phase>.pose` (33 joints, body coordinates: right, up, forward, in torso lengths), `phases.<phase>.features.<name>` (`median`, `p10`, `p90`, `n`, `measurable`, `basis`), `sources` (url, credit, channel, licence).
- `swings.json`: every swing found, with its shot label and the reasons for each rejection.
- `report.md`: the curation report, including the shot played per usable forehand, why shots stayed unknown, and the hand-label score. Read it before trusting the template.
- `court/<id>.json`: the clicked court points. `labels.csv`, `label_score.json`: your labels and the score.
- `review/`: the reel and kept sheet (contain video frames; delete after checking).
- `compare.json`, `compare.png`: with `--player`.

## For the coach (Prompt 14)

Register `proshape.tools.TOOL_SPECS` and dispatch with `ProShapeTools(...).run(name, args)`:

- `list_pro_sources(group?)`
- `get_pro_shape(phase, group?)`
- `compare_to_pro_shape(swing_path, group?)` (paths outside the processed swings folder are refused)

`group` is `all`, `men` or `women`, from the player's setting; it defaults to `all`. Pass the all-pros template path to `ProShapeTools`; the group files are found next to it. Every result carries the `PRO SHAPE · shape only` label and says which group it used. When it fell back to all pros, `note` says so and the coach should say it too. In watch-both mode, `check_difference` should answer CANNOT MEASURE for a pro comparison whose feature is not measurable in the template.

## For the 3D view

Draw `compare.json` → `overlay_mediapipe_axes.<phase>` as a dashed violet skeleton labelled `PRO SHAPE · SHAPE ONLY`, with a toggle, and the source links underneath. Built (Prompt 14): the page asks the service for `GET /pro_shape/<swing id>?group=` (`overlay.py`), which uses the template when it is on file and `compare.json` otherwise, turns the pose into the swing file's own axes and stands it on your hips at each phase mark, and refuses a pose that doesn't stand the way you stand. Add a setting "Compare me with: men's pros / women's pros / all pros", remember it, and show `group_note` under the label when the choice fell back to all pros. Never draw over a YouTube player, and never show pro footage.

## Adding clips

Add an object to `services/proshape/clips.json` (its fields are documented in `manifest.py`; every value is a string, "" when empty; the list is JSON because the repo never commits CSV files). Set `start_s`/`end_s` to the useful part, `slowdown` when you know it, `hand` when you know it, `group` from the tour, and `shots`. Prefer the main camera behind the court for matches, and genuine high-frame-rate slow motion for solo clips. The list was found by title on 2 Dec 2026 and nobody has watched it: the report and the review reel tell you which clips gave usable straight drives.

## Tested

- `python -m pytest proshape -q`: 50 tests on synthetic swings and fake files (no clips, no network, no model), including the curve, the many-swings rule, the court map, every shot label, two synthetic players hitting alternately, replays, colour identity, the view gate, the label score and the men's/women's choice.
- Two-player smoke test in the cloud on a real phone clip of one person, shown twice side by side 0.8 s apart with a fake 1 s cut: over 99% of main-camera frames tracked for both, no identity swaps, the cut excluded, then swings, shot labels (meaningless here: it is not squash), the report and the review reel all ran. It also showed the swing finder misses some of the second copy's swings, which would leave more shots unknown in a real match: check item 2 in the reel.
- Single-player end to end on a 48 s, 30 fps phone clip (not a pro): pose, 32 candidate swings, 4 accepted after the quality checks, template, compare and drawing.
- Not tested: fetching from YouTube (blocked from the cloud), any real pro clip, and the court map, main-camera gate and shot labels on real broadcast footage. The review reel and the 50-swing labels are how you test them.
