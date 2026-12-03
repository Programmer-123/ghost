# /ghost

The demo flow has four steps: **pick a swing**, **the coach's call**, **the ghost** making the fix, then **on court** with both PREDICTED ball paths. Nothing in the browser measures or computes a metric: it only shows numbers that `services/` produced.

| File | Job |
|---|---|
| `ghost-demo.tsx` | The flow: steps, which swing and fix, loading |
| `sources.ts` | Swings from the swing API or the saved samples |
| `ghost-stage.tsx`, `skeleton-scene.ts`, `skeleton-shape.ts` | The 3D view (three.js) and playback |
| `compare.ts`, `swing.ts`, `wrist.ts` | Checks the JSON before anything is drawn |
| `provenance.ts`, `joint-legend.tsx`, `prediction-panel.tsx`, `reason-list.tsx` | Which joints were measured and which guessed, what wasn't judged or measured, and "How this was predicted" |
| `wrist-panel.tsx` | The Wrist sensor panel on the coach's call |

## Where swings come from

1. **Live, from Dev's Python service** (`services/pipeline/server.py`), reached through the same-origin Next.js proxy (`app/api/[...path]/route.ts`), so the browser never calls another origin. The page uses `GET /api/swings` (with each swing's label), `GET /api/swings/{id}`, `POST /api/coach/{id}` for the coach's call and `POST /api/compare/{id}` for each ghost. A 502 from `/api` means the service isn't running, and the page falls back to the saved samples.
2. **Saved samples in `public/swings/`.** These always work, including offline and on the deployed site. The demo opens on `defaultSwing` in `catalogue.json`: the real forehand over-rotation swing.

### Opening a swing by link

`/ghost?swing=<id>` opens on that swing at the coach's call. `/upload` ("Try your own swing", linked from the header) sends a clip to the pipeline and then opens the new swing this way. The page waits for both lists before it decides, and a live swing wins over a saved sample with the same ID, so the swing on screen never switches. If neither list has the ID, the page says so and offers **Check again** (re-reads the live list) instead of showing a different swing. The demo reads the query in the browser, so `page.tsx` wraps it in `<Suspense>` (required by `useSearchParams` when the page is prerendered). It is keyed by the ID, so a new `?swing=` starts fresh even when Next has kept the page alive in the background.

### The coach's voice

For live swings only (saved samples never call it), the page asks `GET /api/coach/{id}/voice` (Henoch's #60) for `{cue, audioUrl, source}` on a step that shows the caption (the coach's call, the ghost or on court), once the coach has answered and the live service is online. It never asks from the swing list, so nothing is worded or paid for until someone opens a live swing. A first call can take a few seconds (Claude, then ElevenLabs), so the plain caption shows meanwhile. Then `cue` replaces the caption's cue. **Hear the coach** plays `audioUrl` with `new Audio(audioUrl).play()`, and a new play stops the one before. The clip stops and is released when the caption goes: back to the swing list, another swing, or leaving `/ghost`. The button is hidden when `audioUrl` is null. The caption says **worded by Claude** only when `source` is `"claude"`. When the coach found no fault but couldn't check everything, the page doesn't ask for a voice at all (see **Coach** under Measured or guessed).

A 404 (a swing the service doesn't know), any error, a 28 s timeout (just under the proxy's 30 s) or a malformed answer all keep the plain caption, with no message. Only a voice with audio is kept until the page reloads. No voice, or one without audio (no ElevenLabs key yet), isn't kept: the next time the caption shows, for example after **Check again** finds the service or once the service has its keys, the page asks again. Only an inline `data:audio/…` clip or a path on this site is played: one leading `/`, no backslash, and it must resolve to the page's own origin.

### Physics' explanation and the real-ball check

Two optional compare fields. A file without them looks exactly as before.

- **`fix.explain`** (text): physics' chain from body to ball for the fix, e.g. "Your hips turned 157°, which pointed the racket face 13.5° across court, so the ball went cross-court. …". It shows under the cue on the coach's call, in the caption's secondary text, after "Physics:" so it isn't read as the coach's words. It shows only when the ghost's fix is the one the coach's top fault names, so it explains the cue on screen, and never when physics made no correction.
- **`validation`** (`{predicted, tracked, error_deg, error_m, method}`): physics checked the PREDICTED ball against a real ball. On the court step a small badge says "Reference check against a real ball: 1.92 m predicted, 1.90 m tracked", with "Method: tracked" or "Method: hand-labelled" under it. It's worded as a reference check, so the court view's "There is no real ball" lines stay as they are. The numbers print as the file holds them. The badge needs `predicted` and `tracked` as numbers and `method` as one of those two values; anything else is ignored rather than shown.

The ghost starts on the coach's `ghost_fix` with `ghost_fix_amount`, and the caption shows `ghost_note` when the ghost shows a different fix from the top fault. Older coach files without those fields fall back to the worst fault physics can fix. Fixes the coach didn't flag use a small fixed demo size (`demoAmounts` in the catalogue). **Keep your wrist firm** (`firm_wrist`, #80) has no demo size: physics applies it only at the coach's amount, on a swing with wrist-sensor data. So it's offered only when the coach names it, as a sensor swing's ghost fix or a flagged fault, and no other swing's list changes (`COACH_ONLY_FIXES` in `compare.ts`). A fix physics can't apply to a swing shows its reason. When a fix leaves both PREDICTED paths identical, the court step draws one path and says so.

## Wrist sensor panel

When a swing has forearm-sensor data, the coach's call step shows a **Wrist sensor** panel. With no data it is hidden. The data is one swing's entry in a `wrist_series.json` from `services/wrist` (format in `services/wrist/README.md`); the swing's own `wrist` field is the one in `docs/interfaces.md`. The panel shows:

- **Wrist speed at contact**: the forearm's turn rate at 0 ms, read from `angular_speed_dps`.
- **Roll through contact**: `roll_change_deg`, from −150 to +100 ms (the number the coach quotes).
- **Peak roll rate**: the coach's `forearm_roll_rate_dps`, when the coach read the sensor.
- Two small charts sharing the time axis, −300 to +200 ms. One is `roll_deg`, the other `angular_speed_dps`. Contact is marked, the measured window is shaded, and there is a crosshair readout on hover or with the arrow keys. **Show the numbers** gives the same values as a table.
- A **Rolled wrist** badge when the coach's `rolled_wrist` fault fired (in `faults`, the top `fault` or the live coach's `other_faults`). **Firm wrist** when the coach read the sensor and the fault didn't fire. **Not judged**, with the coach's reason, when it didn't read the sensor.

Every value is labelled **MEASURED (sensor)**, plus **MOCK** when the file says `"mock": true`. The rate chart is the forearm's *total* turn rate (|gyro|, smoothed over 30 ms), the only rate series `wrist_series.json` exports. It is not the roll rate about the forearm, and the page doesn't work one out from the roll angle. The tempo, impact and racket-speed fields are ESTIMATES, so the panel doesn't show them. An entry with `"usable": false` shows nothing.

**Giving a saved sample wrist data:** put the `wrist_series.json` from `python -m wrist.run` in `public/swings/` and name it in that swing's catalogue entry as `"wristSeries": "<file>.json"`. Its `swings` must be keyed by the sample's `id`. Regenerate the sample's coach file from the swing with its `wrist` entry attached (`coach.wrist_sensor.attach_wrist`, or `python -m coach.agent <swing> --wrist wrist_metrics.json`), so the coach judges `rolled_wrist`. Live swings don't show the panel yet: the API doesn't serve wrist data.

## Where the player stands (display only)

Pipeline skeletons are hip-centred, y up, and face +z. The court's front wall is at z = 0, so `skeleton-scene.ts` turns both figures 180° about y (`[x, y, z] -> [-x, y, -z]`). Seen from behind, a right-handed forehand then hits on the player's right, as in the phone video. On the court step, the player moves so the hitting wrist at the contact frame is exactly over the PREDICTED ball's first point in x and z. The wrist is joint 16 for `R` and 15 for `L`, from `metadata.hand`, else the hand compare used. The ghost moves by the same offset. Height isn't snapped: the wrist is about 0.9 m up at contact and the ball's assumed start is 0.6 m, so the feet stay on the floor and the ball leaves about 30 cm below the hand. Physics would need to start the ball at the measured hand height for both to line up.

None of that applies when a compare response has top-level `"coordinateSystem": "court"`: physics has then already placed the swings in court coordinates. Those swings are drawn exactly as given, with no turn, floor offset or placement. The camera aims at the hips at contact. Any other value, or no field, means hip-centred. The raw swing shown before a compare loads is always hip-centred.

Either way the ghost stands at the player's own spot: overlaid by default, half transparent, or 0.4 m beside the player towards the middle of the court with **Side by side**. Both PREDICTED ball paths are never moved: they're drawn where physics put them, from the contact point, in both layouts.

## Reference layers (Prompt 14)

For live swings only (saved samples never ask), the page asks the service for two layers, both already placed on your swing in the swing file's own axes:

- `GET /api/reference/swing/{id}`: **REFERENCE**, another player's clean hits as one swing at your size: the reference template's median bone directions at each of your frames' phase times, laid end to end with your bone lengths, following your hips (`reference.template.template_swing`). Drawn as a thin solid violet line, labelled `REFERENCE · MEASURED`, or `REFERENCE · MOCK` for the made-up set, and played in step with you.
- `GET /api/pro_shape/{id}?group=men|women|all`: **PRO SHAPE**, the pros' pose at each phase mark it finds on your swing (top, forward, contact, finish), standing on your hips at that frame (`proshape/overlay.py`). Drawn as a dashed violet skeleton, labelled `PRO SHAPE · SHAPE ONLY`. Between marks the view holds the nearest mark's pose, named in the frame readout, instead of making up the motion. No speed, timing or ball flight comes from it.

`reference.ts` lines both up with the swing on screen. Before physics answers, that is the raw swing (turned y-up if the file was y-down). After, it is physics' court copy, and the page finds the map from the file to it by fitting one of the four half-turns plus one shift to every frame, within a centimetre (physics makes that copy exactly that way: `court_axes`, then one shift). A layer made from a different copy of the swing, or one that doesn't fit, isn't drawn, and a line under the controls says why. Both layers are drawn over everything (no depth test), so they read where they cross your bones. Neither changes a number, the ghost or a fix. Violet (`#9C86F2`) is the reference's colour, as on the contact sheet.

The switches sit under the playback controls (**Reference**, on by default; **Pro shape**, off by default) and are remembered in this browser (`stored-choice.ts`), as is **Compare me with: men's pros / women's pros / all pros**. When too few pro swings of that group are on file, the service falls back to all pros and its `group_note` shows under the PRO SHAPE label. The same setting goes to the coach as `pro_group` on `/agent/turn` and `/agent/watch_both`. The clips PRO SHAPE was made from are listed underneath, each linked (plain https links only). A service with no template on file answers 404 and the page shows its reason; a swing labelled a backhand gets 422, since both layers are forehand drives.

## Watch both panel

Below the coach agent. Pick one of your hits (`GET /api/agent/hits`: ids, blocks and clean flags, no numbers) and press **Watch both**: `POST /api/agent/watch_both` streams one look (`services/coach/watch_both.py`). The panel shows the contact sheet (`GET /api/agent/reference/sheets/{sheet_id}`, built from the 16-character id only), every difference Claude named with the code's verdict (a NOT SUPPORTED one struck through, "looked different, measurement says no"; a CANNOT MEASURE one "looked different, can't be measured", with why), what Claude said about the supported ones, and the cue. Looks are recorded in `public/agent-runs/watch-both/` and replay without the service, labelled RECORDED; a recording's sheet picture stays on the computer that made it. The coach chat shows contact sheets and differences the same way when its reference tools are on, and its front-wall panel shows the reference player's clean hits as violet dots, `REFERENCE · MEASURED`.

## What-if slider

Under the front wall in "Measured on court" (`what-if-panel.tsx`, `what-if.ts`, `what-if-marks.tsx`). Pick a fix and drag its size: the wall shows the mean of the picked hits (orange ring with a cross, MEASURED, or MOCK on the MOCK table) and where the fix would put it (cyan diamond, PREDICTED) with a cyan box from the 10th to the 90th percentile. The slider runs from a small change to the edge of the player's own range, in steps of 5% of the room left, and the arrow keys move it one step. It starts on the coach's own fix and hits when the coach has chosen one in this session (`latestFixChoice` reads the transcript), else on the last block. Every number comes from `POST /api/whatif` (`services/model/whatif.py`), which uses the fix finder's own functions and says whether the answer is `learned` or `RULES, not learned`. It never changes the coach's pick, logs nothing, and is refused, with the reason shown, during the blind trials or for a size outside the player's own range.

## Measured or guessed

A guess is never drawn or written as a measurement. `provenance.ts` reads, per frame, whichever of these the swing JSON has. A joint counts as guessed (the camera couldn't see it) when:

- `frames[i].filled[j]` is `true` (docs/interfaces.md, #39);
- `frames[i].visibility[j]` is below 0.5, the coach's cut-off;
- `frames[i].approximatedJoints` lists it, by index or by MediaPipe name (`right_wrist`, `RIGHT_WRIST` and `rightWrist` all work);
- or `metadata.approximatedJoints` lists it, which covers the whole swing, so every frame.

A list with the wrong length, or an entry that isn't a joint, is ignored. A frame with none of these fields draws every joint solid, but absence means unknown, not measured, so the legend never calls those joints measured. The backhand sample has `filled` and `visibility` on every frame (#54). The forehand sample has neither. The ghost is your swing with one fix, so it also takes your flags frame for frame.

- **3D view:** a guessed joint and every bone touching it are drawn at 35% of the figure's opacity, as thin dashes, on that frame only. The head fades with an ear and the neck with a shoulder. The frame counter names what's faded, e.g. `you f28 (est. right wrist)`, and the slider's screen-reader text says it too.
- **Legend under the view:** faded = estimated (the camera couldn't see it). Solid = "measured from video" only on a frame the file marks, for every figure drawn, and only when the file records `visibility`. A file that marks guesses with `filled` or `approximatedJoints` alone never says the other joints were seen, so there it reads "Solid: not flagged as guessed". On a frame the file doesn't mark, it reads "Solid: not marked in this file". A file with no frame marks also says so, and a partly marked file says how many frames aren't marked.
- **"How this was predicted"** (collapsed, under everything): two-camera 3D pose and this swing's camera count (`source`, else `metadata.reconstruction`); how physics stands you on court from the racket head at contact; every input the ball model used, each with the label the compare response gives it (`ESTIMATE`, `ASSUMED`, `RECORDED`, …), never one the page makes up; and how many frames show a faded joint, with which joints and frames. The share of frames counts the joints the figure draws. Guessed points it doesn't draw (face, little fingers, thumbs) are listed on their own.
- **Coach:** the checks the coach skipped because they'd read a guessed joint (`metrics.guessed_joints`, plus the older `stance_skipped` / `wrist_skipped`) show as "Not judged: … The camera couldn't see the right elbow (visibility 0.41 at contact)." `not_measured` lists the faults it couldn't check. `rolled_wrist` carries the coach's `wrist_sensor_skipped` reason, e.g. "no wrist sensor data for this swing". The caption says plain "No fault found" only when nothing was skipped. Otherwise it says "No fault found in what was checked" and lists what wasn't checked, and the coach details say the same. Its cue then reads "Nothing to fix in what the coach could check." instead of the coach's "Nothing to fix on this swing", and the page doesn't ask for a voice (no spoken cue, play button or "worded by Claude"), so nothing reads as an all-clear.
- **What the fix changes:** physics leaves out any body measurement that reads a guessed joint and lists it in compare's `notMeasured` ({measurement: why}). The card lists those as "Not measured: … and why" under the table. On the Ball card, physics keeps ball speed and racket speed but flags them (`ball_speed`, `racket_speed`), so those rows say "Not a measurement" and why. Front wall height and Lands from front wall follow from the same launch as ball speed, so they carry the `ball_speed` flag too. A row the coach says reads a guessed joint says so too.
- **No correction:** when a fix would edit a guessed joint, the live service returns the unchanged comparison with `noCorrection: true` and the reason in `ghostNote`. Both cards then show that reason. The ghost's key reads "no correction: your swing unchanged", and "This fix changes your body position, not the ball" is hidden, because nothing was changed.

To see it, serve a swing with flags through the live service. Write a folder holding the swing file and a `manifest.json` of `{"files": ["<swing>.json"]}`, then point `GHOST_SWINGS_DIR` at that folder.

To try live swings, run this from the repo folder with the venv activated:

```
python -m uvicorn pipeline.server:app --app-dir services --port 8000
```

Swings come from `data/processed/` unless `GHOST_SWINGS_DIR` points somewhere else.

## Saved sample files

| File in `public/swings/` | Made by | What it holds |
|---|---|---|
| `catalogue.json` | the script below (backhand), #35 (forehand) | The samples, each fix's size and file or why it's unavailable, units, demo sizes, `defaultSwing` |
| `swing_2116_bh_stereo.json` | pipeline (two-camera stereo, 120 fps) | The input swing, the same as `data/samples/swing_sample.json` |
| `coach_2116_bh_stereo.json` | `coach.agent.coach_swing(swing, "backhand")` plus `faults` from `coach.faults.detect_faults` | Top fault and cue (the caption), and every fault, worst first |
| `compare_2116_<fix>.json` | `physics.compare.compare(swing, fix, amount)` | You and ghost swings, metrics, deltas, both PREDICTED ball paths |
| `swing_fh_over_rotation.json`, `coach_fh_over_rotation.json`, `compare_fh_over_rotation_<fix>.json` | #35, the same way | The forehand over-rotation demo swing (one-camera depth) |

There is one compare file for each fix in `physics.ghost.FIXES`. A fix the coach flagged uses the fault library's `fix_amount`. Other fixes use a small demo size and are labelled as such. Joint positions are rounded to 0.1 mm, the input's precision, after every metric has been computed.

## Regenerate the saved samples

The script below regenerates the backhand sample. It updates only that swing's entry in `catalogue.json` and keeps the other swings and `defaultSwing`. Save it as `make_swing_data.py` outside the repo, for example in Downloads. Then run it from inside `services/` with the venv activated.

Mac:

```
cd services
python - < ~/Downloads/make_swing_data.py
```

Windows PowerShell (PowerShell has no `<`, so pipe the file in):

```
cd services
Get-Content $HOME\Downloads\make_swing_data.py | python -
```

```python
import json
from pathlib import Path

from coach.agent import coach_swing
from coach.faults import detect_faults, measure_swing
from physics.compare import compare
from physics.ghost import EDITS, FIXES

OUT = Path("../public/swings")
SWING_FILE = "swing_2116_bh_stereo.json"
STROKE = "backhand"  # the clip is a labelled backhand; stroke detection is low confidence
# Fix size when the coach didn't flag the fault (and for live swings): compare.py's examples.
DEMO_AMOUNT = {
    "straighten_elbow": 12.0, "bend_elbow": 12.0,
    "turn_shoulders_more": 15.0, "turn_shoulders_less": 15.0,
    "hold_wrist_cock": 40.0, "close_stance": 15.0,
}


def round_swing(swing):
    for f in swing["frames"]:
        f["joints"] = [[round(c, 4) for c in p] for p in f["joints"]]
        for key in ("racketTip", "racketThroat"):
            if f.get(key) is not None:
                f[key] = [round(c, 4) for c in f[key]]


def write(name, data):
    (OUT / name).write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")


missing = set(FIXES) - set(DEMO_AMOUNT)
assert not missing, f"add a demo amount for {missing}"

swing = json.loads((OUT / SWING_FILE).read_text())
coach = coach_swing(swing, STROKE)
coach["faults"] = detect_faults(swing, metrics=measure_swing(swing, STROKE))
write("coach_2116_bh_stereo.json", coach)
flagged = {f["fix"]: f for f in coach["faults"]}

fixes = {}
for fix in FIXES:
    amount = flagged[fix]["fix_amount"] if fix in flagged else DEMO_AMOUNT[fix]
    entry = {"amount": amount, "flagged": fix in flagged}
    try:
        result = compare(swing, fix, amount)
    except ValueError as e:  # e.g. the stance is already closer than that
        entry["error"] = str(e)
    else:
        round_swing(result["you"]["swing"])
        round_swing(result["ghost"]["swing"])
        entry["file"] = f"compare_2116_{fix}.json"
        write(entry["file"], result)
    fixes[fix] = entry

entry = {
    "id": swing["id"],
    "label": "Backhand · two-camera stereo · 120 fps",
    "stroke": STROKE,
    "swing": SWING_FILE,
    "coach": "coach_2116_bh_stereo.json",
    "fixes": fixes,
}
# Update only this swing's entry: keep the other samples and defaultSwing.
path = OUT / "catalogue.json"
catalogue = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"swings": []}
catalogue["fixes"] = list(FIXES)
catalogue["units"] = {fix: EDITS[edit]["unit"] for fix, (edit, _) in FIXES.items()}
catalogue["demoAmounts"] = DEMO_AMOUNT
others = [s for s in catalogue["swings"] if s["id"] != entry["id"]]
catalogue["swings"] = [entry] + others
path.write_text(json.dumps(catalogue, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
```

When physics adds a fix, add its demo size to `DEMO_AMOUNT` and run the script again. The page reads the fix list from the catalogue, so no code changes are needed.
