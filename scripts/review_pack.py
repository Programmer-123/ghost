"""A review pack: every hit, feed and wall the sound analysis found, on the clip's own video, to check by eye.

From inside services/, with the Python environment active:

    python ../scripts/review_pack.py --videos ~/Downloads
    open ../data/processed/review/index.html

For each real-time clip in data/raw/audio it runs the acoustic analysis (acoustic.run.analyse),
makes a 720p H.264 copy of the original video in data/processed/review/videos/ (same frame rate,
same sound, so any browser plays it), writes the events to data/processed/review/events/<clip>.csv,
and builds one page, index.html, that plays each clip with the labels on top. On the page you mark
each label right or wrong, add hits it missed, and download your marks as a CSV.

The originals are only read, never changed. A clip whose sound is slowed down (a slow-motion export)
is listed on the page as not checked, with the reason. Labels come from the clip's own sound: they
are measured, not mock. Copies that already exist are reused, so a second run takes seconds.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from acoustic.audio import SlowedAudioError  # noqa: E402
from acoustic.clip_truth import IMG_5341_FEED  # noqa: E402
from acoustic.run import analyse  # noqa: E402

AUDIO = ROOT / "data" / "raw" / "audio"
OUT = ROOT / "data" / "processed" / "review"
VIDEO_SUFFIXES = (".mov", ".mp4", ".m4v")
# How the ball was fed in each clip (acoustic.geometry.feed_type). IMG_5341's comes from its
# video and aryan's marks (a tap to the front wall before every drive); the drives checked on
# IMG_2108's video are dropped and bounced. Every other clip gets --feed (tap unless told otherwise).
FEEDS = {"IMG_5341": IMG_5341_FEED, "IMG_2108": "drop"}
# Clips the sound check lets through but whose sound is not real time (checked by eye on the video).
NOT_REAL_TIME = {
    "IMG_2110": ("a 4x slow-motion export (a 30 fps render of a 120 fps clip). Its sound passes the slowed-sound "
                 "check at -21 dB, but the loudest racket sound comes about 0.2 s after the contact you can see "
                 "in the video, so its sound times can't be trusted"),
}


def find_video(folder: Path | None, stem: str) -> Path | None:
    if folder is None or not folder.is_dir():
        return None
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.stem == stem and p.suffix.lower() in VIDEO_SUFFIXES:
            return p
    return None


def ffmpeg_bin(name: str = "ffmpeg") -> str | None:
    return shutil.which(name) or next((str(p) for p in (Path("/opt/homebrew/bin") / name, Path("/usr/local/bin") / name)
                                       if p.exists()), None)


def video_info(path: Path) -> dict[str, Any]:
    """Device, frame rate and duration from ffprobe (empty when ffprobe is missing)."""
    probe = ffmpeg_bin("ffprobe")
    if probe is None:
        return {}
    r = subprocess.run([probe, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return {}
    meta = json.loads(r.stdout)
    video = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"), {})
    tags = meta.get("format", {}).get("tags", {})
    num, _, den = str(video.get("avg_frame_rate", "0/1")).partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else None
    return {"device": tags.get("com.apple.quicktime.model"), "fps": None if not fps else round(fps, 2),
            "duration_s": round(float(meta.get("format", {}).get("duration", 0.0)), 2),
            "filmed": tags.get("com.apple.quicktime.creationdate")}


def transcode(src: Path, dst: Path, height: int = 720, bitrate: str = "3M") -> str:
    """A browser-friendly copy (H.264 + AAC, same frame rate and timing). Reuses a copy newer than the source."""
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return "reused"
    ffmpeg = ffmpeg_bin()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found (brew install ffmpeg)")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part.mp4")
    base = [ffmpeg, "-v", "error", "-y", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0",
            "-vf", f"scale=-2:{height},format=yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart"]
    errors = []
    for codec in (["-c:v", "h264_videotoolbox", "-b:v", bitrate], ["-c:v", "libx264", "-preset", "veryfast", "-crf", "24"]):
        r = subprocess.run(base + codec + [str(tmp)], capture_output=True, text=True)
        if r.returncode == 0:
            tmp.replace(dst)
            return "made"
        errors.append(r.stderr.strip()[-300:])
    tmp.unlink(missing_ok=True)
    raise RuntimeError("ffmpeg could not copy the video: " + " | ".join(errors))


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:05.2f}"


def shown(event: dict[str, Any]) -> str:
    """The label the page shows: hit, maybe (a hit that might be a feed), notfed (sounded like a hit, but nothing
    fed it), feed, wall, floor, clap or other."""
    info = event.get("info") or {}
    if event["label"] == "racket":
        return "maybe" if info.get("possible_feed") or info.get("not_swinging") else "hit"
    if event["label"] == "unknown" and info.get("not_fed"):
        return "notfed"
    return {"unknown": "other"}.get(event["label"], event["label"])


def numbers(event: dict[str, Any], partner: dict[str, Any] | None) -> str:
    """One plain line with the numbers behind the label."""
    info = event.get("info") or {}
    kind = shown(event)
    if kind == "feed":
        return (f"{info['lead_s']:.2f} s before the hit at {mmss(info['drive_s'])}, "
                f"{info['quieter_by_db']:.0f} dB quieter" + (f", arm turning {info['turn_dps']:.0f} deg/s"
                                                              if info.get("turn_dps") is not None else ""))
    if kind == "notfed":
        return "no wall sound, and no " + ("bounce just before it" if info.get("missing") == "bounce"
                                           else "feed in the 2.5 s before it")
    if kind in ("wall", "floor") and info.get("rule") == "feed sequence":
        what = "the fed ball on the front wall" if kind == "wall" else "the fed ball's bounce"
        return f"{what}, {info['lead_s']:.2f} s before the hit at {mmss(info['drive_s'])}"
    if kind == "maybe" and info.get("not_swinging"):
        return f"the watch says the arm was turning only {info['turn_dps']:.0f} deg/s"
    if kind == "maybe":
        return f"a sound {info['quieter_by_db']:.1f} dB louder came {info['lead_s']:.2f} s later, at {mmss(info['drive_s'])}"
    if kind == "hit":
        wall = f"front wall {1000 * (partner['t'] - event['t']):.0f} ms later" if partner else "no wall sound found"
        cleared = "; was a maybe, cleared by its wall sound" if info.get("cleared") else ""
        return f"loudness {event['level_db']:.0f} dB, {wall}{cleared}"
    if kind == "wall" and partner:
        return f"{1000 * (event['t'] - partner['t']):.0f} ms after the hit at {mmss(partner['t'])}"
    return f"loudness {event['level_db']:.0f} dB, sharpness {event['score_db']:.0f} dB"


PLAIN = [("gap pattern: strong sharp onset", "a strong, sharp sound"),
         ("targeted search: weaker onset", "found on a finer second look: a weaker sound"),
         ("guess: quieter sound", "a guess: a quieter sound"),
         ("after a racket sound", "after a hit")]


def plain_why(basis: str, label: str) -> str:
    """The label's basis in plain words (the CSV keeps the original)."""
    if not basis:
        return "a sharp sound that didn't fit a hit, a wall or a floor" if label == "unknown" else ""
    for a, b in PLAIN:
        basis = basis.replace(a, b)
    return basis[0].upper() + basis[1:]


def page_events(result: dict[str, Any]) -> list[dict[str, Any]]:
    events = result["events"]
    out = []
    for e in events:
        partner = events[e["pair"]] if e.get("pair") is not None else None
        out.append({"t": round(float(e["t"]), 4), "kind": shown(e), "label": e["label"],
                    "nums": numbers(e, partner), "why": plain_why(e.get("basis", ""), e["label"]),
                    "level": round(float(e["level_db"]), 1)})
    return out


def write_csv(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    events = result["events"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "time", "shown", "label", "level_db", "score_db", "unc_ms", "partner_s", "numbers", "basis"])
        for e in events:
            partner = events[e["pair"]] if e.get("pair") is not None else None
            w.writerow([f"{e['t']:.4f}", mmss(e["t"]), shown(e), e["label"], f"{e['level_db']:.1f}",
                        f"{e['score_db']:.1f}", f"{1000 * e['unc_s']:.2f}",
                        "" if partner is None else f"{partner['t']:.4f}", numbers(e, partner), e.get("basis", "")])


def clip_entry(stem: str, result: dict[str, Any], video: str | None, info: dict[str, Any]) -> dict[str, Any]:
    counts = result["counts"]
    return {"id": stem, "video": video, "device": info.get("device"), "fps": info.get("fps"),
            "duration_s": result["duration_s"], "filmed": info.get("filmed"), "feed_type": result.get("feed_type"),
            "counts": {k: counts.get(k, 0)
                       for k in ("racket", "feed", "possible_feeds", "not_fed", "wall", "floor", "unknown")},
            "events": page_events(result)}


def build_page(clips: list[dict[str, Any]], skipped: list[dict[str, str]], made_at: str) -> str:
    data = json.dumps({"clips": clips, "skipped": skipped, "made_at": made_at}, ensure_ascii=False, separators=(",", ":"))
    data = data.replace("</", "<\\/")  # keep any "</script>" inside the data from closing the tag
    return PAGE.replace("__DATA__", data).replace("__MADE_AT__", html.escape(made_at))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the review pack: the sound labels on each clip's video.")
    ap.add_argument("--videos", type=Path, help="folder with the original clips (read only), e.g. ~/Downloads")
    ap.add_argument("--audio", type=Path, default=AUDIO, help="folder with the clips' sound as .wav")
    ap.add_argument("--clips", nargs="*", help="clip names (default: every .wav in --audio)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-video", action="store_true", help="page and CSVs only, no video copies")
    ap.add_argument("--feed", choices=("tap", "drop", "none"), default="tap",
                    help="how the ball was fed, for clips not in FEEDS (default tap)")
    args = ap.parse_args(argv)

    wavs = sorted(args.audio.glob("*.wav")) if args.audio.is_dir() else []
    if args.clips:
        wavs = [w for w in wavs if w.stem in set(args.clips)]
    if not wavs:
        print(f"No .wav files in {args.audio}. Nothing was written.")
        return 2
    videos = args.videos.expanduser() if args.videos else None
    clips, skipped = [], []
    for wav in wavs:
        stem = wav.stem
        if stem in NOT_REAL_TIME:
            skipped.append({"id": stem, "group": "a slow-motion export whose sound is out of step with the video",
                            "why": NOT_REAL_TIME[stem]})
            print(f"{stem}: skipped, {NOT_REAL_TIME[stem]}")
            continue
        try:
            result = analyse(wav, feed=FEEDS.get(stem, args.feed))
        except SlowedAudioError as exc:
            db = re.search(r"\((-?\d+(?:\.\d+)?) dB", str(exc))
            skipped.append({"id": stem, "group": "slowed-down slow-motion exports",
                            "why": "almost nothing above 5 kHz" + (f" ({db.group(1)} dB against the 1 to 3 kHz band)" if db else "")
                                   + ", so every gap between sounds is stretched"})
            print(f"{stem}: skipped, slowed sound")
            continue
        write_csv(args.out / "events" / f"{stem}.csv", result)
        src = find_video(videos, stem)
        rel, info = None, {}
        if src is not None:
            info = video_info(src)
            if not args.no_video:
                dst = args.out / "videos" / f"{stem}.mp4"
                try:
                    how = transcode(src, dst)
                    rel = f"videos/{stem}.mp4"
                    print(f"{stem}: video {how} ({dst.stat().st_size / 1e6:.0f} MB)")
                except RuntimeError as exc:
                    print(f"{stem}: no video copy: {exc}")
        else:
            print(f"{stem}: no original video found" + (f" in {videos}" if videos else " (pass --videos)"))
        clips.append(clip_entry(stem, result, rel, info))
        c = result["counts"]
        print(f"{stem} (feed: {result['feed_type']}): {c['racket']} hits ({c['possible_feeds']} maybe feeds), "
              f"{c['feed']} feeds, {c['not_fed']} not hits (nothing fed them), {c['wall']} walls")
    args.out.mkdir(parents=True, exist_ok=True)
    made_at = datetime.now().strftime("%d %b %Y %H:%M")
    page = args.out / "index.html"
    page.write_text(build_page(clips, skipped, made_at), encoding="utf-8")
    print(f"Wrote {page}\nOpen it with: open {page}")
    return 0


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ghost hit check</title>
<style>
:root {
  --bg: #0f1012; --panel: #17181b; --panel2: #1e2024; --line: #2a2d33; --text: #ececee; --muted: #a2a5ad; --dim: #6f737c;
  --hit: #FF8A3D; --maybe: #F5C542; --notfed: #E58FB0; --feed: #7AA2FF; --wall: #E6E6E6; --floor: #A6A6A6; --clap: #C79BFF; --other: #7C7F88;
  --ok: #4ADE80; --bad: #F87171; --focus: #FFD27A;
}
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--text); font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif; }
button, select, input { font: inherit; color: inherit; }
button { background: var(--panel2); border: 1px solid var(--line); border-radius: 8px; padding: 6px 10px; cursor: pointer; }
button:hover { border-color: #3c4048; }
button:focus-visible, select:focus-visible, input:focus-visible, canvas:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
button[aria-pressed="true"] { background: #2b2e35; border-color: #50555f; }
header { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 16px; padding: 14px 20px; border-bottom: 1px solid var(--line); }
header h1 { font-size: 17px; margin: 0; font-weight: 650; letter-spacing: .1px; }
header .sub { color: var(--muted); font-size: 13px; }
header .grow { flex: 1; }
.clips { display: flex; flex-wrap: wrap; gap: 8px; padding: 12px 20px 0; }
.clips button { display: flex; flex-direction: column; align-items: flex-start; gap: 2px; min-width: 150px; }
.clips button small { color: var(--muted); font-size: 12px; }
.clips .skipped { color: var(--dim); font-size: 12px; align-self: center; max-width: 520px; }
main { display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(320px, 1fr); gap: 16px; padding: 14px 20px 24px; }
@media (max-width: 1000px) { main { grid-template-columns: 1fr; } }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; }
.stage { position: relative; background: #000; border-radius: 12px 12px 0 0; overflow: hidden; }
video { display: block; width: 100%; max-height: 62vh; background: #000; }
.novideo { padding: 48px 20px; color: var(--muted); text-align: center; }
.overlay { position: absolute; left: 12px; top: 12px; display: flex; align-items: center; gap: 10px; pointer-events: none;
  background: rgba(10, 10, 12, .72); border-radius: 10px; padding: 8px 12px; opacity: 0; transition: opacity .12s; max-width: calc(100% - 24px); }
.overlay.on { opacity: 1; }
.overlay .big { font-weight: 800; font-size: 26px; letter-spacing: .5px; }
.overlay .meta { font-size: 13px; color: #d9dade; }
.strip { display: block; width: 100%; height: 30px; cursor: pointer; border-top: 1px solid var(--line); }
.zoom { display: block; width: 100%; height: 64px; cursor: pointer; border-top: 1px solid var(--line); }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 10px 12px; border-top: 1px solid var(--line); }
.controls .time { font-variant-numeric: tabular-nums; color: var(--muted); margin-left: auto; }
.keys { color: var(--dim); font-size: 12px; padding: 0 12px 12px; }
kbd { background: #26282d; border: 1px solid #383b42; border-bottom-width: 2px; border-radius: 4px; padding: 0 5px; font: 12px ui-monospace, Menlo, monospace; color: var(--text); }
.side { display: flex; flex-direction: column; min-height: 0; max-height: calc(62vh + 190px); }
@media (max-width: 1000px) { .side { max-height: none; } }
.filters { display: flex; flex-wrap: wrap; gap: 6px; padding: 12px; border-bottom: 1px solid var(--line); }
.filters button { font-size: 12.5px; padding: 4px 9px; display: inline-flex; align-items: center; gap: 6px; }
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
.progress { padding: 8px 12px; color: var(--muted); font-size: 12.5px; border-bottom: 1px solid var(--line); }
.list { overflow: auto; flex: 1; min-height: 200px; }
.row { display: grid; grid-template-columns: 74px 1fr; gap: 4px 10px; padding: 9px 12px; border-bottom: 1px solid #222428; cursor: pointer; }
.row:hover { background: #1b1d21; }
.row.cur { background: #24262b; box-shadow: inset 3px 0 0 var(--focus); }
.row .t { font-variant-numeric: tabular-nums; color: var(--muted); padding-top: 2px; }
.chip { display: inline-block; font-weight: 750; font-size: 12px; letter-spacing: .4px; border-radius: 6px; padding: 1px 7px; color: #111; }
.row .nums { font-size: 13px; }
.row .why { grid-column: 2; color: var(--dim); font-size: 12px; }
.row .verdict { grid-column: 2; display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-top: 2px; }
.verdict button { padding: 2px 9px; font-size: 12.5px; }
.verdict button.ok[aria-pressed="true"] { background: #173323; border-color: var(--ok); color: var(--ok); }
.verdict button.bad[aria-pressed="true"] { background: #3a1a1a; border-color: var(--bad); color: var(--bad); }
.verdict button.unsure[aria-pressed="true"] { background: #3a3315; border-color: var(--maybe); color: var(--maybe); }
.verdict select, .verdict input { background: #121316; border: 1px solid var(--line); border-radius: 6px; padding: 2px 6px; font-size: 12.5px; }
.verdict input { flex: 1; min-width: 120px; }
.empty { padding: 24px 12px; color: var(--muted); }
details.help { margin: 12px 20px 0; background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 12px 16px; }
details.help summary { cursor: pointer; font-weight: 650; }
details.help ol { margin: 8px 0 4px 18px; padding: 0; }
details.help li { margin: 5px 0; }
details.help p { margin: 8px 0; color: var(--muted); }
.legend { display: flex; flex-wrap: wrap; gap: 6px 14px; margin-top: 8px; font-size: 12.5px; color: var(--muted); }
dialog { background: var(--panel); color: var(--text); border: 1px solid var(--line); border-radius: 12px; width: min(680px, 92vw); }
dialog textarea { width: 100%; height: 260px; background: #111214; color: var(--text); border: 1px solid var(--line); border-radius: 8px; padding: 8px; font: 12.5px ui-monospace, Menlo, monospace; }
.toast { position: fixed; bottom: 18px; left: 50%; transform: translateX(-50%); background: #26282d; border: 1px solid #3a3d44; padding: 8px 14px; border-radius: 8px; opacity: 0; transition: opacity .2s; pointer-events: none; }
.toast.on { opacity: 1; }
@media (prefers-reduced-motion: reduce) { .overlay, .toast { transition: none; } }
</style>
</head>
<body>
<header>
  <h1>Ghost hit check</h1>
  <span class="sub">What the sound analysis found on each clip, labelled on the video. Labels are measured from each clip's own sound, not mock. Built __MADE_AT__.</span>
  <span class="grow"></span>
  <button id="copy" type="button">Copy a summary</button>
  <button id="download" type="button">Download my marks</button>
</header>
<details class="help" id="help" open>
  <summary>What to check (about 20 minutes)</summary>
  <p>The labels changed after your marks on the first minute of IMG_5341 (2 Dec). That minute now matches your marks exactly, so start that clip at 1:00.</p>
  <ol>
    <li>Pick <b>IMG_5341</b> and play from 1:00 with the sound on. Each real drive should get an orange <b>HIT</b> as the racket meets the ball. If a drive gets no orange label, press <kbd>M</kbd> right then to mark a missed hit.</li>
    <li>Only the tap that feeds the ball is blue <b>FEED</b> now. The fed ball on the front wall and then on the floor are <b>WALL</b> and <b>FLOOR</b>, hidden at first: turn them on above the list to check them. If a real drive shows as FEED, mark it wrong and pick "a hit".</li>
    <li>Pink <b>NOT A HIT</b> sounded like a hit, but no wall sound came after it and nothing fed the ball before it, so it is left out of the hits (picking the ball up off a wall, the clap at the start). If one is really a drive, mark it wrong and pick "a hit".</li>
    <li>If an orange HIT sits on something that isn't you hitting the ball (the front wall, the floor, the back wall, a footstep, picking the ball up), mark it wrong and say what it was.</li>
    <li>Yellow <b>HIT?</b> labels are the ones the sound alone couldn't decide. Say which they are: a drive, a feed, or something else such as fetching the ball or handling the camera.</li>
    <li>Then a minute or two of each other clip. Walls, floors and other sounds are hidden at first; turn them on above the list if you want to check those too.</li>
    <li>Click <b>Download my marks</b> (it saves a CSV, usually to Downloads) and tell me in the thread, or click <b>Copy a summary</b> and paste it there.</li>
  </ol>
  <p id="oldMarks" hidden>The marks you made on the earlier page are still saved in this browser. <button id="oldDownload" type="button">Download the earlier marks</button></p>
  <p>Not in this check: forehand or backhand (sound can't tell; the watch will) and shadow swings (no ball, so no ball sounds for these rules to act on). Your marks stay in this browser until you download them.</p>
  <div class="legend" id="legend"></div>
</details>
<div class="clips" id="clips"></div>
<main>
  <section class="card" aria-label="Video">
    <div class="stage" id="stage">
      <video id="video" controls preload="auto" playsinline></video>
      <div class="overlay" id="overlay" aria-live="polite"><span class="big" id="ovBig"></span><span class="meta" id="ovMeta"></span></div>
    </div>
    <canvas class="zoom" id="zoom" tabindex="0" aria-label="The next and last few seconds of labels; click to jump"></canvas>
    <canvas class="strip" id="strip" tabindex="0" aria-label="The whole clip; click to jump"></canvas>
    <div class="controls">
      <button id="prev" type="button" aria-label="Previous label">&larr; Prev</button>
      <button id="replay" type="button">Replay this one</button>
      <button id="play" type="button">Play</button>
      <button id="next" type="button" aria-label="Next label">Next &rarr;</button>
      <button id="speed" type="button" aria-label="Playback speed">1x</button>
      <button id="missed" type="button">Missed hit here</button>
      <span class="time" id="time">0:00.00</span>
    </div>
    <div class="keys"><kbd>Space</kbd> play or pause &nbsp; <kbd>&larr;</kbd> <kbd>&rarr;</kbd> previous or next label &nbsp; <kbd>R</kbd> replay it &nbsp; <kbd>Y</kbd> right &nbsp; <kbd>N</kbd> wrong &nbsp; <kbd>U</kbd> not sure &nbsp; <kbd>M</kbd> missed hit &nbsp; <kbd>S</kbd> speed</div>
  </section>
  <section class="card side" aria-label="Labels">
    <div class="filters" id="filters"></div>
    <div class="progress" id="progress"></div>
    <div class="list" id="list" role="list"></div>
  </section>
</main>
<dialog id="dlg"><p>Copy this and paste it in the thread:</p><textarea id="dlgText" readonly></textarea><p><button type="button" id="dlgClose">Close</button></p></dialog>
<div class="toast" id="toast" role="status"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
(() => {
  const DATA = JSON.parse(document.getElementById("data").textContent);
  const KINDS = {
    hit:   {name: "HIT",   color: "var(--hit)",   hex: "#FF8A3D", desc: "counted as a hit"},
    maybe: {name: "HIT?",  color: "var(--maybe)", hex: "#F5C542", desc: "counted as a hit, might be a feed"},
    notfed: {name: "NOT A HIT", color: "var(--notfed)", hex: "#E58FB0", desc: "sounded like a hit, but nothing fed the ball and no wall sound came after it: left out"},
    feed:  {name: "FEED",  color: "var(--feed)",  hex: "#7AA2FF", desc: "the tap that feeds the ball before a drive, kept out of the hits"},
    wall:  {name: "WALL",  color: "var(--wall)",  hex: "#E6E6E6", desc: "the ball on the front wall, after a hit or a feed"},
    floor: {name: "FLOOR", color: "var(--floor)", hex: "#A6A6A6", desc: "the ball on the floor, such as a fed ball's bounce"},
    clap:  {name: "CLAP",  color: "var(--clap)",  hex: "#C79BFF", desc: "a clap"},
    other: {name: "OTHER", color: "var(--other)", hex: "#7C7F88", desc: "a sharp sound not used"},
  };
  const REALLY = [["", "It is really..."], ["hit", "a hit"], ["feed", "a feed tap"], ["wall", "the front wall"], ["floor", "the floor"],
                  ["pickup", "picking the ball up"], ["ball", "another ball sound"], ["noise", "not a ball sound"], ["time", "right label, wrong time"], ["other", "something else"]];
  const SPEEDS = [1, 0.5, 0.25];
  const STORE = "ghost-hit-check:v2";  // v1: the page before the labels changed on 2 Dec
  const OLD_STORE = "ghost-hit-check:v1";
  const $ = (id) => document.getElementById(id);
  const video = $("video"), list = $("list"), strip = $("strip"), zoom = $("zoom");
  let marks = load(), clip = null, shownKinds = new Set(["hit", "maybe", "notfed", "feed"]), cur = -1, stopAt = null, speedIx = 0, lastRowCur = -1;
  let pin = null, ourSeek = false;  // pin: the row jumped to stays current until the playhead reaches it

  function load() { try { return JSON.parse(localStorage.getItem(STORE)) || {}; } catch (e) { return {}; } }
  function save() { try { localStorage.setItem(STORE, JSON.stringify(marks)); } catch (e) { toast("Couldn't keep your marks in this browser: download them before closing"); } }
  function fmt(t) { const m = Math.floor(t / 60); const s = (t - 60 * m).toFixed(2).padStart(5, "0"); return m + ":" + s; }
  function key(e) { return e.t.toFixed(4); }
  function clipMarks() { return (marks[clip.id] = marks[clip.id] || {}); }
  function toast(msg) { const el = $("toast"); el.textContent = msg; el.classList.add("on"); clearTimeout(toast.h); toast.h = setTimeout(() => el.classList.remove("on"), 2200); }
  function visible() { return clip.events.filter((e) => shownKinds.has(e.kind)); }

  // Legend
  $("legend").innerHTML = Object.entries(KINDS).map(([k, v]) => `<span><span class="chip" style="background:${v.color}">${v.name}</span> ${v.desc}</span>`).join("");

  // Clip buttons
  function drawClips() {
    const box = $("clips");
    box.innerHTML = "";
    DATA.clips.forEach((c) => {
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("aria-pressed", String(clip && clip.id === c.id));
      const m = marks[c.id] || {};
      const done = Object.keys(m).filter((k) => !k.startsWith("missed:")).length;
      b.innerHTML = `<span><b>${c.id}</b></span><small>${c.device || "unknown device"}${c.fps ? ", " + Math.round(c.fps) + " fps" : ""}, ${fmt(c.duration_s).replace(/\.\d+$/, "")}</small>` +
        `<small>${c.counts.racket} hits, ${c.counts.feed} feeds${c.feed_type ? " (feed: " + c.feed_type + ")" : ""}${done ? ", " + done + " checked" : ""}</small>`;
      b.onclick = () => pick(c.id);
      box.appendChild(b);
    });
    if (DATA.skipped.length) {
      const groups = {};
      DATA.skipped.forEach((s) => (groups[s.group] = groups[s.group] || []).push(s));
      const d = document.createElement("div");
      d.className = "skipped";
      d.innerHTML = "Not checked: " + Object.entries(groups).map(([g, items]) =>
        items.map((s) => `<span title="${esc(s.why)}">${esc(s.id)}</span>`).join(", ") + ` (${esc(g)})`).join("; ") + ". Hover a name for why.";
      box.appendChild(d);
    }
  }

  function drawFilters() {
    const box = $("filters");
    box.innerHTML = "";
    Object.entries(KINDS).forEach(([k, v]) => {
      const n = clip.events.filter((e) => e.kind === k).length;
      if (!n) return;
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("aria-pressed", String(shownKinds.has(k)));
      b.innerHTML = `<span class="dot" style="background:${v.color}"></span>${v.name} ${n}`;
      b.onclick = () => { shownKinds.has(k) ? shownKinds.delete(k) : shownKinds.add(k); cur = -1; drawFilters(); drawList(); drawStrip(); };
      box.appendChild(b);
    });
  }

  function drawProgress() {
    const m = clipMarks();
    const parts = ["hit", "maybe", "notfed", "feed"].map((k) => {
      const all = clip.events.filter((e) => e.kind === k);
      if (!all.length) return null;
      return `${all.filter((e) => m[key(e)]).length} of ${all.length} ${KINDS[k].name}`;
    }).filter(Boolean);
    const wrong = Object.values(m).filter((x) => x.verdict === "wrong").length;
    const missed = Object.keys(m).filter((k) => k.startsWith("missed:")).length;
    $("progress").textContent = `Checked ${parts.join(", ")}. ${wrong} marked wrong, ${missed} missed hits added.`;
  }

  function rowHTML(e, i) {
    const m = clipMarks()[key(e)] || {};
    const k = KINDS[e.kind];
    const opts = REALLY.map(([v, l]) => `<option value="${v}" ${m.really === v ? "selected" : ""}>${l}</option>`).join("");
    const bad = m.verdict === "wrong";
    return `<div class="row${i === cur ? " cur" : ""}" role="listitem" data-i="${i}">
      <div class="t">${fmt(e.t)}</div>
      <div><span class="chip" style="background:${k.color}">${k.name}</span> <span class="nums">${esc(e.nums)}</span></div>
      <div class="why">${esc(e.why)}</div>
      <div class="verdict">
        <button type="button" class="ok" data-v="right" aria-pressed="${m.verdict === "right"}" aria-label="Right">&#10003; Right</button>
        <button type="button" class="bad" data-v="wrong" aria-pressed="${bad}" aria-label="Wrong">&#10007; Wrong</button>
        <button type="button" class="unsure" data-v="unsure" aria-pressed="${m.verdict === "unsure"}" aria-label="Not sure">?</button>
        ${bad ? `<select aria-label="What it really is">${opts}</select><input type="text" placeholder="note (optional)" value="${esc(m.note || "")}" aria-label="Note">` : ""}
      </div></div>`;
  }
  function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c])); }

  function drawList() {
    const ev = visible();
    const missed = Object.entries(clipMarks()).filter(([k]) => k.startsWith("missed:"));
    let h = ev.map((e, i) => rowHTML(e, i)).join("");
    if (missed.length) h += `<div class="row" style="cursor:default"><div class="t">Missed</div><div>${missed.map(([k, v]) => `<button type="button" data-missed="${k}" title="Remove">${fmt(v.t)} &times;</button>`).join(" ")}</div></div>`;
    list.innerHTML = h || `<div class="empty">No labels of the kinds you picked. Turn some on above.</div>`;
    drawProgress();
  }

  list.addEventListener("click", (ev) => {
    const mb = ev.target.closest("button[data-missed]");
    if (mb) { delete clipMarks()[mb.dataset.missed]; save(); drawList(); drawStrip(); return; }
    const row = ev.target.closest(".row[data-i]");
    if (!row) return;
    const i = +row.dataset.i, e = visible()[i];
    const b = ev.target.closest("button[data-v]");
    if (b) { setVerdict(e, b.dataset.v); cur = i; drawList(); return; }
    if (ev.target.closest("select, input")) return;
    go(i, true);
  });
  list.addEventListener("change", (ev) => {
    const row = ev.target.closest(".row[data-i]");
    if (!row) return;
    const e = visible()[+row.dataset.i], m = clipMarks()[key(e)];
    if (!m) return;
    if (ev.target.tagName === "SELECT") m.really = ev.target.value; else m.note = ev.target.value;
    save();
  });
  list.addEventListener("input", (ev) => {
    if (ev.target.tagName !== "INPUT") return;
    const row = ev.target.closest(".row[data-i]");
    const m = clipMarks()[key(visible()[+row.dataset.i])];
    if (m) { m.note = ev.target.value; save(); }
  });

  function setVerdict(e, v) {
    const m = clipMarks(), k = key(e);
    if (m[k] && m[k].verdict === v) delete m[k];
    else m[k] = Object.assign(m[k] || {}, {verdict: v, kind: e.kind, t: e.t, at: new Date().toISOString()});
    if (m[k] && v !== "wrong") { delete m[k].really; delete m[k].note; }
    save(); drawClips();
  }

  function go(i, play) {
    const ev = visible();
    if (!ev.length) return;
    cur = Math.max(0, Math.min(ev.length - 1, i));
    pin = cur;
    const e = ev[cur];
    if (clip.video) {
      ourSeek = true;
      video.currentTime = Math.max(0, e.t - 2.0);
      stopAt = e.t + 1.0;
      if (play) video.play().catch(() => {});
    }
    drawList(); scrollCur(); showOverlay(e, true);
  }
  function scrollCur() { const r = list.querySelector(".row.cur"); if (r) r.scrollIntoView({block: "nearest"}); }

  function showOverlay(e, force) {
    const ov = $("overlay");
    if (!e) { ov.classList.remove("on"); return; }
    const k = KINDS[e.kind];
    $("ovBig").textContent = k.name; $("ovBig").style.color = k.hex;
    $("ovMeta").textContent = `${fmt(e.t)}  ${e.nums}`;
    ov.classList.add("on");
  }

  // Draw the whole-clip strip and the +-5 s zoom
  function sizeCanvas(c) { const r = c.getBoundingClientRect(), d = window.devicePixelRatio || 1; c.width = Math.round(r.width * d); c.height = Math.round(r.height * d); const g = c.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0); return [g, r.width, r.height]; }
  function drawStrip() {
    if (!clip) return;
    const [g, w, h] = sizeCanvas(strip), T = clip.duration_s || 1;
    g.fillStyle = "#121316"; g.fillRect(0, 0, w, h);
    visible().forEach((e) => { g.fillStyle = KINDS[e.kind].hex; const x = e.t / T * w; g.fillRect(x, e.kind === "hit" ? 4 : 9, 1.5, e.kind === "hit" ? h - 8 : h - 18); });
    Object.entries(clipMarks()).forEach(([k, v]) => { if (k.startsWith("missed:")) { g.fillStyle = "#F87171"; g.fillRect(v.t / T * w - 1, 0, 3, h); } });
    g.fillStyle = "#FFD27A"; g.fillRect(video.currentTime / T * w - 1, 0, 2, h);
  }
  function drawZoom() {
    if (!clip) return;
    const [g, w, h] = sizeCanvas(zoom), now = video.currentTime, span = 10, t0 = now - span / 2;
    g.fillStyle = "#121316"; g.fillRect(0, 0, w, h);
    g.fillStyle = "#2a2d33";
    for (let s = Math.ceil(t0); s < t0 + span; s++) { const x = (s - t0) / span * w; g.fillRect(x, h - 10, 1, 10); }
    g.font = "600 11px -apple-system, system-ui, sans-serif"; g.textAlign = "center";
    visible().forEach((e) => {
      if (e.t < t0 - 1 || e.t > t0 + span + 1) return;
      const x = (e.t - t0) / span * w, k = KINDS[e.kind];
      g.fillStyle = k.hex; g.fillRect(x - 1, 20, 2, h - 32);
      g.fillText(k.name, x, 14);
    });
    Object.entries(clipMarks()).forEach(([kk, v]) => { if (kk.startsWith("missed:") && v.t > t0 && v.t < t0 + span) { const x = (v.t - t0) / span * w; g.fillStyle = "#F87171"; g.fillRect(x - 1.5, 18, 3, h - 28); g.fillText("MISSED", x, h - 2); } });
    g.fillStyle = "#FFD27A"; g.fillRect(w / 2 - 1, 0, 2, h);
  }
  function seekFromCanvas(c, ev, whole) {
    const r = c.getBoundingClientRect(), f = (ev.clientX - r.left) / r.width;
    video.currentTime = whole ? f * (clip.duration_s || 0) : Math.max(0, video.currentTime - 5 + f * 10);
    stopAt = null; pin = null;
  }
  strip.addEventListener("click", (ev) => seekFromCanvas(strip, ev, true));
  zoom.addEventListener("click", (ev) => seekFromCanvas(zoom, ev, false));

  // Follow the playhead
  function tick() {
    if (clip && clip.video) {
      const now = video.currentTime;
      if (stopAt !== null && now >= stopAt && !video.paused) { video.pause(); stopAt = null; }
      $("time").textContent = fmt(now);
      const ev = visible();
      let last = -1;
      for (let i = 0; i < ev.length && ev[i].t <= now + 0.005; i++) last = i;
      const e = last >= 0 ? ev[last] : null;
      const live = e && now - e.t < 0.8;
      if (!video.paused) {
        showOverlay(live ? e : null);
        if (pin !== null && last >= pin) pin = null;
        if (pin === null && last !== lastRowCur && last >= 0) { cur = last; lastRowCur = last; drawList(); scrollCur(); }
      }
      drawStrip(); drawZoom();
    }
    requestAnimationFrame(tick);
  }

  function pick(id) {
    clip = DATA.clips.find((c) => c.id === id);
    cur = -1; lastRowCur = -1; stopAt = null; pin = null;
    const stage = $("stage");
    stage.querySelector(".novideo")?.remove();
    if (clip.video) { video.hidden = false; video.src = clip.video; video.playbackRate = SPEEDS[speedIx]; }
    else {
      video.hidden = true; video.removeAttribute("src");
      const d = document.createElement("div"); d.className = "novideo";
      d.textContent = "No video copy for this clip (run the script with --videos pointing at the folder with the original). The labels are still listed.";
      stage.appendChild(d);
    }
    showOverlay(null); drawClips(); drawFilters(); drawList(); drawStrip(); drawZoom();
    try { localStorage.setItem(STORE + ":clip", id); } catch (e) {}
  }

  function addMissed() {
    if (!clip || !clip.video) return;
    const t = video.currentTime;
    clipMarks()["missed:" + t.toFixed(3)] = {verdict: "missed", t, at: new Date().toISOString()};
    save(); drawList(); drawClips(); toast(`Missed hit marked at ${fmt(t)}`);
  }

  // Controls
  $("play").onclick = () => { stopAt = null; video.paused ? video.play().catch(() => {}) : video.pause(); };
  video.addEventListener("play", () => $("play").textContent = "Pause");
  video.addEventListener("pause", () => $("play").textContent = "Play");
  video.addEventListener("seeking", () => { lastRowCur = -1; if (!ourSeek) pin = null; ourSeek = false; });
  $("prev").onclick = () => go(cur <= 0 ? 0 : cur - 1, true);
  $("next").onclick = () => go(cur + 1, true);
  $("replay").onclick = () => go(cur < 0 ? 0 : cur, true);
  $("speed").onclick = () => { speedIx = (speedIx + 1) % SPEEDS.length; video.playbackRate = SPEEDS[speedIx]; $("speed").textContent = SPEEDS[speedIx] + "x"; };
  $("missed").onclick = addMissed;
  document.addEventListener("keydown", (ev) => {
    if (ev.target.closest("input, select, textarea") || ev.metaKey || ev.ctrlKey || ev.altKey) return;
    const k = ev.key.toLowerCase(), e = cur >= 0 ? visible()[cur] : null;
    if (k === " ") { ev.preventDefault(); $("play").click(); }
    else if (k === "arrowright") { ev.preventDefault(); $("next").click(); }
    else if (k === "arrowleft") { ev.preventDefault(); $("prev").click(); }
    else if (k === "r") $("replay").click();
    else if (k === "m") addMissed();
    else if (k === "s") $("speed").click();
    else if (e && (k === "y" || k === "n" || k === "u")) { setVerdict(e, {y: "right", n: "wrong", u: "unsure"}[k]); drawList(); }
  });

  // Export
  function rows() {
    const out = [];
    DATA.clips.forEach((c) => {
      const m = marks[c.id] || {};
      Object.entries(m).forEach(([k, v]) => {
        const e = k.startsWith("missed:") ? null : c.events.find((x) => key(x) === k);
        out.push({clip: c.id, t: v.t, shown: e ? KINDS[e.kind].name : "(none)", verdict: v.verdict, really: v.really || "", note: v.note || "",
                  numbers: e ? e.nums : "", why: e ? e.why : ""});
      });
    });
    return out.sort((a, b) => a.clip.localeCompare(b.clip) || a.t - b.t);
  }
  const q = (s) => `"${String(s ?? "").replace(/"/g, '""')}"`;
  function saveCSV(lines, name) {
    const a = document.createElement("a");
    const stamp = new Date().toISOString().slice(0, 16).replace(/[-:T]/g, "");
    a.href = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], {type: "text/csv"}));
    a.download = `${name}-${stamp}.csv`;
    document.body.appendChild(a); a.click(); a.remove();
  }
  $("download").onclick = () => {
    const r = rows();
    if (!r.length) { toast("No marks yet"); return; }
    saveCSV(["clip,time_s,time,shown,verdict,really,note,numbers,why"].concat(
      r.map((x) => [x.clip, x.t.toFixed(3), fmt(x.t), x.shown, x.verdict, x.really, x.note, x.numbers, x.why].map(q).join(","))),
      "ghost-hit-check-marks");
    toast(`Saved ${r.length} marks`);
  };
  // Marks made on the page before the labels changed stay in this browser under the old key; they can still be saved.
  const OLD_NAMES = {hit: "HIT", maybe: "HIT?", feed: "FEED", wall: "WALL", floor: "FLOOR", clap: "CLAP", other: "OTHER"};
  let oldRows = [];
  try {
    const old = JSON.parse(localStorage.getItem(OLD_STORE)) || {};
    oldRows = Object.entries(old).flatMap(([c, m]) => Object.values(m || {}).map((v) => Object.assign({clip: c}, v)))
      .filter((x) => typeof x.t === "number").sort((a, b) => a.clip.localeCompare(b.clip) || a.t - b.t);
  } catch (e) { oldRows = []; }
  if (oldRows.length) {
    $("oldMarks").hidden = false;
    $("oldDownload").onclick = () => {
      saveCSV(["clip,time_s,time,shown_then,verdict,really,note"].concat(oldRows.map((x) =>
        [x.clip, x.t.toFixed(3), fmt(x.t), x.verdict === "missed" ? "(none)" : OLD_NAMES[x.kind] || x.kind || "", x.verdict,
         x.really || "", x.note || ""].map(q).join(","))), "ghost-hit-check-earlier-marks");
      toast(`Saved ${oldRows.length} earlier marks`);
    };
  }
  $("copy").onclick = async () => {
    const r = rows();
    if (!r.length) { toast("No marks yet"); return; }
    const lines = [`Ghost hit check, ${new Date().toLocaleString()}`];
    DATA.clips.forEach((c) => {
      const mine = r.filter((x) => x.clip === c.id);
      if (!mine.length) return;
      const n = (v) => mine.filter((x) => x.verdict === v).length;
      lines.push(`${c.id}: ${n("right")} right, ${n("wrong")} wrong, ${n("unsure")} not sure, ${n("missed")} missed hits.`);
      mine.filter((x) => x.verdict === "wrong").forEach((x) => lines.push(`  ${fmt(x.t)} ${x.shown} is really ${REALLY.find(([v]) => v === x.really)?.[1] || "(not said)"}${x.note ? " (" + x.note + ")" : ""}`));
      mine.filter((x) => x.verdict === "missed").forEach((x) => lines.push(`  ${fmt(x.t)} missed hit`));
      mine.filter((x) => x.verdict === "unsure").forEach((x) => lines.push(`  ${fmt(x.t)} ${x.shown} not sure`));
    });
    const text = lines.join("\n");
    try { await navigator.clipboard.writeText(text); toast("Summary copied"); }
    catch (e) { $("dlgText").value = text; $("dlg").showModal(); $("dlgText").select(); }
  };
  $("dlgClose").onclick = () => $("dlg").close();
  window.addEventListener("resize", () => { drawStrip(); drawZoom(); });

  let first = null;
  try { first = localStorage.getItem(STORE + ":clip"); } catch (e) {}
  if (!DATA.clips.length) { $("clips").innerHTML = '<div class="skipped">No clips in this pack.</div>'; return; }
  pick(DATA.clips.some((c) => c.id === first) ? first : (DATA.clips.find((c) => c.id === "IMG_5341") || DATA.clips[0]).id);
  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
