"""YouTube coaching clips -> skeletons + the coach's own words as labels. PROOF OF CONCEPT, research only.

aryan, 15 Dec 2026: "scrape the internet, YouTube ... for coaching advice tied to clips ... I just want proof of
concept ... we'll cross the legal hurdles when they arise". Downloading from YouTube breaks YouTube's terms of
service; aryan accepted that risk. So every row here is tagged source youtube_poc, commercial_ok = False, and
(update 21 Dec 2026) what is learned from it may improve Ghost's coaching and coaching model, but the videos and
stills are never shown in the product, and everything derived from it carries PROVENANCE so it can be removed later. Runs on aryan's Mac only
(YouTube is blocked from the cloud). Videos are deleted once their skeleton is made; no clip is re-shown.

Stages (from services/, on the Mac, with `pip install yt-dlp` once):

    python -m strokebank.youtube search  [--per-query 40] [--sports golf tennis ...]
        yt-dlp search -> candidates.jsonl (id, title, channel, duration). No video downloaded.
    python -m strokebank.youtube subs    [--limit N]
        auto-captions (English) for each candidate -> subs/<id>.vtt. No video downloaded.
    python -m strokebank.youtube moments
        captions -> advice moments: sentences that name a body part or stroke part AND give a directive
        ("try", "keep", "don't", "too early", ...). -> moments.jsonl (video, t0, t1, text, tags).
    python -m strokebank.youtube clips   [--limit N] [--per-video 6]
        downloads ONLY the few seconds around each moment (<= 720p), runs Ghost's pose code, deletes the video.
        -> pose/<id>_<k>.npz
    python -m strokebank.youtube labels
        -> labels.jsonl: advice-clip-v1 rows (skeleton file, advice text, tags, timing, source link).
    python -m strokebank.youtube status

Everything goes to data/processed/strokebank/youtube_poc/ (git-ignored); transient video to data/raw/youtube_poc/.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from strokebank.rows import OUT_ROOT, REPO

SOURCE = "youtube_poc"
SCHEMA = "advice-clip-v1"
WORK = OUT_ROOT / SOURCE
RAW = REPO / "data" / "raw" / SOURCE
SEARCHES = "searches.jsonl"
LABEL = ("YOUTUBE-DERIVED: may train and improve Ghost's coaching model; the videos and stills are never shown in "
         "the product (aryan, 21 Dec 2026); YouTube terms risk accepted by aryan")
# Every row, judgement and model that draws on this data carries this tag, so it can be separated out later.
PROVENANCE = {"derived_from": "youtube_poc", "product_use": "coaching_model_only_no_media"}

STROKES = {
    "tennis": ["tennis forehand", "tennis backhand", "tennis two handed backhand", "tennis one handed backhand",
               "tennis serve", "tennis volley", "tennis slice backhand", "tennis return of serve"],
    "golf": ["golf swing", "golf driver swing", "golf iron swing", "golf downswing", "golf backswing",
             "golf chipping", "golf pitch shot", "golf bunker shot"],
    "cricket": ["cricket cover drive", "cricket pull shot", "cricket forward defence", "cricket batting stance",
                "fast bowling action", "spin bowling action", "cricket sweep shot", "cricket straight drive"],
    "boxing": ["boxing jab", "boxing cross", "boxing hook", "boxing uppercut", "boxing footwork",
               "boxing slip and roll", "boxing combination", "boxing guard"],
    "squash": ["squash forehand drive", "squash backhand drive", "squash boast", "squash volley",
               "squash serve", "squash drop shot",
               # 22 Dec: no boast, lob or return cards in the first library
               "squash lob", "squash return of serve", "squash volley drop", "squash backhand", "squash kill shot",
               "squash movement"],
    "badminton": ["badminton smash", "badminton clear", "badminton drop shot", "badminton net shot",
                  "badminton backhand", "badminton footwork"],
    "baseball": ["baseball swing", "pitching mechanics", "softball swing"],
    "padel": ["padel forehand", "padel backhand", "padel volley", "padel bandeja", "padel vibora", "padel smash",
              "padel lob", "padel serve", "padel return of serve", "padel back glass shot"],
}
TEMPLATES = ["{s} lesson", "{s} common mistakes fix", "{s} technique correction coach",
             "{s} before and after lesson", "{s} drill for beginners", "{s} swing analysis",
             # 21 Dec: the first 282 searches stopped at ~5,000 unique videos; these widen the net
             "how to {s}", "{s} tips", "{s} biggest mistake", "{s} coaching session", "{s} breakdown explained",
             "fix your {s}"]
QUERIES = {sport: [t.format(s=s) for s in strokes for t in TEMPLATES] for sport, strokes in STROKES.items()}
MAX_DURATION_S = 30 * 60
MIN_DURATION_S = 30

BODY = re.compile(r"\b(hips?|shoulders?|elbows?|wrists?|knees?|feet|foot|heels?|toes?|weight|head|chest|arms?|"
                  r"hands?|legs?|core|torso|spine|grip|racket|racquet|club ?face|face|bat|backswing|downswing|"
                  r"follow[- ]?through|takeaway|stance|contact|swing|turn|rotat\w*|load|transfer|balance|"
                  r"guard|chin|jab|cross|hook|stride|release|lag|posture|extension)\b", re.I)
DIRECTIVE = re.compile(r"\b(try|keep|don'?t|do not|make sure|instead|need to|needs to|you want|want to|should|"
                        r"focus|the fix|fix (this|that|it)|the problem|mistake|fault|notice|see how|watch how|"
                        r"too (much|early|late|far|high|low|soon|quick|fast|open|closed)|not enough|more|less|"
                        r"stop|avoid|better|earlier|later|drill)\b", re.I)
TAGS = {
    "too_early": r"\btoo (early|soon|quick)\b", "too_late": r"\b(too late|late)\b",
    "too_much": r"\btoo (much|far|big)\b", "not_enough": r"\bnot enough\b|\bmore\b",
    "open": r"\bopen\b", "closed": r"\bclosed\b|\bshut\b", "balance": r"\bbalance|\bfalling\b",
    "sequence": r"\bsequenc|\bfirst\b.*\bthen\b|\bstart(s)? with\b", "rotation": r"\brotat|\bturn",
    "weight_transfer": r"\bweight|\btransfer|\bshift", "contact_point": r"\bcontact|\bin front\b",
    "grip": r"\bgrip", "posture": r"\bposture|\bspine|\bbend", "head": r"\bhead\b|\beyes?\b",
    "arm": r"\belbow|\barm|\bwrist", "legs": r"\bknee|\bleg|\bfeet|\bfoot|\bhip",
}
PAD_S = 3.0
MAX_CLIP_S = 10.0


def _ytdlp() -> list[str]:
    # slow on purpose: on the night of 21 Dec two jobs at once with 1 s pauses got the Mac asked to prove it is no bot
    return [sys.executable, "-m", "yt_dlp", "--no-progress", "--no-warnings", "--sleep-requests", "1.5",
            "--sleep-interval", "4", "--max-sleep-interval", "10", "--sleep-subtitles", "2", "--socket-timeout", "30"]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")  # two jobs may write the same file; the last whole one wins
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = [x for x in path.read_text().splitlines() if x.strip()]
    rows = []
    for i, x in enumerate(lines):
        try:
            rows.append(json.loads(x))
        except json.JSONDecodeError:
            if i != len(lines) - 1:  # only the last line may be half written, by a run still appending to it
                raise
    return rows


# ---------------------------------------------------------------- search
def search(sports: list[str], per_query: int) -> int:
    """Searches not done yet. Stops when YouTube asks to slow down; run it again later to go on."""
    seen = {r["id"]: r for r in _read_jsonl(WORK / "candidates.jsonl")}
    # searches run before the list was kept count as done if they found anything
    done = {r["query"] for r in seen.values()} | {r["query"] for r in _read_jsonl(WORK / SEARCHES)}
    for sport in sports:
        for q in QUERIES[sport]:
            if q in done:
                continue
            cmd = _ytdlp() + ["--flat-playlist", "--dump-json", f"ytsearch{per_query}:{q}"]
            res = subprocess.run(cmd, capture_output=True, text=True)
            try:
                raise_if_not_the_videos_fault(res.stderr)
            except (Blocked, Offline) as exc:
                print(f"stopping, run search again later: {exc}", flush=True)
                return 4
            n = 0
            for line in res.stdout.splitlines():
                try:
                    info = json.loads(line)
                except json.JSONDecodeError:
                    continue
                vid, dur = info.get("id"), info.get("duration") or 0
                if not vid or vid in seen or not (MIN_DURATION_S <= dur <= MAX_DURATION_S):
                    continue
                seen[vid] = {"id": vid, "sport": sport, "query": q, "title": info.get("title", ""),
                             "channel": info.get("channel") or info.get("uploader") or "",
                             "duration": dur, "url": f"https://www.youtube.com/watch?v={vid}"}
                n += 1
            print(f"{sport}: '{q}' +{n}", flush=True)
            _write_jsonl(WORK / "candidates.jsonl", list(seen.values()))
            with (WORK / SEARCHES).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"query": q, "sport": sport, "new": n}) + "\n")
    print(f"{len(seen)} candidates")
    return 0


# ---------------------------------------------------------------- captions
class Blocked(RuntimeError):
    """YouTube asked this address to slow down. Leave it alone for hours; never work around it (no cookies, no
    other address)."""


class Offline(RuntimeError):
    """No connection, or a broken one. Says nothing about the video."""


ASKED_TO_STOP = re.compile(r"not a bot|HTTP Error 429|Too Many Requests|rate.?limited", re.I)
NO_LINE = re.compile(r"Failed to resolve|Network is (unreachable|down)|Connection (refused|reset|aborted)|"
                     r"nodename nor servname|timed out|No route to host|Remote end closed|EOF occurred|"
                     r"IncompleteRead|Input/output error", re.I)
OFFLINE_WAIT_S, BLOCK_WAIT_S, MAX_BLOCKS = 300, 3600, 4


def raise_if_not_the_videos_fault(stderr: str | None) -> None:
    text = stderr or ""
    if ASKED_TO_STOP.search(text):
        raise Blocked(text.strip()[-200:])
    if NO_LINE.search(text):
        raise Offline(text.strip()[-200:])


def has_captions_answer(vid: str) -> bool:
    d = WORK / "subs"
    return (d / f"{vid}.vtt").exists() or (d / f"{vid}.none").exists()


def one_track(page: dict) -> str:
    """The one caption track of a video worth asking for: English written by a person, else YouTube's own for a video
    spoken in English. '' when the only English is a machine translation: YouTube limits those the most."""
    written, heard = page.get("subtitles") or {}, page.get("automatic_captions") or {}
    for lang in ["en", "en-GB", "en-US", *sorted(x for x in written if x.startswith("en-"))]:
        if written.get(lang):
            return lang
    return next((x for x in ("en-orig", "en") if heard.get(x) and "tlang=" not in heard[x][0].get("url", "")), "")


def fetch_captions(c: dict) -> bool:
    """English captions for one video -> subs/<id>.vtt, or <id>.none when YouTube has none. A dropped connection or a
    request to slow down raises instead, so a bad night cannot mark good videos as captionless. Asks for the video's
    page once and then for one track; asking by language alone fetched the same track twice."""
    d = WORK / "subs"
    d.mkdir(parents=True, exist_ok=True)
    look = _ytdlp() + ["--skip-download", "--ignore-no-formats-error"]
    res = subprocess.run(look + ["--extractor-args", "youtube:skip=hls,dash,translated_subs", "-J", c["url"]],
                         capture_output=True, text=True)
    raise_if_not_the_videos_fault(res.stderr)
    try:
        page = json.loads(res.stdout)
    except json.JSONDecodeError:  # private, removed or for members only
        page = {}
    lang = one_track(page)
    if not lang:
        only = "only as a machine translation" if (page.get("automatic_captions") or {}).get("en") else ""
        (d / f"{c['id']}.none").write_text(only)
        return False
    saved = d / f"{c['id']}.page.json"
    # without its address a page that fails is not asked for again at once
    saved.write_text(json.dumps({k: v for k, v in page.items() if k not in ("webpage_url", "original_url")}))
    try:
        res = subprocess.run(look + ["--abort-on-error", "--load-info-json", str(saved), "--write-subs",
                                     "--write-auto-subs", "--sub-langs", lang, "--sub-format", "vtt",
                                     "-o", str(d / "%(id)s.%(ext)s")],
                             capture_output=True, text=True)
    finally:
        saved.unlink()
    got = sorted(d.glob(f"{c['id']}*.vtt"))
    if got:
        os.replace(got[0], d / f"{c['id']}.vtt")
        return True
    raise_if_not_the_videos_fault(res.stderr)
    (d / f"{c['id']}.none").write_text(f"listed but not fetched: {(res.stderr or '').strip()[-200:]}")
    return False


def subs(limit: int | None, sleep=time.sleep, sports: list[str] | None = None) -> int:
    """Captions still missing, `limit` of them. sports: only these, in this order; else all, as they were found."""
    d = WORK / "subs"
    todo = [c for c in _read_jsonl(WORK / "candidates.jsonl") if not has_captions_answer(c["id"])]
    if sports:
        todo = sorted((c for c in todo if c["sport"] in sports), key=lambda c: sports.index(c["sport"]))
    todo = todo[:limit]
    i = blocks = 0
    while i < len(todo):
        try:
            fetch_captions(todo[i])
        except Offline as exc:
            print(f"  no connection, waiting: {exc}", flush=True)
            sleep(OFFLINE_WAIT_S)
            continue
        except Blocked as exc:
            blocks += 1
            print(f"  YouTube asked us to slow down ({blocks}): {exc}", flush=True)
            if blocks > MAX_BLOCKS:
                return 4
            sleep(BLOCK_WAIT_S * 2 ** (blocks - 1))
            continue
        i, blocks = i + 1, 0
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
    print(f"captions: {len(list(d.glob('*.vtt')))} videos")
    return 0


TS = re.compile(r"(\d+):(\d\d):(\d\d)\.(\d\d\d)\s+-->\s+(\d+):(\d\d):(\d\d)\.(\d\d\d)")
TAG = re.compile(r"<[^>]+>")


def _secs(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_vtt(text: str) -> list[tuple[float, float, str]]:
    """Cues as (start, end, text), with YouTube's rolling duplicate lines removed."""
    cues, last = [], ""
    blocks = re.split(r"\n\s*\n", text.replace("\r", ""))
    for b in blocks:
        m = TS.search(b)
        if not m:
            continue
        t0, t1 = _secs(*m.groups()[:4]), _secs(*m.groups()[4:])
        lines = [TAG.sub("", ln).strip() for ln in b[m.end():].split("\n")]
        lines = [ln for ln in lines if ln and ln != last]
        for ln in lines:
            if cues and ln == cues[-1][2]:
                continue
            cues.append((t0, t1, ln))
            last = ln
    return cues


def sentences(cues: list[tuple[float, float, str]], max_s: float = 10.0) -> list[tuple[float, float, str]]:
    """Join cues into sentence-ish chunks: break at . ? ! or after max_s seconds."""
    out, buf, t0, t1 = [], [], None, None
    for a, b, txt in cues:
        if t0 is None:
            t0 = a
        buf.append(txt)
        t1 = b
        if re.search(r"[.?!]$", txt) or (t1 - t0) >= max_s:
            out.append((t0, t1, " ".join(buf)))
            buf, t0 = [], None
    if buf:
        out.append((t0, t1, " ".join(buf)))
    return out


def is_advice(text: str) -> bool:
    return bool(BODY.search(text) and DIRECTIVE.search(text)) and len(text.split()) >= 5


def tags_of(text: str) -> list[str]:
    return sorted(k for k, rx in TAGS.items() if re.search(rx, text, re.I))


def moments_of(c: dict) -> list[dict]:
    """The advice moments in one captioned video. k numbers them, and labels point at k, so the rule that picks
    them must stay the same for every job that reads the same captions."""
    vtt = WORK / "subs" / f"{c['id']}.vtt"
    if not vtt.exists():
        return []
    said = (x for x in sentences(parse_vtt(vtt.read_text(errors="ignore"))) if is_advice(x[2]))
    return [{"video": c["id"], "sport": c["sport"], "k": k, "t0": round(t0, 2), "t1": round(t1, 2), "text": txt,
             "tags": tags_of(txt), "url": c["url"], "channel": c["channel"], "title": c["title"]}
            for k, (t0, t1, txt) in enumerate(said)]


def moments() -> int:
    cands = {c["id"]: c for c in _read_jsonl(WORK / "candidates.jsonl")}
    out = []
    for vtt in sorted((WORK / "subs").glob("*.vtt")):
        if vtt.stem in cands:
            out += moments_of(cands[vtt.stem])
    _write_jsonl(WORK / "moments.jsonl", out)
    print(f"{len(out)} advice moments in {len({m['video'] for m in out})} videos")
    return 0


# ---------------------------------------------------------------- clips + pose
@dataclass
class Window:
    t0: float
    t1: float
    ks: list[int]


def windows(ms: list[dict], per_video: int | None) -> list[Window]:
    """Merge each advice moment's padded window with its neighbours; keep the first per_video (None: all)."""
    ws: list[Window] = []
    for m in sorted(ms, key=lambda m: m["t0"]):
        a, b = max(0.0, m["t0"] - PAD_S), min(m["t1"] + PAD_S, m["t0"] - PAD_S + MAX_CLIP_S)
        if ws and a <= ws[-1].t1 and b - ws[-1].t0 <= MAX_CLIP_S:
            ws[-1].t1 = max(ws[-1].t1, b)
            ws[-1].ks.append(m["k"])
        else:
            ws.append(Window(a, b, [m["k"]]))
    return ws[:per_video]


N_KEYFRAMES = 4
KEYFRAME_W = 384


def _keyframes(video: Path, stem: Path, n: int = N_KEYFRAMES, width: int = KEYFRAME_W) -> list[Path]:
    """A few small stills spread over the clip, kept (the video is not) so a vision model can check the label."""
    import cv2

    stem.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = []
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((i + 0.5) * total / n) if total else 0)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        if w > width:
            frame = cv2.resize(frame, (width, int(h * width / w)))
        path = stem.parent / f"{stem.name}_{i}.jpg"
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        out.append(path)
    cap.release()
    return out


def make_clip(vid: str, j: int, w: Window, target_fps: float = 15.0, model: str | None = None,
              raw_dir: Path | None = None) -> bool:
    """One window of one video -> skeleton + stills. The video is deleted whatever happens. False if the video itself
    failed; Offline or Blocked if the connection did."""
    import cv2
    import numpy as np

    from pipeline.pose import extract_raw

    raw_dir = raw_dir or RAW
    raw_dir.mkdir(parents=True, exist_ok=True)
    (WORK / "pose").mkdir(parents=True, exist_ok=True)
    stem = raw_dir / f"{vid}_{j}"
    cmd = _ytdlp() + ["-f", "bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]",
                      "--download-sections", f"*{w.t0:.2f}-{w.t1:.2f}", "--force-keyframes-at-cuts",
                      "-o", str(stem) + ".%(ext)s", f"https://www.youtube.com/watch?v={vid}"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        vids = [p for p in raw_dir.glob(f"{vid}_{j}.*") if p.suffix in (".mp4", ".webm", ".mkv")]
        if not vids:
            raise_if_not_the_videos_fault(res.stderr)
            return False
        cap = cv2.VideoCapture(str(vids[0]))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        step = max(1, int(round(fps / target_fps)))  # pose every step-th frame: about target_fps
        kw = {"model_path": model} if model else {}
        raw = extract_raw(str(vids[0]), max_width=1280, step=step, **kw)
        _keyframes(vids[0], WORK / "frames" / f"{vid}_{j}")
        part = WORK / "pose" / f"{vid}_{j}.part"  # other jobs read this folder: they must never see half a file
        with part.open("wb") as f:
            np.savez_compressed(f, fps=raw["fps"], t=raw["t"] + w.t0, img=raw["img"], world=raw["world"],
                                vis=raw["vis"], size=np.asarray(raw["size"]), window=np.asarray([w.t0, w.t1]),
                                moments=np.asarray(w.ks))
        os.replace(part, WORK / "pose" / f"{vid}_{j}.npz")
        return True
    except (Blocked, Offline):
        raise
    except Exception as exc:  # one bad clip must not stop the run
        print(f"  {vid}_{j}: {exc}", file=sys.stderr)
        return False
    finally:
        for p in raw_dir.glob(f"{vid}_{j}.*"):
            p.unlink(missing_ok=True)  # the video never stays


def clips(limit: int | None, per_video: int, target_fps: float = 15.0, model: str | None = None) -> int:
    pose_dir = WORK / "pose"
    by_vid: dict[str, list[dict]] = {}
    for m in _read_jsonl(WORK / "moments.jsonl"):
        by_vid.setdefault(m["video"], []).append(m)
    done = 0
    for vid, ms in list(by_vid.items())[:limit]:
        for j, w in enumerate(windows(ms, per_video)):
            if (pose_dir / f"{vid}_{j}.npz").exists():
                continue
            try:
                done += make_clip(vid, j, w, target_fps, model)
            except Offline:  # left undone; the next run of this step tries it again
                time.sleep(OFFLINE_WAIT_S)
            except Blocked as exc:
                print(f"YouTube asked us to slow down; stopping: {exc}", flush=True)
                return 4
        print(f"  {vid}: {len(list(pose_dir.glob(f'{vid}_*.npz')))} clips", flush=True)
    print(f"{done} new skeleton clips")
    return 0


# ---------------------------------------------------------------- labels
def label_rows(npz: Path, ms: dict[tuple[str, int], dict], lane: str = "coach") -> list[dict]:
    """One row per advice sentence in this clip. lane: which search found the video (coach videos or learners)."""
    import numpy as np

    vid, _ = npz.stem.rsplit("_", 1)
    with np.load(npz) as z:
        posed = float(np.isfinite(z["world"][:, 0, 0]).mean()) if len(z["world"]) else 0.0
        window = [float(x) for x in z["window"]]
        ks = [int(k) for k in z["moments"]]
        fps = float(z["fps"])
    stills = [f"{npz.stem}_{i}.jpg" for i in range(N_KEYFRAMES)]
    stills = [f for f in stills if (WORK / "frames" / f).exists()]
    return [{"schema": SCHEMA, "source": SOURCE, "commercial_ok": False, "label": LABEL, **PROVENANCE, "lane": lane,
             "sport": m["sport"], "video": vid, "url": m["url"], "channel": m["channel"], "title": m.get("title", ""),
             "skeleton": npz.name, "window_s": window, "advice_t": [m["t0"], m["t1"]], "frames": stills,
             "advice": m["text"], "tags": m["tags"], "fps": fps, "posed_share": round(posed, 3),
             "advice_kind": "auto-caption sentence; not checked by a person"}
            for m in (ms.get((vid, k)) for k in ks) if m]


def labels() -> int:
    learner = _read_jsonl(WORK / "learner_moments.jsonl")  # strokebank.learners: same clips folder, own search
    ms = {(m["video"], m["k"]): m for m in learner + _read_jsonl(WORK / "moments.jsonl")}
    lane = {m["video"]: "learner" for m in learner}
    out = []
    for npz in sorted((WORK / "pose").glob("*.npz")):
        out += label_rows(npz, ms, lane.get(npz.stem.rsplit("_", 1)[0], "coach"))
    _write_jsonl(WORK / "labels.jsonl", out)
    print(f"{len(out)} labelled advice clips from {len({r['video'] for r in out})} videos")
    return 0


def status() -> int:
    for name in ("candidates.jsonl", "moments.jsonl", "labels.jsonl"):
        print(f"{name}: {len(_read_jsonl(WORK / name))}")
    print(f"captions: {len(list((WORK / 'subs').glob('*.vtt')))}, skeleton clips: {len(list((WORK / 'pose').glob('*.npz')))}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.youtube")
    ap.add_argument("step", choices=("search", "subs", "moments", "clips", "labels", "status"))
    ap.add_argument("--sports", nargs="*", choices=list(QUERIES), help="search and subs: only these, in this order")
    ap.add_argument("--per-query", type=int, default=40)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--per-video", type=int, default=6)
    ap.add_argument("--fps", type=float, default=15.0, help="pose rate for clips (frames per second posed)")
    ap.add_argument("--model", help="pose model file (default: Ghost's heavy model; full is about 2x faster)")
    a = ap.parse_args(argv)
    print(LABEL)
    if a.step == "search":
        return search(a.sports or list(QUERIES), a.per_query)
    if a.step == "subs":
        return subs(a.limit, sports=a.sports)
    if a.step == "moments":
        return moments()
    if a.step == "clips":
        return clips(a.limit, a.per_video, a.fps, a.model)
    if a.step == "labels":
        return labels()
    return status()


if __name__ == "__main__":
    raise SystemExit(main())
