"""Label pro swings forehand or backhand on a page in your browser, served from this computer only.

    python -m proshape.labelpage            # opens http://127.0.0.1:8765 (about 150 swings, 10 to 15 minutes)
    python -m proshape.labelpage --score    # how often the current calls agree with you
    python -m proshape.labelpage --template # only the swings the template would use: check them before trusting it

Each swing loops in slow motion, cropped around the player who hits (orange box until contact), with the whole
frame at contact beside it. Keys: f forehand, b backhand, x can't tell or not a swing; 1-8 an optional shot type
(straight drive, crosscourt drive, drop, lob, boast, volley, kill, other); u undo; space pause; s speed. There is
an optional comment box. The current call is never shown while you label.

Order: every other swing is the one the classifier is least sure about (those teach it most); the rest are picked
at random across the matches, and only those count towards the headline agreement, so the score is not biased
towards hard swings. For a match between a right-hander and a left-hander, the page first asks which shirt is the
left-hander (players.py).

The server listens on 127.0.0.1 only. Frames are cut from the clips on this computer as you go and never saved;
labels go to data/processed/pro_shape/stroke_labels.jsonl (git-ignored, never committed). Your labels count most
when the classifier is trained (python -m proshape.strokes --train).

--template queues only the swings the PRO SHAPE template would use (straight forehand drives that pass every check),
tagged "template" so they never count towards the random headline. --score then also says how many of the labelled
template swings you called a forehand straight drive.

--score compares your labels with the calls in swings.json. Once the classifier has been trained on your labels, those
calls have seen them: read the leave-one-out "label page" rows of stroke_report.md instead, where each match's labels
are predicted by a model trained without that match.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from proshape.strokes import MATCH_S, hand_known, swing_key

STROKES = {"f": "forehand", "b": "backhand", "x": "skip"}
SHOT_TYPES = ("straight drive", "crosscourt drive", "drop", "lob", "boast", "volley", "kill", "other")
TARGET = 150
PRE_S, POST_S = 0.8, 0.5        # the loop, around contact
TILE = 320                       # crop tile side, pixels
COLS = 8
MAX_FRAMES = 48                  # longer windows (slow motion) keep every n-th frame
ORANGE = (61, 138, 255)          # BGR of #FF8A3D


def labels_path(out_dir: Path) -> Path:
    return Path(out_dir) / "stroke_labels.jsonl"


def read_records(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def latest(records: list[dict]) -> dict[str, dict]:
    """The last word on each swing: a label, or nothing when the last thing done to it was an undo."""
    out: dict[str, dict] = {}
    for r in records:
        if r.get("undo"):
            out.pop(r["key"], None)
        elif "key" in r:
            out[r["key"]] = r
    return out


def read_labels(path: Path) -> dict[str, dict]:
    """Key -> your label, forehand or backhand only (skips dropped)."""
    return {k: r for k, r in latest(read_records(path)).items() if r.get("stroke") in ("forehand", "backhand")}


def append(path: Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record, at=datetime.now(timezone.utc).isoformat(timespec="seconds"))) + "\n")


def find_swing(by_slot: dict, clip: str, slot, t_clip: float, tol: float = MATCH_S) -> dict | None:
    """The swing a label was given to, by clip, slot and nearest contact time (ids change between runs)."""
    cands = by_slot.get((clip, slot), [])
    if not cands:
        return None
    best = min(cands, key=lambda w: abs(w["t_clip"] - t_clip))
    return best if abs(best["t_clip"] - t_clip) <= tol else None


def index_swings(summaries: list[dict]) -> dict:
    by_slot: dict = {}
    for s in summaries:
        for w in s.get("swings", []):
            by_slot.setdefault((s["clip"], w.get("slot")), []).append(dict(w, clip=s["clip"]))
    return by_slot


def candidates(summaries: list[dict], accepted_only: bool = False) -> list[dict]:
    """Swings worth labelling: tracking good, the hitter's hand known, the classifier's P(forehand) known, not flagged
    by the hit check (hits.py), and in match footage the hitter's feet on the court (not someone in the crowd).
    accepted_only: just the swings the template would use."""
    out = []
    for s in summaries:
        for w in s.get("swings", []):
            if not w.get("ok") or not hand_known(w) or w.get("p_forehand") is None or w.get("real_shot") is False:
                continue
            if accepted_only and not w.get("accepted"):
                continue
            if w.get("dup_of"):   # a follow-through found again (dupes.py, only with --dedupe)
                continue
            if "slot" in w and w.get("floor") is None:
                continue
            out.append(dict(w, clip=s["clip"], key=swing_key(s["clip"], w), title=s.get("player", s["clip"])))
    return out


def queue(cands: list[dict], done: set[str], n: int = TARGET, seed: int = 0, tag: str | None = None) -> list[dict]:
    """Every other swing is the most uncertain left; the rest are random, spread across the matches.
    With a tag, every swing is taken in the spread order and tagged with it (the template check)."""
    rng = random.Random(seed)
    todo = [c for c in cands if c["key"] not in done]
    by_clip: dict[str, list[dict]] = {}
    for c in todo:
        by_clip.setdefault(c["clip"], []).append(c)
    for v in by_clip.values():
        rng.shuffle(v)
    clips = sorted(by_clip)
    rng.shuffle(clips)
    spread = []
    while any(by_clip.values()):
        for c in clips:
            if by_clip[c]:
                spread.append(by_clip[c].pop())
    if tag:
        return [dict(c, pick=tag) for c in spread[:n]]
    unsure = sorted(todo, key=lambda c: abs(float(c["p_forehand"]) - 0.5))
    out, used = [], set()
    ri = ui = 0
    while len(out) < n and (ri < len(spread) or ui < len(unsure)):
        want_unsure = len(out) % 2 == 1
        src, i = (unsure, ui) if want_unsure else (spread, ri)
        while i < len(src) and src[i]["key"] in used:
            i += 1
        if i >= len(src):          # one list ran out: take from the other
            want_unsure = not want_unsure
            src, i = (unsure, ui) if want_unsure else (spread, ri)
            while i < len(src) and src[i]["key"] in used:
                i += 1
            if i >= len(src):
                break
        pick = dict(src[i], pick="uncertain" if want_unsure else "random")
        used.add(pick["key"])
        out.append(pick)
        if want_unsure:
            ui = i + 1
        else:
            ri = i + 1
    return out


def score(summaries: list[dict], records: list[dict]) -> dict:
    """Your labels against the current calls. Headline: random picks only."""
    by_slot = index_swings(summaries)
    rows = []
    for r in latest(records).values():
        if r.get("stroke") not in ("forehand", "backhand"):
            continue
        w = find_swing(by_slot, r["clip"], r.get("slot"), float(r["t_clip"]))
        rows.append({"you": r["stroke"], "call": (w or {}).get("shot", "missing"), "pick": r.get("pick", "random"),
                     "clip": r["clip"]})

    def agg(sub: list[dict]) -> dict:
        called = [x for x in sub if x["call"] in ("forehand", "backhand")]
        conf: dict[str, dict[str, int]] = {}
        for x in sub:
            conf.setdefault(x["you"], {}).setdefault(x["call"], 0)
            conf[x["you"]][x["call"]] += 1
        right = {s: [x["call"] == s for x in called if x["you"] == s] for s in ("forehand", "backhand")}
        return {"labelled": len(sub), "called": len(called),
                "agree_when_called": float(np.mean([x["call"] == x["you"] for x in called])) if called else None,
                "unknown_share": 1 - len(called) / len(sub) if sub else None,
                "forehand_right": float(np.mean(right["forehand"])) if right["forehand"] else None,
                "backhand_right": float(np.mean(right["backhand"])) if right["backhand"] else None,
                "you_vs_call": conf}

    used = []                       # every label on a swing the template uses, whatever queue it came from
    for r in latest(records).values():
        w = find_swing(by_slot, r["clip"], r.get("slot"), float(r["t_clip"]))
        if w and w.get("accepted"):
            used.append((r.get("stroke"), r.get("shot_type") or ""))
    template = {"labelled": len(used),
                "forehand_straight_drive": sum(s == "forehand" and t == "straight drive" for s, t in used),
                "forehand_other_shot": sum(s == "forehand" and t not in ("", "straight drive") for s, t in used),
                "forehand_no_shot_type": sum(s == "forehand" and t == "" for s, t in used),
                "backhand": sum(s == "backhand" for s, t in used),
                "skipped": sum(s == "skip" for s, t in used)}
    return {"random": agg([x for x in rows if x["pick"] == "random"]), "all": agg(rows),
            "by_clip": {c: agg([x for x in rows if x["clip"] == c]) for c in sorted({x["clip"] for x in rows})},
            "template": template}


# --- frames ------------------------------------------------------------------------------------------------------


def _box(pts: np.ndarray) -> tuple[float, float, float, float] | None:
    p = pts[:, :2][np.isfinite(pts[:, :2]).all(axis=1)]
    if len(p) < 5:
        return None
    (x0, y0), (x1, y1) = p.min(axis=0), p.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def _frames(video: Path, t0: float, t1: float) -> tuple[list[np.ndarray], float, int]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        f0, f1 = max(0, int(round(t0 * fps))), int(round(t1 * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        frames = []
        for _ in range(f0, f1 + 1):
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        return frames, fps, f0
    finally:
        cap.release()


def window(raw: dict, swing: dict, pad_s: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """The hitter's image points (n, 33, 3) and clip times around one swing, so the clip's pose file can be let go."""
    t = np.asarray(raw["t"], dtype=float)
    t_c, sd = float(swing["t_clip"]), float(swing.get("slowdown") or 1.0)
    a = int(np.searchsorted(t, t_c - (PRE_S + pad_s) * sd))
    b = int(np.searchsorted(t, t_c + (POST_S + pad_s) * sd)) + 1
    img = np.asarray(raw["img"])
    pts = img[a:b, int(swing.get("slot", 0))] if img.ndim == 4 else img[a:b]
    return t[a:b].copy(), np.array(pts, dtype=float)


def sprite(video: Path, win: tuple[np.ndarray, np.ndarray], swing: dict) -> tuple[bytes, dict]:
    """A grid of square crops around the hitter, contact marked by index; plus how to play it."""
    import cv2

    t_c, sd = float(swing["t_clip"]), float(swing.get("slowdown") or 1.0)
    frames, fps, f0 = _frames(video, t_c - PRE_S * sd, t_c + POST_S * sd)   # clip seconds: slow motion is longer
    if not frames:
        raise ValueError("no frames")
    near = int(np.argmin([abs((f0 + k) / fps - t_c) for k in range(len(frames))]))
    step = max(1, -(-len(frames) // MAX_FRAMES))
    keep = list(range(near % step, len(frames), step))
    frames, times = [frames[k] for k in keep], [(f0 + k) / fps for k in keep]
    contact = keep.index(near)
    t_raw, pts = win
    if not len(t_raw):
        raise ValueError("no pose around this swing")
    boxes = []
    for tk in times:
        i = int(np.clip(np.searchsorted(t_raw, tk - 1e-6), 0, len(t_raw) - 1))
        boxes.append(_box(pts[i]))
    known = [b for b in boxes if b]
    if not known:
        raise ValueError("hitter not tracked")
    x0, y0 = min(b[0] for b in known), min(b[1] for b in known)
    x1, y1 = max(b[2] for b in known), max(b[3] for b in known)
    h, w = frames[0].shape[:2]
    side = min(max(160.0, 1.3 * max(x1 - x0, y1 - y0)), w, h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, c = int(np.clip(cx - side / 2, 0, w - side)), int(np.clip(cy - side / 2, 0, h - side))
    s = int(side)
    rows = (len(frames) + COLS - 1) // COLS
    sheet = np.zeros((rows * TILE, COLS * TILE, 3), np.uint8)
    for k, frame in enumerate(frames):
        f = frame.copy()
        b = boxes[k]
        if b and k <= contact:
            cv2.rectangle(f, (int(b[0]) - 6, int(b[1]) - 6), (int(b[2]) + 6, int(b[3]) + 6), ORANGE, 2)
        tile = cv2.resize(f[c:c + s, a:a + s], (TILE, TILE), interpolation=cv2.INTER_AREA)
        r, q = divmod(k, COLS)
        sheet[r * TILE:(r + 1) * TILE, q * TILE:(q + 1) * TILE] = tile
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 82])
    full = frames[contact].copy()
    if boxes[contact]:
        b = boxes[contact]
        cv2.rectangle(full, (int(b[0]) - 8, int(b[1]) - 8), (int(b[2]) + 8, int(b[3]) + 8), ORANGE, 3)
    full = cv2.resize(full, (480, int(480 * h / w)), interpolation=cv2.INTER_AREA)
    ok2, buf2 = cv2.imencode(".jpg", full, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not (ok and ok2):
        raise ValueError("could not encode the frames")
    return buf.tobytes(), {"frames": len(frames), "cols": COLS, "tile": TILE, "fps": fps / step, "contact": contact,
                           "context": buf2.tobytes()}


def player_thumbs(video: Path, raw2: dict, samples: dict, cluster: np.ndarray, margin: np.ndarray,
                  per: int = 3) -> dict[int, list[bytes]]:
    """A few crops of each shirt colour, spread over the clip, for the left-hander question."""
    import cv2

    out: dict[int, list[bytes]] = {0: [], 1: []}
    for k in (0, 1):
        idx = np.flatnonzero((cluster == k) & (margin >= 0.3))
        if not len(idx):
            continue
        for j in idx[np.linspace(0, len(idx) - 1, min(per, len(idx))).astype(int)]:
            frames, fps, _ = _frames(video, float(samples["t"][j]), float(samples["t"][j]))
            if not frames:
                continue
            b = _box(np.asarray(raw2["img"][int(samples["frame"][j]), int(samples["slot"][j])]))
            if not b:
                continue
            f = frames[0]
            h, w = f.shape[:2]
            side = int(min(max(160, 1.4 * max(b[2] - b[0], b[3] - b[1])), w, h))
            a = int(np.clip((b[0] + b[2]) / 2 - side / 2, 0, w - side))
            c = int(np.clip((b[1] + b[3]) / 2 - side / 2, 0, h - side))
            ok, buf = cv2.imencode(".jpg", cv2.resize(f[c:c + side, a:a + side], (220, 220)), [cv2.IMWRITE_JPEG_QUALITY, 85])
            out[k].append(buf.tobytes())
    return out


# --- the server --------------------------------------------------------------------------------------------------


class Labeller:
    def __init__(self, out_dir: Path, summaries: list[dict], clips: dict, raw_dir: Path, video_for, n: int,
                 seed: int = 0, template: bool = False):
        self.out_dir, self.raw_dir, self.video_for = Path(out_dir), Path(raw_dir), video_for
        self.summaries, self.clips = summaries, clips
        self.path = labels_path(out_dir)
        self.lock = threading.Lock()
        self.windows: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.cache: OrderedDict = OrderedDict()
        recs = latest(read_records(self.path))
        self.mode = "template" if template else "all"
        self.q = queue(candidates(summaries, accepted_only=template), set(recs), n, seed,
                       tag="template" if template else None)
        self.target = self.done_count(recs) + len(self.q)
        self.pos = 0
        self.history: list[str] = []
        self.later: set[str] = set()     # mixed-hand clips you said "not sure" about this session

    def raw(self, clip: str) -> dict:
        from proshape.skeleton import load_raw

        return load_raw(self.raw_dir / f"{clip}.npz")

    def window_of(self, sw: dict) -> tuple[np.ndarray, np.ndarray]:
        """Load a clip's pose file once and keep just the windows of its queued swings (a match's file is large)."""
        with self.lock:
            if sw["key"] not in self.windows:
                raw = self.raw(sw["clip"])
                for c in self.q:
                    if c["clip"] == sw["clip"]:
                        self.windows[c["key"]] = window(raw, c)
            return self.windows[sw["key"]]

    def done_count(self, recs: dict[str, dict]) -> int:
        return sum(r.get("pick") == "template" for r in recs.values()) if self.mode == "template" else len(recs)

    def state(self) -> dict:
        done = self.done_count(latest(read_records(self.path)))
        cur = self.q[self.pos] if self.pos < len(self.q) else None
        nxt = self.q[self.pos + 1]["key"] if self.pos + 1 < len(self.q) else None
        return {"done": done, "target": self.target, "shot_types": SHOT_TYPES, "mixed": self.mixed_pending(),
                "mode": self.mode,
                "next": nxt,
                "swing": None if cur is None else {"key": cur["key"], "clip": cur["clip"], "title": cur["title"],
                                                   "slot": cur.get("slot"), "t_clip": cur["t_clip"]}}

    def clip_sprite(self, key: str) -> tuple[bytes, dict]:
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        sw = next((c for c in self.q if c["key"] == key), None)
        if sw is None:
            raise KeyError(key)
        video = self.video_for(self.clips[sw["clip"]]) if sw["clip"] in self.clips else None
        if video is None:
            raise ValueError("clip not on disk")
        result = sprite(video, self.window_of(sw), sw)
        with self.lock:
            self.cache[key] = result
            while len(self.cache) > 12:
                self.cache.popitem(last=False)
        return result

    def label(self, body: dict) -> None:
        cur = self.q[self.pos] if self.pos < len(self.q) else None
        if cur is None or body.get("key") != cur["key"] or body.get("stroke") not in STROKES.values():
            raise ValueError("not the current swing, or not f, b or x")
        shot = body.get("shot_type") or ""
        if shot and shot not in SHOT_TYPES:
            raise ValueError("unknown shot type")
        append(self.path, {"key": cur["key"], "clip": cur["clip"], "slot": cur.get("slot"), "t_clip": cur["t_clip"],
                           "swing": cur["id"], "stroke": body["stroke"], "shot_type": shot,
                           "comment": str(body.get("comment") or "")[:500], "pick": cur["pick"],
                           "p_forehand": cur.get("p_forehand"), "call": cur.get("shot")})
        self.history.append(cur["key"])
        self.pos += 1

    def undo(self) -> None:
        if not self.history:
            raise ValueError("nothing to undo")
        key = self.history.pop()
        append(self.path, {"key": key, "undo": True})
        self.pos = max(0, self.pos - 1)

    # mixed-hand matches: which shirt is the left-hander?
    def mixed_pending(self) -> list[dict]:
        from proshape.players import read_answers

        answers = read_answers(self.out_dir)
        return [{"clip": cid, "title": c.player} for cid, c in self.clips.items()
                if c.hand == "R+L" and cid not in answers and cid not in self.later
                and (self.raw_dir / f"{cid}.npz").exists() and self.video_for(c) is not None]

    def players(self, clip: str):
        from proshape import players as pl

        c = self.clips[clip]
        video = self.video_for(c)
        if video is None:
            raise ValueError("clip not on disk")
        raw2 = self.raw(clip)
        samples = pl.cached_samples(self.out_dir, clip, video, raw2, self.raw_dir / f"{clip}.npz")
        centres, cluster, margin = pl.two_players(samples["lab"])
        return video, raw2, samples, centres, cluster, margin


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stroke labels</title><style>
:root{--bg:#121417;--panel:#1c1f24;--line:#2c3138;--text:#e9ecef;--muted:#9aa3ad;--orange:#FF8A3D;--cyan:#5BE7F0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 -apple-system,system-ui,sans-serif}
main{max-width:1180px;margin:0 auto;padding:16px}header{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
h1{font-size:18px;margin:0}.muted{color:var(--muted)}.bar{height:6px;background:var(--line);border-radius:3px;margin:10px 0 16px}
.bar>i{display:block;height:100%;background:var(--orange);border-radius:3px;width:0}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:16px}@media(max-width:860px){.grid{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}
canvas{width:100%;max-width:640px;aspect-ratio:1;display:block;margin:0 auto;background:#000;border-radius:6px}
#ctx{width:100%;border-radius:6px;display:block}.big{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:12px 0}
button{font:inherit;color:var(--text);background:#262a31;border:1px solid var(--line);border-radius:8px;padding:10px;cursor:pointer}
button:hover{border-color:var(--muted)}button:focus-visible{outline:2px solid var(--cyan);outline-offset:2px}
.big button{font-size:20px;font-weight:600;padding:18px 8px}.big .f{border-color:var(--orange)}
.chips{display:flex;flex-wrap:wrap;gap:6px}.chips button{padding:6px 10px;font-size:13px}.chips button[aria-pressed=true]{background:var(--orange);color:#111;border-color:var(--orange)}
textarea{width:100%;min-height:56px;background:#0f1114;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:8px;font:inherit}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:8px}kbd{background:#2a2f37;border-radius:4px;padding:1px 5px;font-size:12px}
.thumbs{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0}.thumbs img{width:110px;height:110px;border-radius:6px}
.err{color:#ff8f8f}.done{font-size:18px;padding:40px;text-align:center}
</style></head><body><main>
<header><h1>Forehand or backhand?</h1><span class="muted" id="count">loading</span></header>
<p id="mode" class="muted" hidden>Template check: these are the swings the PRO SHAPE template would use. Press F, B or X as usual, and 1 as well if it is a straight drive.</p>
<div class="bar"><i id="prog"></i></div>
<section id="mixed" class="panel" hidden></section>
<section id="work" class="grid" hidden>
 <div class="panel"><canvas id="cv" width="640" height="640" aria-label="the swing, looping"></canvas>
  <div class="row muted"><button id="play" type="button">Pause <kbd>space</kbd></button><button id="speed" type="button">Speed 0.5x <kbd>s</kbd></button>
  <span id="cinfo"></span></div></div>
 <div class="panel"><div class="muted" id="who"></div><img id="ctx" alt="the whole frame at contact, hitter boxed in orange">
  <div class="big"><button class="f" data-s="forehand">F<br><small>forehand</small></button><button class="f" data-s="backhand">B<br><small>backhand</small></button><button data-s="skip">X<br><small>can't tell</small></button></div>
  <div class="muted">Shot type, if you can tell (optional) <kbd>1</kbd>-<kbd>8</kbd></div><div class="chips" id="chips"></div>
  <div class="row"><label for="cm" class="muted">Comment (optional)</label></div><textarea id="cm" placeholder="e.g. wrong person tracked, volley, shot from the T"></textarea>
  <div class="row"><button id="undo" type="button">Undo <kbd>u</kbd></button><span id="msg" class="muted" role="status"></span></div></div>
</section><section id="fin" class="panel done" hidden>All done for now. Thank you. Close this tab and stop the server with Ctrl+C.</section>
</main><script>
let st=null,img=null,meta=null,frame=0,playing=true,speeds=[0.25,0.5,1],si=1,shot="",timer=null,busy=false;
const cv=document.getElementById('cv'),cx=cv.getContext('2d');
async function j(u,o){const r=await fetch(u,o);if(!r.ok)throw new Error(await r.text());return r.json()}
function say(t,bad){const m=document.getElementById('msg');m.textContent=t;m.className=bad?'err':'muted'}
async function load(){st=await j('/api/state');document.getElementById('count').textContent=st.done+' of '+st.target+' labelled';
 document.getElementById('prog').style.width=(100*st.done/Math.max(1,st.target))+'%';
 document.getElementById('mode').hidden=st.mode!=='template';
 if(st.mixed.length){return mixed(st.mixed[0])}
 document.getElementById('mixed').hidden=true;
 if(!st.swing){document.getElementById('work').hidden=true;document.getElementById('fin').hidden=false;return}
 document.getElementById('work').hidden=false;shot="";chips();document.getElementById('cm').value="";
 document.getElementById('who').textContent=st.swing.title+' · '+st.swing.t_clip.toFixed(1)+' s';
 say('loading the swing');
 try{meta=await j('/api/meta?key='+encodeURIComponent(st.swing.key));}catch(e){say('could not cut this swing: '+e.message+' (press x to skip)',true);return}
 img=new Image();img.onload=()=>{frame=0;say('');run();if(st.next)fetch('/api/meta?key='+encodeURIComponent(st.next)).catch(()=>{})};
 img.src='/sprite?key='+encodeURIComponent(st.swing.key);
 document.getElementById('ctx').src='/context?key='+encodeURIComponent(st.swing.key)}
function draw(){if(!img||!meta)return;const c=frame%meta.frames,r=Math.floor(c/meta.cols),q=c%meta.cols;
 cx.drawImage(img,q*meta.tile,r*meta.tile,meta.tile,meta.tile,0,0,640,640);
 if(c===meta.contact){cx.strokeStyle='#FF8A3D';cx.lineWidth=6;cx.strokeRect(3,3,634,634)}
 document.getElementById('cinfo').textContent=c<meta.contact?'before contact':c===meta.contact?'contact':'after contact'}
function run(){clearInterval(timer);draw();timer=setInterval(()=>{if(playing){frame++;draw()}},1000/(meta.fps*speeds[si]))}
function chips(){const el=document.getElementById('chips');el.innerHTML='';st.shot_types.forEach((t,i)=>{const b=document.createElement('button');
 b.type='button';b.textContent=(i+1)+' '+t;b.setAttribute('aria-pressed',shot===t);b.onclick=()=>{shot=shot===t?'':t;chips()};el.appendChild(b)})}
async function send(s){if(busy||!st||!st.swing)return;busy=true;try{await j('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({key:st.swing.key,stroke:s,shot_type:shot,comment:document.getElementById('cm').value})});await load()}catch(e){say(e.message,true)}finally{busy=false}}
async function undo(){if(busy)return;busy=true;try{await j('/api/undo',{method:'POST'});await load()}catch(e){say(e.message,true)}finally{busy=false}}
async function mixed(m){document.getElementById('work').hidden=true;const el=document.getElementById('mixed');el.hidden=false;
 el.innerHTML='<h2 style="font-size:16px;margin:0 0 6px">'+m.title+'</h2><p class="muted">One of these players is left-handed. Reading the shirts (takes a minute the first time)...</p>';
 let d;try{d=await j('/api/players?clip='+encodeURIComponent(m.clip))}catch(e){el.innerHTML+='<p class="err">'+e.message+'</p>';return}
 const col=k=>'<div><b>Shirt '+'AB'[k]+'</b><div class="thumbs">'+d.thumbs[k].map((_,i)=>'<img alt="player in shirt '+'AB'[k]+'" src="/thumb?clip='+encodeURIComponent(m.clip)+'&k='+k+'&i='+i+'">').join('')+'</div></div>';
 el.innerHTML='<h2 style="font-size:16px;margin:0 0 6px">'+m.title+'</h2><p>Which shirt is the <b>left-hander</b>? (Your answer is saved and used the next time the swings are rebuilt.)</p>'+col(0)+col(1)+
 '<div class="row"><button data-a="0">Shirt A is left-handed</button><button data-a="1">Shirt B is left-handed</button><button data-a="R">Both play right-handed</button><button data-a="skip">Not sure, later</button></div>';
 el.querySelectorAll('button[data-a]').forEach(b=>b.onclick=async()=>{await j('/api/players',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({clip:m.clip,answer:b.dataset.a})});load()})}
document.querySelectorAll('.big button').forEach(b=>b.onclick=()=>send(b.dataset.s));
document.getElementById('undo').onclick=undo;
document.getElementById('play').onclick=()=>{playing=!playing;document.getElementById('play').firstChild.textContent=playing?'Pause ':'Play '};
document.getElementById('speed').onclick=()=>{si=(si+1)%speeds.length;document.getElementById('speed').firstChild.textContent='Speed '+speeds[si]+'x ';if(meta)run()};
document.addEventListener('keydown',e=>{if(e.target.tagName==='TEXTAREA'||e.metaKey||e.ctrlKey)return;const k=e.key.toLowerCase();
 if(k==='f')send('forehand');else if(k==='b')send('backhand');else if(k==='x')send('skip');else if(k==='u')undo();
 else if(k===' '){e.preventDefault();document.getElementById('play').click()}else if(k==='s')document.getElementById('speed').click();
 else if(k>='1'&&k<='8'&&st){const t=st.shot_types[+k-1];shot=shot===t?'':t;chips()}});
load();
</script></body></html>"""


def make_handler(lab: Labeller):
    thumbs: dict = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):   # quiet
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):   # noqa: N802
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                if u.path == "/api/state":
                    return self._json(lab.state())
                if u.path in ("/api/meta", "/sprite", "/context"):
                    data, meta = lab.clip_sprite(q["key"])
                    if u.path == "/sprite":
                        return self._send(200, data, "image/jpeg")
                    if u.path == "/context":
                        return self._send(200, meta["context"], "image/jpeg")
                    return self._json({k: v for k, v in meta.items() if k != "context"})
                if u.path == "/api/players":
                    video, raw2, samples, centres, cluster, margin = lab.players(q["clip"])
                    thumbs[q["clip"]] = (player_thumbs(video, raw2, samples, cluster, margin), centres)
                    return self._json({"thumbs": {k: [None] * len(v) for k, v in thumbs[q["clip"]][0].items()}})
                if u.path == "/thumb":
                    return self._send(200, thumbs[q["clip"]][0][int(q["k"])][int(q["i"])], "image/jpeg")
            except Exception as exc:   # report it on the page; the server keeps going
                return self._send(500, str(exc).encode(), "text/plain")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):   # noqa: N802
            from proshape.players import save_answer

            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/label":
                    lab.label(body)
                elif self.path == "/api/undo":
                    lab.undo()
                elif self.path == "/api/players":
                    a = body.get("answer")
                    if a in ("0", "1", "R"):
                        centres = thumbs.get(body["clip"], (None, None))[1]
                        if centres is None:
                            centres = lab.players(body["clip"])[3]
                        save_answer(lab.out_dir, body["clip"], centres, None if a == "R" else int(a),
                                    "R" if a == "R" else None)
                    elif a == "skip":
                        lab.later.add(body["clip"])
                    else:
                        raise ValueError("answer 0, 1, R or skip")
                else:
                    return self._send(404, b"not found", "text/plain")
                return self._json({"ok": True})
            except Exception as exc:
                return self._send(400, str(exc).encode(), "text/plain")

    return H


def strokes_trained_on_labels() -> bool:
    from proshape.extract import OUT_DIR
    from proshape.strokes import load_model, model_path

    model = load_model(model_path(OUT_DIR))
    return bool(model and "label page" in (model.get("report") or {}).get("by_kind", {}))


def main() -> None:
    from proshape.extract import OUT_DIR, RAW_DIR
    from proshape.fetch import CLIP_DIR, local_file
    from proshape.manifest import MANIFEST_PATH, load as load_manifest

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=TARGET, help="how many swings this session")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    ap.add_argument("--manifest", default=str(MANIFEST_PATH))
    ap.add_argument("--template", action="store_true",
                    help="only the swings the template would use (check them before trusting the template)")
    a = ap.parse_args()
    summaries = json.loads((OUT_DIR / "swings.json").read_text())
    if a.score:
        result = score(summaries, read_records(labels_path(OUT_DIR)))
        (OUT_DIR / "stroke_label_score.json").write_text(json.dumps(result, indent=1))
        r, tp = result["random"], result["template"]
        if tp["labelled"]:
            print(f"Template swings labelled: {tp['labelled']}; forehand straight drive {tp['forehand_straight_drive']}, "
                  f"other forehand shot {tp['forehand_other_shot']}, forehand without a shot type "
                  f"{tp['forehand_no_shot_type']}, backhand {tp['backhand']}, skipped {tp['skipped']}.")
        if not r["labelled"]:
            print("No random-pick labels yet: python -m proshape.labelpage")
            return
        pct = lambda v: "n/a" if v is None else f"{v:.0%}"   # noqa: E731
        print(f"{r['labelled']} random swings labelled; the current calls agree with you on {pct(r['agree_when_called'])} "
              f"of the {r['called']} they call (forehands {pct(r['forehand_right'])}, backhands "
              f"{pct(r['backhand_right'])}); {pct(r['unknown_share'])} left unknown.")
        if strokes_trained_on_labels():
            print("The classifier was trained with your labels, so this flatters it: see the label page rows of "
                  "stroke_report.md (leave-one-out) for the fair number.")
        return
    clips = {c.id: c for c in load_manifest(a.manifest)}
    lab = Labeller(OUT_DIR, summaries, clips, RAW_DIR, lambda c: local_file(c, CLIP_DIR), a.n, template=a.template)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(lab))
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Label page: {url}  ({len(lab.q)} swings queued; Ctrl+C to stop). Labels: {lab.path}", flush=True)
    if not a.no_open:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
