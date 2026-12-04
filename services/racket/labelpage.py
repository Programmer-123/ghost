"""Click the racket's named points on a page in your browser, served from this computer only. Owner: aryan.

    python -m racket.labelpage --session 2026-12-03-pilot            # opens http://127.0.0.1:8770
    python -m racket.labelpage --session 2026-12-03-pilot --score    # compare a detector with your clicks
    python -m racket.labelpage --session 2026-12-05-racket --score --colour 230,250,40    # say the tape's colour

About 12 hits spread over the session, 4 frames each (20, 10 and 5 frames before contact, then contact),
enlarged around the racket hand, plus 2 frames shown a second time to measure how repeatable a click is.
Click the points in the order the page asks (a small diagram shows which one is next). Keys: x can't see it,
u undo, n next frame (the rest of this frame's points count as unseen). An optional comment box keeps a note
per frame. Every click is saved at once to data/processed/frontier/racket/labels/<session>.jsonl (git-ignored,
never committed), so closing the tab or reloading loses nothing. The page says how many frames are left and
ends with "Done, thank you".

Frames are cut from the session's phone clips (data/raw/sessions/<session>/phone/) as you go and never saved.
The crop is centred on the racket wrist that the measuring code found at contact (its overlays). --score runs
the tape detector on every clicked frame (and, with --detector PATH, any other detector's points in the same
jsonl format) and prints how far it lands from your clicks, plus your own click repeatability (a lower bound, with
a 95% interval). The tape's colour is --colour R,G,B (0 to 255) when given, else learned for each hit from the
pixels you clicked on the other hits' tape points (never its own), else the documented default pure green
51,255,64; the output says which.
"""

from __future__ import annotations

import argparse
import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from racket import io, render, tape

CLICK_ORDER = ("butt", "throat", "hoop_left", "tip", "hoop_right")
FRAME_OFFSETS = (-20, -10, -5, 0)
N_HITS = 12
REPEATS = 2  # frames shown twice, to measure click repeatability
CROP_PX = 400  # side of the crop around the racket hand, in video pixels
VIEW_PX = 640  # side of the enlarged crop on the page
PORT = 8770
NEAR_PX = 10.0  # a detector point within this of the click counts as found
BREAK_EVEN_PX = 2.0  # PREDICTED (MOCK swings): with bare-frame clicks this good or better, tape buys little
MIN_CHROMA = 0.2  # a learned tape colour less vivid than this (max minus min of red, green, blue) is doubtful


class LabelError(ValueError):
    """A request the label page cannot carry out."""


@dataclass(frozen=True)
class Task:
    key: str
    hit_id: str
    offset: int
    frame: int
    clip: str
    centre: tuple[float, float]
    title: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def spread(items: list, n: int) -> list:
    """n items evenly spread over the list (all of them when there are fewer)."""
    if len(items) <= n:
        return list(items)
    idx = np.unique(np.round(np.linspace(0, len(items) - 1, n)).astype(int))
    return [items[i] for i in idx]


def make_tasks(hits: list[dict], n_hits: int = N_HITS, repeats: int = REPEATS) -> list[Task]:
    """The frames to click: 4 per hit, in time order, then a few repeats."""
    tasks = []
    for h in spread(hits, n_hits):
        centre = tuple(h["hand_px"]) if h.get("hand_px") else (960.0, 540.0)
        for off in FRAME_OFFSETS:
            when = "contact" if off == 0 else f"{-off} frames before contact"
            tasks.append(Task(key=f"{h['hit_id']}@{off}", hit_id=h["hit_id"], offset=off,
                              frame=int(h["contact_frame"]) + off, clip=h["clip"], centre=centre,
                              title=f"{h['hit_id']}, {when}"))
    picks = spread(tasks, repeats + 2)[1:-1] if repeats and len(tasks) > 2 else []
    for t in picks[:repeats]:
        tasks.append(Task(key=f"{t.key}#repeat", hit_id=t.hit_id, offset=t.offset, frame=t.frame, clip=t.clip,
                          centre=t.centre, title=f"{t.title} (shown again to check repeatability)"))
    return tasks


class RealFrames:
    """Frames cut from the session's clips as they are needed. Nothing is saved."""

    def __init__(self, session: str, hand: str = "right"):
        self.session = session
        self.hits = io.real_hits(session, hand)

    def image(self, task: Task) -> np.ndarray:
        return io.read_frame(io.video_path(self.session, task.clip), task.frame)


class MadeUpFrames:
    """MOCK frames for tests: a stick racket drawn through known points, moving from frame to frame."""

    def __init__(self, n_hits: int = 3, size: tuple[int, int] = (720, 1280)):
        self.size = size
        self.hits = [{"hit_id": f"mock-{i:03d}", "clip": "mock.mov", "contact_frame": 100 + 50 * i,
                      "hand_px": [640.0, 360.0]} for i in range(n_hits)]

    def points(self, task: Task) -> dict[str, tuple[float, float]]:
        a = np.radians(-60.0 + 3.0 * task.offset)
        d = np.array([np.cos(a), np.sin(a)])
        side = np.array([-d[1], d[0]])
        base = np.array([600.0, 380.0])
        return {"butt": tuple(base), "throat": tuple(base + 60 * d), "tip": tuple(base + 150 * d),
                "hoop_left": tuple(base + 105 * d - 28 * side), "hoop_right": tuple(base + 105 * d + 28 * side)}

    def image(self, task: Task) -> np.ndarray:
        return render.stick_racket(self.points(task), self.size, seed=task.frame)


def crop(image: np.ndarray, centre: tuple[float, float], side: int = CROP_PX) -> tuple[np.ndarray, tuple[int, int]]:
    """A side x side crop centred on `centre` (padded with black at the frame's edges) and its top-left corner."""
    h, w = image.shape[:2]
    x0, y0 = int(round(centre[0] - side / 2)), int(round(centre[1] - side / 2))
    out = np.zeros((side, side, 3))
    xs, ys = max(x0, 0), max(y0, 0)
    xe, ye = min(x0 + side, w), min(y0 + side, h)
    if xe > xs and ye > ys:
        out[ys - y0:ye - y0, xs - x0:xe - x0] = image[ys:ye, xs:xe, :3]
    return out, (x0, y0)


def replay(records: list[dict]) -> dict[str, list[dict]]:
    """Each frame's clicks in order, after undos: key -> [{name, xy}]. An undo removes the latest click."""
    stack: list[tuple[str, dict]] = []
    for r in records:
        kind = r.get("kind")
        if kind == "click":
            stack.append((r["key"], {"name": r["name"], "xy": r.get("xy")}))
        elif kind == "undo" and stack:
            stack.pop()
    out: dict[str, list[dict]] = {}
    for key, c in stack:
        out.setdefault(key, []).append(c)
    return out


def latest_clicks(records: list[dict]) -> dict[str, dict[int, dict[str, list | None]]]:
    """hit_id -> frame offset -> {point name: [x, y] full-frame pixels, or None for "can't see it"}.
    Repeat frames are left out (they only measure repeatability)."""
    by_key = replay(records)
    meta = {r["key"]: r for r in records if r.get("kind") == "click"}
    out: dict[str, dict[int, dict]] = {}
    for key, clicks in by_key.items():
        if key.endswith("#repeat"):
            continue
        m = meta[key]
        out.setdefault(m["hit_id"], {})[int(m["offset"])] = {c["name"]: c["xy"] for c in clicks}
    return out


class Labeller:
    """The page's state: which frame is next, which point is next, and the file every click goes to."""

    def __init__(self, session: str, source, path: Path, n_hits: int = N_HITS):
        self.session, self.source, self.path = session, source, Path(path)
        self.tasks = make_tasks(source.hits, n_hits)
        self.by_key = {t.key: t for t in self.tasks}
        self.lock = threading.Lock()

    def _clicks(self) -> dict[str, list[dict]]:
        return replay(io.read_records(self.path))

    def _comments(self) -> dict[str, str]:
        return {r["key"]: r.get("text", "") for r in io.read_records(self.path) if r.get("kind") == "comment"}

    def current(self, clicks: dict[str, list[dict]]) -> Task | None:
        for t in self.tasks:
            if len(clicks.get(t.key, [])) < len(CLICK_ORDER):
                return t
        return None

    def state(self) -> dict:
        with self.lock:
            clicks = self._clicks()
            task = self.current(clicks)
            done = sum(len(clicks.get(t.key, [])) >= len(CLICK_ORDER) for t in self.tasks)
            out = {"session": self.session, "done": done, "total": len(self.tasks), "order": list(CLICK_ORDER),
                   "view": VIEW_PX, "crop": CROP_PX, "task": None}
            if task is None:
                return out
            mine = clicks.get(task.key, [])
            x0, y0 = self.corner(task)
            out["task"] = {"key": task.key, "title": task.title, "offset": task.offset,
                           "next_point": CLICK_ORDER[len(mine)],
                           "clicked": [{"name": c["name"], "xy": None if c["xy"] is None else
                                        [c["xy"][0] - x0, c["xy"][1] - y0]} for c in mine],
                           "comment": self._comments().get(task.key, "")}
            return out

    def corner(self, task: Task) -> tuple[int, int]:
        return int(round(task.centre[0] - CROP_PX / 2)), int(round(task.centre[1] - CROP_PX / 2))

    def frame_png(self, key: str) -> bytes:
        task = self._task(key)
        img, _ = crop(self.source.image(task), task.centre)
        return io.encode_png(img)

    def _task(self, key: str) -> Task:
        if key not in self.by_key:
            raise LabelError(f"no frame called {key!r} in this session's list")
        return self.by_key[key]

    def click(self, key: str, xy_crop: list | None) -> None:
        """Save the next point of this frame: xy in crop pixels, or None for "can't see it"."""
        with self.lock:
            task = self._task(key)
            clicks = self._clicks()
            have = clicks.get(key, [])
            if self.current(clicks) is not task or len(have) >= len(CLICK_ORDER):
                raise LabelError("that frame is not the one waiting for clicks; reload the page")
            xy = None
            if xy_crop is not None:
                x, y = float(xy_crop[0]), float(xy_crop[1])
                if not (0.0 <= x <= CROP_PX and 0.0 <= y <= CROP_PX):
                    raise LabelError("the click fell outside the picture")
                x0, y0 = self.corner(task)
                xy = [x0 + x, y0 + y]
            io.append_record(self.path, {"kind": "click", "session": self.session, "key": key, "hit_id": task.hit_id,
                                         "offset": task.offset, "frame": task.frame, "clip": task.clip,
                                         "name": CLICK_ORDER[len(have)], "xy": xy, "utc": _now()})

    def next_frame(self, key: str) -> None:
        """The rest of this frame's points count as unseen."""
        while True:
            with self.lock:
                have = len(self._clicks().get(key, []))
            if have >= len(CLICK_ORDER):
                return
            self.click(key, None)

    def undo(self) -> None:
        with self.lock:
            if not any(self._clicks().values()):
                raise LabelError("there is nothing to undo")
            io.append_record(self.path, {"kind": "undo", "session": self.session, "utc": _now()})

    def comment(self, key: str, text: str) -> None:
        with self.lock:
            self._task(key)
            io.append_record(self.path, {"kind": "comment", "session": self.session, "key": key,
                                         "text": str(text)[:2000], "utc": _now()})


# ---- --score ------------------------------------------------------------------------------------------------

def score(records: list[dict], detections: dict[str, dict[int, dict[str, list | None]]]) -> dict:
    """How far a detector's points land from the clicks, per point name, and the clicks' own repeatability."""
    clicks = latest_clicks(records)
    per: dict[str, dict] = {}
    for hit, frames in clicks.items():
        for off, pts in frames.items():
            det = detections.get(hit, {}).get(off, {})
            for name, xy in pts.items():
                row = per.setdefault(name, {"clicked": 0, "cant_see": 0, "detected": 0, "dist": []})
                if xy is None:
                    row["cant_see"] += 1
                    continue
                row["clicked"] += 1
                d = det.get(name)
                if d is not None:
                    dist = float(np.hypot(d[0] - xy[0], d[1] - xy[1]))
                    row["dist"].append(dist)
                    row["detected"] += dist <= NEAR_PX
    rep = []
    by_key = replay(records)
    for key, again in by_key.items():
        if not key.endswith("#repeat"):
            continue
        first = {c["name"]: c["xy"] for c in by_key.get(key[:-len("#repeat")], [])}
        for c in again:
            a = first.get(c["name"])
            if a is not None and c["xy"] is not None:
                rep.append(float(np.hypot(a[0] - c["xy"][0], a[1] - c["xy"][1])))
    out = {"label": "clicks on real frames; MOCK when the frames are made up", "report_only": True,
           "points": {k: {"clicked": v["clicked"], "cant_see": v["cant_see"], "found_within_px": NEAR_PX,
                          "found": v["detected"], "median_dist_px": float(np.median(v["dist"])) if v["dist"] else None}
                      for k, v in per.items()},
           "repeat_pairs": len(rep), "repeat_median_px": float(np.median(rep)) if rep else None}
    out.update(click_sd(rep))
    out["break_even_bare_px"] = BREAK_EVEN_PX
    out["tape_buys_little"] = None if out["click_sd_px"] is None else bool(out["click_sd_px"] <= BREAK_EVEN_PX)
    return out


def click_sd(gaps: list[float]) -> dict:
    """One click's sd (per axis) from the distances between repeated clicks, with a 95% interval.

    Each axis of a click carries noise s, so a repeat pair's difference has 2 s^2 per axis and the sum of n squared
    distances over 2 s^2 is chi-square with 2n degrees of freedom. A lower bound on the click error: repeats see
    only its random part, not a habit of clicking beside the point."""
    if not gaps:
        return {"click_sd_px": None, "click_sd_interval_px": None, "click_sd_is_lower_bound": True}
    from scipy.stats import chi2

    n, ss = len(gaps), float(np.sum(np.square(gaps)))
    lo, hi = (float(np.sqrt(ss / (2.0 * chi2.ppf(q, 2 * n)))) for q in (0.975, 0.025))
    return {"click_sd_px": float(np.sqrt(ss / (4.0 * n))), "click_sd_interval_px": [lo, hi],
            "click_sd_is_lower_bound": True}


def parse_colour(text: str) -> np.ndarray:
    """--colour R,G,B (each 0 to 255) as red, green, blue in 0..1, the frames' scale."""
    try:
        vals = np.array([float(p) for p in str(text).split(",")])
    except ValueError:
        vals = np.array([])
    if vals.shape != (3,) or not np.all(np.isfinite(vals)) or np.any(vals < 0) or np.any(vals > 255):
        raise LabelError(f"--colour needs three numbers from 0 to 255 as R,G,B (for example 51,255,64); got {text!r}")
    return vals / 255.0


def rgb255(rgb: np.ndarray) -> str:
    """A 0..1 colour as "R,G,B" in 0 to 255."""
    return ",".join(str(int(round(255.0 * float(c)))) for c in rgb)


def colour_samples(records: list[dict], source, radius: int = 2) -> dict[str, list[np.ndarray]]:
    """hit_id -> at each clicked tape point of that hit, the most vivid pixel (largest max minus min of red, green,
    blue) within `radius` px of the click."""
    tasks = {t.key: t for t in make_tasks(source.hits)}
    out: dict[str, list[np.ndarray]] = {}
    for hit, frames in latest_clicks(records).items():
        for off, pts in frames.items():
            task = tasks.get(f"{hit}@{off}")
            names = [n for n in render_names() if pts.get(n) is not None]
            if task is None or not names:
                continue
            image = np.asarray(source.image(task), float)
            h, w = image.shape[:2]
            for n in names:
                x, y = int(round(pts[n][0])), int(round(pts[n][1]))
                x0, x1, y0, y1 = max(x - radius, 0), min(x + radius + 1, w), max(y - radius, 0), min(y + radius + 1, h)
                if x1 <= x0 or y1 <= y0:
                    continue
                patch = image[y0:y1, x0:x1, :3].reshape(-1, 3)
                out.setdefault(hit, []).append(patch[int(np.argmax(patch.max(axis=1) - patch.min(axis=1)))])
    return out


def choose_colours(colour: np.ndarray | None, records: list[dict], source) -> tuple[np.ndarray, dict, str]:
    """The tape colour for --score: (the fallback colour, a colour per hit, where they came from).

    --colour when given. Else each hit gets the median colour of the clicked tape points of the OTHER hits, so no
    hit is scored with a colour learned from its own clicks. A hit with no other hit's tape clicks, or no clicks
    at all, falls back to the documented default pure green (render.TAPE_RGB)."""
    default = render.TAPE_RGB.copy()
    if colour is not None:
        c = np.asarray(colour, float)
        return c, {}, f"{rgb255(c)}, from --colour"
    samples = colour_samples(records, source)
    hits = list(latest_clicks(records))
    per_hit = {}
    for hit in hits:
        others = [x for h, xs in samples.items() if h != hit for x in xs]
        if others:
            per_hit[hit] = np.median(np.array(others), axis=0)
    if not per_hit:
        why = ("no tape point was clicked" if not samples else
               "only one hit has tape clicks, and a hit is never scored with a colour learned from its own clicks")
        return default, {}, (f"{rgb255(default)}, the documented default pure green (ASSUMED): no --colour was given "
                             f"and {why}")
    every = np.median(np.array([x for xs in samples.values() for x in xs]), axis=0)
    how = (f"learned for each hit from the other hits' clicked tape points, leaving that hit out ("
           f"{sum(len(xs) for xs in samples.values())} points over {len(samples)} hits, {rgb255(every)} all together; "
           f"{tape.LABEL})")
    left = [h for h in hits if h not in per_hit]
    if left:
        how += f"; {len(left)} hit(s) with no other hit's tape clicks use the default pure green {rgb255(default)}"
    if float(every.max() - every.min()) < MIN_CHROMA:
        how += "; it does not look like bright tape, so these frames may have none"
    return default, per_hit, how


def tape_detections(records: list[dict], source, colour: np.ndarray = render.TAPE_RGB,
                    per_hit: dict[str, np.ndarray] | None = None) -> dict:
    """Run the tape detector on each clicked frame, predicting each marker at its click (search 25 px), with the
    hit's own colour from `per_hit` where it has one, else `colour`."""
    out: dict[str, dict[int, dict]] = {}
    tasks = {t.key: t for t in make_tasks(source.hits)}
    for hit, frames in latest_clicks(records).items():
        for off, pts in frames.items():
            task = tasks.get(f"{hit}@{off}")
            names = [n for n in render_names() if pts.get(n) is not None]
            if task is None or not names:
                continue
            image = source.image(task)
            xy, _, seen = tape.detect(image, (per_hit or {}).get(hit, colour), np.array([pts[n] for n in names]))
            out.setdefault(hit, {})[off] = {n: (xy[i].tolist() if seen[i] else None) for i, n in enumerate(names)}
    return out


def render_names() -> tuple[str, ...]:
    """The points that carry tape by default (racket.model.TAPE_PLACES)."""
    from racket.model import TAPE_PLACES

    return TAPE_PLACES


def read_detections(path: Path) -> dict:
    """Another detector's points: jsonl lines {"hit_id", "offset", "name", "xy": [x, y] or null}."""
    out: dict[str, dict[int, dict]] = {}
    for r in io.read_records(path):
        try:
            out.setdefault(str(r["hit_id"]), {}).setdefault(int(r["offset"]), {})[str(r["name"])] = r.get("xy")
        except (KeyError, TypeError, ValueError):
            continue
    return out


# ---- the page -----------------------------------------------------------------------------------------------

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Racket points</title><style>
:root{--bg:#121417;--panel:#1c1f24;--line:#2c3138;--text:#e9ecef;--muted:#9aa3ad;--orange:#FF8A3D;--cyan:#5BE7F0}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 -apple-system,system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:16px}header{display:flex;justify-content:space-between;align-items:baseline;
gap:12px;flex-wrap:wrap}h1{font-size:18px;margin:0}.muted{color:var(--muted)}
.bar{height:6px;background:var(--line);border-radius:3px;margin:10px 0 16px}
.bar>i{display:block;height:100%;background:var(--orange);border-radius:3px;width:0}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:16px}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}
canvas{width:100%;max-width:640px;aspect-ratio:1;display:block;margin:0 auto;background:#000;border-radius:6px;
cursor:crosshair}
button{font:inherit;color:var(--text);background:#262a31;border:1px solid var(--line);border-radius:8px;padding:10px;
cursor:pointer}
button:hover{border-color:var(--muted)}button:focus-visible{outline:2px solid var(--cyan);outline-offset:2px}
.next{font-size:20px;font-weight:600;margin:6px 0 10px}.next b{color:var(--cyan)}
textarea{width:100%;min-height:56px;background:#0f1114;color:var(--text);border:1px solid var(--line);border-radius:8px;
padding:8px;font:inherit}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:8px}
kbd{background:#2a2f37;border-radius:4px;padding:1px 5px;font-size:12px}.err{color:#ff8f8f}
.done{font-size:20px;padding:48px;text-align:center}svg{display:block;margin:0 auto}
</style></head><body><main>
<header><h1>Click the racket's points</h1><span class="muted" id="count">loading</span></header>
<div class="bar"><i id="prog"></i></div>
<section id="work" class="grid" hidden>
 <div class="panel"><canvas id="cv" width="640" height="640" aria-label="the frame around the racket hand"></canvas>
  <div class="muted" id="title"></div></div>
 <div class="panel"><div class="next" id="next" role="status"></div>
  <svg id="dia" width="200" height="230" viewBox="0 0 200 230" aria-label="where the next point is on the racket"></svg>
  <div class="row"><button id="cant" type="button">Can't see it <kbd>x</kbd></button>
   <button id="undo" type="button">Undo <kbd>u</kbd></button>
   <button id="skip" type="button">Next frame <kbd>n</kbd></button></div>
  <div class="row"><label for="cm" class="muted">Comment on this frame (optional)</label></div>
  <textarea id="cm" placeholder="e.g. racket blurred, hand covers the throat"></textarea>
  <div class="row"><span id="msg" class="muted" role="status"></span></div></div>
</section><section id="fin" class="panel done" hidden>Done, thank you. You can close this tab and stop the server
with Ctrl+C.</section>
</main><script>
const POS={butt:[100,220],throat:[100,130],hoop_left:[52,70],tip:[100,10],hoop_right:[148,70]};
let st=null,img=null,busy=false;const cv=document.getElementById('cv'),cx=cv.getContext('2d');
async function j(u,o){const r=await fetch(u,o);if(!r.ok)throw new Error(await r.text());return r.json()}
function say(t,bad){const m=document.getElementById('msg');m.textContent=t;m.className=bad?'err':'muted'}
function nice(n){return n.replace('_',' ')}
function dia(next,done){
 let s='<ellipse cx="100" cy="70" rx="48" ry="62" fill="none" stroke="#9aa3ad" stroke-width="3"/>'+
 '<line x1="100" y1="132" x2="100" y2="220" stroke="#9aa3ad" stroke-width="6"/>';
 for(const [n,p] of Object.entries(POS)){const c=n===next?'#5BE7F0':done.includes(n)?'#FF8A3D':'#555';
 s+='<circle cx="'+p[0]+'" cy="'+p[1]+'" r="'+(n===next?9:6)+'" fill="'+c+'"/>'}
 document.getElementById('dia').innerHTML=s}
function draw(){if(!img)return;cx.drawImage(img,0,0,640,640);const k=640/st.crop;cx.font='14px system-ui';
 for(const c of st.task.clicked){if(!c.xy)continue;cx.fillStyle='#FF8A3D';cx.beginPath();
 cx.arc(c.xy[0]*k,c.xy[1]*k,5,0,7);cx.fill();cx.fillText(nice(c.name),c.xy[0]*k+8,c.xy[1]*k-8)}}
async function load(){st=await j('/api/state');const left=st.total-st.done;
 document.getElementById('count').textContent=left+' of '+st.total+' frames left';
 document.getElementById('prog').style.width=(100*st.done/Math.max(1,st.total))+'%';
 if(!st.task){document.getElementById('work').hidden=true;document.getElementById('fin').hidden=false;return}
 document.getElementById('work').hidden=false;document.getElementById('fin').hidden=true;const t=st.task;
 document.getElementById('title').textContent=t.title;
 document.getElementById('next').innerHTML='Click the <b>'+nice(t.next_point)+'</b>';
 dia(t.next_point,t.clicked.map(c=>c.name));const cm=document.getElementById('cm');
 if(cm.dataset.key!==t.key){cm.value=t.comment;cm.dataset.key=t.key}
 if(!img||img.dataset.key!==t.key){img=new Image();img.dataset.key=t.key;img.onload=draw;
 img.onerror=()=>say('could not cut this frame (press n to skip it)',true);
 img.src='/frame?key='+encodeURIComponent(t.key)}
 else draw()}
async function post(u,b){if(busy||!st||!st.task)return;busy=true;try{await j(u,{method:'POST',
 headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});say('');await load()}catch(e){say(e.message,true)}
 finally{busy=false}}
cv.addEventListener('click',e=>{if(!st||!st.task)return;const r=cv.getBoundingClientRect(),k=st.crop/r.width;
 post('/api/click',{key:st.task.key,xy:[(e.clientX-r.left)*k,(e.clientY-r.top)*k]})});
document.getElementById('cant').onclick=()=>st&&st.task&&post('/api/click',{key:st.task.key,xy:null});
document.getElementById('skip').onclick=()=>st&&st.task&&post('/api/next',{key:st.task.key});
document.getElementById('undo').onclick=async()=>{if(busy)return;busy=true;try{await j('/api/undo',{method:'POST'});
 say('');await load()}catch(e){say(e.message,true)}finally{busy=false}};
document.getElementById('cm').addEventListener('change',e=>{if(st&&st.task)fetch('/api/comment',{method:'POST',
 headers:{'Content-Type':'application/json'},body:JSON.stringify({key:st.task.key,text:e.target.value})})
 .then(()=>say('comment saved')).catch(()=>say('the comment was not saved',true))});
document.addEventListener('keydown',e=>{if(e.target.tagName==='TEXTAREA'||e.metaKey||e.ctrlKey)return;
 const k=e.key.toLowerCase();if(k==='x')document.getElementById('cant').click();
 else if(k==='u')document.getElementById('undo').click();else if(k==='n')document.getElementById('skip').click()});
load().catch(e=>say(e.message,true));
</script></body></html>"""


def make_handler(lab: Labeller):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: object, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                if u.path == "/api/state":
                    return self._json(lab.state())
                if u.path == "/frame":
                    return self._send(200, lab.frame_png(q.get("key", "")), "image/png")
            except Exception as exc:  # shown on the page; the server keeps going
                return self._send(500, str(exc).encode(), "text/plain")
            self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/click":
                    lab.click(str(body.get("key", "")), body.get("xy"))
                elif self.path == "/api/next":
                    lab.next_frame(str(body.get("key", "")))
                elif self.path == "/api/undo":
                    lab.undo()
                elif self.path == "/api/comment":
                    lab.comment(str(body.get("key", "")), str(body.get("text", "")))
                else:
                    return self._send(404, b"not found", "text/plain")
                return self._json({"ok": True})
            except Exception as exc:
                return self._send(400, str(exc).encode(), "text/plain")

    return H


def serve(lab: Labeller, port: int = PORT) -> ThreadingHTTPServer:
    """The page's server, on this computer only (127.0.0.1). Port 0 picks a free port."""
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(lab))


def self_check(folder: Path) -> dict[str, bool]:
    """Bar R11 on made-up frames: the page builds, each click is saved at once, a reload loses nothing,
    the page finishes, and --score runs. Uses an HTTP server on a free local port for the round trip."""
    from urllib.request import Request, urlopen

    path = Path(folder) / "labels" / "mock-session.jsonl"
    source = MadeUpFrames(n_hits=2)
    lab = Labeller("mock-session", source, path, n_hits=2)
    out = {"page builds": False, "click saved at once": False, "reload keeps work": False, "finishes": False,
           "score runs": False}
    server = serve(lab, 0)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(route: str, body: dict) -> None:
        req = Request(base + route, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        urlopen(req, timeout=10).read()

    try:
        page = urlopen(base + "/", timeout=10).read().decode()
        st = json.loads(urlopen(base + "/api/state", timeout=10).read())
        png = urlopen(base + "/frame?key=" + st["task"]["key"], timeout=10).read()
        out["page builds"] = "Click the racket" in page and png[:4] == b"\x89PNG" and st["total"] == 10
        task = lab.by_key[st["task"]["key"]]
        x0, y0 = lab.corner(task)
        truth = source.points(task)
        saved = []
        for name in CLICK_ORDER[:3]:
            post("/api/click", {"key": task.key, "xy": [truth[name][0] - x0, truth[name][1] - y0]})
            saved.append(len(io.read_records(path)))
        out["click saved at once"] = saved == [1, 2, 3]
        again = Labeller("mock-session", source, path, n_hits=2).state()  # a reload: a fresh server, same file
        out["reload keeps work"] = (again["task"]["key"] == task.key and again["task"]["next_point"] == CLICK_ORDER[3]
                                    and len(again["task"]["clicked"]) == 3)
        post("/api/undo", {})
        post("/api/comment", {"key": task.key, "text": "made-up frame"})
        for t in lab.tasks:
            post("/api/next", {"key": t.key})
        out["finishes"] = lab.state()["task"] is None
        result = score(io.read_records(path), tape_detections(io.read_records(path), source))
        out["score runs"] = isinstance(result, dict) and "points" in result
    finally:
        server.shutdown()
        server.server_close()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="the session folder's name, e.g. 2026-12-03-pilot")
    ap.add_argument("--score", action="store_true", help="compare a detector with the clicks")
    ap.add_argument("--detector", type=Path, default=None, help="another detector's points (jsonl) for --score")
    ap.add_argument("--colour", default=None, metavar="R,G,B",
                    help="the tape's colour for --score, each 0 to 255 (default: learned from your clicks on the tape "
                         "points, else pure green 51,255,64)")
    ap.add_argument("--hand", default="right", help="the racket hand (right or left)")
    ap.add_argument("--hits", type=int, default=N_HITS, help="how many hits to click")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    a = ap.parse_args(argv)
    try:
        colour = parse_colour(a.colour) if a.colour else None
    except LabelError as exc:
        print(f"Cannot start: {exc}")
        return 2
    path = io.labels_path(a.session)
    try:
        source = RealFrames(a.session, a.hand)
    except io.RacketIOError as exc:
        print(f"Cannot start: {exc}")
        return 2
    if a.score:
        records = io.read_records(path)
        if not records:
            print(f"No clicks yet in {path}: run python -m racket.labelpage --session {a.session}")
            return 0
        if a.detector:
            dets = read_detections(a.detector)
        else:
            rgb, per_hit, how = choose_colours(colour, records, source)
            print(f"Tape colour: {how}.")
            dets = tape_detections(records, source, rgb, per_hit)
        result = score(records, dets)
        if not a.detector:
            result["tape_colour_source"], result["tape_colour_rgb255_fallback"] = how, rgb255(rgb)
            result["tape_colour_rgb255_by_hit"] = {h: rgb255(c) for h, c in per_hit.items()}
        io.write_json(io.OUT_DIR / f"label_score_{a.session}.json", result)
        print(f"Label: {result['label']}. Report only.")
        print(f"Detector against your clicks ({'file ' + str(a.detector) if a.detector else 'tape detector'}):")
        for name, r in result["points"].items():
            med = "n/a" if r["median_dist_px"] is None else f"{r['median_dist_px']:.1f} px"
            print(f"  {name:<11s} clicked {r['clicked']:>3d}, can't see {r['cant_see']:>3d}, found within "
                  f"{NEAR_PX:g} px {r['found']:>3d}, median distance {med}")
        if result["click_sd_px"] is not None:
            lo, hi = result["click_sd_interval_px"]
            print(f"Your click repeatability: {result['repeat_pairs']} repeated points, median "
                  f"{result['repeat_median_px']:.1f} px apart, so one click is good to about "
                  f"{result['click_sd_px']:.1f} px (95% interval {lo:.1f} to {hi:.1f} px). This is a lower bound: "
                  "repeats see only the random part of a click, not a habit of clicking beside the point.")
            side = "at or below" if result["tape_buys_little"] else "above"
            verdict = ("tape may buy little, but the true click error can be larger" if result["tape_buys_little"]
                       else "tape would help")
            print(f"On frames without tape, that is {side} the break-even of about {BREAK_EVEN_PX:g} px (PREDICTED "
                  f"from MOCK swings): {verdict}.")
            if lo <= BREAK_EVEN_PX <= hi:
                print(f"The interval straddles {BREAK_EVEN_PX:g} px, so this is not settled: click more repeats.")
        return 0
    lab = Labeller(a.session, source, path, a.hits)
    server = serve(lab, a.port)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Label page: {url}  ({len(lab.tasks)} frames; Ctrl+C to stop). Clicks are saved to {path}", flush=True)
    if not a.no_open:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
