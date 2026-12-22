"""The court click page: `python -m rallytrack click <clip> --by NAME [--frame N]` (SPEC 4.1). Owner: aryan.

A person clicks, on one still frame of the session's own clip, every named court point in view, at least 12 extra
points along the far-half lines (2 on the far baseline, 2 on the far service line, 2 on each sideline beyond the
net) and, if they like, the net tape (both ends and the centre strap). The page solves the camera after every
click (camera.solve, the solve `run` and `validate --real` use) and shows each click's residual, the map's SD at
SPEC 2's 7 places (the far-end number before any ball is tracked) and SPEC 4.1's warnings, all before Save.

Save writes court_clicks.yaml beside the clip by exclusive create (handfiles.py): an existing file is backed up and
replaced only when asked, and the new file is read back through io.read_clicks. clicked_by is the person named by
--by; a machine never fills these clicks, and the page never suggests one.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import numpy as np

from . import camera as cm
from . import core
from . import court as ct
from . import handfiles as hf
from . import io as rio
from . import pageserve as ps
from .core import InputError

FAR_LINES = tuple(cm.DESIGN_LINE_CLICKS)  # SPEC 4.1's far-half lines, 2 clicks each
LINE_CLICKS_EACH = 2
LINE_CLICKS_MIN = 12
TAPE_NAMES = ("the tape's left end", "the centre strap", "the tape's right end")
TAPE_WARN_PX = 3.0  # SPEC 4.1: tape clicks should sit within 3 px of the predicted tape (REPORT)
POINT_WORDS = {"far": "far", "near": "near", "base": "baseline", "service": "service line", "dbl": "doubles sideline",
               "sgl": "singles sideline", "centre": "centre mark", "T": "centre line (the T)", "L": "left",
               "R": "right"}


def point_words(name: str) -> str:
    """far_base_dbl_L -> 'far baseline, doubles sideline, left' (left and right as the camera looks up the court)."""
    return ", ".join(POINT_WORDS.get(p, p) for p in name.split("_"))


def _polyline(cam: cm.Camera, X: np.ndarray, w: int, h: int) -> list[list[float]]:
    uv = cam.project(X)
    ok = np.all(np.isfinite(uv), axis=1) & (uv[:, 0] > -w) & (uv[:, 0] < 2 * w) & (uv[:, 1] > -h) & (uv[:, 1] < 2 * h)
    return [[float(a), float(b)] for a, b in uv[ok]]


def tape_curve(cam: cm.Camera, n: int = 200) -> np.ndarray:
    """The net tape's top edge in pixels, post to post (court.net_top), for the tape check and the overlay."""
    x = np.linspace(-ct.POST_X_M, ct.POST_X_M, n)
    return cam.project(np.c_[x, np.full(n, ct.NET_Y_M), ct.net_top(x)])


def tape_check(cam: cm.Camera, tape: list[np.ndarray]) -> list[float]:
    """Each tape click's distance (px) to the predicted tape top: a check of heights, never in the solve."""
    c = tape_curve(cam)
    c = c[np.all(np.isfinite(c), axis=1)]
    if not len(c):
        return [math.nan for _ in tape]
    return [float(np.min(np.hypot(c[:, 0] - q[0], c[:, 1] - q[1]))) for q in tape]


def spec_warnings(cmap: cm.CourtMap | None, clicks: cm.Clicks, tape_px: list[float]) -> list[str]:
    """SPEC 4.1's warnings, in plain words, for the page and the saved file's reader alike."""
    out = []
    if clicks.n_points < cm.MEASURED_POINTS:
        out.append(f"{clicks.n_points} named points: SPEC 4.1 needs {cm.MEASURED_POINTS} for the click SD to come "
                   f"from the residuals; with fewer it is ASSUMED {cm.CLICK_SD_PX} px")
    short = [f"{n} ({len(clicks.lines.get(n, []))} of {LINE_CLICKS_EACH})" for n in FAR_LINES
             if len(clicks.lines.get(n, [])) < LINE_CLICKS_EACH]
    if short or clicks.n_line_clicks < LINE_CLICKS_MIN:
        out.append(f"{clicks.n_line_clicks} far-half line clicks: SPEC 4.1 asks for at least {LINE_CLICKS_MIN}, "
                   f"{LINE_CLICKS_EACH} on each far-half line (they cut the far-end map SD by about a third)"
                   + (f"; short: {', '.join(short)}" if short else ""))
    if cmap is None:
        return out
    out += cmap.warnings
    for name, e in zip(clicks.points, np.hypot(cmap.resid_px[:, 0], cmap.resid_px[:, 1])):
        if e > cm.RESID_WARN_PX:
            out.append(f"{name}: residual {e:.1f} px (over {cm.RESID_WARN_PX:.0f} px; one wrong click pulls the "
                       "others too): check its name and where it sits")
    far = (("far service line", ct.Y_FAR_SERVICE), ("far baseline", ct.LENGTH_M))
    for x in (-ct.XS, 0.0, ct.XS):
        band = cm.tape_band(cmap.cam, x, 0.0)
        if band is None:
            continue
        for n, y in far:
            if band[0] <= y <= band[1]:
                out.append(f"the net tape hides the {n} at x = {x:+.2f} m from this lens: a bounce there is "
                           "behind the tape (SPEC 2, point 5c)")
    for name, d in zip(TAPE_NAMES, tape_px):
        if math.isfinite(d) and d > TAPE_WARN_PX:
            out.append(f"REPORT: {name} is {d:.1f} px from the predicted tape (over {TAPE_WARN_PX:.0f} px): a "
                       "height or the map is off")
    return out


class ClickApp:
    """The page's state: the clip, the person, the clicks on one frame, and the live solve."""

    def __init__(self, clip: str | Path, by: str | None, frame: int | None = None, hfov_deg: float = cm.HFOV_DEG,
                 frames: ps.Frames | None = None):
        self.clip = hf.clip_path(clip)
        self.by = hf.check_by(by)
        if not (math.isfinite(hfov_deg) and 20.0 <= hfov_deg <= 150.0):
            raise InputError("--hfov-deg: a horizontal field of view in degrees, 20 to 150")
        self.hfov = float(hfov_deg)
        self.target = hf.target_beside(self.clip, rio.CLICKS_FILE)
        self.frames = frames or ps.Frames(self.clip)
        self.lock = threading.Lock()
        n = self.frames.n_frames
        if frame is not None and not 0 <= int(frame) < n:
            raise InputError(f"--frame {frame}: the clip has frames 0 to {n - 1}")
        self.start_frame = int(frame) if frame is not None else 0
        self.frame: int | None = None
        self.points: dict[str, list[float]] = {}
        self.skipped: list[str] = []
        self.lines: dict[str, list[list[float]]] = {n: [] for n in FAR_LINES}
        self.tape: list[list[float]] = []
        self.history: list[tuple[str, str]] = []
        self.saved: dict[str, Any] | None = None
        self.before = self.target.read_bytes() if self.target.exists() else None
        self.existing = self._load_existing()

    def _load_existing(self) -> str:
        if self.before is None:
            return ""
        try:
            c = rio.read_clicks(self.target)
        except core.RallyError as exc:
            return f"{self.target.name} is already beside the clip but does not read ({exc}); Save backs it up"
        if c.clip and c.clip != self.clip.name:
            return (f"{self.target.name} beside the clip is for clip {c.clip!r}, not this one; Save would back it up "
                    "and replace it")
        words = f"{c.source} {c.clicked_by}".lower()
        if c.clicked_by != self.by or any(w in words for w in core.MACHINE_WORDS):
            return (f"{self.target.name} beside the clip was clicked by {c.clicked_by!r} (source {c.source!r}), not "
                    f"by {self.by}: its clicks were not loaded, so every click on this page is yours. Save would "
                    "back it up and replace it")
        if c.frame is not None and not 0 <= c.frame < self.frames.n_frames:
            return f"{self.target.name} names frame {c.frame}, outside this clip; it was not loaded"
        self.frame = c.frame if c.frame is not None else self.start_frame
        self.start_frame = self.frame
        for n, q in c.points.items():
            self.points[n] = [float(q[0]), float(q[1])]
            self.history.append(("point", n))
        for n, qs in c.lines.items():
            self.lines.setdefault(n, [])
            for q in qs:
                self.lines[n].append([float(q[0]), float(q[1])])
                self.history.append(("line", n))
        for q in c.net_tape[:len(TAPE_NAMES)]:
            self.tape.append([float(q[0]), float(q[1])])
            self.history.append(("tape", ""))
        return (f"resumed from {self.target.name} (clicked by {c.clicked_by}, {c.n_points} points, "
                f"{c.n_line_clicks} line clicks); Save asks before it backs the old file up and replaces it")

    # ---- the clicks ---------------------------------------------------------------------------------------------

    def _xy(self, xy: Any) -> list[float]:
        try:
            u, v = float(xy[0]), float(xy[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise InputError("a click is [u, v] in pixels") from exc
        w, h = self.frames.size
        if not (math.isfinite(u) and math.isfinite(v) and -0.5 <= u <= w - 0.5 and -0.5 <= v <= h - 0.5):
            raise InputError("that click is outside the frame")
        return [round(u, 2), round(v, 2)]

    def _on_frame(self, frame: Any) -> None:
        try:
            f = int(frame)
        except (TypeError, ValueError) as exc:
            raise InputError("a click names its frame") from exc
        if self.frame is None:
            if not 0 <= f < self.frames.n_frames:
                raise InputError(f"frame {f} is outside the clip")
            self.frame = f
        elif f != self.frame:
            raise InputError(f"the clicks are on frame {self.frame}: every click goes on that one frame. Go back to "
                             f"it, or undo every click to choose another")

    def point(self, name: Any, xy: Any, frame: Any) -> str:
        if name not in ct.POINTS:
            raise InputError(f"{name!r} is not a named point")
        q = self._xy(xy)
        self._on_frame(frame)
        again = name in self.points
        self.points[name] = q
        if name in self.skipped:
            self.skipped.remove(name)
        self.history = [h for h in self.history if h != ("point", name)] + [("point", name)]
        return f"{name} clicked again" if again else ""

    def skip(self, name: Any) -> str:
        if name not in ct.POINTS:
            raise InputError(f"{name!r} is not a named point")
        if name in self.points:
            raise InputError(f"{name} is clicked; undo it first")
        if name not in self.skipped:
            self.skipped.append(name)
            self.history.append(("skip", name))
        return f"{name}: not in view"

    def line(self, name: Any, xy: Any, frame: Any) -> str:
        if name not in ct.LINES:
            raise InputError(f"{name!r} is not a named line")
        q = self._xy(xy)
        self._on_frame(frame)
        self.lines.setdefault(name, []).append(q)
        self.history.append(("line", name))
        return ""

    def tape_click(self, xy: Any, frame: Any) -> str:
        if len(self.tape) >= len(TAPE_NAMES):
            raise InputError("the net tape has its 3 clicks; undo one to click it again")
        q = self._xy(xy)
        self._on_frame(frame)
        self.tape.append(q)
        self.history.append(("tape", ""))
        return ""

    def undo(self) -> str:
        if not self.history:
            return "nothing to undo"
        kind, name = self.history.pop()
        if kind == "point":
            self.points.pop(name, None)
        elif kind == "skip":
            self.skipped.remove(name)
        elif kind == "line":
            self.lines[name].pop()
        else:
            self.tape.pop()
        if not self.points and not any(self.lines.values()) and not self.tape:
            self.frame = None
        return f"undid {kind} {name}".rstrip()

    # ---- the live solve -------------------------------------------------------------------------------------------

    def clicks(self) -> cm.Clicks:
        pts = {n: np.array(self.points[n], float) for n in ct.POINT_ORDER if n in self.points}
        lines = {n: [np.array(q, float) for q in qs] for n, qs in self.lines.items() if qs}
        return cm.Clicks(points=pts, lines=lines, net_tape=[np.array(q, float) for q in self.tape],
                         size=self.frames.size, source=hf.CLICKS_SOURCE, clicked_by=self.by, clip=self.clip.name,
                         frame=self.frame)

    def check(self) -> dict[str, Any]:
        clicks = self.clicks()
        out: dict[str, Any] = {"ok": False, "why": "", "warnings": []}
        cmap = None
        if clicks.n_points < cm.MIN_POINTS:
            out["why"] = f"{clicks.n_points} named points: the camera needs at least {cm.MIN_POINTS}, no 3 in a line"
        else:
            try:
                cmap = cm.solve(clicks, self.hfov)
            except (core.RallyError, np.linalg.LinAlgError) as exc:
                out["why"] = str(exc)
        tape_px = tape_check(cmap.cam, clicks.net_tape) if cmap is not None else []
        out["warnings"] = spec_warnings(cmap, clicks, tape_px)
        if cmap is None:
            return out
        cam = cmap.cam
        w, h = clicks.size
        e = np.hypot(cmap.resid_px[:, 0], cmap.resid_px[:, 1])
        overlay = {"lines": [], "points": {}, "tape": []}
        for n, (x0, y0, x1, y1) in ct.LINES.items():
            s = np.linspace(0.0, 1.0, 24)
            overlay["lines"].append(_polyline(cam, np.c_[x0 + s * (x1 - x0), y0 + s * (y1 - y0), 0 * s], w, h))
        for n in ct.POINT_ORDER:
            uv = cam.project(np.array([*ct.POINTS[n], 0.0]))[0]
            if np.all(np.isfinite(uv)) and -0.5 <= uv[0] <= w - 0.5 and -0.5 <= uv[1] <= h - 0.5:
                overlay["points"][n] = [float(uv[0]), float(uv[1])]
        tc = tape_curve(cam, 60)
        overlay["tape"] = [[float(a), float(b)] for a, b in tc[np.all(np.isfinite(tc), axis=1)]]
        table = cm.map_table(cmap)
        far = next(r for r in table if r["place"] == "far baseline")
        out.update(ok=True, rms_px=cmap.rms_px, click_sd_px=cmap.click_sd_px, click_sd_basis=cmap.click_sd_basis,
                   f_px=cam.f, hfov_deg=math.degrees(2 * math.atan(w / (2 * cam.f))),
                   lens=[float(c) for c in cam.C],
                   resid={n: float(x) for n, x in zip(clicks.points, e)},
                   line_resid=self._line_resid(cmap, clicks),
                   tape_px=tape_px, map_table=table, far_sd_along_cm=far["map_sd_along_cm"],
                   far_sd_across_cm=far["map_sd_across_cm"], overlay=overlay)
        return out

    @staticmethod
    def _line_resid(cmap: cm.CourtMap, clicks: cm.Clicks) -> list[list[Any]]:
        names = [n for n, qs in clicks.lines.items() for _ in qs]
        return [[n, float(r)] for n, r in zip(names, cmap.line_resid_px)]

    def state(self) -> dict[str, Any]:
        w, h = self.frames.size
        return {"meta": {"clip": self.clip.name, "size": [w, h], "n_frames": self.frames.n_frames,
                         "fps": self.frames.fps, "numbering": self.frames.numbering, "by": self.by,
                         "target": str(self.target), "target_exists": self.target.exists(),
                         "existing": self.existing, "start_frame": self.start_frame, "hfov_deg": self.hfov,
                         "mock": self.clip.name.upper().startswith(core.MOCK)},
                "point_order": list(ct.POINT_ORDER), "point_words": {n: point_words(n) for n in ct.POINT_ORDER},
                "far_lines": list(FAR_LINES), "tape_names": list(TAPE_NAMES), "frame": self.frame,
                "points": self.points, "skipped": self.skipped, "lines": self.lines, "tape": self.tape,
                "n_history": len(self.history), "check": self.check(), "saved": self.saved}

    def save(self, replace: bool) -> dict[str, Any]:
        chk = self.check()
        if not chk["ok"]:
            raise InputError(f"nothing saved: the camera does not solve yet ({chk['why']})")
        c = self.clicks()
        text = hf.clicks_text(clicked_by=self.by, clip=self.clip.name, frame=int(self.frame or 0), size=c.size,
                              points={n: q for n, q in c.points.items()},
                              lines={n: qs for n, qs in c.lines.items()}, net_tape=c.net_tape,
                              note=f"{len(chk['warnings'])} warnings were on the page at save.")
        res = hf.write_hand_file(self.target, text, replace=replace, before=self.before, verify=rio.read_clicks)
        self.before = self.target.read_bytes()
        rb = res.pop("read_back")
        res.update(points=rb.n_points, line_clicks=rb.n_line_clicks, clicked_by=rb.clicked_by)
        self.saved = res
        self.existing = f"{self.target.name} saved by this page"
        return res

    def post(self, path: str, body: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        if path == "/api/point":
            return self.point(body.get("name"), body.get("xy"), body.get("frame")), {}
        if path == "/api/skip":
            return self.skip(body.get("name")), {}
        if path == "/api/line":
            return self.line(body.get("name"), body.get("xy"), body.get("frame")), {}
        if path == "/api/tape":
            return self.tape_click(body.get("xy"), body.get("frame")), {}
        if path == "/api/undo":
            return self.undo(), {}
        if path == "/api/save":
            res = self.save(bool(body.get("replace")))
            msg = (f"Saved {res['path']}" + (f" (the old file is kept as {res['backup']})" if res["backup"] else "")
                   + f". Read back: {res['points']} points, {res['line_clicks']} line clicks, clicked by "
                   f"{res['clicked_by']}.")
            return msg, {"saved": res}
        return None

    def intro(self, url: str) -> str:
        w, h = self.frames.size
        return "\n".join([
            f"rallytrack court clicks: clip {self.clip.name} ({w} x {h}, {self.frames.n_frames} frames at "
            f"{self.frames.fps:.1f} fps; frames numbered {self.frames.numbering})",
            f"These clicks are a person's (clicked_by: {self.by}). rallytrack cannot verify who clicked or that each "
            "click is on its mark; it checks that the clicks agree with one camera.",
            f"Save writes {self.target}" + (f" ({self.existing})" if self.existing else ""),
            f"Open {url} in your browser. Press Ctrl+C here to stop (unsaved clicks are lost)."])


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>rallytrack court clicks</title>
""" + ps.STYLE + r"""
</head><body>
<header><h1>Court clicks <span id="mock" class="badge" hidden>MOCK clip</span></h1>
<div id="where"></div>
<p class="note" role="note"><b>These clicks are a person's.</b> <span id="who"></span> rallytrack cannot verify who
clicked or that each click is on its mark: it only checks that the clicks agree with one camera. Click on one sharp
frame where nobody stands on a line. L and R are left and right as the camera looks up the court. The map SD
below is PREDICTED from the click SD.</p></header>
<main><section class="panel" aria-label="the frame">
""" + ps.VIEWER_HTML + r"""
</section><section class="panel" aria-label="clicks and the live check">
<div class="row" role="group" aria-label="what to click">
<button id="m1" type="button">Named points <kbd>1</kbd></button>
<button id="m2" type="button">Far-half lines <kbd>2</kbd></button>
<button id="m3" type="button">Net tape <kbd>3</kbd></button></div>
<p id="ask"></p>
<div class="row"><button id="skip" type="button">Not in view <kbd>x</kbd></button>
<button id="nextItem" type="button">Next item <kbd>n</kbd></button>
<button id="undo" type="button">Undo <kbd>Backspace</kbd></button>
<label><input id="showFit" type="checkbox" checked> Show the fitted court <kbd>l</kbd></label></div>
<div class="list"><ol id="items" class="items" aria-label="the items to click"></ol></div>
<h2>Live check</h2><div id="check"></div>
<h2>Save</h2><p id="target" class="small"></p>
<div class="row"><button id="save" type="button">Save court_clicks.yaml</button>
<button id="replace" type="button">Back up and replace</button></div>
</section></main>
<script>
""" + ps.JS_VIEWER + r"""
let mode=1,cur=null,showFit=true;
function firstFrame(){return st.frame===null?st.meta.start_frame:st.frame}
function frameInfo(){$('finfo').textContent='frame '+fi+' of '+(st.meta.n_frames-1)+' ('+(fi/st.meta.fps).toFixed(3)+
 ' s)'+(st.frame===null?' (no clicks yet: choose a sharp frame)':(fi===st.frame?' (the click frame)':
 ' (the clicks are on frame '+st.frame+')'))}
function items(){if(mode===1)return st.point_order;if(mode===2)return st.far_lines;return st.tape_names}
function done(n){if(mode===1)return n in st.points||st.skipped.includes(n);
 if(mode===2)return (st.lines[n]||[]).length>=2;return st.tape_names.indexOf(n)<st.tape.length}
function pick(){const it=items();if(cur===null||!it.includes(cur)||(mode!==2&&done(cur))){
 cur=it.find(n=>!done(n))||null}}
function nextItem(){const it=items();if(!it.length)return;let k=Math.max(0,it.indexOf(cur));
 for(let j=1;j<=it.length;j++){const n=it[(k+j)%it.length];if(mode===2||!done(n)){cur=n;break}}render()}
function place(u,v){if(!st)return;if(mode===3){post('/api/tape',{xy:[u,v],frame:fi});return}
 if(cur===null){say('everything in this list is done: choose another list or an item to click again');return}
 if(mode===1)post('/api/point',{name:cur,xy:[u,v],frame:fi}).then(()=>{pick();render()});
 else post('/api/line',{name:cur,xy:[u,v],frame:fi}).then(()=>{if((st.lines[cur]||[]).length>=2)nextItem()})}
function setMode(m){mode=m;cur=null;pick();render()}
function overlay(c,s,ox,oy,big){if(!st)return;const ch=st.check,r=big?9:6;
 if(showFit&&ch.ok){c.strokeStyle='#5BE7F0';c.lineWidth=1;ch.overlay.lines.forEach(p=>poly(c,p,s,ox,oy));
  poly(c,ch.overlay.tape,s,ox,oy);for(const n in ch.overlay.points){const q=ch.overlay.points[n];
  ring(c,cv(q[0],s,ox),cv(q[1],s,oy),'#5BE7F0',r)}}
 for(const n in st.points){const q=st.points[n];cross(c,cv(q[0],s,ox),cv(q[1],s,oy),n===cur?'#ffffff':'#FF8A3D',r)}
 for(const n in st.lines)st.lines[n].forEach(q=>ring(c,cv(q[0],s,ox),cv(q[1],s,oy),'#FF8A3D',r/2));
 st.tape.forEach(q=>cross(c,cv(q[0],s,ox),cv(q[1],s,oy),'#FF8A3D',r/2))}
function render(){if(!st)return;pick();const m=st.meta;$('mock').hidden=!m.mock;
 $('where').textContent='clip '+m.clip+', '+m.size[0]+' x '+m.size[1]+', '+m.n_frames+' frames ('+m.numbering+
  '); field of view prior '+m.hfov_deg+' deg (ASSUMED unless given)';
 $('who').textContent='clicked_by: '+m.by+'.';
 ['m1','m2','m3'].forEach((id,k)=>$(id).className=mode===k+1?'sel':'');
 const words=n=>mode===1?' ('+st.point_words[n]+')':'';
 $('ask').innerHTML=mode===3?(st.tape.length<3?'Click <b>'+esc(st.tape_names[st.tape.length])+'</b> on the net '+
  'tape (a check of heights; never in the solve).':'The net tape has its 3 clicks.'):(cur?'Click <b>'+esc(cur)+
  '</b>'+esc(words(cur))+'.':'This list is done.')+(mode===2?' Click anywhere along the line, away from the '+
  'named points: 2 on each far-half line.':'');
 $('items').innerHTML=items().map(n=>{let t=n;if(mode===1)t+=n in st.points?' : clicked'+(st.check.ok&&
  st.check.resid[n]!==undefined?', '+st.check.resid[n].toFixed(1)+' px':''):st.skipped.includes(n)?
  ' : not in view':'';if(mode===2)t+=' : '+(st.lines[n]||[]).length+' clicks';if(mode===3){const k=
  st.tape_names.indexOf(n);t+=k<st.tape.length?' : clicked'+(st.check.ok&&st.check.tape_px[k]!==undefined?', '+
  st.check.tape_px[k].toFixed(1)+' px from the predicted tape':''):''}
  return '<li tabindex="0" data-n="'+esc(n)+'"'+(n===cur?' aria-current="true"':'')+'>'+(n===cur?'<b>'+esc(t)+
  '</b>':esc(t))+'</li>'}).join('');
 document.querySelectorAll('#items li').forEach(li=>{const go=()=>{if(mode!==3){cur=li.dataset.n;render()}};
  li.onclick=go;li.onkeydown=e=>{if(e.key===' '){e.preventDefault();go()}}});
 const ch=st.check;let h='';ch.warnings.forEach(w=>h+='<p class="warn">'+esc(w)+'</p>');
 if(!ch.ok)h+='<p>'+esc(ch.why)+'</p>';else{h+='<p class="good">The camera solves: rms '+ch.rms_px.toFixed(2)+
  ' px over '+Object.keys(st.points).length+' points and '+ch.line_resid.length+' line clicks; click SD '+
  ch.click_sd_px.toFixed(2)+' px ('+esc(ch.click_sd_basis)+'); field of view '+ch.hfov_deg.toFixed(1)+
  ' deg; lens at ('+ch.lens.map(x=>x.toFixed(2)).join(', ')+') m.</p><p><b>Far baseline map SD: '+
  ch.far_sd_along_cm.toFixed(1)+' cm along, '+ch.far_sd_across_cm.toFixed(1)+' cm across (PREDICTED)</b></p>'+
  '<table aria-label="the map at the 7 places"><tr><th>place</th><th>ball px</th><th>cm along per px</th>'+
  '<th>map SD along cm</th><th>across cm</th></tr>'+ch.map_table.map(r=>'<tr><td>'+esc(r.place)+'</td><td>'+
  r.ball_px.toFixed(1)+'</td><td>'+r.along_cm_per_px.toFixed(1)+'</td><td>'+r.map_sd_along_cm.toFixed(1)+
  '</td><td>'+r.map_sd_across_cm.toFixed(1)+'</td></tr>').join('')+'</table>';
  if(ch.line_resid.length)h+='<p class="small">Line clicks off their line (px): '+ch.line_resid.map(x=>esc(x[0])+
   ' '+Math.abs(x[1]).toFixed(1)).join(', ')+'</p>'}
 $('check').innerHTML=h;$('target').textContent='Save writes '+m.target+(m.existing?' ('+m.existing+')':'')+'.';
 $('save').disabled=!ch.ok;$('replace').disabled=!ch.ok||!m.target_exists;frameInfo();draw()}
$('m1').onclick=()=>setMode(1);$('m2').onclick=()=>setMode(2);$('m3').onclick=()=>setMode(3);
$('skip').onclick=()=>{if(mode===1&&cur)post('/api/skip',{name:cur})};$('nextItem').onclick=nextItem;
$('undo').onclick=()=>post('/api/undo',{});
$('showFit').onchange=e=>{showFit=e.target.checked;draw()};
$('save').onclick=()=>post('/api/save',{replace:false});
$('replace').onclick=()=>{if(window.confirm('Back up the existing court_clicks.yaml and replace it?'))
 post('/api/save',{replace:true})};
document.addEventListener('keydown',e=>{if(!st||typing(e)||e.metaKey||e.ctrlKey||e.altKey)return;const k=e.key;
 if(viewerKeys(e,60)){e.preventDefault();return}
 if(k==='1'||k==='2'||k==='3'){setMode(+k)}else if(k==='x'){if(mode===1&&cur)post('/api/skip',{name:cur})}
 else if(k==='n'){nextItem()}else if(k==='Backspace'){post('/api/undo',{})}
 else if(k==='l'){showFit=!showFit;$('showFit').checked=showFit;draw()}else return;e.preventDefault()});
""" + ps.JS_WIRE + r"""
</script></body></html>
"""

KEYS = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "'Enter'", "'x'", "'n'", "'Backspace'", "','", "'.'",
        "'['", "']'", "'+'", "'-'", "'l'", "'1'")
ROUTES = ("/api/state", "/frame?i=", "/api/point", "/api/skip", "/api/line", "/api/tape", "/api/undo", "/api/save")


def main(args: Any) -> int:
    app = ClickApp(args.clip, args.by, args.frame, args.hfov_deg)
    return ps.run_page(app, PAGE, args.port, not args.no_open, app.intro)
