"""The ball truth page: `python -m rallytrack marks <clip> --by NAME [--frame N]` (SPEC 8.3, BARS.md 6). Owner: aryan.

A person steps through the clip's 240 fps frames around each bounce and clicks the ball's centre on each frame:
at least 6 frames each side of the turn within 0.06 s (BARS.md 6), so that a quadratic fits each side. Each bounce
is marked seen (the person could see the ball land) or not seen, may carry mark_call (in or out, read from a court
mark, never from the video), and spans mark the stretches of the clip in which every first bounce was marked (for
R1f). The page shows, for each bounce, the counts each side and where the person's own clicks put the turn and the
touch-down (the truth the scorer will compute, by realscore.truth_of); it never shows the tracker's track or rows,
and it never reads them: the person marks first (SPEC 8.3).

Frame numbers are the decode order io.iter_frames reads (pageserve.Frames); times are the clip's frame clock, read
as `run` and `validate --real` read it (io.takes and io.frame_clock). Save writes rally_marks.yaml beside the clip
by exclusive create (handfiles.py), or rally_marks-<clip stem>.yaml when rally_marks.yaml there is another clip's.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import numpy as np

from . import core
from . import handfiles as hf
from . import io as rio
from . import pageserve as ps
from . import realscore as rs
from .core import InputError
from .sport import TENNIS

JUMP_S = 0.25


def clock_for(clip: Path) -> Any:
    """The clip's frame clock as the scorer reads it: through the session's takes (for the sidecar), else none."""
    folder = clip.parent.parent if clip.parent.name == "phone" else clip.parent
    tks, _ = rio.takes(folder)
    take = next((t for t in tks if Path(t.clip).resolve() == clip.resolve()), None)
    return rio.frame_clock(clip, take.sidecar if take is not None else None)


def choose_target(clip: Path) -> Path:
    """rally_marks.yaml beside the clip, unless that file is another clip's: then rally_marks-<stem>.yaml."""
    main = hf.target_beside(clip, rio.MARKS_FILE)
    if not main.exists():
        return main
    try:
        other = str(rio.read_yaml(main).get("clip", ""))
    except core.RallyError:
        other = ""
    if other == clip.name:
        return main
    return hf.target_beside(clip, f"{rio.MARKS_FILE[:-5]}-{clip.stem}.yaml")


class MarksApp:
    """The page's state: the clip and its clock, the person, the bounces with their ball clicks, and the spans."""

    def __init__(self, clip: str | Path, by: str | None, frame: int | None = None, surface: str = "hard",
                 frames: ps.Frames | None = None, clock: Any = None):
        self.clip = hf.clip_path(clip)
        self.by = hf.check_by(by)
        self.surf = TENNIS.surface(surface)
        self.frames = frames or ps.Frames(self.clip)
        self.clock = clock if clock is not None else clock_for(self.clip)
        self.times = np.asarray(self.clock.t, float)
        self.n = int(min(self.frames.n_frames, len(self.times)))
        self.fps = float(self.clock.fps)
        if frame is not None and not 0 <= int(frame) < self.n:
            raise InputError(f"--frame {frame}: the clip has frames 0 to {self.n - 1}")
        self.start_frame = int(frame) if frame is not None else 0
        self.target = choose_target(self.clip)
        self.lock = threading.Lock()
        self.bounces: list[dict[str, Any]] = []
        self.spans: list[list[float]] = []
        self.span_start: float | None = None
        self.cur: int | None = None
        self.saved: dict[str, Any] | None = None
        self.before = self.target.read_bytes() if self.target.exists() else None
        self.existing = self._load_existing()

    def _load_existing(self) -> str:
        if self.before is None:
            return ""
        try:
            m = rs.read_marks_file(self.target)
        except core.RallyError as exc:
            return f"{self.target.name} is already beside the clip but does not read ({exc}); Save backs it up"
        if m["mock"] or m["clicked_by"] != self.by:
            return (f"{self.target.name} beside the clip was marked by {m['clicked_by']!r}"
                    + (" (MOCK)" if m["mock"] else "") + f", not by {self.by}: its marks were not loaded, so every "
                    "mark on this page is yours. Save would back it up and replace it")
        if m["clip"] != self.clip.name:
            return f"{self.target.name} is for clip {m['clip']!r}: not loaded"
        for b in m["bounces"]:
            fr = b["frame"] if b["frame"] is not None else (int(np.median([q[0] for q in b["ball"]]))
                                                             if b["ball"] else 0)
            self.bounces.append({"id": b["id"], "seen": b["seen"], "frame": fr, "mark_call": b["mark_call"],
                                 "ball": {int(f): [u, v] for f, u, v in b["ball"]}})
        self.spans = [[a, b] for a, b in m["spans"]]
        if self.bounces:
            self.cur = 0
            self.start_frame = self.bounces[0]["frame"] if self.start_frame == 0 else self.start_frame
        return (f"resumed from {self.target.name} ({len(self.bounces)} bounces, {len(self.spans)} spans); Save asks "
                "before it backs the old file up and replaces it")

    # ---- the marks ------------------------------------------------------------------------------------------------

    def _frame(self, frame: Any) -> int:
        try:
            f = int(frame)
        except (TypeError, ValueError) as exc:
            raise InputError("a mark names its frame") from exc
        if not 0 <= f < self.n:
            raise InputError(f"frame {f} is outside the clip (0 to {self.n - 1})")
        return f

    def _bounce(self) -> dict[str, Any]:
        if self.cur is None or not 0 <= self.cur < len(self.bounces):
            raise InputError("no bounce is chosen: press b on the frame where the ball lands to add one")
        return self.bounces[self.cur]

    def _new_id(self) -> str:
        used = {b["id"] for b in self.bounces}
        k = 1
        while f"b{k:02d}" in used:
            k += 1
        return f"b{k:02d}"

    def new_bounce(self, frame: Any) -> str:
        f = self._frame(frame)
        self.bounces.append({"id": self._new_id(), "seen": True, "frame": f, "mark_call": None, "ball": {}})
        self.bounces.sort(key=lambda b: b["frame"])
        self.cur = next(i for i, b in enumerate(self.bounces) if b["frame"] == f and not b["ball"])
        return f"new bounce {self.bounces[self.cur]['id']} at frame {f}: click the ball on at least 6 frames each side"

    def select(self, i: Any) -> str:
        try:
            k = int(i)
        except (TypeError, ValueError) as exc:
            raise InputError("choose a bounce by its place in the list") from exc
        if not 0 <= k < len(self.bounces):
            raise InputError("no such bounce")
        self.cur = k
        return ""

    def ball(self, frame: Any, xy: Any) -> str:
        b = self._bounce()
        f = self._frame(frame)
        try:
            u, v = float(xy[0]), float(xy[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise InputError("a click is [u, v] in pixels") from exc
        w, h = self.frames.size
        if not (math.isfinite(u) and math.isfinite(v) and -0.5 <= u <= w - 0.5 and -0.5 <= v <= h - 0.5):
            raise InputError("that click is outside the frame")
        for other in self.bounces:
            if other is not b and f in other["ball"]:
                raise InputError(f"frame {f} already has a click for bounce {other['id']}; a frame's ball belongs "
                                 "to one bounce")
        b["ball"][f] = [round(u, 2), round(v, 2)]
        return ""

    def clear(self, frame: Any) -> str:
        b = self._bounce()
        f = self._frame(frame)
        return f"cleared frame {f}" if b["ball"].pop(f, None) is not None else f"frame {f} had no click"

    def seen(self, value: Any) -> str:
        b = self._bounce()
        b["seen"] = bool(value)
        return f"{b['id']}: " + ("seen" if b["seen"] else "not seen (in no bar; its frame still counts for R1f)")

    def call(self, value: Any) -> str:
        b = self._bounce()
        if value not in (None, *rio.MARK_CALLS):
            raise InputError("mark_call is in, out, or none")
        b["mark_call"] = value
        return f"{b['id']}: mark_call " + (value or "none")

    def delete(self) -> str:
        b = self._bounce()
        self.bounces.remove(b)
        self.cur = (min(self.cur or 0, len(self.bounces) - 1) if self.bounces else None)
        return f"deleted bounce {b['id']}"

    def span(self, edge: Any, frame: Any) -> str:
        t = float(self.times[self._frame(frame)])
        if edge == "start":
            self.span_start = t
            return f"a span starts at {t:.3f} s: go to its end and press }}"
        if edge != "end":
            raise InputError("a span edge is start or end")
        if self.span_start is None:
            raise InputError("start the span first ({ on its first frame)")
        if not t > self.span_start:
            raise InputError("a span must end after it starts")
        self.spans.append([round(self.span_start, 4), round(t, 4)])
        self.spans.sort()
        self.span_start = None
        return f"span {self.spans[-1][0]:.3f} to {t:.3f} s: every first bounce in it must be marked"

    def drop_span(self, k: Any) -> str:
        try:
            got = self.spans.pop(int(k))
        except (TypeError, ValueError, IndexError) as exc:
            raise InputError("no such span") from exc
        return f"removed span {got[0]:.3f} to {got[1]:.3f} s"

    # ---- the check, from the person's own clicks only ---------------------------------------------------------------

    def check(self, b: dict[str, Any]) -> dict[str, Any]:
        ball = [(f, q[0], q[1]) for f, q in sorted(b["ball"].items())]
        tr = rs.truth_of(ball, self.times[:self.n], None, self.surf)
        centre = float(tr["tx_video_s"]) if "tx_video_s" in tr else float(self.times[b["frame"]])
        win = np.flatnonzero(np.abs(self.times[:self.n] - centre) <= rs.WINDOW_S)
        out = {"ok": bool(tr["ok"]), "why": tr.get("why", ""), "n_clicks": len(ball),
               "n_before": tr.get("n_before", tr.get("n_in_window_before")),
               "n_after": tr.get("n_after", tr.get("n_in_window_after")),
               "window": [int(win[0]), int(win[-1])] if win.size else None}
        if "tx_video_s" in tr:
            k = int(np.argmin(np.abs(self.times[:self.n] - tr["tx_video_s"])))
            out.update(tx_s=float(tr["tx_video_s"]), tx_frame=k, t_touch_s=float(tr["t_video"]),
                       uv=[float(x) for x in tr["uv"]], scatter_px=float(tr["scatter_px"]),
                       gap_px=float(tr["gap_px"]), lead_ms=float(tr["lead_ms"]))
        if b["seen"] and not tr["ok"]:
            out["block"] = f"{b['id']} is marked seen but {tr.get('why') or 'its clicks do not give a turn'}"
        return out

    def state(self) -> dict[str, Any]:
        w, h = self.frames.size
        bs = []
        for b in self.bounces:
            bs.append({"id": b["id"], "seen": b["seen"], "frame": b["frame"], "mark_call": b["mark_call"],
                       "ball": {str(f): q for f, q in sorted(b["ball"].items())}, "check": self.check(b)})
        blocks = [x["check"]["block"] for x in bs if x["check"].get("block")]
        return {"meta": {"clip": self.clip.name, "size": [w, h], "n_frames": self.n, "fps": self.fps,
                         "numbering": self.frames.numbering, "clock": getattr(self.clock, "source", ""),
                         "by": self.by, "target": str(self.target), "target_exists": self.target.exists(),
                         "existing": self.existing, "start_frame": self.start_frame,
                         "jump": max(1, round(JUMP_S * self.fps)), "window_s": rs.WINDOW_S,
                         "each_side": rs.EACH_SIDE, "lead_ms": 1000 * rs.touchdown_lead_s(self.surf),
                         "mock": self.clip.name.upper().startswith(core.MOCK)},
                "bounces": bs, "cur": self.cur,
                "spans": self.spans, "span_start": self.span_start, "blocks": blocks, "saved": self.saved}

    def save(self, replace: bool) -> dict[str, Any]:
        st = self.state()
        if st["blocks"]:
            raise InputError("nothing saved: " + "; ".join(st["blocks"]))
        if self.span_start is not None:
            raise InputError("nothing saved: a span is started but not ended (press } on its last frame)")
        bounces = [{"id": b["id"], "seen": b["seen"], "frame": b["frame"], "mark_call": b["mark_call"],
                    "ball": [(f, q[0], q[1]) for f, q in sorted(b["ball"].items())]}
                   for b in sorted(self.bounces, key=lambda b: b["frame"])]
        text = hf.marks_text(clicked_by=self.by, clip=self.clip.name, fps=round(self.fps, 3),
                             spans=[(a, b) for a, b in self.spans], bounces=bounces,
                             note=f"Frame times from {getattr(self.clock, 'source', 'the frame clock')}.")
        res = hf.write_hand_file(self.target, text, replace=replace, before=self.before, verify=rs.read_marks_file)
        self.before = self.target.read_bytes()
        rb = res.pop("read_back")
        res.update(bounces=len(rb["bounces"]), seen=sum(b["seen"] for b in rb["bounces"]), spans=len(rb["spans"]),
                   clicked_by=rb["clicked_by"])
        self.saved = res
        self.existing = f"{self.target.name} saved by this page"
        return res

    def get(self, path: str) -> dict[str, Any] | None:
        """The frame times, once, for the page (they are not sent with every state)."""
        if path == "/api/times":
            return {"times": [round(float(t), 6) for t in self.times[:self.n]]}
        return None

    def post(self, path: str, body: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        routes = {"/api/new": lambda: self.new_bounce(body.get("frame")),
                  "/api/select": lambda: self.select(body.get("i")),
                  "/api/ball": lambda: self.ball(body.get("frame"), body.get("xy")),
                  "/api/clear": lambda: self.clear(body.get("frame")),
                  "/api/seen": lambda: self.seen(body.get("seen")),
                  "/api/call": lambda: self.call(body.get("call")),
                  "/api/delete": self.delete,
                  "/api/span": lambda: self.span(body.get("edge"), body.get("frame")),
                  "/api/dropspan": lambda: self.drop_span(body.get("k"))}
        if path in routes:
            return routes[path](), {}
        if path == "/api/save":
            res = self.save(bool(body.get("replace")))
            msg = (f"Saved {res['path']}" + (f" (the old file is kept as {res['backup']})" if res["backup"] else "")
                   + f". Read back: {res['bounces']} bounces ({res['seen']} seen), {res['spans']} spans, marked by "
                   f"{res['clicked_by']}.")
            return msg, {"saved": res}
        return None

    def intro(self, url: str) -> str:
        w, h = self.frames.size
        return "\n".join([
            f"rallytrack ball marks: clip {self.clip.name} ({w} x {h}, {self.n} frames at {self.fps:.1f} fps; frames "
            f"numbered {self.frames.numbering}; times from {getattr(self.clock, 'source', 'the frame clock')})",
            f"These marks are a person's clicks (clicked_by: {self.by}). rallytrack cannot verify who marked them or "
            "that each click is on the ball. The tracker's track and rows are never shown here: you mark first.",
            f"Save writes {self.target}" + (f" ({self.existing})" if self.existing else ""),
            f"Open {url} in your browser. Press Ctrl+C here to stop (unsaved marks are lost)."])


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>rallytrack ball marks</title>
""" + ps.STYLE + r"""
</head><body>
<header><h1>Ball marks <span id="mock" class="badge" hidden>MOCK clip</span></h1>
<div id="where"></div>
<p class="note" role="note"><b>These marks are a person's clicks.</b> <span id="who"></span> rallytrack cannot
verify who marked them or that each click is on the ball. The tracker's track and rows are never shown here: you
mark first. Click the ball's centre on at least <span id="each"></span> frames each side of the bounce within
<span id="win"></span> s. Mark a bounce not seen when you cannot see the ball land. A call (in or out) comes from a
court mark, never from the video.</p></header>
<main><section class="panel" aria-label="the frame">
""" + ps.VIEWER_HTML + r"""
</section><section class="panel" aria-label="bounces, spans and save">
<div class="row"><button id="new" type="button">New bounce here <kbd>b</kbd></button>
<button id="prevB" type="button">Previous bounce <kbd>p</kbd></button>
<button id="nextB" type="button">Next bounce <kbd>n</kbd></button></div>
<div class="list"><table aria-label="the bounces"><thead><tr><th>bounce</th><th>frame</th><th>seen</th>
<th>before / after</th><th>call</th><th>check</th></tr></thead><tbody id="blist"></tbody></table></div>
<h2 id="curH">No bounce chosen</h2><div id="cur"></div>
<div class="row"><button id="seen" type="button">Seen / not seen <kbd>s</kbd></button>
<button id="cin" type="button">Call in <kbd>i</kbd></button><button id="cout" type="button">Call out <kbd>o</kbd>
</button><button id="cnone" type="button">No call <kbd>u</kbd></button>
<button id="clear" type="button">Clear this frame <kbd>Backspace</kbd></button>
<button id="del" type="button">Delete bounce</button></div>
<div id="strip" class="row" role="group" aria-label="the frames around the bounce"></div>
<h2>Spans (every first bounce inside is marked)</h2><div id="spans"></div>
<div class="row"><button id="s0" type="button">Span starts here <kbd>{</kbd></button>
<button id="s1" type="button">Span ends here <kbd>}</kbd></button></div>
<h2>Save</h2><div id="blocks"></div><p id="target" class="small"></p>
<div class="row"><button id="save" type="button">Save the marks</button>
<button id="replace" type="button">Back up and replace</button></div>
</section></main>
<script>
""" + ps.JS_VIEWER + r"""
let T=[];async function before(){T=(await api('/api/times')).times}
function firstFrame(){return st.meta.start_frame}
function B(){return st.cur===null?null:st.bounces[st.cur]}
function frameInfo(){const t=T[fi];const b=B();let x='';if(b){const c=b.check;
 x=(String(fi) in b.ball)?' : ball clicked for '+b.id:' : no click for '+b.id;
 if(c.tx_frame!==undefined)x+=' ('+(fi-c.tx_frame>0?'+':'')+(fi-c.tx_frame)+' frames from the turn)'}
 $('finfo').textContent='frame '+fi+' of '+(st.meta.n_frames-1)+' at '+(t===undefined?'?':t.toFixed(4))+' s'+x}
function place(u,v){if(!st)return;if(!B()){say('press b first: a new bounce on the frame where the ball lands',true);
 return}post('/api/ball',{frame:fi,xy:[u,v]}).then(r=>{if(r)setFrame(fi+1)})}
function overlay(c,s,ox,oy,big){const b=B();if(!b)return;const r=big?9:5;
 for(const f in b.ball){const q=b.ball[f];if(+f===fi)cross(c,cv(q[0],s,ox),cv(q[1],s,oy),'#FF8A3D',r);
  else{c.fillStyle='#FF8A3D';c.fillRect(cv(q[0],s,ox)-1.5,cv(q[1],s,oy)-1.5,3,3)}}
 const ch=b.check;if(ch.uv)ring(c,cv(ch.uv[0],s,ox),cv(ch.uv[1],s,oy),'#5BE7F0',big?14:8)}
function goB(k){if(!st.bounces.length)return;const i=((k%st.bounces.length)+st.bounces.length)%st.bounces.length;
 post('/api/select',{i:i}).then(()=>{const b=B();if(b)setFrame(b.check.tx_frame!==undefined?b.check.tx_frame:
 b.frame)})}
function render(){if(!st)return;const m=st.meta;$('mock').hidden=!m.mock;
 $('where').textContent='clip '+m.clip+', '+m.size[0]+' x '+m.size[1]+', '+m.n_frames+' frames at '+
  m.fps.toFixed(2)+' fps ('+m.numbering+'); times from '+m.clock+'; touch-down '+m.lead_ms.toFixed(2)+
  ' ms before the turn (ASSUMED contact model)';
 $('who').textContent='clicked_by: '+m.by+'.';$('each').textContent=m.each_side;$('win').textContent=m.window_s;
 $('blist').innerHTML=st.bounces.map((b,i)=>{const c=b.check;return '<tr tabindex="0" data-i="'+i+'"'+
  (i===st.cur?' class="cur" aria-current="true"':(c.block?' class="flag"':''))+'><td>'+esc(b.id)+'</td><td>'+
  b.frame+'</td><td>'+(b.seen?'seen':'not seen')+'</td><td>'+(c.n_before===undefined?'-':c.n_before+' / '+
  c.n_after)+'</td><td>'+(b.mark_call||'')+'</td><td>'+(c.ok?'ok':esc(c.why||''))+'</td></tr>'}).join('');
 document.querySelectorAll('#blist tr').forEach(tr=>{tr.onclick=()=>goB(+tr.dataset.i);
  tr.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();goB(+tr.dataset.i)}}});
 const b=B();if(b){const c=b.check;$('curH').textContent='Bounce '+b.id+(b.seen?' (seen)':' (not seen)');
  let h=c.ok?'<p class="good">':'<p class="warn">';h+=c.n_clicks+' clicks. '+(c.n_before===undefined?'':
  c.n_before+' before and '+c.n_after+' after the turn within '+m.window_s+' s (needs '+m.each_side+
  ' each side). ')+(c.ok?'':esc(c.why))+'</p>';
  if(c.tx_s!==undefined)h+='<p class="small">From your clicks: the turn at '+c.tx_s.toFixed(4)+' s (frame '+
   c.tx_frame+'), touch-down '+c.t_touch_s.toFixed(4)+' s; click scatter '+c.scatter_px.toFixed(2)+
   ' px; the two sides pass '+c.gap_px.toFixed(1)+' px apart'+(c.gap_px>3?' (check the clicks near the turn)':
   '')+'.</p>';$('cur').innerHTML=h;
  let s='';if(c.window){for(let f=c.window[0];f<=c.window[1];f++){const on=String(f) in b.ball;
   s+='<button type="button" data-f="'+f+'" aria-label="frame '+f+(on?', clicked':', not clicked')+'"'+
   (f===fi?' class="sel"':'')+'>'+(on?'&#9679;':'&#9675;')+'</button>'}}
  $('strip').innerHTML=s;document.querySelectorAll('#strip button').forEach(x=>x.onclick=()=>setFrame(+x.dataset.f))}
 else{$('curH').textContent='No bounce chosen';$('cur').innerHTML='<p>Go to the frame where the ball lands and '+
  'press b.</p>';$('strip').innerHTML=''}
 ['seen','cin','cout','cnone','clear','del'].forEach(id=>$(id).disabled=!b);
 $('spans').innerHTML=st.spans.map((x,k)=>'<div class="row">'+x[0].toFixed(3)+' to '+x[1].toFixed(3)+
  ' s <button type="button" data-k="'+k+'">Remove span</button></div>').join('')+(st.span_start===null?'':
  '<p>A span starts at '+st.span_start.toFixed(3)+' s.</p>')+(st.spans.length?'':'<p class="small">No spans: '+
  'R1f is NOT RUN without them.</p>');
 document.querySelectorAll('#spans button').forEach(x=>x.onclick=()=>post('/api/dropspan',{k:+x.dataset.k}));
 $('blocks').innerHTML=st.blocks.map(x=>'<p class="warn">'+esc(x)+'</p>').join('');
 $('target').textContent='Save writes '+m.target+(m.existing?' ('+m.existing+')':'')+'.';
 $('save').disabled=st.blocks.length>0;$('replace').disabled=st.blocks.length>0||!m.target_exists;frameInfo();draw()}
$('new').onclick=()=>post('/api/new',{frame:fi});$('prevB').onclick=()=>goB((st.cur===null?0:st.cur)-1);
$('nextB').onclick=()=>goB(st.cur===null?0:st.cur+1);
$('seen').onclick=()=>post('/api/seen',{seen:!B().seen});$('cin').onclick=()=>post('/api/call',{call:'in'});
$('cout').onclick=()=>post('/api/call',{call:'out'});$('cnone').onclick=()=>post('/api/call',{call:null});
$('clear').onclick=()=>post('/api/clear',{frame:fi});
$('del').onclick=()=>{if(window.confirm('Delete bounce '+B().id+' and its clicks?'))post('/api/delete',{})};
$('s0').onclick=()=>post('/api/span',{edge:'start',frame:fi});$('s1').onclick=()=>post('/api/span',{edge:'end',
 frame:fi});
$('save').onclick=()=>post('/api/save',{replace:false});
$('replace').onclick=()=>{if(window.confirm('Back up the existing marks file and replace it?'))
 post('/api/save',{replace:true})};
document.addEventListener('keydown',e=>{if(!st||typing(e)||e.metaKey||e.ctrlKey||e.altKey)return;const k=e.key;
 if(viewerKeys(e,st.meta.jump)){e.preventDefault();return}const b=B();
 if(k==='b')post('/api/new',{frame:fi});else if(k==='n')goB(st.cur===null?0:st.cur+1);
 else if(k==='p')goB((st.cur===null?0:st.cur)-1);else if(k==='s'&&b)post('/api/seen',{seen:!b.seen});
 else if(k==='i'&&b)post('/api/call',{call:'in'});else if(k==='o'&&b)post('/api/call',{call:'out'});
 else if(k==='u'&&b)post('/api/call',{call:null});else if(k==='Backspace'&&b)post('/api/clear',{frame:fi});
 else if(k==='{')post('/api/span',{edge:'start',frame:fi});else if(k==='}')post('/api/span',{edge:'end',frame:fi});
 else return;e.preventDefault()});
""" + ps.JS_WIRE + r"""
</script></body></html>
"""

KEYS = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "'Enter'", "'Backspace'", "','", "'.'", "'['", "']'",
        "'+'", "'-'", "'b'", "'n'", "'p'", "'s'", "'i'", "'o'", "'u'", "'{'", "'}'")
ROUTES = ("/api/state", "/api/times", "/frame?i=", "/api/new", "/api/select", "/api/ball", "/api/clear", "/api/seen",
          "/api/call", "/api/delete", "/api/span", "/api/dropspan", "/api/save")


def main(args: Any) -> int:
    app = MarksApp(args.clip, args.by, args.frame, args.surface)
    return ps.run_page(app, PAGE, args.port, not args.no_open, app.intro)
