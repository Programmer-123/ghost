"""The two hand pages' shared parts: one clip's exact frames, the local server, and the style and viewer the pages
share. Owner: aryan.

Frames: frame k is the k-th picture cv2 decodes from the start, as io.iter_frames reads it for the tracker, so a
click on frame k is on the picture the tracker saw as frame k. The next frames are read in order. Any other frame
is found by its time stamp: ffprobe lists every frame's presentation time, cv2 seeks to a little before it and
reads forward, and each picture read is named by cv2's own time stamp of it (CAP_PROP_POS_MSEC), never by cv2's
frame count, which on a variable-rate iPhone clip can be a frame off (4.2 ms at 240 fps, as much as BARS.md's B5).
If a picture's time stamp is not in the list, the clip is read from the start in order instead (slow, exact).

The server is services/mapclick's pattern written again (rallytrack never imports mapclick): it listens on
127.0.0.1 only, answers only requests addressed to 127.0.0.1 or localhost on its own port, and takes only JSON
POSTs from its own page. The pages load nothing from the network.
"""

from __future__ import annotations

import json
import math
import subprocess
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import io as rio
from .core import InputError

PORT = 8781
MAX_BODY = 8192
JPEG_QUALITY = 92
FORWARD_MAX = 240  # read forward (never seek) when the asked frame is at most this many frames ahead
SEEK_BACK_S = (0.05, 0.5, 4.0)  # seek this far before the asked frame, then read forward to it


def container_times(clip: Path) -> np.ndarray | None:
    """Each frame's presentation time (seconds, increasing) from ffprobe, or None when ffprobe cannot say."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                              "-of", "csv=p=0", str(clip)], capture_output=True, text=True, timeout=300, check=True)
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    vals = []
    for line in out.stdout.splitlines():
        line = line.strip().rstrip(",")
        try:
            vals.append(float(line))
        except ValueError:
            continue
    t = np.sort(np.asarray(vals, float))
    return t if t.size and np.all(np.diff(t) > 0) else None


class Frames:
    """One clip's pictures by frame number (module docstring), each read only when asked for."""

    def __init__(self, clip: Path):
        import cv2

        self._cv2 = cv2
        self.path = rio.check_read(clip)
        self._lock = threading.Lock()
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._cap: Any = None
        self._next = 0
        self.reads = {"in_order": 0, "seeks": 0, "from_start": 0}
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise InputError(f"{self.path.name}: OpenCV cannot open the clip")
        try:
            ok, img = cap.read()
            if not ok or img is None:
                raise InputError(f"{self.path.name}: OpenCV cannot read its frames")
            self.size = (int(img.shape[1]), int(img.shape[0]))
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        finally:
            cap.release()
        pts = container_times(self.path)
        self.pts_ms = None if pts is None else 1000.0 * (pts - pts[0])
        self.n_frames = int(len(pts)) if pts is not None else max(1, count)
        if pts is not None and len(pts) > 1:
            fps = 1.0 / float(np.median(np.diff(pts)))
        self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
        self.numbering = ("by time stamp (ffprobe's list of frame times)" if pts is not None else
                          "in decode order only: ffprobe is missing, so any jump back reads the clip from the start")

    def _open(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap = self._cv2.VideoCapture(str(self.path))
        self._next = 0

    def _index_of(self, ms: float) -> int | None:
        if self.pts_ms is None:
            return None
        k = int(np.argmin(np.abs(self.pts_ms - ms)))
        half = 0.5 * 1000.0 / self.fps
        return k if abs(self.pts_ms[k] - ms) <= 0.5 * half else None

    def _forward(self, i: int) -> np.ndarray:
        while self._next < i:
            if not self._cap.grab():
                raise InputError(f"frame {self._next} of {self.path.name} could not be read")
            self._next += 1
        ok, img = self._cap.read()
        if not ok or img is None:
            raise InputError(f"frame {i} of {self.path.name} could not be read")
        self._next = i + 1
        return img

    def _seek(self, i: int) -> np.ndarray | None:
        for back in SEEK_BACK_S:
            self._cap.set(self._cv2.CAP_PROP_POS_MSEC, max(0.0, float(self.pts_ms[i]) - 1000.0 * back))
            ok, img = self._cap.read()
            if not ok or img is None:
                return None
            k = self._index_of(float(self._cap.get(self._cv2.CAP_PROP_POS_MSEC)))
            if k is None:
                return None
            if k <= i:
                self._next = k + 1
                return img if k == i else self._forward(i)
        return None

    def image(self, i: int) -> np.ndarray:
        i = int(i)
        if not 0 <= i < self.n_frames:
            raise InputError(f"frame {i} is outside the clip (0 to {self.n_frames - 1})")
        if self._cap is None:
            self._open()
        if self._next <= i <= self._next + FORWARD_MAX:
            self.reads["in_order"] += 1
            return self._forward(i)
        if self.pts_ms is not None:
            img = self._seek(i)
            if img is not None:
                self.reads["seeks"] += 1
                return img
        self.reads["from_start"] += 1
        self._open()
        return self._forward(i)

    def jpeg(self, i: int) -> bytes:
        with self._lock:
            if i in self._cache:
                self._cache.move_to_end(i)
                return self._cache[i]
            ok, buf = self._cv2.imencode(".jpg", self.image(i), [self._cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise InputError(f"frame {i} could not be made into a picture")
            data = buf.tobytes()
            self._cache[i] = data
            while len(self._cache) > 48:
                self._cache.popitem(last=False)
            return data

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


# ---- the server -----------------------------------------------------------------------------------------------------

PostFn = Callable[[str, dict[str, Any]], "tuple[str, dict[str, Any]] | None"]


def make_handler(app: Any, page: str) -> type[BaseHTTPRequestHandler]:
    """app has frames (Frames), lock, state(), post(path, body) -> (message, extra) or None for an unknown path, and
    optionally get(path) -> a JSON object or None."""

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(rio.jsonable(obj)).encode(), "application/json")

        def _refused(self, post: bool) -> str:
            port = self.server.server_address[1]
            host = (self.headers.get("Host") or "").lower()
            if host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                return "this page answers only on 127.0.0.1 or localhost"
            if not post:
                return ""
            origin = self.headers.get("Origin")
            if origin is not None and origin.lower() not in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}:
                return "a POST from another site is refused"
            if (self.headers.get("Sec-Fetch-Site") or "same-origin") not in ("same-origin", "none"):
                return "a POST from another site is refused"
            if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                return "a POST must be application/json"
            return ""

        def do_GET(self) -> None:  # noqa: N802
            why = self._refused(post=False)
            if why:
                return self._send(403, why.encode(), "text/plain")
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    return self._send(200, page.encode(), "text/html; charset=utf-8")
                if u.path == "/api/state":
                    return self._json(app.state())
                if u.path == "/frame":
                    return self._send(200, app.frames.jpeg(int(q.get("i", "0"))), "image/jpeg")
                got = app.get(u.path) if hasattr(app, "get") else None
                if got is not None:
                    return self._json(got)
            except (ValueError, OSError) as exc:  # shown on the page; the server keeps going
                return self._send(400, str(exc).encode(), "text/plain")
            self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            why = self._refused(post=True)
            if why:
                return self._send(403, why.encode(), "text/plain")
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if not 0 <= n <= MAX_BODY:
                return self._send(400, b"bad Content-Length", "text/plain")
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise InputError("the request body must be a JSON object")
                with app.lock:
                    got = app.post(urlparse(self.path).path, body)
                    if got is None:
                        return self._send(404, b"not found", "text/plain")
                    msg, extra = got
                    return self._json({"ok": True, "message": msg, "state": app.state(), **extra})
            except (ValueError, OSError) as exc:  # RallyError is a ValueError
                return self._send(400, str(exc).encode(), "text/plain")

    return H


def serve(app: Any, page: str, port: int = PORT) -> ThreadingHTTPServer:
    """The page's server, on this computer only (127.0.0.1). Port 0 picks a free port."""
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(app, page))


def start_in_thread(app: Any, page: str, port: int = 0) -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = serve(app, page, port)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return server, th


def run_page(app: Any, page: str, port: int, open_browser: bool, intro: Callable[[str], str]) -> int:
    """Serve until Ctrl+C. Returns 0."""
    import webbrowser

    try:
        server = serve(app, page, port)
    except OSError as exc:
        raise InputError(f"port {port} is busy or refused ({exc}); give another with --port") from exc
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(intro(url), flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
        app.frames.close()
    return 0


def page_problems(page: str, keys: tuple[str, ...], routes: tuple[str, ...]) -> list[str]:
    """Static checks of a page: offline, its keys handled, the product colours, labels and visible focus."""
    problems = []
    if any(s in page for s in ("http://", "https://", "<link", "<script src", "@import")):
        problems.append("the page loads something from the network")
    problems += [f"key {k} is not handled" for k in keys if k not in page]
    problems += [f"colour {c} is missing" for c in ("#FF8A3D", "#5BE7F0") if c not in page]
    if page.count("aria-label") < 4:
        problems.append("the canvases and controls are not labelled")
    if ":focus-visible" not in page:
        problems.append("no visible focus style")
    problems += [f"route {r} is never called" for r in routes if r not in page]
    return problems


# ---- the style and the viewer the two pages share -------------------------------------------------------------------
# Light panels with the browser's own text shade (rallytrack's spelling rule keeps the CSS free of that property's
# name): warnings by a red bar and bold text, the product's orange for the person's clicks, cyan for what the fit puts
# there.

STYLE = r"""
<style>
:root{--orange:#FF8A3D;--cyan:#5BE7F0}
*{box-sizing:border-box}body{margin:0;background:#f4f5f7;font:14px/1.45 -apple-system,system-ui,sans-serif}
header{padding:10px 14px;border-bottom:1px solid #d3d8de;background:#fff}h1{font-size:18px;margin:0 0 4px}
h2{font-size:15px;margin:12px 0 4px}.small{font-size:12px}
.note{border-left:4px solid var(--orange);background:#fff5ec;padding:5px 10px;margin:6px 0 0;max-width:120ch}
.warn{border-left:4px solid #b3261e;background:#fdecea;padding:4px 8px;margin:4px 0;font-weight:600}
.good{border-left:4px solid #2e7d4f;background:#e9f6ee;padding:4px 8px;margin:4px 0}
.badge{background:var(--orange);border-radius:4px;padding:1px 6px;font-weight:700}
main{display:grid;grid-template-columns:minmax(0,1fr) 400px;gap:12px;padding:12px}
@media(max-width:1050px){main{grid-template-columns:1fr}}
.panel{background:#fff;border:1px solid #d3d8de;border-radius:10px;padding:10px;min-width:0}
canvas{display:block;background:#000;border-radius:6px;max-width:100%}#view{width:100%;cursor:crosshair}
#loupe{width:320px;height:320px;cursor:crosshair}
button{font:inherit;background:#fff;border:1px solid #aab2bc;border-radius:7px;padding:5px 9px;cursor:pointer}
button:hover{background:#eef1f4}button:disabled{opacity:.5;cursor:default}
button.sel{background:var(--cyan);border:1px solid #1f8f98;font-weight:700}
button:focus-visible,input:focus-visible,select:focus-visible,canvas:focus-visible,li:focus-visible{
outline:3px solid #1356b8;outline-offset:2px}
.row{display:flex;gap:6px;align-items:baseline;flex-wrap:wrap;margin:6px 0}
kbd{background:#eef0f3;border:1px solid #c4cad1;border-radius:4px;padding:0 5px;font-size:12px}
input[type=number]{font:inherit;width:7em;padding:2px 5px}input[type=range]{flex:1;min-width:160px}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{border-bottom:1px solid #e1e5e9;padding:3px 4px;
text-align:left;vertical-align:top}tr.flag td{font-weight:700;background:#fdecea}tr.cur td{background:#e6fbfc}
.list{max-height:330px;overflow:auto}ol.items{margin:0;padding-left:22px}ol.items li{padding:1px 2px}
#msg{min-height:1.5em}#msg.err{font-weight:700;border-left:4px solid #b3261e;padding-left:6px}
</style>"""[1:]

JS_VIEWER = r"""
const V=document.getElementById('view'),vx=V.getContext('2d');
const L=document.getElementById('loupe'),lx=L.getContext('2d'),LS=320;
let st=null,fi=0,want=0,img=null,zc=null,zf=6;const cache=new Map();
function $(id){return document.getElementById(id)}
function say(t,bad){const m=$('msg');m.textContent=t||'';m.className=bad?'err':''}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function api(path,body){const opt=body===undefined?{}:{method:'POST',
 headers:{'Content-Type':'application/json'},body:JSON.stringify(body)};
 const r=await fetch(path,opt);const t=await r.text();if(!r.ok)throw new Error(t||r.statusText);
 return t?JSON.parse(t):{}}
async function post(path,body){try{const r=await api(path,body);if(r.state)st=r.state;
 say(r.message||'');render();return r}catch(e){say(e.message,true);return null}}
function getImg(i){if(cache.has(i))return cache.get(i);const im=new Image();im.src='/frame?i='+i;
 cache.set(i,im);if(cache.size>40)cache.delete(cache.keys().next().value);return im}
function setFrame(i){const n=st.meta.n_frames;want=Math.max(0,Math.min(n-1,i|0));const k=want,im=getImg(k);
 const show=()=>{if(k!==want)return;fi=k;img=im;$('scrub').value=fi;$('fnum').value=fi;frameInfo();draw()};
 const bad=()=>say('frame '+k+' could not be read',true);
 if(im.complete){if(im.naturalWidth)show();else bad()}else{im.onload=show;im.onerror=bad}}
function sz(){return st.meta.size}
function cv(u,s,o){return (u+0.5-o)*s}
function cross(c,x,y,col,r){c.strokeStyle=col;c.lineWidth=2;c.beginPath();c.moveTo(x-r,y);c.lineTo(x+r,y);
 c.moveTo(x,y-r);c.lineTo(x,y+r);c.stroke()}
function ring(c,x,y,col,r){c.strokeStyle=col;c.lineWidth=2;c.beginPath();c.arc(x,y,r,0,7);c.stroke()}
function poly(c,p,s,ox,oy){c.beginPath();p.forEach((q,k)=>{const x=cv(q[0],s,ox),y=cv(q[1],s,oy);
 if(k)c.lineTo(x,y);else c.moveTo(x,y)});c.stroke()}
function draw(){if(!st||!img)return;const [w,h]=sz();V.width=Math.min(1280,w);V.height=Math.round(V.width*h/w);
 const s=V.width/w;vx.drawImage(img,0,0,V.width,V.height);if(!zc)zc=[w/2,h/2];overlay(vx,s,0,0,false);
 const half=LS/(2*zf);vx.strokeStyle='#5BE7F0';vx.lineWidth=1;
 vx.strokeRect((zc[0]+0.5-half)*s,(zc[1]+0.5-half)*s,2*half*s,2*half*s);loupe()}
function loupe(){const half=LS/(2*zf),ox=zc[0]+0.5-half,oy=zc[1]+0.5-half;lx.imageSmoothingEnabled=false;
 lx.fillStyle='#000';lx.fillRect(0,0,LS,LS);lx.drawImage(img,ox,oy,2*half,2*half,0,0,LS,LS);
 overlay(lx,zf,ox,oy,true);lx.strokeStyle='#5BE7F0';lx.lineWidth=1;const m=LS/2;lx.beginPath();
 lx.moveTo(m-30,m);lx.lineTo(m-6,m);lx.moveTo(m+6,m);lx.lineTo(m+30,m);lx.moveTo(m,m-30);lx.lineTo(m,m-6);
 lx.moveTo(m,m+6);lx.lineTo(m,m+30);lx.stroke();
 $('lpos').textContent='loupe on ['+zc[0].toFixed(1)+', '+zc[1].toFixed(1)+'] x'+zf}
function zoom(k){zf=Math.max(2,Math.min(32,zf*k));draw()}
function canvasXY(e,el){const b=el.getBoundingClientRect();return [(e.clientX-b.left)*el.width/b.width,
 (e.clientY-b.top)*el.height/b.height]}
V.addEventListener('click',e=>{const [x,y]=canvasXY(e,V),s=V.width/sz()[0];zc=[x/s-0.5,y/s-0.5];draw()});
L.addEventListener('click',e=>{const [a,b]=canvasXY(e,L),half=LS/(2*zf);
 place(zc[0]+0.5-half+a/zf-0.5,zc[1]+0.5-half+b/zf-0.5)});
function moveLoupe(dx,dy){zc=[zc[0]+dx,zc[1]+dy];draw()}
function typing(e){const t=e.target.tagName;return t==='INPUT'||t==='SELECT'||t==='TEXTAREA'}
function viewerKeys(e,big){const k=e.key,d=e.shiftKey?5:0.5;
 if(k==='ArrowLeft'){moveLoupe(-d,0);return true}if(k==='ArrowRight'){moveLoupe(d,0);return true}
 if(k==='ArrowUp'){moveLoupe(0,-d);return true}if(k==='ArrowDown'){moveLoupe(0,d);return true}
 if(k==='Enter'){place(zc[0],zc[1]);return true}if(k==='+'||k==='='){zoom(1.5);return true}
 if(k==='-'){zoom(1/1.5);return true}if(k==='.'){setFrame(fi+1);return true}if(k===','){setFrame(fi-1);return true}
 if(k===']'){setFrame(fi+big);return true}if(k==='['){setFrame(fi-big);return true}return false}
"""[1:]

VIEWER_HTML = r"""
<canvas id="view" tabindex="0" aria-label="the frame: click to aim the loupe"></canvas>
<div class="row"><button id="prev" type="button">Previous frame <kbd>,</kbd></button>
<input id="scrub" type="range" min="0" value="0" aria-label="frame of the clip">
<button id="next" type="button">Next frame <kbd>.</kbd></button>
<label>Frame <input id="fnum" type="number" min="0" value="0" aria-label="frame number"></label></div>
<div class="row"><span id="finfo"></span></div>
<div class="row"><canvas id="loupe" width="320" height="320" tabindex="0"
aria-label="the loupe: click the exact spot, or move with the arrow keys and press Enter"></canvas>
<div><div id="lpos" class="small"></div><p class="small">Click the frame to aim the loupe, then click the spot in the
loupe. Or move it with the arrow keys (<kbd>Shift</kbd> for 5 px) and press <kbd>Enter</kbd>.
<kbd>+</kbd> <kbd>-</kbd> zoom.</p></div></div>
<p id="msg" role="status" aria-live="polite"></p>
"""[1:]

JS_WIRE = r"""
$('prev').onclick=()=>setFrame(fi-1);$('next').onclick=()=>setFrame(fi+1);
$('scrub').oninput=e=>setFrame(+e.target.value);$('fnum').onchange=e=>setFrame(+e.target.value);
async function start(){try{st=await api('/api/state');if(typeof before==='function')await before()}
 catch(e){say(e.message,true);return}
 $('scrub').max=st.meta.n_frames-1;render();setFrame(firstFrame())}
start();
"""[1:]
