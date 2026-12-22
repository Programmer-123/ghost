"""Click the crease corners and each delivery's pitching point on a page in your browser, on this computer only.
Owner: aryan.

    python -m bowltarget label --clip ../data/raw/nets/2026-12-20/behind_bowler.mov --session nets-2026-12-20 \\
        --config ../data/raw/nets/2026-12-20
    python -m bowltarget label --mock            # try the page on a drawn MOCK pitch, no clip needed

The page and its server are serve's label page (services/serve/labelpage.py, aryan, 13 Dec 2026), copied with
credit because nothing outside serve may import it, and changed from serves to deliveries. It steps through the clip
frame by frame. Click the big frame to choose where to look; the zoom on the right shows that spot enlarged, and
every point is placed by clicking in the zoom.

Pitch mode (key m switches): click the named crease corners in the order shown (x = can't see it, Backspace =
undo). The two creases at the batter's end are the least; the bowler's popping crease and any tape marks help the
middle of the pitch, where lengths are judged.

Delivery mode, per delivery: pick its block (keys 1 to 9 pick the session's blocks in order), step to the frame
where the ball lands (arrows: 1 frame, Shift+arrows: 10, [ and ]: 60) and click the point where the ball meets the
pitch. Press v to overlay the frames either side and click where its path comes down to the pitch between them.
Never click the ball in the air, and never its centre: the ground mapping puts a ball in the air further from the
camera than it is (from behind the bowler: too full). f marks a full toss (it did not pitch), n a delivery not seen;
neither has a pitching point and neither is ever judged. r types a radar reading (km/h, optional). Enter saves the
delivery, Esc clears it; the block stays for the next one. s saves a labels snapshot (a new json file each time).

Every action is appended at once to the click log <out>/labels/<session>.jsonl (git-ignored), so closing the tab
loses nothing; a later save of the same delivery replaces the earlier one. Frames are read from the clip as you go
and never saved. The server listens on 127.0.0.1 only, answers only requests addressed to 127.0.0.1 or localhost on
its own port, and takes only JSON POSTs from its own page. Everything works offline.
"""

from __future__ import annotations

import argparse
import json
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from bowltarget import io
from bowltarget import labels as lb
from bowltarget import pitch as pt
from bowltarget.io import BowlError

PORT = 8775
JPEG_QUALITY = 90
MAX_BODY = 65536


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Labeller:
    """The page's state: a frame source, and the click log it appends to."""

    def __init__(self, frames: Any, log_path: Path, meta: dict[str, Any]):
        self.frames = frames
        self.log = Path(log_path)
        self.lock = threading.Lock()
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        if self.log.is_symlink():
            raise io.UnsafePathError(f"{self.log} is a symlink: bowltarget never appends through one")
        records = io.read_log(self.log) if self.log.exists() else []
        if self.log.exists() and self.log.stat().st_size and not records:
            raise BowlError(f"{self.log} is not a bowltarget click log (no JSON records): give another --session")
        old = lb.replay(records)["meta"]
        if records and not old:
            raise BowlError(f"{self.log} has records but no meta line: give another --session")
        if old and old.get("clip") != meta.get("clip"):
            raise BowlError(f"{self.log} belongs to another clip ({old.get('clip')}): give another --session")
        self.meta = old or meta
        if not old:
            io.append_record(self.log, dict(meta, kind="meta", at=_now()))

    def labels(self) -> dict[str, Any]:
        lab = lb.replay(io.read_log(self.log))
        lab["meta"] = self.meta
        return lab

    def state(self) -> dict[str, Any]:
        lab = self.labels()
        pts = lab["pitch_points"]
        nxt = next((n for n in pt.POINT_ORDER if n not in pts), None)
        ids = [d["id"] for d in lab["deliveries"]]
        k = len(ids) + 1
        while f"d{k:03d}" in ids:
            k += 1
        blocks = list(dict.fromkeys([*(self.meta.get("blocks") or []), *(d["block"] for d in lab["deliveries"])]))
        return {"meta": self.meta, "mock": self.meta.get("label") == lb.MOCK, "pitch_points": pts,
                "point_order": list(pt.POINT_ORDER), "point_help": pt.POINT_HELP, "next_point": nxt,
                "deliveries": lab["deliveries"], "next_id": f"d{k:03d}", "blocks": blocks or ["B1"],
                "log": str(self.log)}

    def frame_jpeg(self, i: int) -> bytes:
        import cv2

        with self.lock:
            if i in self.cache:
                self.cache.move_to_end(i)
                return self.cache[i]
            img = self.frames.frame(int(i))
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise BowlError(f"frame {i} could not be encoded")
            data = buf.tobytes()
            self.cache[i] = data
            while len(self.cache) > 16:
                self.cache.popitem(last=False)
            return data

    def pitch(self, body: dict[str, Any]) -> None:
        name = body.get("name")
        if name not in pt.POINTS:
            raise BowlError(f"unknown pitch point {name!r}")
        p = body.get("xy")
        if p is not None:
            p = lb.xy(p, self.meta.get("size"), name)
        io.append_record(self.log, {"kind": "pitch", "name": name, "xy": p, "frame": body.get("frame"), "at": _now()})

    def pitch_undo(self) -> None:
        io.append_record(self.log, {"kind": "pitch_undo", "at": _now()})

    def delivery(self, body: dict[str, Any]) -> str:
        rec = lb.check_delivery(body, self.meta)
        io.append_record(self.log, dict(rec, kind="delivery", at=_now()))
        return rec["id"]

    def delete(self, did: str) -> None:
        io.append_record(self.log, {"kind": "delete", "id": str(did), "at": _now()})

    def snapshot(self) -> Path:
        lab = self.labels()
        name = io.new_name(self.log.parent, f"{self.log.stem}_labels", ".json")
        return io.write_json(name, io.stamp({"kind": "bowl_labels", **lab},
                                            lb.MOCK if self.meta.get("label") == lb.MOCK else lb.MEASURED))


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Bowling labels</title>
<style>
:root{--bg:#000;--panel:#07080b;--line:#2a2d33;--text:#edeff5;--muted:#a9b0be;--orange:#FF8A3D;--cyan:#5BE7F0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,sans-serif}
header{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:10px 14px;border-bottom:1px solid var(--line)}
h1{font-size:17px;font-weight:300;margin:0}.muted{color:var(--muted)}
.badge{border:1px dashed #E8B84A;color:#E8B84A;padding:1px 6px;font:12px ui-monospace,monospace}
main{display:grid;grid-template-columns:minmax(0,1fr) 500px;gap:12px;padding:12px}
@media(max-width:1100px){main{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);padding:10px}
canvas{display:block;background:#000;max-width:100%}#view{width:100%;cursor:crosshair}
#zoom{width:480px;height:480px;cursor:crosshair}
button{font:inherit;color:var(--text);background:#111318;border:1px solid var(--line);padding:6px 10px;
cursor:pointer;min-height:36px}
button:hover{border-color:var(--muted)}button:focus-visible,input:focus-visible{outline:2px solid var(--cyan);
outline-offset:2px}button[aria-pressed=true]{border-color:var(--text);color:var(--text);background:#1d2027}
.row{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:6px 0}
kbd{background:#1d2027;padding:0 5px;font-size:12px}
input{font:inherit;background:#000;color:var(--text);border:1px solid var(--line);padding:4px 6px;width:100%}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{border-bottom:1px solid var(--line);padding:2px 4px;
text-align:left}tr.sel{background:#1d2027}tbody tr{cursor:pointer}.list{max-height:220px;overflow:auto}
.err{color:#ff8f8f}
</style></head><body>
<header><h1>Bowling labels</h1><span id="mock" class="badge" hidden>MOCK</span>
<button id="mPitch" type="button">Pitch corners <kbd>m</kbd></button>
<button id="mDel" type="button">Deliveries <kbd>m</kbd></button>
<span id="finfo" class="muted"></span><span id="msg" class="muted" role="status" aria-live="polite"></span></header>
<main><section class="panel"><canvas id="view" aria-label="the whole frame: click to choose where the zoom looks">
</canvas>
<div class="row muted"><kbd>&larr;</kbd><kbd>&rarr;</kbd> 1 frame, <kbd>Shift</kbd> 10, <kbd>[</kbd><kbd>]</kbd> 60,
<kbd>g</kbd> go to frame, <kbd>z</kbd> zoom, <kbd>v</kbd> frames either side, <kbd>s</kbd> save a labels snapshot
</div></section>
<section class="panel">
<canvas id="zoom" width="480" height="480" aria-label="zoomed view: click here to place the point"></canvas>
<div id="pitchPanel"><p><b>Next pitch point:</b> <span id="nextPt"></span></p><p id="nextHelp" class="muted"></p>
<div class="row"><button id="cant" type="button">Can't see it <kbd>x</kbd></button>
<button id="pundo" type="button">Undo <kbd>Backspace</kbd></button></div>
<div class="list"><table><thead><tr><th>point</th><th>pixel</th></tr></thead><tbody id="ptList"></tbody></table>
</div></div>
<div id="delPanel" hidden><p><b>Delivery <span id="did"></span></b> <span id="res" class="muted"></span></p>
<p class="muted">Click the point where the ball meets the pitch. Press <kbd>v</kbd> to see the frames either side
and click where its path comes down to the pitch between them. Never the ball in the air, never its centre.</p>
<div class="row" id="blocks" role="group" aria-label="Block"></div>
<div class="row">Result <button data-r="pitched" type="button">pitched <kbd>p</kbd></button>
<button data-r="full_toss" type="button">full toss <kbd>f</kbd></button>
<button data-r="not_seen" type="button">not seen <kbd>n</kbd></button></div>
<label class="muted" for="pace">Radar, km/h (optional) <kbd>r</kbd></label><input id="pace" inputmode="decimal">
<label class="muted" for="note">Note (optional)</label><input id="note" maxlength="300">
<div class="row"><button id="save" type="button">Save delivery <kbd>Enter</kbd></button>
<button id="clear" type="button">Clear <kbd>Esc</kbd></button>
<button id="del" type="button">Delete this delivery</button></div>
<div class="list"><table><thead><tr><th>id</th><th>block</th><th>result</th><th>frame</th><th>radar</th></tr>
</thead><tbody id="dList"></tbody></table></div></div>
</section></main><script>
let st=null,fi=0,want=0,img=null,zc=null,zf=4,onion=false,mode='pitch',cur=null;const cache=new Map();
const V=document.getElementById('view'),vx=V.getContext('2d'),Z=document.getElementById('zoom'),
zx=Z.getContext('2d'),$=id=>document.getElementById(id);
async function j(u,o){const r=await fetch(u,o);if(!r.ok)throw new Error(await r.text());return r.json()}
const post=(u,b)=>j(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});
function say(t,bad){const m=$('msg');m.textContent=t;m.className=bad?'err':'muted'}
function blank(){const keep=cur||{};return{id:st.next_id,block:keep.block||st.blocks[0],result:'pitched',
pitch:null,pace_kph:null,note:''}}
function getImg(i){if(cache.has(i))return cache.get(i);const im=new Image();im.src='/frame?i='+i;cache.set(i,im);
if(cache.size>24)cache.delete(cache.keys().next().value);return im}
async function refresh(){st=await j('/api/state');$('mock').hidden=!st.mock;if(!cur)cur=blank();draw();panels()}
function loading(){return want!==fi||!img||!img.complete}
function busy(){if(!loading())return false;say('wait: frame '+want+' is still loading');return true}
function setFrame(i){const n=st.meta.n_frames;want=Math.max(0,Math.min(n-1,i));const k=want,im=getImg(k);
getImg(Math.min(n-1,k+1));
const show=()=>{if(k!==want)return;fi=k;img=im;draw();$('finfo').textContent='frame '+fi+' of '+(n-1)+' · '+
(fi/st.meta.fps).toFixed(3)+' s'};
if(im.complete){if(im.naturalWidth)show();else say('frame '+k+' could not be read',true)}else{im.onload=show;
im.onerror=()=>say('frame '+k+' could not be read',true)}}
function sz(){return st.meta.size}
function draw(){if(!st||!img||!img.complete)return;const [w,h]=sz();V.width=Math.min(1600,w);
V.height=Math.round(V.width*h/w);vx.drawImage(img,0,0,V.width,V.height);const s=V.width/w;if(!zc)zc=[w/2,h/2];
const half=240/zf;vx.strokeStyle='#5BE7F0';vx.lineWidth=1;vx.strokeRect((zc[0]-half)*s,(zc[1]-half)*s,2*half*s,
2*half*s);marks(vx,s,0,0);zoom()}
function cross(c,x,y,col,r){c.strokeStyle=col;c.lineWidth=2;c.beginPath();c.moveTo(x-r,y);c.lineTo(x+r,y);
c.moveTo(x,y-r);c.lineTo(x,y+r);c.stroke()}
function marks(c,s,ox,oy){for(const p of Object.values(st.pitch_points)){if(p)cross(c,(p[0]-ox)*s,(p[1]-oy)*s,
'#5BE7F0',6)}if(cur&&cur.pitch)cross(c,(cur.pitch.xy[0]-ox)*s,(cur.pitch.xy[1]-oy)*s,
cur.pitch.frame===fi?'#FF8A3D':'#8a5a3a',8)}
function zoom(){const half=240/zf,x0=zc[0]-half,y0=zc[1]-half;zx.imageSmoothingEnabled=false;zx.fillStyle='#000';
zx.fillRect(0,0,480,480);zx.globalAlpha=1;zx.drawImage(img,x0,y0,2*half,2*half,0,0,480,480);
if(onion){for(const d of[-1,1]){const o=getImg(fi+d);if(o.complete&&o.naturalWidth){zx.globalAlpha=.35;
zx.drawImage(o,x0,y0,2*half,2*half,0,0,480,480)}}zx.globalAlpha=1}marks(zx,zf,x0,y0);
cross(zx,240,240,'rgba(255,255,255,.25)',10)}
function esc(t){return String(t).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function panels(){$('pitchPanel').hidden=mode!=='pitch';$('delPanel').hidden=mode!=='del';
$('mPitch').setAttribute('aria-pressed',mode==='pitch');$('mDel').setAttribute('aria-pressed',mode==='del');
$('nextPt').textContent=st.next_point||'all done (re-click any point from the list)';
$('nextHelp').textContent=st.next_point?st.point_help[st.next_point]:'';
$('ptList').innerHTML=st.point_order.map(n=>'<tr data-n="'+n+'"><td>'+n+'</td><td>'+(n in st.pitch_points?
(st.pitch_points[n]?st.pitch_points[n].map(v=>v.toFixed(1)).join(', '):"can't see"):'')+'</td></tr>').join('');
document.querySelectorAll('#ptList tr').forEach(r=>r.onclick=()=>{st.next_point=r.dataset.n;panels()});
$('did').textContent=cur.id;$('res').textContent=cur.result==='pitched'?(cur.pitch?'pitched at frame '+
cur.pitch.frame:'next zoom click: where it pitched'):(cur.result==='full_toss'?'a full toss: no pitching point':
'not seen: no pitching point');
$('blocks').innerHTML='Block '+st.blocks.map((b,i)=>'<button type="button" data-b="'+esc(b)+'" aria-pressed="'+
(cur.block===b)+'">'+esc(b)+(i<9?' <kbd>'+(i+1)+'</kbd>':'')+'</button>').join('');
document.querySelectorAll('#blocks button').forEach(b=>b.onclick=()=>{cur.block=b.dataset.b;panels()});
document.querySelectorAll('button[data-r]').forEach(b=>b.setAttribute('aria-pressed',cur.result===b.dataset.r));
$('pace').value=cur.pace_kph??'';$('note').value=cur.note||'';
$('dList').innerHTML=st.deliveries.map(d=>'<tr data-id="'+esc(d.id)+'"'+(d.id===cur.id?' class="sel"':'')+'><td>'+
esc(d.id)+'</td><td>'+esc(d.block)+'</td><td>'+d.result+'</td><td>'+(d.pitch?d.pitch.frame:'')+'</td><td>'+
(d.pace_kph??'')+'</td></tr>').join('');
document.querySelectorAll('#dList tr').forEach(r=>r.onclick=()=>{
cur=JSON.parse(JSON.stringify(st.deliveries.find(d=>d.id===r.dataset.id)));if(cur.pitch)setFrame(cur.pitch.frame);
panels()})}
function setResult(r){cur.result=r;if(r!=='pitched')cur.pitch=null;panels();draw()}
V.onclick=e=>{const r=V.getBoundingClientRect(),[w]=sz();const s=w/r.width;zc=[(e.clientX-r.left)*s,
(e.clientY-r.top)*s];draw()};
Z.onclick=async e=>{if(busy())return;const r=Z.getBoundingClientRect(),half=240/zf;
const x=zc[0]-half+(e.clientX-r.left)*(480/r.width)/zf,y=zc[1]-half+(e.clientY-r.top)*(480/r.height)/zf;
const xy=[Math.round(x*100)/100,Math.round(y*100)/100];
if(mode==='pitch'){if(!st.next_point)return say('pick a point from the list to re-click it');
try{await post('/api/pitch',{name:st.next_point,xy:xy,frame:fi});await refresh();say('saved')}
catch(err){say(err.message,true)}return}
cur.pitch={frame:fi,xy:xy};cur.result='pitched';draw();panels()};
async function saveDelivery(){try{cur.note=$('note').value;const p=$('pace').value.trim();
cur.pace_kph=p===''?null:Number(p);const r=await post('/api/delivery',cur);say('saved delivery '+r.id);
const keep={block:cur.block};cur=null;await refresh();cur=Object.assign(blank(),keep);panels()}
catch(err){say(err.message,true)}}
document.querySelectorAll('button[data-r]').forEach(b=>b.onclick=()=>setResult(b.dataset.r));
$('save').onclick=saveDelivery;
$('clear').onclick=()=>{cur=Object.assign(blank(),{block:cur.block});panels();draw()};
$('del').onclick=async()=>{if(!st.deliveries.some(d=>d.id===cur.id))return say('this delivery is not saved');
await post('/api/delete',{id:cur.id});cur=null;await refresh();say('deleted')};
$('cant').onclick=async()=>{if(st.next_point){await post('/api/pitch',{name:st.next_point,xy:null,frame:fi});
await refresh()}};
$('pundo').onclick=async()=>{await post('/api/pitch_undo');await refresh()};
$('mPitch').onclick=()=>{mode='pitch';panels()};$('mDel').onclick=()=>{mode='del';panels()};
document.addEventListener('keydown',async e=>{if(e.target.tagName==='INPUT'){if(e.key==='Enter')saveDelivery();
else if(e.key==='Escape')e.target.blur();return}if(e.metaKey||e.ctrlKey||!st)return;
const k=e.key,step=e.shiftKey?10:1;
if(k==='ArrowRight'||k==='.'){e.preventDefault();setFrame(want+step)}else if(k==='ArrowLeft'||k===','){
e.preventDefault();setFrame(want-step)}else if(k===']')setFrame(want+60);else if(k==='[')setFrame(want-60);
else if(k==='g'){const v=prompt('Go to frame');if(v!==null&&!isNaN(+v))setFrame(+v)}
else if(k==='m'){mode=mode==='pitch'?'del':'pitch';panels()}else if(k==='z'){zf=zf>=8?2:zf*2;draw()}
else if(k==='v'){onion=!onion;draw()}
else if(k==='s'){try{const r=await post('/api/save');say('snapshot saved: '+r.path)}catch(err){say(err.message,true)}}
else if(mode==='pitch'){if(k==='x')$('cant').click();else if(k==='Backspace'){e.preventDefault();$('pundo').click()}}
else{if(/^[1-9]$/.test(k)&&st.blocks[+k-1]){cur.block=st.blocks[+k-1];panels()}
else if(k==='p')setResult('pitched');else if(k==='f')setResult('full_toss');else if(k==='n')setResult('not_seen');
else if(k==='r'){e.preventDefault();$('pace').focus()}
else if(k==='Enter'){e.preventDefault();saveDelivery()}else if(k==='Escape')$('clear').click();
else if(k==='j'&&cur.pitch)setFrame(cur.pitch.frame)}});
refresh().then(()=>setFrame(0)).catch(err=>say(err.message,true));
</script></body></html>"""


def make_handler(lab: Labeller):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:  # quiet
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: object, code: int = 200) -> None:
            self._send(code, json.dumps(io.plain(obj)).encode(), "application/json")

        def _refused(self, post: bool) -> str:
            """Why this request is refused ("" when fine): it must be addressed to this computer on this port, and
            a POST must be JSON from the page itself (no other origin)."""
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if (self.headers.get("Host") or "").strip().lower() not in hosts:
                return "this page answers only requests to 127.0.0.1 or localhost on its own port"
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
                    return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                if u.path == "/api/state":
                    return self._json(lab.state())
                if u.path == "/frame":
                    return self._send(200, lab.frame_jpeg(int(q.get("i", "0"))), "image/jpeg")
            except Exception as exc:  # shown on the page; the server keeps going
                return self._send(500, str(exc).encode(), "text/plain")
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
                    raise BowlError("the request body must be a JSON object")
                if self.path == "/api/pitch":
                    lab.pitch(body)
                elif self.path == "/api/pitch_undo":
                    lab.pitch_undo()
                elif self.path == "/api/delivery":
                    return self._json({"ok": True, "id": lab.delivery(body)})
                elif self.path == "/api/delete":
                    lab.delete(str(body.get("id", "")))
                elif self.path == "/api/save":
                    return self._json({"ok": True, "path": str(lab.snapshot())})
                else:
                    return self._send(404, b"not found", "text/plain")
                return self._json({"ok": True})
            except Exception as exc:
                return self._send(400, str(exc).encode(), "text/plain")

    return H


def serve_page(lab: Labeller, port: int = PORT) -> ThreadingHTTPServer:
    """The page's server, on this computer only (127.0.0.1). Port 0 picks a free port."""
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(lab))


def run(a: argparse.Namespace) -> int:
    """python -m bowltarget label (cli.py)."""
    from bowltarget import mock

    out = io.out_folder(a.out)
    if a.mock:
        session = io.check_session(a.session or "mock-page")
        s = mock.make()
        frames: Any = mock.MockFrames(s, scale=0.5)
        meta = dict(s.meta, size=frames.info["size"], session=session)
    else:
        if not a.clip or not a.session:
            raise BowlError("give --clip and --session (and --config for the block names), or --mock to try the page")
        blocks: list[str] = []
        if a.config:
            from bowltarget.targets import plan

            blocks = list(plan(io.session_yaml(a.config)[1]).targets)
        frames = io.VideoFrames(a.clip)
        meta = {**frames.info, "session": io.check_session(a.session), "blocks": blocks, "label": lb.MEASURED}
    log = io.session_log(out, meta["session"])
    try:
        lab = Labeller(frames, log, meta)
    except Exception:
        frames.close()
        raise
    server = serve_page(lab, PORT if a.port is None else a.port)
    print(f"Label page: http://127.0.0.1:{server.server_address[1]}/  (Ctrl+C to stop). Every click is saved to "
          f"{log}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        frames.close()
    return 0


def self_check(folder: Path) -> dict[str, bool]:
    """The page on MOCK frames over a real local HTTP round trip: it builds, a frame comes back as a JPEG, a pitch
    click and a delivery are saved at once, a reload keeps them, a bad delivery is refused, a snapshot is written,
    and a POST from another site (or not JSON) and a request to another host name are refused."""
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from bowltarget import mock

    s = mock.make()
    frames = mock.MockFrames(s, scale=0.25)
    meta = dict(s.meta, size=frames.info["size"], session="selfcheck")
    log = Path(folder) / "labels" / "selfcheck.jsonl"
    lab = Labeller(frames, log, meta)
    out = {k: False for k in ("page builds", "frame is a jpeg", "pitch click saved at once",
                              "delivery saved at once", "reload keeps work", "bad delivery refused",
                              "snapshot written", "other-site or non-JSON post refused", "other host name refused")}
    server = serve_page(lab, 0)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(route: str, body: dict) -> dict:
        req = Request(base + route, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return json.loads(urlopen(req, timeout=10).read())

    try:
        page = urlopen(base + "/", timeout=10).read().decode()
        st = json.loads(urlopen(base + "/api/state", timeout=10).read())
        out["page builds"] = ("Bowling labels" in page and st["next_point"] == pt.POINT_ORDER[0] and st["mock"]
                              and st["blocks"] == list(mock.KINDS))
        out["frame is a jpeg"] = urlopen(base + "/frame?i=10", timeout=10).read()[:2] == b"\xff\xd8"
        post("/api/pitch", {"name": pt.POINT_ORDER[0], "xy": [100.0, 50.0], "frame": 0})
        out["pitch click saved at once"] = len(io.read_log(log)) == 2
        rec = {"id": "d001", "block": "good-length", "result": "pitched", "pitch": {"frame": 30, "xy": [240.0, 120.0]},
               "pace_kph": 117, "note": "MOCK"}
        post("/api/delivery", rec)
        out["delivery saved at once"] = [d["id"] for d in lb.replay(io.read_log(log))["deliveries"]] == ["d001"]
        again = Labeller(frames, log, meta).state()
        out["reload keeps work"] = (again["pitch_points"] == {pt.POINT_ORDER[0]: [100.0, 50.0]}
                                    and len(again["deliveries"]) == 1 and again["next_id"] == "d002")
        try:
            post("/api/delivery", dict(rec, id="d009", result="pitched", pitch=None))
        except HTTPError as exc:
            out["bad delivery refused"] = exc.code == 400 and len(lb.replay(io.read_log(log))["deliveries"]) == 1
        snap = json.loads(Path(post("/api/save", {})["path"]).read_text(encoding="utf-8"))
        out["snapshot written"] = snap["report_only"] is True and snap["label"] == lb.MOCK and len(
            snap["deliveries"]) == 1
        codes = []
        n_before = len(io.read_log(log))
        for headers in ({"Content-Type": "application/json", "Origin": "http://evil.example"},
                        {"Content-Type": "text/plain"}):
            try:
                urlopen(Request(base + "/api/delivery", data=json.dumps(dict(rec, id="d077")).encode(),
                                headers=headers), timeout=10)
                codes.append(200)
            except HTTPError as exc:
                codes.append(exc.code)
        out["other-site or non-JSON post refused"] = codes == [403, 403] and len(io.read_log(log)) == n_before
        try:
            urlopen(Request(base + "/api/state", headers={"Host": "evil.example"}), timeout=10)
        except HTTPError as exc:
            out["other host name refused"] = exc.code == 403
    finally:
        server.shutdown()
        server.server_close()
        frames.close()
    return out


def page_problems(page: str = PAGE) -> list[str]:
    """Static checks of the page text: offline, every key the docstring promises is handled, the two product
    colours, labelled canvases, and every route called."""
    problems = []
    if "http://" in page or "https://" in page or "<link" in page:
        problems.append("the page loads something from the network")
    for key in ("'ArrowRight'", "'ArrowLeft'", "']'", "'['", "'g'", "'m'", "'z'", "'v'", "'s'", "'x'", "'Backspace'",
                "/^[1-9]$/", "'p'", "'f'", "'n'", "'r'", "'Enter'", "'Escape'", "'j'"):
        if key not in page:
            problems.append(f"key {key} is not handled")
    for colour in ("#FF8A3D", "#5BE7F0"):
        if colour not in page:
            problems.append(f"colour {colour} is missing")
    if page.count("aria-label") < 2:
        problems.append("the canvases have no labels")
    for route in ("/api/state", "/frame?i=", "/api/pitch", "/api/pitch_undo", "/api/delivery", "/api/delete",
                  "/api/save"):
        if route not in page:
            problems.append(f"route {route} is never called")
    return problems


__all__ = ["Labeller", "PAGE", "page_problems", "run", "self_check", "serve_page"]
