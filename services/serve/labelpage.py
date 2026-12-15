"""Click the court and each serve's bounce on a page in your browser, served from this computer only. Owner: aryan.

    python -m serve label --clip ../data/raw/serve/2026-12-20/back_fence.mov --session 2026-12-20
    python -m serve label --mock                 # try the page on a drawn MOCK court, no clip needed

The page steps through the clip frame by frame. Click the big frame to choose where to look; the zoom on the right
shows that spot enlarged, and every point is placed by clicking in the zoom.

Court mode (key m switches): click the named court corners in the order shown (x = can't see it, Backspace =
undo). Spread them over the near and the far end; 8 or more lets the code measure its own error.

Serve mode, per serve: step to the first bounce (arrows: 1 frame, Shift+arrows: 10, [ and ]: 60) and click the
point where the ball meets the court (key b re-arms the bounce). Press v to overlay the frames either side and
click where the ball's path comes down to the court between them. Never click the ball on a frame where it is in
the air, and never its centre: the court mapping puts a ball in the air LONG, by about 7 x its height (20 to 40 cm
at 4K60 half a frame either side of the bounce). Step forwards onto the bounce where you can: forward steps read the
clip in order and are exact, while a backward step seeks, which on iPhone HEVC can be slow or land a frame off.
A click is recorded on the frame shown; while a new frame loads, clicks and c wait. Optional: c marks the current
frame as contact, a then a zoom click marks the toss apex (top of the ball's toss). Tag it: w wide, t T or y
body (the target you called), 1 first, 2 second, 3 flat out, i in, o out, n net, d damp ball. Enter saves the
serve, Esc clears it. Target and type stay for the next serve. s saves a labels snapshot (a new json file each time).

Every action is appended at once to the click log <out>/labels/<session>.jsonl (git-ignored), so closing the tab
or reloading loses nothing; a later save of the same serve replaces the earlier one. Frames are read from the clip
as you go and never saved. The server listens on 127.0.0.1 only, answers only requests addressed to 127.0.0.1 or
localhost on its own port, and takes only JSON POSTs from its own page (no other origin). Everything works offline
from local files.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from serve import court as ct
from serve import io, marks
from serve import labels as lb
from serve.errors import BadInputError

PORT = 8774
JPEG_QUALITY = 90
MAX_BODY = 65536  # bytes: a serve record is far smaller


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
            raise io.UnsafePathError(f"{self.log} is a symlink: serve never appends through one; give another "
                                     "--session")
        records = io.read_log(self.log) if self.log.exists() else []
        if self.log.exists() and self.log.stat().st_size and not records:
            raise BadInputError(f"{self.log} is not a serve click log (no JSON records): give another --session")
        old = marks.replay(records)["meta"]
        if records and not old:
            raise BadInputError(f"{self.log} has records but no meta line, so it cannot be tabled: give another "
                                "--session")
        if old and old.get("clip") != meta.get("clip"):
            raise BadInputError(f"{self.log} belongs to another clip ({old.get('clip')}): give another --session")
        self.meta = old or meta
        if not old:  # a new log, or an empty one: the meta line goes first
            io.append_record(self.log, dict(meta, kind="meta", at=_now()))

    def labels(self) -> dict[str, Any]:
        lab = marks.replay(io.read_log(self.log))
        lab["meta"] = self.meta
        return lab

    def state(self) -> dict[str, Any]:
        lab = self.labels()
        pts = lab["court_points"]
        nxt = next((n for n in ct.POINT_ORDER if n not in pts), None)
        ids = [s["id"] for s in lab["serves"]]
        k = len(ids) + 1
        while f"s{k:03d}" in ids:
            k += 1
        return {"meta": self.meta, "mock": self.meta.get("label") == lb.MOCK, "court_points": pts,
                "point_order": list(ct.POINT_ORDER), "point_help": ct.POINT_HELP, "next_point": nxt,
                "serves": lab["serves"], "next_id": f"s{k:03d}", "log": str(self.log)}

    def frame_jpeg(self, i: int) -> bytes:
        import cv2

        with self.lock:
            if i in self.cache:
                self.cache.move_to_end(i)
                return self.cache[i]
            img = self.frames.frame(int(i))
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise BadInputError(f"frame {i} could not be encoded")
            data = buf.tobytes()
            self.cache[i] = data
            while len(self.cache) > 16:
                self.cache.popitem(last=False)
            return data

    def court(self, body: dict[str, Any]) -> None:
        name = body.get("name")
        if name not in ct.POINTS:
            raise BadInputError(f"unknown court point {name!r}")
        xy = body.get("xy")
        if xy is not None:
            xy = marks._xy(xy, self.meta.get("size"), name)
        io.append_record(self.log, {"kind": "court", "name": name, "xy": xy, "frame": body.get("frame"), "at": _now()})

    def court_undo(self) -> None:
        io.append_record(self.log, {"kind": "court_undo", "at": _now()})

    def serve(self, body: dict[str, Any]) -> str:
        rec = marks.check_serve(body, self.meta)
        io.append_record(self.log, dict(rec, kind="serve", at=_now()))
        return rec["id"]

    def delete(self, sid: str) -> None:
        io.append_record(self.log, {"kind": "delete", "id": str(sid), "at": _now()})

    def snapshot(self) -> Path:
        lab = self.labels()
        name = io.new_name(self.log.parent, f"{self.log.stem}_labels", ".json")  # the log's own checked name
        return io.write_json(name, lb.stamp({"kind": "serve_labels", **lab},
                                            lb.MOCK if self.meta.get("label") == lb.MOCK else lb.MEASURED))


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Serve labels</title>

<style>
:root{--bg:#121417;--panel:#1c1f24;--line:#2c3138;--text:#e9ecef;--muted:#9aa3ad;

--orange:#FF8A3D;--cyan:#5BE7F0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);

font:14px/1.45 -apple-system,system-ui,sans-serif}
header{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:10px 14px;

border-bottom:1px solid var(--line)}
h1{font-size:17px;margin:0}.muted{color:var(--muted)}.badge{background:var(--orange);

color:#111;border-radius:4px;padding:1px 6px;font-weight:700}
main{display:grid;grid-template-columns:minmax(0,1fr) 500px;gap:12px;padding:12px}

@media(max-width:1100px){main{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;

padding:10px}
canvas{display:block;background:#000;border-radius:6px;max-width:100%}#view{

width:100%;cursor:crosshair}#zoom{width:480px;height:480px;cursor:crosshair}


button{font:inherit;color:var(--text);background:#262a31;border:1px solid var(--line);

border-radius:7px;padding:6px 10px;cursor:pointer}
button:hover{border-color:var(--muted)}button:focus-visible,input:focus-visible{

outline:2px solid var(--cyan);outline-offset:2px}
button[aria-pressed=true]{background:var(--cyan);color:#111;border-color:var(--cyan)}


.row{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:6px 0}

kbd{background:#2a2f37;border-radius:4px;padding:0 5px;font-size:12px}
input{font:inherit;background:#0f1114;color:var(--text);border:1px solid var(--line);

border-radius:6px;padding:4px 6px;width:100%}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{border-bottom:1px solid var(--line);

padding:2px 4px;text-align:left}
tr.sel{background:#2a3038}tbody tr{cursor:pointer}.list{max-height:220px;

overflow:auto}.err{color:#ff8f8f}
</style></head><body>
<header><h1>Serve labels</h1><span id="mock" class="badge" hidden>MOCK</span>
<button id="mCourt" type="button">Court <kbd>m</kbd></button><button id="mServe" type="button">

Serves <kbd>m</kbd></button>
<span id="finfo" class="muted"></span><span id="msg" class="muted" role="status" aria-live="polite">

</span></header>
<main><section class="panel"><canvas id="view" aria-label="the whole frame: click to choose where the zoom looks">

</canvas>
<div class="row muted"><kbd>&larr;</kbd><kbd>&rarr;</kbd> 1 frame, <kbd>Shift</kbd>

 10, <kbd>[</kbd><kbd>]</kbd> 60,
<kbd>g</kbd> go to frame, <kbd>z</kbd> zoom, <kbd>v</kbd> frames either side, <kbd>

s</kbd> save a labels snapshot</div></section>
<section class="panel">
<canvas id="zoom" width="480" height="480" aria-label="zoomed view: click here to place the point">

</canvas>
<div id="courtPanel"><p><b>Next court point:</b> <span id="nextPt"></span></p><p id="nextHelp" class="muted">

</p>
<div class="row"><button id="cant" type="button">Can't see it <kbd>x</kbd></button>

<button id="cundo" type="button">Undo <kbd>Backspace</kbd></button></div>
<div class="list"><table><thead><tr><th>point</th><th>pixel</th></tr></thead><tbody id="ptList">

</tbody></table></div></div>
<div id="servePanel" hidden><p><b>Serve <span id="sid"></span></b> <span id="arm" class="muted">

</span></p>
<p id="bounceHelp" class="muted">Bounce: click the point where the ball meets the court. Press

<kbd>v</kbd> to see the frames either side and click where its path comes down to the court

between them. Never click the ball in the air on a frame next to the bounce, and never its centre:

both land long, 20 to 40 cm at 60 fps.</p>
<div class="row">Target <button data-k="target" data-v="wide" type="button">wide <kbd>

w</kbd></button><button data-k="target" data-v="T" type="button">T <kbd>t</kbd></button>
<button data-k="target" data-v="body" type="button">body <kbd>y</kbd></button>

</div>
<div class="row">Type <button data-k="type" data-v="first" type="button">first <kbd>

1</kbd></button><button data-k="type" data-v="second" type="button">second <kbd>2</kbd>

</button><button data-k="type" data-v="flat" type="button">flat out <kbd>3</kbd></button>

</div>
<div class="row">Call <button data-k="call" data-v="in" type="button">in <kbd>i</kbd>

</button><button data-k="call" data-v="out" type="button">out <kbd>o</kbd></button>

<button data-k="call" data-v="net" type="button">net <kbd>n</kbd></button>
<button id="damp" type="button" aria-pressed="false">damp ball <kbd>d</kbd></button>

</div>
<div class="row muted" id="pts"></div>
<div class="row"><button id="bArm" type="button">Bounce <kbd>b</kbd></button><button id="aArm" type="button">

Toss apex <kbd>a</kbd></button><button id="cSet" type="button">Contact = this frame <kbd>

c</kbd></button></div>
<label class="muted" for="note">Note (optional)</label><input id="note" maxlength="300">


<div class="row"><button id="save" type="button">Save serve <kbd>Enter</kbd></button>

<button id="clear" type="button">Clear <kbd>Esc</kbd></button><button id="del" type="button">

Delete this serve</button></div>
<div class="list"><table><thead><tr><th>id</th><th>type</th><th>target</th><th>call</th>

<th>bounce</th><th>damp</th></tr></thead><tbody id="sList"></tbody></table></div></div>


</section></main><script>
let st=null,fi=0,want=0,img=null,zc=null,zf=4,onion=false,mode='court',

arm='bounce',cur=null;const cache=new Map();
const V=document.getElementById('view'),vx=V.getContext('2d'),Z=document.getElementById('zoom'),

zx=Z.getContext('2d');
async function j(u,o){const r=await fetch(u,o);if(!r.ok)throw new Error(await r.text());

return r.json()}
const post=(u,b)=>j(u,{method:'POST',headers:{'Content-Type':'application/json'}

,body:JSON.stringify(b||{})});
function say(t,bad){const m=document.getElementById('msg');m.textContent=t;

m.className=bad?'err':'muted'}
function blank(){const keep=cur||{};return{id:st.next_id,bounce:null,contact_frame:null,

apex:null,target:keep.target||null,type:keep.type||'first',call:null,damp:false,

note:''}}
function getImg(i){if(cache.has(i))return cache.get(i);const im=new Image();

im.src='/frame?i='+i;cache.set(i,im);if(cache.size>24)cache.delete(cache.keys().next().value);

return im}
async function refresh(){st=await j('/api/state');document.getElementById('mock').hidden=!st.mock;

if(!cur)cur=blank();draw();panels()}
function loading(){return want!==fi||!img||!img.complete}
function busy(){if(!loading())return false;say('wait: frame '+want+' is still loading');

return true}
function setFrame(i){const n=st.meta.n_frames;want=Math.max(0,Math.min(n-1,i));

const k=want,im=getImg(k);getImg(Math.min(n-1,k+1));
 const show=()=>{if(k!==want)return;fi=k;img=im;draw();

document.getElementById('finfo').textContent='frame '+fi+' of '+(n-1)+' · '+
(fi/st.meta.fps).toFixed(3)+' s'};
 if(im.complete){if(im.naturalWidth)show();else say('frame '+k+' could not be read',

true)}else{im.onload=show;im.onerror=()=>say('frame '+k+' could not be read',true)}}

function sz(){return st.meta.size}
function draw(){if(!st||!img||!img.complete)return;const [w,h]=sz();V.width=Math.min(1600,

w);V.height=Math.round(V.width*h/w);
 vx.drawImage(img,0,0,V.width,V.height);const s=V.width/w;if(!zc)zc=[w/2,

h/2];
 const half=240/zf;vx.strokeStyle='#5BE7F0';vx.lineWidth=1;vx.strokeRect((zc[0]-half)*s,

(zc[1]-half)*s,2*half*s,2*half*s);
 marks(vx,s,0,0);zoom()}
function cross(c,x,y,col,r){c.strokeStyle=col;c.lineWidth=2;c.beginPath();

c.moveTo(x-r,y);c.lineTo(x+r,y);c.moveTo(x,y-r);c.lineTo(x,y+r);c.stroke()}


function marks(c,s,ox,oy){for(const [k,p] of Object.entries(st.court_points)){

if(p)cross(c,(p[0]-ox)*s,(p[1]-oy)*s,'#5BE7F0',6)}
 if(cur&&cur.bounce)cross(c,(cur.bounce.xy[0]-ox)*s,(cur.bounce.xy[1]-oy)*s,

cur.bounce.frame===fi?'#FF8A3D':'#8a5a3a',8);
 if(cur&&cur.apex)cross(c,(cur.apex.xy[0]-ox)*s,(cur.apex.xy[1]-oy)*s,cur.apex.frame===fi?'#FF8A3D':'#8a5a3a',

8)}
function zoom(){const half=240/zf,x0=zc[0]-half,y0=zc[1]-half;zx.imageSmoothingEnabled=false;

zx.fillStyle='#000';zx.fillRect(0,0,480,480);
 zx.globalAlpha=1;zx.drawImage(img,x0,y0,2*half,2*half,0,0,480,480);
 if(onion){for(const d of[-1,1]){const o=getImg(fi+d);if(o.complete&&o.naturalWidth){

zx.globalAlpha=.35;zx.drawImage(o,x0,y0,2*half,2*half,0,0,480,480)}}zx.globalAlpha=1}


 marks(zx,zf,x0,y0);cross(zx,240,240,'rgba(255,255,255,.25)',10)}
function panels(){document.getElementById('courtPanel').hidden=mode!=='court';

document.getElementById('servePanel').hidden=mode!=='serve';
 document.getElementById('mCourt').setAttribute('aria-pressed',mode==='court');

document.getElementById('mServe').setAttribute('aria-pressed',mode==='serve');


 document.getElementById('nextPt').textContent=st.next_point||'all done (re-click any point from the list)';


 document.getElementById('nextHelp').textContent=st.next_point?st.point_help[st.next_point]:'';


 document.getElementById('ptList').innerHTML=st.point_order.map(n=>'<tr data-n="'+
n+'"><td>'+n+'</td><td>'+(n in st.court_points?
(st.court_points[n]?st.court_points[n].map(v=>v.toFixed(1)).join(', '):"can't see"):'')+
'</td></tr>').join('');

 document.querySelectorAll('#ptList tr').forEach(r=>r.onclick=()=>{st.next_point=r.dataset.n;

panels()});
 document.getElementById('sid').textContent=cur.id;document.getElementById('arm').textContent='next zoom click: '+
(arm==='apex'?'toss apex':'bounce');

 document.querySelectorAll('button[data-k]').forEach(b=>b.setAttribute('aria-pressed',

cur[b.dataset.k]===b.dataset.v));
 document.getElementById('damp').setAttribute('aria-pressed',!!cur.damp);

document.getElementById('note').value=cur.note||'';
 const f=p=>p?('frame '+p.frame):'-';document.getElementById('pts').textContent='bounce: '+
f(cur.bounce)+' · contact: '+(cur.contact_frame??'-')+' · apex: '+f(cur.apex);


 document.getElementById('sList').innerHTML=st.serves.map(s=>'<tr data-id="'+
s.id+'"'+(s.id===cur.id?' class="sel"':'')+'><td>'+s.id+'</td><td>'+s.type+
'</td><td>'+(s.target||'')+'</td><td>'+s.call+'</td><td>'+(s.bounce?s.bounce.frame:'')+
'</td><td>'+(s.damp?'yes':'')+'</td></tr>').join('');

 document.querySelectorAll('#sList tr').forEach(r=>r.onclick=()=>{
cur=JSON.parse(JSON.stringify(st.serves.find(s=>s.id===r.dataset.id)));

if(cur.bounce)setFrame(cur.bounce.frame);panels()})}
V.onclick=e=>{const r=V.getBoundingClientRect(),[w]=sz();const s=w/r.width;

zc=[(e.clientX-r.left)*s,(e.clientY-r.top)*s];draw()};
Z.onclick=async e=>{if(busy())return;const r=Z.getBoundingClientRect(),half=240/zf;const x=zc[0]-half+
(e.clientX-r.left)*(480/r.width)/zf,
y=zc[1]-half+(e.clientY-r.top)*(480/r.height)/zf;
 const xy=[Math.round(x*100)/100,Math.round(y*100)/100];
 if(mode==='court'){if(!st.next_point)return say('pick a point from the list to re-click it');

try{await post('/api/court',{name:st.next_point,xy:xy,frame:fi});await refresh();

say('saved')}catch(err){say(err.message,true)}return}
 if(arm==='apex'){cur.apex={frame:fi,xy:xy};arm='bounce'}else cur.bounce={

frame:fi,xy:xy};draw();panels()};
async function saveServe(){try{cur.note=document.getElementById('note').value;

const r=await post('/api/serve',cur);say('saved serve '+r.id);
 const keep={target:cur.target,type:cur.type};cur=null;await refresh();cur=Object.assign(blank(),

keep);panels()}catch(err){say(err.message,true)}}
document.querySelectorAll('button[data-k]').forEach(b=>b.onclick=()=>{cur[b.dataset.k]=b.dataset.v;

panels()});
document.getElementById('damp').onclick=()=>{cur.damp=!cur.damp;panels()}

;
document.getElementById('bArm').onclick=()=>{arm='bounce';panels()};document.getElementById('aArm').onclick=()=>{

arm='apex';panels()};
document.getElementById('cSet').onclick=()=>{if(busy())return;cur.contact_frame=fi;

panels()}

;document.getElementById('save').onclick=saveServe;
document.getElementById('clear').onclick=()=>{cur=Object.assign(blank(),{

target:cur.target,type:cur.type});panels();draw()};
document.getElementById('del').onclick=async()=>{
if(!st.serves.some(s=>s.id===cur.id))return say('this serve is not saved');

await post('/api/delete',{id:cur.id});cur=null;await refresh();say('deleted')}

;
document.getElementById('cant').onclick=async()=>{if(st.next_point){await post('/api/court',

{name:st.next_point,xy:null,frame:fi});await refresh()}};
document.getElementById('cundo').onclick=async()=>{await post('/api/court_undo');

await refresh()};
document.getElementById('mCourt').onclick=()=>{mode='court';panels()};document.getElementById('mServe').onclick=()=>{

mode='serve';panels()};
document.addEventListener('keydown',async e=>{if(e.target.tagName==='INPUT'){

if(e.key==='Enter')saveServe();return}if(e.metaKey||e.ctrlKey||!st)return;
 const k=e.key,step=e.shiftKey?10:1;
 if(k==='ArrowRight'||k==='.'){e.preventDefault();setFrame(want+step)}else if(k==='ArrowLeft'||k===','){

e.preventDefault();setFrame(want-step)}
 else if(k===']')setFrame(want+60);else if(k==='[')setFrame(want-60);
 else if(k==='g'){const v=prompt('Go to frame');if(v!==null&&!isNaN(+v))setFrame(+
v)}

 else if(k==='m'){mode=mode==='court'?'serve':'court';panels()}else if(k==='z'){

zf=zf>=8?2:zf*2;draw()}else if(k==='v'){onion=!onion;draw()}
 else if(k==='s'){try{const r=await post('/api/save');say('snapshot saved: '+
r.path)}
catch(err){say(err.message,true)}}
 else if(mode==='court'){if(k==='x')document.getElementById('cant').click();

else if(k==='Backspace'){e.preventDefault();document.getElementById('cundo').click()}

}
 else{const map={w:['target','wide'],t:['target','T'],y:['target','body'],'1':['type','first'],

'2':['type','second'],'3':['type','flat'],i:['call','in'],o:['call','out'],

n:['call','net']};
  if(map[k]){cur[map[k][0]]=map[k][1];panels()}else if(k==='d'){cur.damp=!cur.damp;

panels()}else if(k==='b'){arm='bounce';panels()}
  else if(k==='a'){arm='apex';panels()}else if(k==='c'){if(busy())return;cur.contact_frame=fi;

panels()}else if(k==='Enter'){e.preventDefault();saveServe()}
  else if(k==='Escape')document.getElementById('clear').click();else if(k==='j'&&cur.bounce)setFrame(cur.bounce.frame)}

});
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
            """Why this request is refused ("" when it is fine): it must be addressed to this computer on this port,
            and a POST must be JSON from the page itself (no other origin)."""
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"} | ({"127.0.0.1", "localhost"} if port == 80 else set())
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
                    raise BadInputError("the request body must be a JSON object")
                if self.path == "/api/court":
                    lab.court(body)
                elif self.path == "/api/court_undo":
                    lab.court_undo()
                elif self.path == "/api/serve":
                    return self._json({"ok": True, "id": lab.serve(body)})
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


def self_check(folder: Path, seed: int = 0) -> dict[str, bool]:
    """The page on MOCK frames, over a real local HTTP round trip: it builds, a frame comes back as a JPEG, a court
    click and a serve are saved at once, a reload keeps them, a bad serve is refused, a snapshot is written, and a
    POST from another site (or not JSON) and a request to another host name are refused."""
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from serve import camera as cm
    from serve import mock

    s = mock.make(n_first=2, n_second=1, n_flat=1, n_damp=1, gap_s=4.0, seed=seed, cam=cm.mock_camera())
    frames = mock.MockFrames(s, scale=0.125)
    meta = dict(s.meta, size=frames.info["size"], session="selfcheck")
    log = Path(folder) / "labels" / "selfcheck.jsonl"
    lab = Labeller(frames, log, meta)
    out = {"page builds": False, "frame is a jpeg": False, "court click saved at once": False,
           "serve saved at once": False, "reload keeps work": False, "bad serve refused": False,
           "snapshot written": False, "other-site or non-JSON post refused": False, "other host name refused": False}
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
        out["page builds"] = "Serve labels" in page and st["next_point"] == ct.POINT_ORDER[0] and st["mock"]
        jpg = urlopen(base + "/frame?i=10", timeout=10).read()
        out["frame is a jpeg"] = jpg[:2] == b"\xff\xd8"
        post("/api/court", {"name": ct.POINT_ORDER[0], "xy": [100.0, 50.0], "frame": 0})
        out["court click saved at once"] = len(io.read_log(log)) == 2
        rec = {"id": "s001", "bounce": {"frame": 30, "xy": [240.0, 120.0]}, "contact_frame": 10, "apex": None,
               "target": "wide", "type": "first", "call": "in", "damp": False, "note": "MOCK"}
        post("/api/serve", rec)
        out["serve saved at once"] = [x["id"] for x in marks.replay(io.read_log(log))["serves"]] == [rec["id"]]
        again = Labeller(frames, log, meta).state()
        out["reload keeps work"] = (again["court_points"] == {ct.POINT_ORDER[0]: [100.0, 50.0]}
                                    and len(again["serves"]) == 1 and again["next_id"] == "s002")
        try:
            post("/api/serve", dict(rec, id="s009", call="maybe"))
        except HTTPError as exc:
            out["bad serve refused"] = exc.code == 400 and len(marks.replay(io.read_log(log))["serves"]) == 1
        path = Path(post("/api/save", {})["path"])
        snap = json.loads(path.read_text(encoding="utf-8"))
        out["snapshot written"] = snap["report_only"] is True and snap["label"] == lb.MOCK and len(snap["serves"]) == 1
        codes = []
        n_before = len(io.read_log(log))
        for headers in ({"Content-Type": "application/json", "Origin": "http://evil.example"},
                        {"Content-Type": "text/plain"}):
            try:
                urlopen(Request(base + "/api/serve", data=json.dumps(dict(rec, id="s077")).encode(), headers=headers),
                        timeout=10)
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
    """Static checks of the page text: offline (no external URL), every key the docstring promises is handled,
    the two product colours, and labelled canvases."""
    problems = []
    if "http://" in page or "https://" in page or "<link" in page or "src=\"http" in page:
        problems.append("the page loads something from the network")
    for key in ("'ArrowRight'", "'ArrowLeft'", "']'", "'['", "'g'", "'m'", "'z'", "'v'", "'s'", "'x'", "'Backspace'",
                "w:[", "t:[", "y:[", "'1':[", "'2':[", "'3':[", "i:[", "o:[", "n:[", "'d'", "'b'", "'a'", "'c'",
                "'Enter'", "'Escape'"):
        if key not in page:
            problems.append(f"key {key} is not handled")
    for colour in ("#FF8A3D", "#5BE7F0"):
        if colour not in page:
            problems.append(f"colour {colour} is missing")
    if page.count("aria-label") < 2:
        problems.append("the canvases have no labels")
    for route in ("/api/state", "/frame?i=", "/api/court", "/api/court_undo", "/api/serve", "/api/delete", "/api/save"):
        if route not in page:
            problems.append(f"route {route} is never called")
    return problems

