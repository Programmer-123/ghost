"""The click page, served from this computer only: a still frame, a loupe, the guided list and the live check.
Owner: aryan.

Click the frame to aim the loupe, then click the mark in the loupe (or move the loupe with the arrow keys and press
Enter). The list asks for each mark in turn; x says it is not in view, Backspace undoes. After enough clicks the
page draws the court lines and marks where the fitted maps put them (cyan) over the clicks (orange), with each
click's error in pixels, and flags a click that the other clicks disagree with.

The server listens on 127.0.0.1 only, answers only requests addressed to 127.0.0.1 or localhost on its own port,
and takes only JSON POSTs from its own page (no other origin), as serve/labelpage.py does. The page loads nothing
from the network.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from mapclick import io

PORT = 8775
MAX_BODY = 4096

# The page is built from shared pieces (the style, the frame and loupe viewer, the input wiring) and the map's own
# pieces, so the bounce-mark page (markpage.py) reuses the same viewer. PAGE itself is unchanged by the split.
STYLE = r"""
<style>
:root{--bg:#121417;--panel:#1c1f24;--line:#2c3138;--text:#e9ecef;--muted:#a3acb6;--orange:#FF8A3D;
--cyan:#5BE7F0;--bad:#ff8f8f}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:14px/1.45 -apple-system,system-ui,sans-serif}
header{padding:10px 14px;border-bottom:1px solid var(--line)}h1{font-size:18px;margin:0 0 4px}
h2{font-size:15px;margin:12px 0 4px}.muted{color:var(--muted)}.err{color:var(--bad)}
.note{border:1px solid var(--orange);border-radius:8px;padding:6px 10px;margin:6px 0 0;max-width:110ch}
.badge{background:var(--orange);color:#111;border-radius:4px;padding:1px 6px;font-weight:700}
main{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:12px;padding:12px}
@media(max-width:1000px){main{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px;min-width:0}
canvas{display:block;background:#000;border-radius:6px;max-width:100%}#view{width:100%;cursor:crosshair}
#loupe{width:320px;height:320px;cursor:crosshair}
button{font:inherit;color:var(--text);background:#262a31;border:1px solid var(--line);border-radius:7px;
padding:5px 9px;cursor:pointer}button:hover{border-color:var(--muted)}
button:disabled{opacity:.5;cursor:default}
button:focus-visible,input:focus-visible,canvas:focus-visible{outline:2px solid var(--cyan);outline-offset:2px}
button.sel{background:var(--cyan);color:#111;border-color:var(--cyan)}
.row{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:6px 0}
kbd{background:#2a2f37;border-radius:4px;padding:0 5px;font-size:12px}
input[type=number]{font:inherit;background:#0f1114;color:var(--text);border:1px solid var(--line);
border-radius:6px;padding:3px 6px;width:7em}input[type=range]{flex:1;min-width:160px}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{border-bottom:1px solid var(--line);
padding:3px 4px;text-align:left;vertical-align:top}tr.flag td{color:var(--bad)}
.list{max-height:360px;overflow:auto}#check p{margin:4px 0}
</style>"""[1:]
JS_STATE = r"""
const V=document.getElementById('view'),vx=V.getContext('2d');
const L=document.getElementById('loupe'),lx=L.getContext('2d'),LS=320;
let st=null,fi=0,want=0,img=null,zc=null,zf=6,cur=null,showMap=true;const cache=new Map();
function $(id){return document.getElementById(id)}
function say(t,bad){const m=$('msg');m.textContent=t;m.className=bad?'err':'muted'}
async function api(path,body){const opt=body===undefined?{}:{method:'POST',
 headers:{'Content-Type':'application/json'},body:JSON.stringify(body)};
 const r=await fetch(path,opt);const t=await r.text();if(!r.ok)throw new Error(t||r.statusText);
 return t?JSON.parse(t):{}}
async function post(path,body){try{const r=await api(path,body);if(r.state)st=r.state;
 if(r.message)say(r.message);render();return r}catch(e){say(e.message,true);return null}}
"""[1:]
JS_FRAMES = r"""
function getImg(i){if(cache.has(i))return cache.get(i);const im=new Image();im.src='/frame?i='+i;
 cache.set(i,im);if(cache.size>24)cache.delete(cache.keys().next().value);return im}
function setFrame(i){const n=st.meta.n_frames;want=Math.max(0,Math.min(n-1,i|0));const k=want,im=getImg(k);
 const show=()=>{if(k!==want)return;fi=k;img=im;$('scrub').value=fi;$('fnum').value=fi;
  $('finfo').textContent='frame '+fi+' of '+(n-1)+' ('+(fi/st.meta.fps).toFixed(3)+' s)';draw()};
 const bad=()=>say('frame '+k+' could not be read',true);
 if(im.complete){if(im.naturalWidth)show();else bad()}else{im.onload=show;im.onerror=bad}}
function sz(){return st.meta.size}
function cv(u,s,o){return (u+0.5-o)*s}
function cross(c,x,y,col,r){c.strokeStyle=col;c.lineWidth=2;c.beginPath();c.moveTo(x-r,y);c.lineTo(x+r,y);
 c.moveTo(x,y-r);c.lineTo(x,y+r);c.stroke()}
function ring(c,x,y,col,r){c.strokeStyle=col;c.lineWidth=2;c.beginPath();c.arc(x,y,r,0,7);c.stroke()}
function poly(c,p,s,ox,oy){c.beginPath();p.forEach((q,k)=>{const x=cv(q[0],s,ox),y=cv(q[1],s,oy);
 if(k)c.lineTo(x,y);else c.moveTo(x,y)});c.stroke()}
"""[1:]
JS_VIEW = r"""
function draw(){if(!st||!img)return;const [w,h]=sz();V.width=Math.min(1280,w);V.height=Math.round(V.width*h/w);
 const s=V.width/w;vx.drawImage(img,0,0,V.width,V.height);if(!zc)zc=[w/2,h/2];overlay(vx,s,0,0,false);
 const half=LS/(2*zf);vx.strokeStyle='#5BE7F0';vx.lineWidth=1;
 vx.strokeRect((zc[0]+0.5-half)*s,(zc[1]+0.5-half)*s,2*half*s,2*half*s);loupe()}
function loupe(){const half=LS/(2*zf),ox=zc[0]+0.5-half,oy=zc[1]+0.5-half;lx.imageSmoothingEnabled=false;
 lx.fillStyle='#000';lx.fillRect(0,0,LS,LS);lx.drawImage(img,ox,oy,2*half,2*half,0,0,LS,LS);
 overlay(lx,zf,ox,oy,true);lx.strokeStyle='#5BE7F0';lx.lineWidth=1;const m=LS/2;lx.beginPath();
 lx.moveTo(m-30,m);lx.lineTo(m-6,m);lx.moveTo(m+6,m);lx.lineTo(m+30,m);lx.moveTo(m,m-30);lx.lineTo(m,m-6);
 lx.moveTo(m,m+6);lx.lineTo(m,m+30);lx.stroke();
 $('lpos').textContent='loupe centre ['+zc[0].toFixed(1)+', '+zc[1].toFixed(1)+'] x'+zf}
function fmt(v){return v===null||v===undefined?'':(+v).toFixed(1)}
"""[1:]
JS_INPUT = r"""
function zoom(k){zf=Math.max(2,Math.min(24,zf*k));draw()}
function canvasXY(e,el){const b=el.getBoundingClientRect();return [(e.clientX-b.left)*el.width/b.width,
 (e.clientY-b.top)*el.height/b.height]}
V.addEventListener('click',e=>{const [x,y]=canvasXY(e,V),s=V.width/sz()[0];zc=[x/s-0.5,y/s-0.5];draw()});
L.addEventListener('click',e=>{const [a,b]=canvasXY(e,L),half=LS/(2*zf);
 place(zc[0]+0.5-half+a/zf-0.5,zc[1]+0.5-half+b/zf-0.5)});
"""[1:]
_MAP_BODY = r"""
<header><h1>Map clicks <span id="mock" class="badge" hidden>MOCK session</span></h1>
<div id="where" class="muted"></div>
<p class="note" role="note"><b>These maps are a person's clicks.</b> <span id="who"></span> mapclick cannot
verify who clicked them or that each click is on the right mark: it only checks that the clicks agree with one
camera and one front wall.</p></header>
<main><section class="panel" aria-label="the frame">
<canvas id="view" tabindex="0" aria-label="the frame: click to aim the loupe"></canvas>
<div class="row"><button id="prev" type="button">Previous frame <kbd>,</kbd></button>
<input id="scrub" type="range" min="0" value="0" aria-label="frame of the clip">
<button id="next" type="button">Next frame <kbd>.</kbd></button>
<label>Frame <input id="fnum" type="number" min="0" value="0"></label></div>
<div class="row"><span id="finfo" class="muted"></span>
<label><input id="showMap" type="checkbox" checked> Show where the maps put the lines and marks <kbd>l</kbd>
</label></div>
<p class="muted">Click the frame to aim the loupe, then click the mark in the loupe. Keys: arrows move the loupe
(<kbd>Shift</kbd> 10 px), <kbd>Enter</kbd> places the mark at the loupe's centre, <kbd>x</kbd> not in view,
<kbd>Backspace</kbd> undo, <kbd>n</kbd> next mark, <kbd>,</kbd> <kbd>.</kbd> one frame,
<kbd>&lt;</kbd> <kbd>&gt;</kbd> 10 frames, <kbd>[</kbd> <kbd>]</kbd> 100 frames, <kbd>+</kbd> <kbd>-</kbd>
zoom. Orange: your clicks. Cyan: where the fitted maps put the marks and lines.</p></section>
<section class="panel" aria-label="the marks to click">
<canvas id="loupe" width="320" height="320" tabindex="0"
aria-label="loupe: click the mark here to place it precisely"></canvas>
<div class="row"><button id="zin" type="button">Zoom in <kbd>+</kbd></button>
<button id="zout" type="button">Zoom out <kbd>-</kbd></button><span id="lpos" class="muted"></span></div>
<h2>Now: <span id="curName"></span></h2><p id="curHelp" class="muted"></p>
<div class="row"><button id="place" type="button">Place at loupe centre <kbd>Enter</kbd></button>
<button id="skip" type="button">Not in view <kbd>x</kbd></button>
<button id="undo" type="button">Undo <kbd>Backspace</kbd></button></div>
<h2>Check</h2><div id="check" aria-live="polite"></div>
<div class="row"><button id="save" type="button">Save</button>
<button id="saveAnyway" type="button" hidden>Save with flagged clicks</button></div>
<p id="msg" class="muted" role="status" aria-live="polite"></p>
<h2>Marks</h2><div class="list"><table><thead><tr><th>mark</th><th>click</th><th>error px</th></tr></thead>
<tbody id="list"></tbody></table></div></section></main>
"""[1:]
_MAP_ITEMS = r"""
function item(id){return st.items.find(i=>i.id===id)}
function done(i){return i.kind==='point'&&(st.points[i.id]||st.skipped.includes(i.id))}
function nextTodo(){const pts=st.items.filter(i=>i.kind==='point');
 return (pts.find(i=>!i.optional&&!done(i))||pts.find(i=>!done(i))||st.items.find(i=>i.kind==='line')).id}
"""[1:]
_MAP_OVERLAY = r"""
function overlay(c,s,ox,oy,big){const ck=st.check,fl=new Set(ck.flagged);
 if(showMap){c.save();c.strokeStyle='#5BE7F0';c.globalAlpha=.75;c.lineWidth=1.5;
  for(const p of ck.floor.lines||[])poly(c,p,s,ox,oy);c.setLineDash([6,4]);
  for(const p of ck.wall.lines||[])poly(c,p,s,ox,oy);c.restore();
  for(const pr of [ck.floor.pred||{},ck.wall.pred||{}])for(const [k,q] of Object.entries(pr))
   ring(c,cv(q[0],s,ox),cv(q[1],s,oy),'#5BE7F0',big?9:5);
  const cr=ck.wall.cross;if(cr&&cr.taped_px)ring(c,cv(cr.taped_px[0],s,ox),cv(cr.taped_px[1],s,oy),
   '#5BE7F0',big?14:8)}
 c.font=(big?13:11)+'px system-ui';
 for(const [k,p] of Object.entries(st.points)){const x=cv(p.xy[0],s,ox),y=cv(p.xy[1],s,oy);
  cross(c,x,y,'#FF8A3D',big?10:6);if(fl.has(k))ring(c,x,y,'#ff5050',big?16:10);
  c.fillStyle=fl.has(k)?'#ff8f8f':'#FF8A3D';c.fillText(k,x+8,y-8)}
 for(const [ln,qs] of Object.entries(st.lines))qs.forEach((p,j)=>{const x=cv(p.xy[0],s,ox),y=cv(p.xy[1],s,oy);
  cross(c,x,y,'#FF8A3D',big?7:4);if(fl.has('line:'+ln+':'+j))ring(c,x,y,'#ff5050',big?12:8)})}
"""[1:]
_MAP_LIST = r"""
function errText(i){const ck=st.check;if(i.kind==='line'){const e=Object.entries(ck.floor.errors||{})
  .filter(([k])=>k.startsWith('line:'+i.name+':')).map(([,v])=>v);return e.length?'cam '+fmt(Math.max(...e)):''}
 const a=(ck.floor.errors||{})[i.id],b=(ck.wall.errors||{})[i.id];
 return [a!==undefined?'cam '+fmt(a):'',b!==undefined?'wall '+fmt(b):''].filter(Boolean).join(' / ')}
function status(i){if(i.kind==='line'){const n=(st.lines[i.name]||[]).length;return n?n+' clicks':'optional'}
 const p=st.points[i.id];if(p)return '['+p.xy[0].toFixed(1)+', '+p.xy[1].toFixed(1)+'] frame '+p.frame;
 return st.skipped.includes(i.id)?'not in view':(i.optional?'optional':'to do')}
function renderList(){const tb=$('list'),fl=new Set(st.check.flagged);tb.textContent='';
 for(const i of st.items){const tr=document.createElement('tr');
  const bad=fl.has(i.id)||(i.kind==='line'&&[...fl].some(k=>k.startsWith('line:'+i.name+':')));
  if(bad)tr.className='flag';const b=document.createElement('button');b.type='button';
  b.textContent=(i.kind==='line'?'line ':'')+i.name;if(i.id===cur)b.className='sel';
  b.setAttribute('aria-label','click '+(i.kind==='line'?'along line ':'')+i.name);
  b.onclick=()=>select(i.id);const t1=document.createElement('td');t1.appendChild(b);
  const t2=document.createElement('td');t2.textContent=status(i)+(bad?' (check this click)':'');
  const t3=document.createElement('td');t3.textContent=errText(i);tr.append(t1,t2,t3);tb.appendChild(tr)}}
function renderCheck(){const ck=st.check,w=ck.wall,f=ck.floor,out=[];
 const P=(t,bad)=>{const p=document.createElement('p');p.textContent=t;if(bad)p.className='err';out.push(p)};
 if(w.ok){P('Front wall map (measure.pilot.wall_homography): fitted from '+w.names.length+' marks; largest '
  +'error '+fmt(Math.max(...Object.values(w.errors)))+' px.');if(w.note)P(w.note)}else P('Front wall map: '+w.why,
  true);
 const cr=w.cross;if(cr&&cr.error_cm!==undefined)P('Taped cross: the wall map puts your cross click '
  +cr.error_cm+' cm from the place taped in session.yaml (within 5 cm: '+(cr.within_5_cm?'yes':'no')+').',
  !cr.within_5_cm);
 if(f.ok)P('Floor map (bounce.floor.solve_clicks): "'+f.label+'" from '+f.n_floor+' floor points, rms '
  +fmt(f.rms_px)+' px. '+f.why_label,f.label!=='clicked floor map');else P('Floor map: '+f.why,true);
 for(const k of ck.flagged)P(k+' is far from where the other clicks put it (over '+ck.flag_px+' px): '
  +'re-click it or mark it not in view.',true);
 if(ck.machine_words)P('bounce will call this map PREDICTED: '+ck.machine_words,true);
 if(!ck.can_save)P('Save is refused until: '+ck.problems.join('; '),true);
 $('check').replaceChildren(...out)}
function render(){if(!st)return;if(!cur||!item(cur))cur=nextTodo();const i=item(cur);
 $('curName').textContent=(i.kind==='line'?'line ':'')+i.name+(i.optional?' (optional)':'');
 $('curHelp').textContent=i.help;$('skip').disabled=i.kind==='line';renderList();renderCheck();draw()}
function select(id){cur=id;const p=st.points[id];if(p)zc=[p.xy[0],p.xy[1]];render()}
async function place(u,v){const i=item(cur);if(!img||want!==fi){say('wait: the frame is still loading');return}
 const body={name:i.name,xy:[+u.toFixed(2),+v.toFixed(2)],frame:fi};
 const r=await post(i.kind==='line'?'/api/line':'/api/click',body);
 if(r&&i.kind==='point'){cur=nextTodo();render()}}
async function skip(){const i=item(cur);if(i.kind!=='point')return;const r=await post('/api/skip',{name:i.name});
 if(r){cur=nextTodo();render()}}
async function save(any){$('saveAnyway').hidden=true;say('saving...');
 const r=await post('/api/save',{allow_flagged:!!any});
 if(!r){if(/flagged|far from/.test($('msg').textContent))$('saveAnyway').hidden=false}}
"""[1:]
_MAP_REST = r"""
$('prev').onclick=()=>setFrame(want-1);$('next').onclick=()=>setFrame(want+1);
$('scrub').addEventListener('input',e=>setFrame(+e.target.value));
$('fnum').addEventListener('change',e=>setFrame(+e.target.value));
$('showMap').addEventListener('change',e=>{showMap=e.target.checked;draw()});
$('zin').onclick=()=>zoom(1.5);$('zout').onclick=()=>zoom(1/1.5);$('place').onclick=()=>place(zc[0],zc[1]);
$('skip').onclick=skip;$('undo').onclick=()=>post('/api/undo',{});$('save').onclick=()=>save(false);
$('saveAnyway').onclick=()=>save(true);
document.addEventListener('keydown',e=>{if(!st)return;const t=e.target,tag=t.tagName;
 if(tag==='INPUT'&&(t.type==='number'||t.type==='range'))return;
 if(tag==='BUTTON'&&(e.key==='Enter'||e.key===' '))return;const step=e.shiftKey?10:1,k=e.key;
 const mv={ArrowLeft:[-step,0],ArrowRight:[step,0],ArrowUp:[0,-step],ArrowDown:[0,step]}[k];
 if(mv){zc=[zc[0]+mv[0],zc[1]+mv[1]];draw();e.preventDefault();return}
 const acts={'Enter':()=>place(zc[0],zc[1]),'x':skip,'Backspace':()=>post('/api/undo',{}),
  'n':()=>{cur=nextTodo();render()},',':()=>setFrame(want-1),'.':()=>setFrame(want+1),
  '<':()=>setFrame(want-10),'>':()=>setFrame(want+10),'[':()=>setFrame(want-100),']':()=>setFrame(want+100),
  '+':()=>zoom(1.5),'=':()=>zoom(1.5),'-':()=>zoom(1/1.5),
  'l':()=>{showMap=!showMap;$('showMap').checked=showMap;draw()}};
 if(acts[k]){acts[k]();e.preventDefault()}});
(async()=>{try{st=await api('/api/state')}catch(e){say(e.message,true);return}const m=st.meta;
 $('mock').hidden=!m.mock;$('who').textContent='clicked_by: '+m.by+'.';
 $('where').textContent='session '+m.session+', phone spot '+m.spot+', clip '+m.clip+' ('+m.size[0]+' x '
  +m.size[1]+'). Save writes '+m.writes.join(' and ')+'.';
 $('scrub').max=m.n_frames-1;$('fnum').max=m.n_frames-1;render();setFrame(m.start_frame)})();
"""[1:]


def html(title: str, body: str, *scripts: str) -> str:
    """A page in the shared frame: the head with its title, the shared style, the body and the scripts."""
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">\n<meta name=\"viewport\" "
            f"content=\"width=device-width,initial-scale=1\"><title>{title}</title>\n{STYLE}</head><body>\n{body}"
            "<script>\n" + "".join(scripts) + "</script></body></html>\n")


PAGE = html("Map clicks", _MAP_BODY, JS_STATE, _MAP_ITEMS, JS_FRAMES, _MAP_OVERLAY, JS_VIEW, _MAP_LIST, JS_INPUT,
            _MAP_REST)


# A page's own POST routes: (session, path, JSON body) -> (message, extra fields), or None for an unknown path.
PostRoutes = Callable[[Any, str, dict[str, Any]], "tuple[str, dict[str, Any]] | None"]


def make_handler(cs: Any, page: str = PAGE, post: PostRoutes | None = None) -> type[BaseHTTPRequestHandler]:
    """The local server's handler: GET the page, /api/state and /frame?i=N; POST the page's routes (the map's own
    when post is None). The guards (_refused) are the same for every page."""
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
            self._send(code, json.dumps(io._plain(obj)).encode(), "application/json")

        def _refused(self, post: bool) -> str:
            """Why this request is refused ('' when it is fine): it must be addressed to this computer on this port,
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
                    return self._send(200, page.encode(), "text/html; charset=utf-8")
                if u.path == "/api/state":
                    return self._json(cs.state())
                if u.path == "/frame":
                    return self._send(200, cs.frames.jpeg(int(q.get("i", "0"))), "image/jpeg")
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
                    raise io.MapClickError("the request body must be a JSON object")
                msg = ""
                extra: dict[str, Any] = {}
                if post is not None:
                    got = post(cs, self.path, body)
                    if got is None:
                        return self._send(404, b"not found", "text/plain")
                    msg, extra = got
                elif self.path == "/api/click":
                    cs.click(body.get("name"), body.get("xy"), body.get("frame"))
                elif self.path == "/api/line":
                    cs.line(body.get("name"), body.get("xy"), body.get("frame"))
                elif self.path == "/api/skip":
                    cs.skip(body.get("name"))
                elif self.path == "/api/undo":
                    msg = cs.undo()
                elif self.path == "/api/save":
                    res = cs.save(bool(body.get("allow_flagged")))
                    extra["saved"] = res
                    msg = save_message(res)
                else:
                    return self._send(404, b"not found", "text/plain")
                return self._json({"ok": True, "message": msg, "state": cs.state(), **extra})
            except (ValueError, OSError) as exc:  # MapClickError and the fits' errors are ValueErrors
                return self._send(400, str(exc).encode(), "text/plain")

    return H


def save_message(res: dict[str, Any]) -> str:
    """What a save did, in plain words."""
    parts = [f"Saved spot {res['spot']} to {res['file']['path']}"]
    s = res.get("session")
    if s:
        parts.append(f"and merged it into {s['path']}" + (f" (backup {s['backup']})" if s.get("backup") else
                                                          " (a new file)"))
        rb = s.get("read_back") or {}
        parts.append(f"Read back: measure maps the wall from {rb.get('measure_wall_map')}; bounce calls the floor "
                     f"map \"{rb.get('bounce_floor_map')}\", so its numbers are {rb.get('bounce_numbers_label')}")
        if s.get("comments_kept"):
            parts.append(f"{len(s['comments_kept'])} comments in pilot_eye.yaml were kept as they were. shotq reads "
                         "any comment that names a machine (an agent, autocal, a fit) as meaning no wall clicks in "
                         "the file are a person's, so read them: " + " | ".join(s["comments_kept"]))
    else:
        once = res.get("once_in_the_session") or {}
        parts.append(f"Once in the session's pilot_eye.yaml (run again with --apply), bounce would call the floor "
                     f"map \"{once.get('floor_label')}\"")
    parts.append("These are a person's clicks; mapclick cannot verify them")
    return ". ".join(parts) + "."


def serve_page(cs: Any, port: int = PORT, page: str = PAGE, post: PostRoutes | None = None) -> ThreadingHTTPServer:
    """The page's server, on this computer only (127.0.0.1). Port 0 picks a free port."""
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(cs, page, post))


def start_in_thread(cs: Any, port: int = 0, page: str = PAGE,
                    post: PostRoutes | None = None) -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = serve_page(cs, port, page, post)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return server, th


def page_problems(page: str = PAGE) -> list[str]:
    """Static checks of the page text: offline, every promised key handled, the product colours, labelled canvases
    and controls, every route called, and the plain words about whose clicks these are."""
    problems = []
    if "http://" in page or "https://" in page or "<link" in page or "<script src" in page or "@import" in page:
        problems.append("the page loads something from the network")
    for key in ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "'Enter'", "'x'", "'Backspace'", "'n'", "','",
                "'.'", "'<'", "'>'", "'['", "']'", "'+'", "'-'", "'l'"):
        if key not in page:
            problems.append(f"key {key} is not handled")
    for colour in ("#FF8A3D", "#5BE7F0"):
        if colour not in page:
            problems.append(f"colour {colour} is missing")
    if page.count("aria-label") < 4:
        problems.append("the canvases and controls are not labelled")
    if ":focus-visible" not in page:
        problems.append("no visible focus style")
    for route in ("/api/state", "/frame?i=", "/api/click", "/api/line", "/api/skip", "/api/undo", "/api/save"):
        if route not in page:
            problems.append(f"route {route} is never called")
    if "a person's clicks" not in page or "cannot" not in page:
        problems.append("the page does not say the map is a person's clicks that mapclick cannot verify")
    return problems
