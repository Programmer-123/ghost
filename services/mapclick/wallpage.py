"""The wall-mark page: the click page's viewer, loupe, keys and guards, walking each hit's wall impact. Owner: aryan.

For each hit the page opens the frames around the moment the ball met the front wall. The person scrubs to the
frame that shows the impact, aims the loupe and clicks the ball's centre where its streak turns, or says the impact
is not visible (x) or unclear (u). The page says only whether measure.wall_point found a point for the hit, never
where: the hit table's wall numbers are not in the page at all. The server is page.py's (127.0.0.1 only, the same
Host, Origin and JSON guards); only the POST routes differ, and they are the bounce-mark page's without held-out
points.
"""

from __future__ import annotations

from typing import Any

from mapclick import markpage as mp
from mapclick import page as pg
from mapclick.wallmarks import HIDDEN_COLUMNS, WallMarkSession, save_message

ROUTES = ("/api/state", "/frame?i=", "/api/mark", "/api/status", "/api/undo", "/api/save")

_BODY = r"""
<header><h1>Wall marks <span id="mock" class="badge" hidden>MOCK session</span></h1>
<div id="where" class="muted"></div>
<p class="note" role="note"><b>These marks are a person's clicks.</b> <span id="who"></span> mapclick cannot
verify who marked them or that each mark is on the ball. measure.wall_point's own wall points are hidden here, so
your marks are your own: the page says only whether it found a point for each hit.</p></header>
<main><section class="panel" aria-label="the frame">
<canvas id="view" tabindex="0" aria-label="the frame: click to aim the loupe"></canvas>
<div class="row"><button id="prev" type="button">Previous frame <kbd>,</kbd></button>
<input id="scrub" type="range" min="0" value="0" aria-label="frame of the clip">
<button id="next" type="button">Next frame <kbd>.</kbd></button>
<label>Frame <input id="fnum" type="number" min="0" value="0"></label></div>
<div class="row"><span id="finfo" class="muted"></span>
<label><input id="showMap" type="checkbox" checked> Show my marks <kbd>l</kbd></label></div>
<p class="muted">Scrub to the frame where the ball meets the front wall: its path runs in to the wall and turns back
there. Click the frame to aim the loupe, then click the ball's centre in the loupe at the impact: the corner where its
streak turns, not the middle of a blurred streak. Keys: arrows move the loupe (<kbd>Shift</kbd> 10 px),
<kbd>Enter</kbd> marks at the loupe's centre, <kbd>x</kbd> not visible, <kbd>u</kbd> unclear, <kbd>Backspace</kbd>
undo, <kbd>n</kbd> next hit, <kbd>p</kbd> previous hit, <kbd>w</kbd> the wall moment's frame, <kbd>,</kbd>
<kbd>.</kbd> one frame, <kbd>&lt;</kbd> <kbd>&gt;</kbd> 10 frames, <kbd>[</kbd> <kbd>]</kbd> 100 frames,
<kbd>+</kbd> <kbd>-</kbd> zoom. Orange: your marks.</p></section>
<section class="panel" aria-label="the hits to mark">
<canvas id="loupe" width="320" height="320" tabindex="0"
aria-label="loupe: click the ball's centre here to mark it precisely"></canvas>
<div class="row"><button id="zin" type="button">Zoom in <kbd>+</kbd></button>
<button id="zout" type="button">Zoom out <kbd>-</kbd></button><span id="lpos" class="muted"></span></div>
<h2>Now: <span id="curName"></span></h2><p id="curHelp" class="muted"></p>
<div class="row"><button id="place" type="button">Mark at loupe centre <kbd>Enter</kbd></button>
<button id="notVisible" type="button">Not visible <kbd>x</kbd></button>
<button id="unclear" type="button">Unclear <kbd>u</kbd></button>
<button id="undo" type="button">Undo <kbd>Backspace</kbd></button></div>
<div class="row"><button id="prevHit" type="button">Previous hit <kbd>p</kbd></button>
<button id="nextHit" type="button">Next hit <kbd>n</kbd></button>
<button id="toWall" type="button">Wall moment <kbd>w</kbd></button></div>
<h2>Check</h2><div id="check" aria-live="polite"></div>
<div class="row"><button id="save" type="button">Save</button></div>
<p id="msg" class="muted" role="status" aria-live="polite"></p>
<h2>Hits</h2><div class="list"><table><thead><tr><th>hit</th><th>mark</th><th>frames</th></tr></thead>
<tbody id="hitList"></tbody></table></div></section></main>
"""[1:]

_LIST = r"""
function hitText(h){const m=st.marks[h.id];if(!m)return 'to do';
 return m.status==='visible'?'['+m.xy[0].toFixed(1)+', '+m.xy[1].toFixed(1)+'] frame '+m.frame:WORDS[m.status]}
function row(tb,id,label,aria,cells){const tr=document.createElement('tr');const b=document.createElement('button');
 b.type='button';b.textContent=label;b.setAttribute('aria-label',aria);if(id===cur)b.className='sel';
 b.onclick=()=>select(id,true);const t1=document.createElement('td');t1.appendChild(b);tr.appendChild(t1);
 for(const c of cells){const td=document.createElement('td');td.textContent=c;tr.appendChild(td)}tb.appendChild(tr)}
function renderLists(){const tb=$('hitList');tb.textContent='';
 for(const h of st.hits)row(tb,'hit:'+h.id,h.id,'mark hit '+h.id,[hitText(h),h.first+' to '+h.last])}
function renderNow(){const h=curHit();if(h){$('curName').textContent='hit '+h.id;
  $('curHelp').textContent='Frames '+h.first+' to '+h.last+' around the wall moment (frame '+h.wall_frame
   +', the wall sound less 0.03 s). '+h.note+'. Click the ball\'s centre at its front-wall impact, or say why you '
   +'cannot.'}
 for(const id of ['notVisible','unclear','toWall'])$(id).disabled=!h}
function renderCheck(){const c=st.counts,out=[];const P=(t,bad)=>{const p=document.createElement('p');
  p.textContent=t;if(bad)p.className='err';out.push(p)};
 P(c.visible+' marked visible, '+c.not_visible+' not visible, '+c.unclear+' unclear, '+c.not_marked
  +' not marked yet.');
 if(st.meta.left_out.length)P(st.meta.left_out.length+' hits have no wall moment in this clip: '
  +st.meta.left_out.map(x=>x.hit_id).join(', ')+'.');
 if(st.meta.machine_words)P('mapclick.walltest will call these marks PREDICTED: '+st.meta.machine_words,true);
 for(const p of st.problems)P(p,true);$('check').replaceChildren(...out)}
function render(){if(!st)return;if(!cur)cur=nextHit(0);renderNow();renderLists();renderCheck();draw()}
function select(id,jump){if(!id)return;cur=id;const h=curHit();
 if(h){const m=st.marks[h.id];if(m&&m.xy)zc=[m.xy[0],m.xy[1]];if(jump)setFrame(m&&m.frame!==null?m.frame:
  h.wall_frame)}render()}
async function place(u,v){if(!isHit())return;if(!img||want!==fi){say('wait: the frame is still loading');return}
 const xy=[+u.toFixed(2),+v.toFixed(2)];const r=await post('/api/mark',{hit:cur.slice(4),xy:xy,frame:fi});
 if(r)select(nextHit(1),true)}
async function setStatus(s){if(!isHit())return;const r=await post('/api/status',{hit:cur.slice(4),status:s});
 if(r)select(nextHit(1),true)}
function goWall(){const h=curHit();if(h)setFrame(h.wall_frame)}
"""[1:]

_REST = r"""
$('prev').onclick=()=>setFrame(want-1);$('next').onclick=()=>setFrame(want+1);
$('scrub').addEventListener('input',e=>setFrame(+e.target.value));
$('fnum').addEventListener('change',e=>setFrame(+e.target.value));
$('showMap').addEventListener('change',e=>{showMap=e.target.checked;draw()});
$('zin').onclick=()=>zoom(1.5);$('zout').onclick=()=>zoom(1/1.5);$('place').onclick=()=>place(zc[0],zc[1]);
$('notVisible').onclick=()=>setStatus('not_visible');$('unclear').onclick=()=>setStatus('unclear');
$('undo').onclick=()=>post('/api/undo',{});
$('prevHit').onclick=()=>select(nextHit(-1),true);$('nextHit').onclick=()=>select(nextHit(1),true);
$('toWall').onclick=goWall;$('save').onclick=()=>{say('saving...');post('/api/save',{})};
document.addEventListener('keydown',e=>{if(!st)return;const t=e.target,tag=t.tagName;
 if(tag==='INPUT'&&(t.type==='number'||t.type==='range'))return;
 if(tag==='BUTTON'&&(e.key==='Enter'||e.key===' '))return;const step=e.shiftKey?10:1,k=e.key;
 const mv={ArrowLeft:[-step,0],ArrowRight:[step,0],ArrowUp:[0,-step],ArrowDown:[0,step]}[k];
 if(mv){zc=[zc[0]+mv[0],zc[1]+mv[1]];draw();e.preventDefault();return}
 const acts={'Enter':()=>place(zc[0],zc[1]),'x':()=>setStatus('not_visible'),'u':()=>setStatus('unclear'),
  'Backspace':()=>post('/api/undo',{}),'n':()=>select(nextHit(1),true),'p':()=>select(nextHit(-1),true),
  'w':goWall,',':()=>setFrame(want-1),'.':()=>setFrame(want+1),'<':()=>setFrame(want-10),
  '>':()=>setFrame(want+10),'[':()=>setFrame(want-100),']':()=>setFrame(want+100),'+':()=>zoom(1.5),
  '=':()=>zoom(1.5),'-':()=>zoom(1/1.5),'l':()=>{showMap=!showMap;$('showMap').checked=showMap;draw()}};
 if(acts[k]){acts[k]();e.preventDefault()}});
(async()=>{try{st=await api('/api/state')}catch(e){say(e.message,true);return}const m=st.meta;
 $('mock').hidden=!m.mock;$('who').textContent='clicked_by: '+m.by+'.';
 $('where').textContent='session '+m.session+', phone spot '+m.spot+', clip '+m.clip+' ('+m.size[0]+' x '
  +m.size[1]+'), '+st.hits.length+' hits from '+m.hits_from+(m.resumed?' (resumed from the saved marks)':'')
  +'. Save writes '+m.writes.join(' and ')+'.';
 $('scrub').max=m.n_frames-1;$('fnum').max=m.n_frames-1;cur=nextHit(0);render();const h=curHit();
 setFrame(h?(st.marks[h.id]&&st.marks[h.id].frame!==null?st.marks[h.id].frame:h.wall_frame):m.start_frame)})();
"""[1:]

PAGE = pg.html("Wall marks", _BODY, pg.JS_STATE, mp._ITEMS, pg.JS_FRAMES, mp._OVERLAY, pg.JS_VIEW, _LIST,
               pg.JS_INPUT, _REST)


def post_routes(ms: WallMarkSession, path: str, body: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """The page's POST routes; page.make_handler answers with the new state."""
    if path == "/api/mark":
        ms.mark(body.get("hit"), body.get("xy"), body.get("frame"))
        return "", {}
    if path == "/api/status":
        ms.set_status(body.get("hit"), body.get("status"))
        return "", {}
    if path == "/api/undo":
        return ms.undo(), {}
    if path == "/api/save":
        res = ms.save()
        return save_message(res), {"saved": res}
    return None


def serve(ms: WallMarkSession, port: int = pg.PORT) -> Any:
    return pg.serve_page(ms, port, PAGE, post_routes)


def start_in_thread(ms: WallMarkSession, port: int = 0) -> Any:
    return pg.start_in_thread(ms, port, PAGE, post_routes)


def page_problems(page: str = PAGE) -> list[str]:
    """Static checks of the page: offline, every promised key handled, the product colours, labelled controls,
    every route called, the plain words about whose marks these are, and nothing of wall_point's numbers."""
    problems = []
    if "http://" in page or "https://" in page or "<link" in page or "<script src" in page or "@import" in page:
        problems.append("the page loads something from the network")
    for key in ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "'Enter'", "'x'", "'u'", "'Backspace'", "'n'",
                "'p'", "'w'", "','", "'.'", "'<'", "'>'", "'['", "']'", "'+'", "'-'", "'l'"):
        if key not in page:
            problems.append(f"key {key} is not handled")
    for colour in ("#FF8A3D", "#5BE7F0"):
        if colour not in page:
            problems.append(f"colour {colour} is missing")
    if page.count("aria-label") < 4 or ":focus-visible" not in page:
        problems.append("the canvases and controls are not labelled, or there is no visible focus style")
    for route in ROUTES:
        if route not in page:
            problems.append(f"route {route} is never called")
    if "a person's clicks" not in page or "cannot" not in page or "hidden" not in page:
        problems.append("the page does not say the marks are a person's, unverified, with wall_point's point hidden")
    for word in HIDDEN_COLUMNS:
        if word in page:
            problems.append(f"the page reads wall_point's {word}")
    return problems
