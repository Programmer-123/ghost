"""The page the coach's phone shows, served by the box on its own Wi-Fi. No internet, no sign-in, no app. Owner: aryan.

GET /            the page
GET /api/now     what the box knows, as JSON
GET /shots.csv   every shot of the session
POST /api/set    {"set": "before", "player": "name"}: which run of balls comes next
POST /api/mark   {"shot": 12, "mark": "in"}: the coach's call on one ball, "in", "out" or "" to take it back
POST /api/clock  {"unix_s": 1798200000.0}: the phone's time, sent once when the page opens

The box's own Wi-Fi has a password, and that is the only lock. A POST must carry the page's own header, so another
site open on the same phone cannot press the buttons.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import core
from .store import Store

BODY_MAX = 2_000

HTML = """<!doctype html>
<html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Ghost kit</title>
<style>
:root{--ink:#f2f2f0;--dim:#8c8c88;--line:#2a2a28;--did:#FF8A3D;--fix:#5BE7F0}
*{box-sizing:border-box;margin:0}
body{background:#000;color:var(--ink);font:300 16px/1.45 -apple-system,"Helvetica Neue",Helvetica,Arial,sans-serif;
padding:max(20px,env(safe-area-inset-top)) 20px 32px;max-width:520px;margin:auto;min-height:100vh}
header{display:flex;justify-content:space-between;align-items:baseline;color:var(--dim);font-size:13px}
#label{color:var(--ink);border:1px solid var(--line);padding:2px 8px;letter-spacing:.06em}
#big{font-size:clamp(112px,40vw,190px);font-weight:200;letter-spacing:-.05em;line-height:1;margin:28px 0 0;
font-variant-numeric:tabular-nums}
#unit{color:var(--dim);min-height:3em}
#marks{display:grid;grid-template-columns:1fr 1fr;border:1px solid var(--line);margin-top:20px}
#marks button{all:unset;cursor:pointer;text-align:center;padding:18px 0;min-height:64px;box-sizing:border-box}
#marks button+button{border-left:1px solid var(--line)}
#marks button[aria-pressed=true]{background:var(--ink);color:#000}
#marks button:disabled{color:#4a4a47;cursor:default}
#verdict{margin-top:16px}
#sets{display:grid;grid-template-columns:1fr 1fr 1fr;border-top:1px solid var(--line);margin-top:20px}
#sets button{all:unset;cursor:pointer;padding:16px 0 14px;border-bottom:1px solid var(--line);color:var(--dim);
min-height:64px}
#sets button+button{padding-left:14px;border-left:1px solid var(--line)}
#sets button[aria-pressed=true]{color:var(--ink);box-shadow:inset 0 -2px 0 var(--ink)}
button:focus-visible,input:focus-visible,a:focus-visible{outline:2px solid var(--fix);outline-offset:2px}
#sets b{display:block;font-weight:200;font-size:34px;line-height:1.1;color:var(--ink);font-variant-numeric:tabular-nums}
#sets small{font-size:13px}
label{display:block;color:var(--dim);font-size:13px;margin-top:24px}
input{width:100%;background:#000;color:var(--ink);border:0;border-bottom:1px solid var(--line);font:inherit;
font-size:18px;padding:8px 0;border-radius:0}
ol{list-style:none;padding:0;margin-top:24px}
li button{all:unset;cursor:pointer;display:flex;justify-content:space-between;width:100%;box-sizing:border-box;
border-top:1px solid var(--line);padding:11px 0;min-height:44px;font-variant-numeric:tabular-nums}
li span:last-child{color:var(--dim);text-align:right;max-width:75%}
#trouble{color:var(--did);margin-top:16px}
a{color:var(--dim)}
</style></head><body>
<header><span id="state">connecting</span><span id="label" hidden></span></header>
<p id="big" aria-live="polite">&ndash;</p>
<p id="unit">mph off the strings</p>
<p id="trouble" role="status"></p>
<div id="marks" role="group" aria-label="Did that ball land in the target? The net counts as missed.">
<button data-mark="in" aria-pressed="false" disabled>In target</button>
<button data-mark="out" aria-pressed="false" disabled>Missed</button>
</div>
<div id="sets" role="group" aria-label="Which run of balls comes next">
<button data-set="before" aria-pressed="false"><b>&ndash;</b><small>Before</small></button>
<button data-set="after" aria-pressed="false"><b>&ndash;</b><small>After</small></button>
<button data-set="other" aria-pressed="false"><b>&ndash;</b><small>Other</small></button>
</div>
<p id="verdict" role="status"></p>
<label for="player">Player</label>
<input id="player" maxlength="40" autocomplete="off" enterkeyhint="done">
<ol id="recent"></ol>
<p style="margin-top:20px"><a href="/shots.csv" download>Save this session as a spreadsheet</a></p>
<script>
const $=s=>document.querySelector(s);let last=null,lost=0,newest=null;
const say={starting:"starting the radar, about 15 seconds",ready:"listening",reading:"reading",stopped:"stopped"};
const post=(to,body)=>fetch(to,{method:"POST",headers:{"Content-Type":"application/json","X-Ghost-Kit":"1"},
body:JSON.stringify(body)}).catch(()=>{});
async function send(set){await post("/api/set",{set,player:$("#player").value});tick(true)}
async function mark(r,m){await post("/api/mark",{shot:r.shot,mark:r.mark===m?"":m});tick(true)}
function show(d){const r=d.recent[0];newest=r||null;
document.querySelectorAll("#marks button").forEach(b=>{b.disabled=!r;
b.setAttribute("aria-pressed",!!r&&r.mark===b.dataset.mark)});
$("#verdict").textContent=d.verdict?d.verdict+" Counted by hand.":"";
$("#state").textContent=(say[d.state]||d.state)+" \u00b7 "+d.ball;
$("#label").hidden=false;$("#label").textContent=d.label;$("#trouble").textContent=d.trouble;
$("#big").textContent=r&&r.mph!==null?Math.round(r.mph):"\u2013";
$("#unit").textContent=!r?"mph off the strings. Hit a ball.":r.mph!==null?"mph off the strings, hit "+r.shot:
"No read on hit "+r.shot+": "+r.why;
document.querySelectorAll("#sets button").forEach(b=>{const s=d.sets[b.dataset.set];
b.setAttribute("aria-pressed",b.dataset.set===d.set);
b.querySelector("b").textContent=s.median_mph===null?"\u2013":Math.round(s.median_mph);
b.querySelector("small").textContent=b.dataset.set[0].toUpperCase()+b.dataset.set.slice(1)+
(s.marked?", in "+s.in+" of "+s.marked:", "+s.hits+" hits")});
if(document.activeElement!==$("#player"))$("#player").value=d.player;
const word={in:"in",out:"missed","":"not marked"};
$("#recent").replaceChildren(...d.recent.slice(1,8).map(x=>{const li=document.createElement("li"),w=
document.createElement("button"),a=document.createElement("span"),b=document.createElement("span");
a.textContent=x.mph===null?"\u2013":x.mph.toFixed(0);b.textContent=(x.mph===null?x.why:"hit "+x.shot+", "+x.set)+
" \u00b7 "+word[x.mark];w.setAttribute("aria-label","Hit "+x.shot+", "+word[x.mark]+". Tap to change.");
w.onclick=()=>mark(x,x.mark==="in"?"out":x.mark==="out"?"out":"in");w.append(a,b);li.append(w);return li}))}
async function tick(once){try{const r=await fetch("/api/now",{cache:"no-store"});const t=await r.text();lost=0;
if(t!==last){last=t;show(JSON.parse(t))}}catch(e){if(++lost>4){last=null;$("#state").textContent=
"lost the box: is this phone still on its Wi-Fi?";$("#big").textContent="\u2013"}}
if(!once)setTimeout(tick,300)}
document.querySelectorAll("#sets button").forEach(b=>b.onclick=()=>send(b.dataset.set));
document.querySelectorAll("#marks button").forEach(b=>b.onclick=()=>newest&&mark(newest,b.dataset.mark));
$("#player").onchange=()=>send(document.querySelector("#sets [aria-pressed=true]")?.dataset.set||"other");
post("/api/clock",{unix_s:Date.now()/1000});tick();
</script></body></html>
"""


def handler(store: Store, now: Callable[[], dict]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "ghost-kit"
        sys_version = ""

        def log_message(self, *args: object) -> None:  # quiet: the page asks three times a second
            pass

        def _reply(self, code: int, body: str, kind: str, name: str | None = None) -> None:
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if name:
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/":
                self._reply(200, HTML, "text/html")
            elif path == "/api/now":
                self._reply(200, json.dumps(now()), "application/json")
            elif path == "/shots.csv":
                self._reply(200, store.csv_text(), "text/csv", "ghost-kit-shots.csv")
            else:
                self._reply(404, "not here", "text/plain")

        def do_POST(self) -> None:
            if self.path not in ("/api/set", "/api/mark", "/api/clock") or self.headers.get("X-Ghost-Kit") != "1":
                self._reply(403, json.dumps({"error": "not allowed"}), "application/json")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= BODY_MAX:
                    raise core.KitError("send a small JSON object")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise core.KitError("send a small JSON object")
                if self.path == "/api/clock":
                    store.set_clock(float(body.get("unix_s", 0.0)))
                elif self.path == "/api/mark":
                    store.mark(int(body.get("shot", 0)), str(body.get("mark", "")))
                else:
                    store.choose(str(body.get("set", "")), str(body.get("player", "")))
            except (ValueError, TypeError) as exc:  # KitError and bad JSON are both ValueErrors
                self._reply(400, json.dumps({"error": str(exc)}), "application/json")
                return
            self._reply(200, json.dumps(now()), "application/json")

    return Handler


def serve(store: Store, now: Callable[[], dict], host: str, port: int) -> ThreadingHTTPServer:
    """The server, bound but not yet running: call serve_forever on it, in its own thread or not."""
    try:
        return ThreadingHTTPServer((host, port), handler(store, now))
    except OSError as exc:
        raise core.KitError(f"cannot open the page on port {port} ({exc.strerror}): is the box already running?") \
            from exc
