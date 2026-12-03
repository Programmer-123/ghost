"""What the player sees and hears during the blind trials, with no web app and no npm. Owner: aryan.

- BrowserScreen: a page served by Python on this computer only (http://127.0.0.1:8765). Open it on the
  laptop facing the court and press F for full screen. It shows the trial and its condition in large type,
  how many balls are measured, then the ghost card (the fix in cyan, PREDICTED) and the cue, and the result
  (MEASURED in orange beside PREDICTED in cyan). It asks this script for the latest screen twice a second.
- TerminalScreen: the same in the terminal, the title in double-size letters where the terminal has them
  (Terminal and iTerm2 do).
- SaySpeaker: the cue read aloud with macOS's own `say`, which works with no internet.
- TerminalOperator: Enter to go on, and while it waits for balls, "s" then Enter skips, "q" then Enter stops.

The 3D ghost itself lives in the web app (/ghost), which needs the Next.js build. This page shows the fix
in words and numbers instead.

The page and its state are served on 127.0.0.1 only. The coach never sees the screen: its only inputs are
the trial's name and its tools.
"""

from __future__ import annotations

import json
import select
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

ORANGE = "#FF8A3D"  # what the player did: MEASURED
CYAN = "#5BE7F0"  # the ghost and the fix: PREDICTED
DEFAULT_PORT = 8765

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ghost blind trial</title>
<style>
:root{--orange:%(orange)s;--cyan:%(cyan)s;--bg:#0b0d10;--fg:#f4f5f7;--dim:#9aa3ad}
*{box-sizing:border-box}html,body{margin:0;height:100%%;background:var(--bg);color:var(--fg);
font-family:-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif}
main{min-height:100%%;display:flex;flex-direction:column;justify-content:center;gap:2.2vh;padding:4vh 5vw}
.top{display:flex;justify-content:space-between;align-items:baseline;font-size:3.2vh;color:var(--dim)}
.label{font-weight:700;letter-spacing:.08em;color:var(--bg);background:var(--fg);padding:.1em .5em;border-radius:.3em}
.title{font-size:min(13vw,22vh);font-weight:800;line-height:.95;color:var(--orange);letter-spacing:-.01em}
.line{font-size:4.4vh;max-width:70ch}.dim{color:var(--dim)}
.balls{font-size:5vh;font-variant-numeric:tabular-nums}
.ghost{border:.5vh solid var(--cyan);border-radius:2vh;padding:2.5vh 3vw;color:var(--cyan)}
.ghost .big{font-size:7vh;font-weight:800;line-height:1.05}.cue{font-size:6vh;font-weight:700;color:var(--fg)}
.tag{font-size:2.6vh;font-weight:700;letter-spacing:.1em}.measured{color:var(--orange)}.predicted{color:var(--cyan)}
.result{display:flex;gap:6vw;font-size:6vh;font-weight:800}.anchor{font-size:2.2vh;color:var(--dim);word-break:break-all}
button{font-size:2.4vh;background:none;color:var(--dim);border:1px solid var(--dim);border-radius:.4em;padding:.3em .8em}
</style></head><body><main id="m"><div class="line dim">Waiting for the trial script&hellip;</div></main>
<script>
const m=document.getElementById('m');let last='';
function esc(s){return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function cm(v){return v==null?'?':Math.round(v)+' cm'}
function render(v){
 if(!v||!v.stage){return '<div class="line dim">Waiting for the trial script&hellip;</div>'}
 const lab=v.label?'<span class="label">'+esc(v.label)+'</span>':'';
 if(v.stage==='finished'){return '<div class="top"><span>'+esc(v.session)+'</span>'+lab+'</div>'+
  '<div class="title">'+(v.left&&v.left.length?'STOPPED':'ALL DONE')+'</div>'+
  '<div class="line">'+(v.left&&v.left.length?'Trials left: '+esc(v.left.join(', ')):'Every trial is finished.')+'</div>'+
  (v.anchor?'<div class="anchor">'+esc(v.anchor)+'</div>':'')}
 let h='<div class="top"><span>'+esc(v.trial)+' &middot; '+v.index+' of '+v.of+' &middot; '+esc(v.block_hint)+'</span>'+lab+'</div>';
 h+='<div class="title">'+esc(v.condition_title)+'</div><div class="line">'+esc(v.condition_text)+'</div>';
 const b=v.balls;
 if(v.stage==='instruction'||v.stage==='baseline'){
  h+='<div class="balls">Hit '+b.need+' balls. Measured: '+b.have+' of '+b.need+(b.with_wall_point!=null?' ('+b.with_wall_point+' with a wall point)':'')+'</div>'}
 if(v.stage==='coach'){h+='<div class="balls dim">The coach is looking at the measurements. It does not know the condition.</div>'}
 if(v.ghost&&(v.stage==='ghost'||v.stage==='retest')){const g=v.ghost;
  h+='<div class="ghost"><div class="tag">GHOST &middot; PREDICTED</div><div class="big">'+esc(g.words)+
   (g.size!=null?' &middot; '+esc(g.size)+' '+esc(g.unit):'')+'</div>'+
   '<div class="line">Ball lands '+cm(g.gain_cm)+' closer (retest range '+cm(g.retest_low_cm)+' to '+cm(g.retest_high_cm)+')</div>'+
   '<div class="cue">&ldquo;'+esc(v.cue)+'&rdquo;</div></div>';
  if(b){h+='<div class="balls">Keep the condition. Change only what the cue says. Retest: '+b.have+' of '+b.need+(b.with_wall_point!=null?' ('+b.with_wall_point+' with a wall point)':'')+'</div>'}
  if(v.note){h+='<div class="line dim">'+esc(v.note)+'</div>'}}
 if(v.stage==='after'){h+='<div class="ghost"><div class="big">No fix this trial ('+esc(v.answer)+')</div></div>';
  if(b){h+='<div class="balls">Hit '+b.need+' more balls the same way. Measured: '+b.have+' of '+b.need+'</div>'}}
 if(v.stage==='done'){const r=v.result||{};
  if(r.answer==='prediction'){h+='<div class="result"><div class="predicted"><div class="tag">PREDICTED</div>'+cm(r.predicted_gain_cm)+
   ' closer</div><div class="measured"><div class="tag">MEASURED</div>'+(r.measured_gain_cm==null?'not scored':cm(r.measured_gain_cm)+' closer')+'</div></div>'}
  else{h+='<div class="line">No fix this trial ('+esc(r.answer)+').</div>'}
  h+='<div class="line dim">Trial done in '+Math.round(v.seconds)+' s. Next trial: press Enter in the terminal.</div>';
  if(v.anchor){h+='<div class="anchor">'+esc(v.anchor)+'</div>'}}
 return h+'<div><button onclick="document.documentElement.requestFullscreen()">Full screen (F)</button></div>'}
async function tick(){try{const r=await fetch('/state',{cache:'no-store'});const t=await r.text();
 if(t!==last){last=t;m.innerHTML=render(JSON.parse(t))}}catch(e){}setTimeout(tick,500)}
document.addEventListener('keydown',e=>{if(e.key==='f'||e.key==='F'){document.documentElement.requestFullscreen()}});
tick();
</script></body></html>
""" % {"orange": ORANGE, "cyan": CYAN}


class BrowserScreen:
    """Serves the page and the latest screen on 127.0.0.1 (see the module docstring)."""

    def __init__(self, port: int = DEFAULT_PORT, open_browser: bool = True) -> None:
        self.state: dict[str, Any] = {}
        self._lock = threading.Lock()
        screen = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 - the http.server name
                if self.path.startswith("/state"):
                    with screen._lock:
                        body = json.dumps(screen.state, ensure_ascii=False).encode("utf-8")
                    kind = "application/json"
                elif self.path in ("/", "/index.html"):
                    body, kind = PAGE.encode("utf-8"), "text/html; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:  # keep the terminal for the operator
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        if open_browser:
            import webbrowser  # noqa: PLC0415

            webbrowser.open(self.url)

    def show(self, view: dict[str, Any]) -> None:
        with self._lock:
            self.state = dict(view)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _big(text: str) -> str:
    """Double-height, double-width letters (DEC escape codes), which Terminal and iTerm2 draw."""
    return f"\x1b#3{text}\n\x1b#4{text}\n"


class TerminalScreen:
    """The screen in the terminal: cleared and drawn again on every change."""

    def __init__(self, stream: Any = None, color: bool = True) -> None:
        self.stream = stream or sys.stdout
        self.color = color
        self.last = ""

    def _c(self, hex_color: str, text: str) -> str:
        if not self.color:
            return text
        r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
        return f"\x1b[1;38;2;{r};{g};{b}m{text}\x1b[0m"

    def render(self, v: dict[str, Any]) -> str:
        if v.get("stage") == "finished":
            left = v.get("left") or []
            out = _big(self._c(ORANGE, "STOPPED" if left else "ALL DONE"))
            out += f"Trials left: {', '.join(left)}\n" if left else "Every trial is finished.\n"
            return out + (f"{v['anchor']}\n" if v.get("anchor") else "")
        head = f"{v['trial']}  ({v['index']} of {v['of']})   {v['block_hint']}"
        if v.get("label"):
            head += f"   [{v['label']}]"
        out = head + "\n\n" + _big(self._c(ORANGE, v["condition_title"])) + v["condition_text"] + "\n\n"
        b = v.get("balls") or {}
        stage = v["stage"]
        if stage in ("instruction", "baseline"):
            out += f"Hit {b.get('need')} balls. Measured: {b.get('have')} of {b.get('need')}\n"
        elif stage == "coach":
            out += "The coach is looking at the measurements. It does not know the condition.\n"
        elif stage in ("ghost", "retest") and v.get("ghost"):
            g = v["ghost"]
            size = f" {g['size']} {g['unit']}" if g.get("size") is not None else ""
            out += self._c(CYAN, f"GHOST, PREDICTED: {g['words']}{size}") + "\n"
            out += self._c(CYAN, f"lands {g.get('gain_cm')} cm closer (retest range {g.get('retest_low_cm')} to "
                                 f"{g.get('retest_high_cm')} cm)") + "\n\n"
            out += _big(f'"{v.get("cue")}"') + "\n"
            out += (f"Keep the condition, change only what the cue says. Retest: {b.get('have')} of "
                    f"{b.get('need')}\n")
            if v.get("note"):
                out += f"{v['note']}\n"
        elif stage == "after":
            out += f"No fix this trial ({v.get('answer')}). Hit {b.get('need')} more balls the same way: " \
                   f"{b.get('have')} of {b.get('need')}\n"
        elif stage == "done":
            r = v.get("result") or {}
            if r.get("answer") == "prediction":
                m = r.get("measured_gain_cm")
                out += self._c(CYAN, f"PREDICTED {r.get('predicted_gain_cm')} cm closer") + "   "
                out += self._c(ORANGE, "MEASURED " + ("not scored" if m is None else f"{m} cm closer")) + "\n"
            else:
                out += f"No fix this trial ({r.get('answer')}).\n"
            out += f"Trial done in {v.get('seconds', 0):.0f} s.\n"
        return out

    def show(self, view: dict[str, Any]) -> None:
        text = self.render(view)
        if text == self.last:
            return
        self.last = text
        self.stream.write("\x1b[2J\x1b[H" + text)
        self.stream.flush()


class SaySpeaker:
    """The cue aloud with macOS's `say` (no internet needed). Silent where there is no `say`."""

    def __init__(self) -> None:
        self.cmd = shutil.which("say")

    def say(self, text: str) -> None:
        if self.cmd and text:
            subprocess.Popen([self.cmd, text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class TerminalOperator:
    """The person at the court, through the terminal."""

    auto = False

    def ready(self, text: str) -> None:
        input(f"{text} ")

    def poll(self) -> str | None:
        try:
            ready, _, _ = select.select([sys.stdin], [], [], 0)
        except (OSError, ValueError):
            return None
        if not ready:
            return None
        line = sys.stdin.readline().strip().lower()
        return line[:1] or None

    def choose(self, text: str, options: dict[str, str], default: str) -> str:
        print(text)
        for k, v in options.items():
            print(f"  {k}: {v}")
        while True:
            got = input(f"Choose [{'/'.join(options)}] (default {default}): ").strip().lower() or default
            if got in options:
                return got

    def next_trial(self, text: str) -> None:
        input(f"{text} ")

    def say(self, text: str) -> None:
        print(text)


__all__ = ["BrowserScreen", "CYAN", "ORANGE", "SaySpeaker", "TerminalOperator", "TerminalScreen"]
