"""The box count's two local pages: click the tape's 4 corners on a still, and the blind review. Owner: aryan.

    python -m bounce.box click --clip <video> --out box.yaml [--frame N]
    python -m bounce.box review --count <count folder> --out review.json [--reviewer NAME]

Both follow rallytrack/pageserve.py's rules, written again here (bounce never imports rallytrack): the server listens
on 127.0.0.1 only; it answers only requests addressed to 127.0.0.1 or localhost on its own port; a POST must come
from its own page (Origin, Sec-Fetch-Site) as application/json, at most MAX_BODY bytes; the pages load nothing from
the network. Files are written by exclusive create (never over a file that is there) and read back to check.

The click page shows one still of the clip. Click the 4 OUTER corners of the tape in turn (wall near, wall far, open
far, open near: the forehand side wall's two corners first, near the front wall then far), then a few points along
the forehand side wall's floor line, type your name and save. The page saves only a box whose map passes its own
checks (boxmap.build), and says why not otherwise.

The review page is blind: it shows, ball by ball, the frames round the time the count looked at (its bounce, or from
the wall sound on when it found none) with the box's clicked corners drawn, and asks IN, OUT or CAN'T TELL. It never
shows Ghost's call, its bounce point or anything computed from them, and the page's data has no such field
(tests/test_boxpage.py). Frames are found by seeking to the frame number (on some clips a frame off; the window is
0.3 s or more, so the bounce is in it).
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from bounce import boxmap
from bounce import io as bio
from bounce.boxfile import CORNERS, BoxError, BoxFile, box_text, plan_box, read_box

MAX_BODY = 65536
JPEG_QUALITY = 90
REVIEW_SHOWN = 24  # frames shown per ball (spread evenly over its window)
ANSWERS = ("IN", "OUT", "CANT_TELL")
BOX_BGR = (255, 255, 255)  # the box outline: white (neither the player's orange nor the ghost's cyan)


class PageError(ValueError):
    """A request or a file the page refuses, with the reason."""


class ClipFrames:
    """One clip's pictures by frame number, read when asked for (module doc)."""

    def __init__(self, clip: Path):
        import cv2

        self._cv2 = cv2
        self.path = bio.check_read(clip)
        self._lock = threading.Lock()
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise PageError(f"{self.path.name}: OpenCV cannot open the clip")
        self.n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._next = 0
        self._cache: OrderedDict[tuple[int, str], bytes] = OrderedDict()

    def image(self, i: int) -> np.ndarray:
        cv2 = self._cv2
        if not (self._next <= i <= self._next + 240):
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(i)))
            self._next = int(i)
        while self._next < i:
            self._cap.grab()
            self._next += 1
        ok, img = self._cap.read()
        if not ok or img is None:
            raise PageError(f"frame {i} of {self.path.name} could not be read")
        self._next = i + 1
        return img

    def jpeg(self, i: int, poly: np.ndarray | None = None) -> bytes:
        key = (int(i), "box" if poly is not None else "")
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            img = self.image(int(i))
            if poly is not None:
                self._cv2.polylines(img, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], True, BOX_BGR, 1,
                                    self._cv2.LINE_AA)
            ok, buf = self._cv2.imencode(".jpg", img, [self._cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise PageError(f"frame {i} could not be made into a picture")
            self._cache[key] = buf.tobytes()
            while len(self._cache) > 200:
                self._cache.popitem(last=False)
            return self._cache[key]

    def close(self) -> None:
        self._cap.release()


def _write_checked(path: Path, text: str, check: Any) -> None:
    """Exclusive create, then read back and check (module doc)."""
    bio.write_new(path, text)
    back = path.read_text(encoding="utf-8")
    if back != text:
        raise PageError(f"{path} did not read back as written")
    check(path)


# ---- the click page --------------------------------------------------------------------------------------------------


PHONE_RANGE = {"from_forehand_wall_m": (0.0, 6.4), "from_front_wall_m": (0.0, 9.75), "height_m": (0.2, 3.0)}


class ClickApp:
    def __init__(self, clip: str | Path, out: str | Path, frame: int | None = None, size: str = "standard",
                 hand: str = "right", lens: str = "1x"):
        self.clip = bio.check_read(Path(clip)).resolve()
        self.out = Path(out).expanduser().resolve()
        if self.out.exists():
            raise PageError(f"{self.out} already exists: give a new --out (the page never overwrites)")
        bio.check_out(self.out.parent)
        self.frames = ClipFrames(self.clip)
        self.frame = int(frame) if frame is not None else max(0, self.frames.n // 2)
        img = self.frames.image(self.frame)
        self.size = (int(img.shape[1]), int(img.shape[0]))
        self.plan = plan_box("straight-drive", size, hand)
        self.lens = lens
        self.lock = threading.Lock()
        self.saved = ""

    def state(self) -> dict[str, Any]:
        return {"page": "click", "clip": self.clip.name, "frame": self.frame, "image_size": list(self.size),
                "corners": list(CORNERS), "box": self.plan.words(), "saved": self.saved}

    def frame_jpeg(self, _q: dict[str, str]) -> bytes:
        return self.frames.jpeg(self.frame)

    def box_from(self, body: dict[str, Any]) -> BoxFile:
        name = str(body.get("clicked_by") or "").strip()
        if not name or len(name) > 60:
            raise PageError("type your name (who clicked the corners), at most 60 letters")
        raw = body.get("corners") or {}
        if not isinstance(raw, dict) or sorted(raw) != sorted(CORNERS):
            raise PageError(f"click all 4 corners: {', '.join(CORNERS)}")
        corners = {k: _px(raw[k]) for k in CORNERS}
        edge = [_px(q) for q in (body.get("edge") or [])][:12]
        line = [_px(q) for q in (body.get("line") or [])][:12]
        phone = body.get("phone")
        ph = None
        if isinstance(phone, dict) and any(phone.get(k) not in (None, "") for k in PHONE_RANGE):
            try:
                ph = {k: float(phone[k]) for k in PHONE_RANGE}
            except (KeyError, TypeError, ValueError) as exc:
                raise PageError("the phone's place: give all three tape-measure numbers in metres, or none") from exc
            for k, (lo, hi) in PHONE_RANGE.items():
                if not (np.isfinite(ph[k]) and lo <= ph[k] <= hi):
                    raise PageError(f"the phone's place: {k.replace('_', ' ')} {ph[k]:g} is not {lo:g} to {hi:g} m")
        return BoxFile(self.plan, corners, self.size, edge, lens=self.lens, feed=str(body.get("feed") or "drop"),
                       phone=ph, clip=self.clip.name, frame=self.frame,
                       provenance={"clicked_by": name, "source": "hand-clicked on the bounce box page"},
                       near_line_px=line)

    def post(self, path: str, body: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        if path != "/api/save":
            return None
        box = self.box_from(body)
        try:
            bm = boxmap.build(box)
        except BoxError as exc:
            raise PageError(f"not saved: {exc}") from exc
        text = box_text(box, f"clicked on frame {self.frame} of {self.clip.name}")

        def check(p: Path) -> None:
            r = read_box(p)
            if any(not np.allclose(r.corners_px[k], box.corners_px[k], atol=0.006) for k in CORNERS):
                raise PageError(f"{p} read back with different corners")

        _write_checked(self.out, text, check)
        self.saved = str(self.out)
        return (f"saved {self.out.name}: side wall {bm.edge_check['result']}; service line "
                f"{bm.line_check['result']}", {"rms_px": round(bm.rms_px, 2)})


def _px(q: Any) -> np.ndarray:
    try:
        u, v = (float(x) for x in q)
    except (TypeError, ValueError) as exc:
        raise PageError("a click must be [u, v] pixels") from exc
    if not (np.isfinite(u) and np.isfinite(v)):
        raise PageError("a click must be finite")
    return np.array([u, v])


# ---- the review page -------------------------------------------------------------------------------------------------


class ReviewApp:
    def __init__(self, count_dir: str | Path, out: str | Path, reviewer: str = ""):
        self.count_dir = bio.check_read(Path(count_dir)).resolve()
        p = self.count_dir / "count.json"
        raw = p.read_bytes()
        self.count = json.loads(raw)
        self.count_sha = hashlib.sha256(raw).hexdigest()
        self.out = Path(out).expanduser().resolve()
        if self.out.exists():
            raise PageError(f"{self.out} already exists: give a new --out (the page never overwrites)")
        bio.check_out(self.out.parent)
        self.label = str(self.count.get("label", ""))
        clip = self.count.get("clip_path") or ""
        if not clip:
            raise PageError("this count has no clip to show (a MOCK count made in memory): nothing to review")
        self.frames = ClipFrames(Path(clip))
        clock = bio.frame_clock(Path(clip))
        self.poly = np.array([self.count["box_map"]["corners_px"][k] for k in CORNERS], float)
        self.balls = []
        for b in self.count["balls"]:
            t0, t1 = b["review_window_s"]
            i0, i1 = clock.index_of(t0), clock.index_of(t1)
            idx = sorted({int(round(x)) for x in np.linspace(i0, i1, REVIEW_SHOWN)})
            self.balls.append({"ball": int(b["ball"]), "frames": idx})
        self.taps: dict[int, str] = {}
        self.reviewer = reviewer
        self.lock = threading.Lock()
        self.saved = ""

    def state(self) -> dict[str, Any]:
        """What the page may know: ball numbers, frame numbers and the taps so far. Never a call (module doc)."""
        return {"page": "review", "label": self.label, "clip": self.count.get("clip"), "box": self.count.get("box"),
                "balls": self.balls, "taps": {str(k): v for k, v in self.taps.items()}, "reviewer": self.reviewer,
                "saved": self.saved}

    def frame_jpeg(self, q: dict[str, str]) -> bytes:
        i = int(q.get("i", "-1"))
        if not any(i in b["frames"] for b in self.balls):
            raise PageError("that frame is not one the review shows")
        return self.frames.jpeg(i, self.poly)

    def post(self, path: str, body: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        if path == "/api/tap":
            k, a = int(body.get("ball", -1)), str(body.get("answer", ""))
            if k not in {b["ball"] for b in self.balls} or a not in ANSWERS:
                raise PageError(f"a tap is a ball of this count and one of {', '.join(ANSWERS)}")
            self.taps[k] = a
            return f"ball {k}: {a}", {}
        if path != "/api/save":
            return None
        name = str(body.get("reviewer") or self.reviewer).strip()
        if not name:
            raise PageError("type your name (who reviewed)")
        missing = [b["ball"] for b in self.balls if b["ball"] not in self.taps]
        if missing:
            raise PageError(f"{len(missing)} balls have no answer yet (first: ball {missing[0]})")
        rec = {"review_version": 1, "label": self.label, "count_folder": str(self.count_dir),
               "count_sha256": self.count_sha, "clip": self.count.get("clip"), "reviewer": name,
               "source": "blind review on the bounce box review page (Ghost's calls not shown)",
               "taps": [{"ball": b["ball"], "review": self.taps[b["ball"]]} for b in self.balls]}
        text = json.dumps(rec, indent=1) + "\n"

        def check(p: Path) -> None:
            if json.loads(p.read_text(encoding="utf-8")) != rec:
                raise PageError(f"{p} read back different")

        _write_checked(self.out, text, check)
        self.saved = str(self.out)
        return f"saved {self.out.name}", {}


# ---- the server ------------------------------------------------------------------------------------------------------


def make_handler(app: Any, page: str) -> type[BaseHTTPRequestHandler]:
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

        def _refused(self, post: bool) -> str:
            port = self.server.server_address[1]
            if (self.headers.get("Host") or "").lower() not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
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
                    with app.lock:
                        return self._send(200, json.dumps(app.state()).encode(), "application/json")
                if u.path == "/frame":
                    return self._send(200, app.frame_jpeg(q), "image/jpeg")
            except (ValueError, OSError) as exc:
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
                    raise PageError("the request body must be a JSON object")
                with app.lock:
                    got = app.post(urlparse(self.path).path, body)
                    if got is None:
                        return self._send(404, b"not found", "text/plain")
                    msg, extra = got
                    out = {"ok": True, "message": msg, "state": app.state(), **extra}
                return self._send(200, json.dumps(out).encode(), "application/json")
            except (ValueError, OSError) as exc:
                return self._send(400, str(exc).encode(), "text/plain")

    return H


def serve(app: Any, page: str, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(app, page))


def _run(app: Any, page: str, port: int, what: str) -> None:
    server = serve(app, page, port)
    print(f"{what}: open http://127.0.0.1:{server.server_address[1]}/ (this computer only). Ctrl+C stops.",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
        app.frames.close()


def serve_click(clip: str, out: str, *, frame: int | None, size: str, hand: str, port: int, lens: str = "1x") -> None:
    _run(ClickApp(clip, out, frame, size, hand, lens), CLICK_PAGE, port, "the box corner page")


def serve_review(count_dir: str, out: str, *, reviewer: str, port: int) -> None:
    _run(ReviewApp(count_dir, out, reviewer), REVIEW_PAGE, port, "the blind review page")


_STYLE = """
body{font:15px/1.4 system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:12px}
h1{font-size:18px;margin:0 0 8px}
button{font:inherit;padding:8px 14px;margin:2px;border-radius:6px;border:1px solid #888;background:#222;color:#eee}
button:focus-visible,input:focus-visible{outline:3px solid #fff;outline-offset:2px}
button[aria-pressed=true]{background:#eee;color:#111}
#msg{min-height:1.4em;margin:6px 0}
.mock{background:#a00;color:#fff;padding:2px 6px;border-radius:4px}
img{max-width:100%;cursor:crosshair;display:block}
label{margin-right:10px}
"""

CLICK_PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Box corners</title>
<style>""" + _STYLE + """</style></head><body>
<h1>Click the tape's 4 outer corners, then the side wall's floor line and the service box's back line</h1>
<p id="what"></p>
<p>Now clicking: <strong id="now"></strong>. Keys: 1 to 4 choose a corner, e the side wall's floor line, l the
service box's back line (click its back edge, the one nearer the back wall, past the box's open corner too), z undoes
the last line click.</p>
<div id="pick"></div>
<label>Your name <input id="who" autocomplete="name"></label>
<p>The lens's place by tape measure, in metres (recommended: the count's ball arcs need it):
<label>from the forehand side wall <input id="pfh" inputmode="decimal" size="5"></label>
<label>from the front wall <input id="pfr" inputmode="decimal" size="5"></label>
<label>height <input id="ph" inputmode="decimal" size="5"></label></p>
<button id="save">Save box.yaml</button>
<div id="msg" role="status" aria-live="polite"></div>
<canvas id="c" aria-label="the still: click to place the chosen point"></canvas>
<script>
const names=["wall_near","wall_far","open_far","open_near"];let st=null,cur=0,pts={},edge=[],line=[],img=new Image();
const c=document.getElementById("c"),g=c.getContext("2d");
function val(id){const t=document.getElementById(id).value.trim();return t===""?null:t;}
function dots(a,col){a.forEach(q=>{g.strokeStyle=col;g.beginPath();g.arc(q[0]+.5,q[1]+.5,4,0,7);g.stroke();});}
function draw(){c.width=img.width;c.height=img.height;g.drawImage(img,0,0);g.lineWidth=2;
 names.forEach((n,i)=>{if(pts[n]){g.strokeStyle="#fff";g.beginPath();g.arc(pts[n][0]+.5,pts[n][1]+.5,6,0,7);g.stroke();
 g.fillStyle="#fff";g.fillText(String(i+1),pts[n][0]+8,pts[n][1]-8);}});dots(edge,"#ff0");dots(line,"#0ff");
 document.getElementById("now").textContent=cur<4?names[cur].replace("_"," "):cur===4?"the side wall's floor line":
 "the service box's back line (its back edge)";}
function pick(){const d=document.getElementById("pick");d.innerHTML="";
 names.concat(["side wall line","service line"]).forEach((n,i)=>{const b=document.createElement("button");
 b.textContent=(i<4?i+1:i===4?"e":"l")+" "+n;
 b.setAttribute("aria-pressed",String(cur===i));b.onclick=()=>{cur=i;pick();draw();};d.appendChild(b);});}
c.addEventListener("click",e=>{const r=c.getBoundingClientRect(),u=(e.clientX-r.left)*c.width/r.width-.5,
 v=(e.clientY-r.top)*c.height/r.height-.5;if(cur<4){pts[names[cur]]=[u,v];cur=Math.min(4,cur+1);}
 else(cur===4?edge:line).push([u,v]);pick();draw();});
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;if("1234".includes(e.key)){cur=+e.key-1;}
 else if(e.key==="e"){cur=4;}else if(e.key==="l"){cur=5;}else if(e.key==="z"){(cur===5?line:edge).pop();}
 else return;pick();draw();});
document.getElementById("save").onclick=async()=>{const m=document.getElementById("msg");
 const r=await fetch("/api/save",{method:"POST",headers:{"Content-Type":"application/json"},
 body:JSON.stringify({corners:pts,edge:edge,line:line,clicked_by:document.getElementById("who").value,
 phone:{from_forehand_wall_m:val("pfh"),from_front_wall_m:val("pfr"),height_m:val("ph")}})});
 m.textContent=r.ok?(await r.json()).message:await r.text();};
fetch("/api/state").then(r=>r.json()).then(s=>{st=s;document.getElementById("what").textContent=
 s.box+" ("+s.clip+", frame "+s.frame+")";img.onload=draw;img.src="/frame";pick();});
</script></body></html>"""

REVIEW_PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Blind review</title>
<style>""" + _STYLE + """</style></head><body>
<h1>Blind review: where did the ball first bounce?</h1>
<p id="what"></p>
<p>Ball <strong id="ball"></strong> (<span id="done"></span> answered). Frame <span id="fr"></span>: left and right
arrows step through the frames, i = IN, o = OUT, c = CAN'T TELL, n and p = next and previous ball. On the tape counts
IN.</p>
<button id="in">IN (i)</button><button id="out">OUT (o)</button><button id="cant">CAN'T TELL (c)</button>
<button id="prev">Previous ball (p)</button><button id="next">Next ball (n)</button>
<label>Your name <input id="who" autocomplete="name"></label><button id="save">Save the review</button>
<div id="msg" role="status" aria-live="polite"></div>
<img id="im" alt="the frames round this ball's bounce, the box's corners drawn in white">
<script>
let st=null,b=0,f=0;const $=id=>document.getElementById(id);
function show(){const ball=st.balls[b];f=Math.max(0,Math.min(f,ball.frames.length-1));$("ball").textContent=ball.ball+
 " of "+st.balls.length;$("fr").textContent=(f+1)+" of "+ball.frames.length;$("im").src="/frame?i="+ball.frames[f];
 $("done").textContent=Object.keys(st.taps).length;const a=st.taps[String(ball.ball)]||"";
 [["in","IN"],["out","OUT"],["cant","CANT_TELL"]].forEach(([id,v])=>$(id).setAttribute("aria-pressed",String(a===v)));}
async function post(p,body){const r=await fetch(p,{method:"POST",headers:{"Content-Type":"application/json"},
 body:JSON.stringify(body)});if(!r.ok){$("msg").textContent=await r.text();return null;}const j=await r.json();
 st=j.state;$("msg").textContent=j.message;return j;}
async function tap(a){if(await post("/api/tap",{ball:st.balls[b].ball,answer:a})){if(b<st.balls.length-1){b++;f=0;}
 show();}}
$("in").onclick=()=>tap("IN");$("out").onclick=()=>tap("OUT");$("cant").onclick=()=>tap("CANT_TELL");
$("next").onclick=()=>{b=Math.min(st.balls.length-1,b+1);f=0;show();};
$("prev").onclick=()=>{b=Math.max(0,b-1);f=0;show();};
$("save").onclick=()=>post("/api/save",{reviewer:$("who").value});
document.addEventListener("keydown",e=>{if(e.target.tagName==="INPUT")return;const k=e.key;
 if(k==="ArrowRight"){f++;show();}else if(k==="ArrowLeft"){f--;show();}else if(k==="i")tap("IN");else if(k==="o")
 tap("OUT");else if(k==="c")tap("CANT_TELL");else if(k==="n")$("next").click();else if(k==="p")$("prev").click();});
fetch("/api/state").then(r=>r.json()).then(s=>{st=s;$("who").value=s.reviewer||"";$("what").innerHTML=
 (s.label==="MOCK"?'<span class="mock">MOCK</span> ':"")+s.box+" ("+s.clip+")";show();});
</script></body></html>"""
