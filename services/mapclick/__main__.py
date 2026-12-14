"""The command: open the click page for one session, phone spot and clip. Owner: aryan.

    python -m mapclick <session-name-or-folder> --spot A --video <clip> --by <your name> [--frame N]
                       [--apply [--replace]] [--port 8775] [--no-open]

The session is a name in data/raw/sessions (or a path to one there). --video is a clip file, or a clip's name in
the session's phone/ folder. --by is the name of the person clicking (required; it is written as clicked_by).
Save writes data/processed/mapclick/<session>/pilot_eye_clicks.yaml; with --apply it also merges the spot into the
session's pilot_eye.yaml after a timestamped backup, refusing to replace the spot's existing blocks unless
--replace. Stop with Ctrl+C (unsaved clicks are lost).
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

from mapclick import io
from mapclick import maps
from mapclick.page import PORT, serve_page
from mapclick.session import ClickSession


def build(args: argparse.Namespace, raw_root: Path = io.RAW_SESSIONS,
          processed_root: Path = io.PROCESSED) -> tuple[ClickSession, io.Frames]:
    folder = io.session_folder(args.session, raw_root)
    clip = io.find_video(args.video, folder)
    frames = io.Frames(clip)
    try:
        cs = ClickSession(frames, folder, args.spot, args.by, clip_name=clip.name, apply=args.apply,
                          replace=args.replace, start_frame=args.frame, raw_root=raw_root,
                          processed_root=processed_root)
    except Exception:
        frames.close()
        raise
    return cs, frames


def intro(cs: ClickSession, url: str) -> str:
    w, h = cs.size
    lines = [f"mapclick: session {cs.folder.name}, phone spot {cs.spot}, clip {cs.clip} ({w} x {h}, "
             f"{cs.n_frames} frames)",
             f"These maps are a person's clicks (clicked_by: {cs.by}). mapclick cannot verify who clicked them or "
             "that each click is on the right mark; it only checks that the clicks agree with one camera and one "
             "front wall.",
             "Save writes: " + " and ".join(cs.state()["meta"]["writes"])
             + (" (after a backup of it)" if cs.apply else ""),
             f"Open {url} in your browser. Press Ctrl+C here to stop (unsaved clicks are lost)."]
    machine = maps.check({}, {}, cs.size, by=cs.by)["machine_words"]
    if machine:
        lines.insert(2, f"Warning: bounce will call this floor map PREDICTED: {machine}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mapclick", description=__doc__.split("\n")[0])
    ap.add_argument("session", help="a session name in data/raw/sessions, or a path to its folder")
    ap.add_argument("--spot", required=True, help="the phone spot these clicks are for, such as A or B")
    ap.add_argument("--video", required=True, help="the clip to click on (a file, or a clip name in phone/)")
    ap.add_argument("--by", required=True, help="the name of the person clicking (written as clicked_by)")
    ap.add_argument("--frame", type=int, default=0, help="the frame the page opens on (default 0)")
    ap.add_argument("--apply", action="store_true", help="also merge the clicks into the session's pilot_eye.yaml")
    ap.add_argument("--replace", action="store_true", help="with --apply: replace the spot's existing blocks")
    ap.add_argument("--port", type=int, default=PORT, help=f"the local port (default {PORT})")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    a = ap.parse_args(argv)
    if a.replace and not a.apply:
        print("mapclick: --replace only works with --apply", file=sys.stderr)
        return 2
    try:
        cs, frames = build(a)
    except ValueError as exc:
        print(f"mapclick: {exc}", file=sys.stderr)
        return 2
    try:
        server = serve_page(cs, a.port)
    except OSError as exc:
        frames.close()
        print(f"mapclick: cannot listen on 127.0.0.1:{a.port} ({exc}): give another --port", file=sys.stderr)
        return 2
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(intro(cs, url), flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nmapclick: stopped." + ("" if cs.saved else " Nothing was saved."))
    finally:
        server.server_close()
        frames.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
