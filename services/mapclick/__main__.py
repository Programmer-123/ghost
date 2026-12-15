"""The command: open the click page for one session, phone spot and clip. Owner: aryan.

    python -m mapclick <session-name-or-folder> --spot A --video <clip> --by <your name> [--frame N]
                       [--apply [--replace]] [--port 8775] [--no-open]
    python -m mapclick <session> --spot A --video <clip> --by <your name> --marks bounce
                       [--bounces <bounces.json>] [--hits <hits.parquet>] [--replace] [--port 8775] [--no-open]
    python -m mapclick <session> --spot A --video <clip> --by <your name> --marks wall
                       [--hits <hits.parquet>] [--replace] [--port 8775] [--no-open]

The session is a name in data/raw/sessions (or a path to one there). --video is a clip file, or a clip's name in
the session's phone/ folder. --by is the name of the person clicking (required; it is written as clicked_by).
Save writes data/processed/mapclick/<session>/pilot_eye_clicks.yaml; with --apply it also merges the spot into the
session's pilot_eye.yaml after a timestamped backup, refusing to replace the spot's existing blocks unless
--replace. Stop with Ctrl+C (unsaved clicks are lost).

--marks bounce opens the bounce-mark page instead (mapclick/marks.py): each hit's first floor contact, clicked by hand
for bounce's court test, saved to data/processed/mapclick/<session>/bounce_marks.yaml. The hits come from bounce's
bounces.json (--bounces) or, without one, from the hit table (--hits, default the session's built table).

--marks wall (added 15 Dec 2026) opens the wall-mark page (mapclick/wallmarks.py): each hit's front-wall impact,
clicked by hand for the wall point's court test (python -m mapclick.walltest), saved to
data/processed/mapclick/<session>/wall_marks.yaml. The hits come from the hit table (--hits, default the session's
built table).
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path
from typing import Any

from mapclick import io
from mapclick import maps
from mapclick import markpage
from mapclick import marks as mk
from mapclick import wallmarks as wm
from mapclick import wallpage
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


def build_marks(args: argparse.Namespace, raw_root: Path = io.RAW_SESSIONS, processed_root: Path = io.PROCESSED,
                clock_fn: Any = None) -> tuple[mk.MarkSession, io.Frames]:
    """The bounce-mark page's session: the clip, its frame clock (measure.pilot.default_frame_clock, the clock
    bounce reads) and the hits of the clip, from bounces.json or the hit table."""
    from measure.pilot import default_frame_clock

    folder = io.session_folder(args.session, raw_root)
    clip = io.find_video(args.video, folder)
    frames = io.Frames(clip)
    try:
        clock = (clock_fn or default_frame_clock)(clip)
        n = min(int(frames.n_frames), int(clock.t.size))
        table = getattr(args, "hits", None)
        if getattr(args, "bounces", None):
            hit_clips = None
            data = mk.read_json(Path(args.bounces))
            if len(data.get("clips") or {}) > 1:
                rows = mk.read_hit_rows(Path(table) if table else mk.default_hits(folder))
                hit_clips = {str(r.get("hit_id")): str(r.get("clip")) for r in rows}
            hits, left = mk.hits_from_bounces(data, clip.name, clock, n, hit_clips)
            source = str(Path(args.bounces))
        else:
            path = Path(table) if table else mk.default_hits(folder)
            hits, left = mk.hits_from_table(mk.read_hit_rows(path), clip.name, clock, n)
            source = f"{path} (no bounces.json: windows from the wall sound)"
        ms = mk.MarkSession(frames, folder, args.spot, args.by, clip_name=clip.name, hits=hits, hits_from=source,
                            left_out=left, replace=args.replace, start_frame=args.frame, raw_root=raw_root,
                            processed_root=processed_root)
    except Exception:
        frames.close()
        raise
    return ms, frames


def build_wall_marks(args: argparse.Namespace, raw_root: Path = io.RAW_SESSIONS, processed_root: Path = io.PROCESSED,
                     clock_fn: Any = None) -> tuple[wm.WallMarkSession, io.Frames]:
    """The wall-mark page's session: the clip, its frame clock (measure.pilot.default_frame_clock, as for the bounce
    marks) and the hits of the clip with a wall sound, from the hit table."""
    from measure.pilot import default_frame_clock

    folder = io.session_folder(args.session, raw_root)
    clip = io.find_video(args.video, folder)
    frames = io.Frames(clip)
    try:
        clock = (clock_fn or default_frame_clock)(clip)
        n = min(int(frames.n_frames), int(clock.t.size))
        table = getattr(args, "hits", None)
        path = Path(table) if table else mk.default_hits(folder)
        hits, left = wm.hits_from_table(mk.read_hit_rows(path), clip.name, clock, n)
        ms = wm.WallMarkSession(frames, folder, args.spot, args.by, clip_name=clip.name, hits=hits,
                                hits_from=f"{path} (the wall sound less {wm.LEAD_S} s)", left_out=left,
                                replace=args.replace, start_frame=args.frame, raw_root=raw_root,
                                processed_root=processed_root)
    except Exception:
        frames.close()
        raise
    return ms, frames


def intro_wall_marks(ms: wm.WallMarkSession, url: str) -> str:
    w, h = ms.size
    lines = [f"mapclick wall marks: session {ms.folder.name}, phone spot {ms.spot}, clip {ms.clip} ({w} x {h}, "
             f"{ms.n_frames} frames), {len(ms.hits)} hits from {ms.hits_from}"
             + (f"; {len(ms.left_out)} hits have no wall moment in this clip" if ms.left_out else "")
             + ("; resumed from the saved marks" if ms.resumed else ""),
             f"These marks are a person's clicks (clicked_by: {ms.by}). mapclick cannot verify who marked them or "
             "that each mark is on the ball. measure.wall_point's own wall points are hidden, so the marks are your "
             "own.",
             "Save writes: " + str(ms.out),
             f"Open {url} in your browser. Press Ctrl+C here to stop (unsaved marks are lost)."]
    if mk.provenance_words(ms.by):
        lines.insert(2, f"Warning: mapclick.walltest will call these marks PREDICTED: {mk.provenance_words(ms.by)}")
    return "\n".join(lines)


def intro_marks(ms: mk.MarkSession, url: str) -> str:
    w, h = ms.size
    lines = [f"mapclick bounce marks: session {ms.folder.name}, phone spot {ms.spot}, clip {ms.clip} ({w} x {h}, "
             f"{ms.n_frames} frames), {len(ms.hits)} hits from {ms.hits_from}"
             + (f"; {len(ms.left_out)} hits have no frames in this clip" if ms.left_out else "")
             + ("; resumed from the saved marks" if ms.resumed else ""),
             f"These marks are a person's clicks (clicked_by: {ms.by}). mapclick cannot verify who marked them or "
             "that each mark is on the ball. bounce's own floor points are hidden, so the marks are your own.",
             "Save writes: " + str(ms.out),
             f"Open {url} in your browser. Press Ctrl+C here to stop (unsaved marks are lost)."]
    if mk.provenance_words(ms.by):
        lines.insert(2, f"Warning: bounce.courttest will call these marks PREDICTED: {mk.provenance_words(ms.by)}")
    return "\n".join(lines)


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
    ap.add_argument("--marks", choices=("map", "bounce", "wall"), default="map",
                    help="what to click: the court map (default), each hit's first floor bounce for bounce's "
                         "court test, or each hit's front-wall impact for the wall point's court test")
    ap.add_argument("--bounces", help="with --marks bounce: bounce's bounces.json for the session")
    ap.add_argument("--hits", help="with --marks bounce or wall: the hit table (default: the session's built "
                                   "hits.parquet)")
    a = ap.parse_args(argv)
    if a.marks == "bounce":
        return main_marks(a)
    if a.marks == "wall":
        return main_wall_marks(a)
    if a.bounces or a.hits:
        print("mapclick: --bounces and --hits only work with --marks bounce (and --hits with --marks wall)",
              file=sys.stderr)
        return 2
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


def main_wall_marks(a: argparse.Namespace) -> int:
    """--marks wall: the wall-mark page (module doc)."""
    if a.apply:
        print("mapclick: --apply is for the court map; wall marks are saved only to data/processed/mapclick/"
              "<session>/wall_marks.yaml", file=sys.stderr)
        return 2
    if a.bounces:
        print("mapclick: --bounces only works with --marks bounce (wall marks read the hit table)", file=sys.stderr)
        return 2
    try:
        ms, frames = build_wall_marks(a)
    except ValueError as exc:
        print(f"mapclick: {exc}", file=sys.stderr)
        return 2
    try:
        server = wallpage.serve(ms, a.port)
    except OSError as exc:
        frames.close()
        print(f"mapclick: cannot listen on 127.0.0.1:{a.port} ({exc}): give another --port", file=sys.stderr)
        return 2
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(intro_wall_marks(ms, url), flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nmapclick: stopped." + ("" if ms.saved else " Nothing was saved."))
    finally:
        server.server_close()
        frames.close()
    return 0


def main_marks(a: argparse.Namespace) -> int:
    """--marks bounce: the bounce-mark page (module doc)."""
    if a.apply:
        print("mapclick: --apply is for the court map; bounce marks are saved only to data/processed/mapclick/"
              "<session>/bounce_marks.yaml", file=sys.stderr)
        return 2
    try:
        ms, frames = build_marks(a)
    except ValueError as exc:
        print(f"mapclick: {exc}", file=sys.stderr)
        return 2
    try:
        server = markpage.serve(ms, a.port)
    except OSError as exc:
        frames.close()
        print(f"mapclick: cannot listen on 127.0.0.1:{a.port} ({exc}): give another --port", file=sys.stderr)
        return 2
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(intro_marks(ms, url), flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nmapclick: stopped." + ("" if ms.saved else " Nothing was saved."))
    finally:
        server.server_close()
        frames.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
