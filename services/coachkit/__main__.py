"""The command line of the coach's kit. Owner: aryan.

    python -m coachkit run --mock                     the whole box with a pretend radar, page on port 8080
    python -m coachkit run --session DIR --port /dev/ttyACM0 [--mic plughw:1,0] [--ball tennis] [--behind 2.5]
    python -m coachkit again DIR                      read a session's saved radar samples again with today's code
    python -m coachkit report --radar shots.jsonl [--phone run.json --target deep] [--player NAME] [--json OUT]
    python -m coachkit visible                        can this radar see this ball? (PREDICTED)
    python -m coachkit validate --synthetic           the registered MOCK bars

Exit codes: 0 fine or passed, 1 a bar failed, 2 bad arguments or an input that cannot be read, 3 not run.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from . import core


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m coachkit", description="the coach's ball speed box: report only")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="the box: hear a hit, read the radar, show the speed")
    r.add_argument("--mock", action="store_true", help="a pretend radar and pretend sound, labelled MOCK")
    r.add_argument("--session", help="the folder this session is written to")
    r.add_argument("--port", default="/dev/ttyACM0", help="the radar's serial device")
    r.add_argument("--mic", default="default", help="the ALSA name of the microphone (arecord -L lists them)")
    r.add_argument("--power-pin", type=int, help="the GPIO pin that works the radar's power switch")
    r.add_argument("--ball", default="tennis", choices=("tennis", "padel", "golf"))
    r.add_argument("--behind", type=float, default=2.5, help="metres from the box to where the ball is hit")
    r.add_argument("--host", default="0.0.0.0", help="who may open the page (default: anyone on the box's Wi-Fi)")
    r.add_argument("--http", type=int, default=8080)
    r.add_argument("--hits", type=int, default=0, help="--mock only: stop after this many hits")
    a = sub.add_parser("again", help="read a session's saved samples again")
    a.add_argument("session")
    rp = sub.add_parser("report", help="before against after: balls in the target, and speed")
    rp.add_argument("--radar", required=True, help="the box's shots.jsonl, or a ready-made radar's CSV")
    rp.add_argument("--phone", help="the JSON from python -m rallytrack run <session> --json FILE. Without it, "
                    "only the coach's own marks count")
    rp.add_argument("--target", default="deep")
    rp.add_argument("--player")
    rp.add_argument("--time-col")
    rp.add_argument("--speed-col")
    rp.add_argument("--units", choices=("mph", "kmh", "mps"))
    rp.add_argument("--clip-began", type=float, help="unix time the clip began, when both clocks were set")
    rp.add_argument("--clocks-within", type=float, help="with --clip-began: how far the clocks may differ (s)")
    rp.add_argument("--json")
    sub.add_parser("visible", help="can this radar see this ball?")
    v = sub.add_parser("validate", help="the registered bars")
    v.add_argument("--synthetic", action="store_true", required=True)
    v.add_argument("--seed-set", type=int, default=0)
    v.add_argument("--json")
    return p


def _pretend(every_s: tuple[float, float], hits: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """Court sound in real time, one hit every few seconds."""
    from .trigger import RATE, STEP, mock_sound

    done, start, sent = 0, time.monotonic(), 0
    while not hits or done < hits:
        gap = float(rng.uniform(*every_s))
        for block in np.array_split(mock_sound([gap - 0.5], [-12.0], gap, rng, wind_db=-90.0), int(gap * RATE / STEP)):
            sent += len(block)
            ahead = sent / RATE - (time.monotonic() - start)
            if ahead > 0.004:
                time.sleep(ahead)
            yield block
        done += 1


def _run(a: argparse.Namespace) -> int:
    from dataclasses import replace

    from . import box, fakeradar, ops243, page, parts, power, scene, trigger
    from .store import Store

    ball = parts.BALLS[a.ball]
    radar = parts.OPS243A_GOLF if a.ball == "golf" else parts.OPS243A
    stand = replace(parts.GOLF_STAND if a.ball == "golf" else parts.TENNIS_STAND, behind_m=a.behind)
    fake = None
    if a.mock:
        rng = core.rng_for("dev", int(time.time()))
        world = scene.GOLFBAY if a.ball == "golf" else scene.VERDICT
        folder = a.session or f"../data/processed/coachkit/mock-{int(time.time())}"
        fake = fakeradar.FakeBoard(fakeradar.shots(radar, stand, ball, world, rng, [], rcs_dbsm=-31.0))
        board = ops243.Ops243(fake.path, radar, label=core.MOCK, settle_s=0.5)
        sound, late = _pretend((3.0, 5.0), a.hits, rng), 0.0
    else:
        if not a.session:
            raise core.KitError("say where to keep this session: --session FOLDER")
        folder = a.session
        board = ops243.Ops243(a.port, radar, power=None if a.power_pin is None else power.pi_pin(a.power_pin))
        sound, late = trigger.microphone(a.mic), None
    store = Store(folder, board.label, {"ball": a.ball, "behind_m": a.behind, "radar": radar.name})
    unit = box.Box(board, sound, store, ball, stand, late_s=late)
    server = page.serve(store, unit.snapshot, a.host, a.http)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"coachkit [{board.label}]: page on http://localhost:{a.http} , shots in {folder}", flush=True)
    try:
        unit.run()
    except KeyboardInterrupt:
        unit.stop.set()
    finally:
        server.shutdown()
        board.close()
        if fake is not None:
            fake.close()
    read = sum(r["speed_mps"] is not None for r in store.rows)
    print(f"{len(store.rows)} hits, {read} read")
    return core.EXIT_PASS


def _again(a: argparse.Namespace) -> int:
    from dataclasses import replace

    from . import parts, speed, trigger
    from .store import load

    folder = Path(a.session)
    try:
        head = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise core.KitError(f"{folder} is not a kit session") from exc
    golf = head.get("ball") == "golf"
    radar, ball = parts.OPS243A_GOLF if golf else parts.OPS243A, parts.BALLS[head.get("ball", "tennis")]
    stand = replace(parts.GOLF_STAND if golf else parts.TENNIS_STAND, behind_m=float(head.get("behind_m", 2.5)))
    late = 0.0 if head["label"] == core.MOCK else trigger.late_s(stand.behind_m)
    for r in load(folder / "shots.jsonl"):
        if "iq" not in r:
            continue
        i, q = np.load(folder / r["iq"], allow_pickle=False).astype(float)
        new = speed.read(i + 1j * q, radar, ball, stand, late_s=late)
        was = "no read" if r["speed_mps"] is None else f"{r['speed_mps']:.2f} m/s"
        now = f"no read ({new.why})" if new.speed is None else f"{new.speed:.2f} m/s +- {new.sd:.2f}"
        print(f"hit {r['shot']} [{r['label']}]: was {was}, now {now}")
    return core.EXIT_PASS


def _report(a: argparse.Namespace) -> int:
    from . import join, report

    if a.target not in report.TARGETS:
        raise core.KitError(f"no target {a.target!r}: use one of {', '.join(report.TARGETS)}")
    radar = join.radar_rows(a.radar, a.time_col, a.speed_col, a.units)
    if a.phone is None:
        rows, out = radar, report.compare(radar, report.BY_HAND, a.player)
    else:
        m, rows = join.joined(radar, join.phone_rows(a.phone), a.clocks_within, a.clip_began)
        if not m.ok:
            raise core.KitError(f"the radar and the film could not be lined up: {m.why}")
        out = report.compare(rows, report.TARGETS[a.target], a.player)
        out["matched"] = {"pairs": len(m.pairs), "radar_hits": len(radar), "runner_up": m.second}
    print(f"[{out['label']}] {out['target']}: {out['verdict']}. {out['words']}")
    for side in ("before", "after"):
        s = out[side]
        print(f"  {side}: {s['in_target']} of {s['judged']} in the target ({s['by_film']} by the film, "
              f"{s['by_hand']} by hand), {s['not_judged']} not judged; "
              f"median speed {s['speed_mph']} mph from {s['speeds_read']} of {s['hits']} hits")
    if a.json:
        Path(a.json).write_text(json.dumps({**out, "rows": rows}, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {a.json}")
    return core.EXIT_PASS


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        if a.cmd == "run":
            return _run(a)
        if a.cmd == "again":
            return _again(a)
        if a.cmd == "report":
            return _report(a)
        if a.cmd == "visible":
            from . import visible

            print(visible.text())
            return core.EXIT_PASS
        from . import validate

        return validate.synthetic(a.seed_set, a.json)
    except core.KitError as exc:
        print(f"coachkit: {exc}", file=sys.stderr)
        return core.EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
