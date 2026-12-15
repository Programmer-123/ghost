"""The serve command line: calibrate, label, table, report, check, targets, mock. Owner: aryan.

    python -m serve label --clip CLIP --session NAME [--side deuce] [--hand right]   the label page (court, serves)
    python -m serve label --mock                                                      the page on a drawn MOCK court
    python -m serve calibrate --labels LOG [--side deuce]                             court homography and its errors
    python -m serve table --labels LOG [--calibration CAL] [--clip CLIP --pose-model M | --pose POSE]
                          [--watch EXPORT] [--sync SYNC]                               the serve table
                          [--targets SESSION_YAML]                                     with target zones
    python -m serve report --table TABLE [--table DAY2_TABLE]                         aim map, effort ladder, misses
                                                                                      (and Target practice)
    python -m serve check --table TABLE --tape TAPE                                   damp-ball landing check
    python -m serve targets SESSION_YAML [--labels LOG]                               each block's zone in words
    python -m serve mock [--targets] [--run]                                          a MOCK session (and the chain)

Outputs go only into --out (default data/processed/frontier/serve/, git-ignored), as new files: a name that is
taken gets _2, _3 and so on, and nothing is ever overwritten. Exit codes: 0 ok, 2 bad input, 3 not enough data.
An output is MOCK when any input is: the labels, the calibration file, the pose file, the watch or the sync file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from serve import court as ct
from serve import homography as hg
from serve import io, marks
from serve import labels as lb
from serve import reports as rp
from serve import table as tb
from serve import targets as tg
from serve.errors import BadInputError, NotEnoughDataError, ServeError


def load_labels(path: str | Path) -> dict[str, Any]:
    """Labels from the page's click log (.jsonl) or a snapshot (.json), meta checked."""
    p = io.check_file(path)
    lab = marks.replay(io.read_log(p)) if p.suffix.lower() == ".jsonl" else marks.from_snapshot(io.read_json(p))
    lab["meta"] = marks.check_meta(lab["meta"])
    if lab.get("skipped"):
        print(f"Note: {lab['skipped']} record(s) in {p.name} did not check out and were skipped", file=sys.stderr)
    return lab


def file_label(data: dict[str, Any], what: str) -> str:
    """The MEASURED or MOCK label a serve file carries; a file with neither is refused."""
    label = data.get("label")
    if label not in (lb.MEASURED, lb.MOCK):
        raise BadInputError(f"the {what} carries no MEASURED or MOCK label: give a file serve wrote")
    return label


def _size(v: Any) -> list[int]:
    try:
        size = [int(v[0]), int(v[1])]
    except (TypeError, ValueError, IndexError, KeyError) as exc:
        raise BadInputError(f"a frame size must be [width, height], not {v!r}") from exc
    if len(v) != 2 or size[0] <= 0 or size[1] <= 0:
        raise BadInputError(f"a frame size must be [width, height], not {v!r}")
    return size


def _enough(points: dict[str, Any]) -> None:
    n = sum(v is not None for v in points.values())
    if n < hg.MIN_POINTS:
        raise NotEnoughDataError(f"only {n} court corners are clicked; at least {hg.MIN_POINTS} are needed (8 or more "
                                 "spread over both ends is better): click them in Court mode on the label page (key m)")


def calibration_from(args_cal: str | None, lab: dict[str, Any]) -> tuple[hg.Calibration, str]:
    """(calibration, its data label): from a calibration file, or from the labels' own court clicks."""
    if args_cal:
        data = io.read_json(args_cal)
        if not isinstance(data, dict) or data.get("kind") != "serve_calibration":
            raise BadInputError(f"{args_cal} is not a serve calibration: run python -m serve calibrate")
        label = file_label(data, "calibration file")
        size = _size(data.get("size"))
        points = marks.check_points(data.get("points"), size)
        if size != list(lab["meta"]["size"]):
            raise BadInputError(f"the calibration is for a {size[0]}x{size[1]} frame but the labels are "
                                f"{lab['meta']['size'][0]}x{lab['meta']['size'][1]}: give the calibration of this clip")
    else:
        size = lab["meta"]["size"]
        points = marks.check_points(lab["court_points"], size)
        label = lb.data_label(lab["meta"].get("label") == lb.MOCK)
    _enough(points)
    return hg.calibrate(points, size), label


def calibration_report(cal: hg.Calibration, side: str, label: str) -> dict[str, Any]:
    from serve.camera import from_homography

    pp = hg.per_pixel(cal, side)
    try:
        cam = from_homography(cal.H, *cal.size)
        camera = {"f_px": round(cam.f, 1), "position_m": [round(float(v), 3) for v in cam.C],
                  "height_m": round(float(cam.C[2]), 3), "behind_baseline_m": round(float(-cam.C[1]), 3),
                  "basis": "recovered from the homography, principal point at the frame's centre (ASSUMED)"}
    except ValueError as exc:
        camera = {"why_empty": str(exc)}
    loo = cal.loo_m[np.isfinite(cal.loo_m)]
    return lb.stamp({
        "kind": "serve_calibration", "size": list(cal.size),
        "points": {n: [round(float(u), 2), round(float(v), 2)] for n, (u, v) in zip(cal.names, cal.px)},
        "n_points": len(cal.names), "H_court_to_px": cal.H.tolist(), "H_px_to_court": cal.H_inv.tolist(),
        "reprojection_px": {"rms": round(float(np.sqrt(np.mean(cal.resid_px ** 2))), 3),
                            "max": round(float(cal.resid_px.max()), 3),
                            "per_point": {n: round(float(r), 3) for n, r in zip(cal.names, cal.resid_px)}},
        "click_sd_px": round(cal.click_sd_px, 3), "click_sd_basis": cal.click_sd_basis,
        "leave_one_out_m": None if not loo.size else {"rms": round(float(np.sqrt(np.mean(loo ** 2))), 4),
                                                       "max": round(float(loo.max()), 4)},
        "far_box_per_pixel_PREDICTED": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in pp.items()},
        "camera": camera, "side": side,
        "data_label": label,
    }, label)


def calibration_md(rep: dict[str, Any]) -> str:
    pp, loo, cam = rep["far_box_per_pixel_PREDICTED"], rep["leave_one_out_m"], rep["camera"]
    lines = [f"# Court calibration ({rep['label']}, report only)", "",
             f"{rep['n_points']} court corners. Reprojection RMS {rep['reprojection_px']['rms']} px, worst "
             f"{rep['reprojection_px']['max']} px. Click SD {rep['click_sd_px']} px ({rep['click_sd_basis']}).",
             "", "Leave-one-out error (each corner mapped through a fit that never saw it): " +
             ("n/a (fewer than 5 corners)" if loo is None else f"RMS {loo['rms']} m, worst {loo['max']} m") + ".", "",
             f"PREDICTED: in the middle of the far {rep['side']} box one pixel of click error moves a bounce "
             f"{pp['depth_m_per_px'] * 100:.1f} cm in depth and {pp['side_m_per_px'] * 100:.1f} cm sideways.", ""]
    if "height_m" in cam:
        lines.append(f"Camera (recovered): {cam['height_m']} m above the court, {cam['behind_baseline_m']} m behind "
                     f"the baseline, focal length {cam['f_px']} px. Tape-measure the phone's height to check it.")
    return "\n".join(lines) + "\n"


def _write(out: Path, stem: str, report: dict[str, Any], md: str | None) -> list[Path]:
    paths = [io.write_json(io.new_name(out, stem, ".json"), report)]
    if md is not None:
        paths.append(io.write_text(io.new_name(out, stem, ".md"), md))
    return paths


def cmd_calibrate(a: argparse.Namespace) -> int:
    out = io.out_folder(a.out)
    if a.labels:
        lab = load_labels(a.labels)
        size = lab["meta"]["size"]
        points, label = marks.check_points(lab["court_points"], size), lb.data_label(lab["meta"].get("label") ==
                                                                                     lb.MOCK)
    else:
        data = io.read_json(a.points)
        if not isinstance(data, dict) or "points" not in data or "size" not in data:
            raise BadInputError("--points needs {\"size\": [w, h], \"points\": {name: [x, y] or null}}")
        size = _size(data["size"])
        points = marks.check_points(data["points"], size)
        label = lb.MOCK if data.get("label") == lb.MOCK else lb.MEASURED
    _enough(points)
    cal = hg.calibrate(points, size)
    rep = calibration_report(cal, ct.check_side(a.side), label)
    md = calibration_md(rep)
    for p in _write(out, "calibration", rep, md):
        print(f"wrote {p}")
    print(md)
    return 0


def cmd_label(a: argparse.Namespace) -> int:
    from serve import labelpage as lp

    out = io.out_folder(a.out)
    if a.mock:
        from serve import camera as cm
        from serve import mock

        session = io.check_session(a.session or "mock-page")
        log = io.session_log(out, session)
        s = mock.make(seed=a.seed, cam=cm.mock_camera())
        frames: Any = mock.MockFrames(s, scale=0.5)
        meta = dict(s.meta, size=frames.info["size"], session=session)
    else:
        if not a.clip or not a.session:
            raise BadInputError("give --clip and --session (or --mock to try the page)")
        log = io.session_log(out, a.session)
        frames = io.VideoFrames(a.clip)
        meta = {**frames.info, "session": a.session, "side": ct.check_side(a.side), "hand": a.hand,
                "label": lb.MEASURED}
    try:
        lab = lp.Labeller(frames, log, meta)
    except Exception:
        frames.close()
        raise
    server = lp.serve_page(lab, a.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Label page: {url}  (Ctrl+C to stop). Every click is saved to {log}", flush=True)
    if not a.no_open:
        import webbrowser

        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        frames.close()
    return 0


def _pose(a: argparse.Namespace, lab: dict[str, Any], out: Path) -> tuple[dict | None, str, str | None]:
    """(pose per serve id, why there is none, the pose's data label)."""
    from serve import swing as sw

    if a.pose:
        data = io.read_json(a.pose)
        if not isinstance(data, dict) or data.get("kind") != "serve_pose" or not isinstance(data.get("serves"), dict):
            raise BadInputError(f"{a.pose} is not a serve pose file (python -m serve table --clip ... writes one)")
        label = file_label(data, "pose file")
        meta = lab["meta"]
        try:
            fps_ok = abs(float(data["fps"]) - float(meta["fps"])) <= 1e-6 * float(meta["fps"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BadInputError(f"{a.pose} has no clip fps: give the pose file serve wrote for this clip") from exc
        if not fps_ok or _size(data.get("size")) != list(meta["size"]):
            raise BadInputError(f"{a.pose} is for another clip ({data.get('fps')} fps, {data.get('size')}) than the "
                                f"labels ({meta['fps']} fps, {meta['size']}): give the pose file of this clip")
        return data["serves"], "", label
    if a.clip and a.pose_model:
        windows = sw.pose_windows(lab["serves"], lab["meta"]["fps"], tb.FLIGHT_GUESS_S)
        io.check_read(a.pose_model)

        def pose_fn(clip: str, start_s: float, end_s: float) -> dict:
            from pipeline.pose import extract_raw

            return extract_raw(clip, start_s=start_s, end_s=end_s, model_path=str(a.pose_model))

        def progress(k: int, n: int, sid: str) -> None:
            print(f"  pose {k} of {n} ({sid})", flush=True)

        pose = sw.run_pose(str(io.check_read(a.clip)), windows, pose_fn, progress)
        p = io.write_json(io.new_name(out, "pose", ".json"),
                          lb.stamp({"kind": "serve_pose", "fps": lab["meta"]["fps"], "size": lab["meta"]["size"],
                                    "source": "pipeline.pose.extract_raw", "serves": pose}, lb.MEASURED))
        print(f"wrote {p} (give it with --pose next time)")
        return pose, "", lb.MEASURED
    return None, "no pose: give --pose, or --clip with --pose-model to run MediaPipe on each serve", None


def _join(a: argparse.Namespace, lab: dict[str, Any]) -> tuple[Any, str, bool]:
    """(the watch join, why there is none, whether the watch or the sync file is MOCK)."""
    from serve import watchjoin as wj

    if not a.watch:
        return None, "no watch export given (--watch)", False
    rec = io.read_watch(a.watch)
    if a.sync:
        sync = io.read_json(a.sync)
        join = wj.join_from_sync(rec, sync)
        return join, "", bool(rec.mock) or sync.get("label") == lb.MOCK
    fps = lab["meta"]["fps"]
    contacts = [s["contact_frame"] / fps for s in lab["serves"] if s["contact_frame"] is not None]
    try:
        return wj.join_from_contacts(rec, contacts), "", bool(rec.mock)
    except NotEnoughDataError as exc:
        print(f"Watch not joined: {exc}")
        return None, f"watch not on the video clock: {exc}", bool(rec.mock)


def _targets(a: argparse.Namespace, zones: dict[str, tg.Zone] | None = None) -> dict[str, tuple[float, float]]:
    """Each target's spot: court.TARGET_BOX, then each zone's middle, then --target-wide and --target-t."""
    out = dict(ct.TARGET_BOX)
    for k, z in (zones or {}).items():
        out[k] = z.spot()
    for key, val in (("wide", a.target_wide), ("T", a.target_t)):
        if val and zones and key in zones:
            raise BadInputError(f"--target-{key.lower()} and the {key} zone in --targets both set the {key} spot: "
                                "give one of them")
        if val:
            try:
                side_m, depth_m = (float(v) for v in val.split(","))
            except ValueError as exc:
                raise BadInputError(f"--target-{key.lower()} is side_m,depth_m in the box, e.g. 3.6,5.4") from exc
            out[key] = (side_m, depth_m)
    return out


def cmd_table(a: argparse.Namespace) -> int:
    out = io.out_folder(a.out)
    lab = load_labels(a.labels)
    if not lab["serves"]:
        raise NotEnoughDataError("the labels hold no serves yet: label some on the page (Serve mode)")
    zones = tg.load(a.targets) if a.targets else {}
    tg.check_side(zones, lab["meta"]["side"])
    spots = _targets(a, zones)
    cal, cal_label = calibration_from(a.calibration, lab)
    pose, pose_why, pose_label = _pose(a, lab, out)
    join, watch_why, watch_mock = _join(a, lab)
    mock = lb.MOCK in (lab["meta"].get("label"), cal_label, pose_label) or watch_mock
    table = tb.build(lab, cal, pose, join, mock=mock, click_sd_px=a.click_sd_px, bounce_speed_mps=a.bounce_speed,
                     targets=spots, watch_why=watch_why or "no watch", pose_why=pose_why or "no pose",
                     target_zones=tg.to_json(zones) or None)
    md = tb.markdown(table)
    paths = _write(out, "table", table, md)
    paths.append(io.write_text(io.new_name(out, "table", ".csv"), io.csv_text(tb.csv_rows(table), table["columns"])))
    for p in paths:
        print(f"wrote {p}")
    print(md)
    return 0


def _read_table(path: str) -> dict[str, Any]:
    t = io.read_json(path)
    if not isinstance(t, dict) or t.get("kind") != "serve_table":
        raise BadInputError(f"{path} is not a serve table: run python -m serve table")
    return t


def _table_spots(t: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """The target spots the table was built with (its assumed.targets_box_m), over court.TARGET_BOX."""
    got = (t.get("assumed") or {}).get("targets_box_m") or {}
    return {**ct.TARGET_BOX, **{k: (float(v[0]), float(v[1])) for k, v in got.items()}}


def cmd_report(a: argparse.Namespace) -> int:
    from serve import practice

    out = io.out_folder(a.out)
    tables = [_read_table(p) for p in a.table]
    if not any(r.get("in_out") in ("in", "out", "net") for t in tables for r in t["rows"]):
        raise NotEnoughDataError("no serve in the table has an outcome (in, out or net)")
    label = lb.MOCK if any(t["label"] == lb.MOCK for t in tables) else lb.MEASURED
    body: dict[str, Any] = {"kind": "serve_reports", "sessions": [t.get("session") for t in tables],
                            "aim_map": [rp.aim_map(t, _table_spots(t)) for t in tables],
                            "effort_ladder": [rp.effort_ladder(t) for t in tables],
                            "miss_finder": rp.miss_finder(tables, n_boot=a.n_boot),
                            "notes": [lb.SHOCK_NOTE, lb.SPIN_NOTE]}
    tp = practice.build(tables)
    page = None
    if tp is not None:
        tps, L = tp
        page = practice.html_page(tps, L.as_json(), label)
        problems = practice.check_page(page, L.as_json())
        if problems:
            raise ServeError("; ".join(problems))
        body["target_practice"] = practice.json_ready(tps, L)
    rep = lb.stamp(body, label)
    lines = [f"# Serve reports ({label}, report only)", "",
             "Numbers from the serve table are " + label + "; detectable effect sizes are PREDICTED.", ""]
    if tp is not None:
        for t in tp[0]:
            lines += practice.markdown(t, tp[1].as_json())
    for i, t in enumerate(tables):
        lines += [f"Session {i + 1}: {t.get('session')}", ""] + rp.aim_md(rep["aim_map"][i]) + rp.ladder_md(
            rep["effort_ladder"][i])
    lines += rp.miss_md(rep["miss_finder"]) + [f"- {n}" for n in rep["notes"]]
    md = "\n".join(lines) + "\n"
    paths = _write(out, "reports", rep, md)
    if page is not None:
        paths.append(io.write_text(io.new_name(out, "target_practice", ".html"), page))
    for p in paths:
        print(f"wrote {p}")
    print(md)
    return 0


def cmd_targets(a: argparse.Namespace) -> int:
    raw = tg.read(a.file)
    zones = tg.plan(raw)
    side, called, mock_labels = None, None, False
    if a.labels:
        lab = load_labels(a.labels)
        side = lab["meta"]["side"]
        mock_labels = lab["meta"].get("label") == lb.MOCK
        called = {t: sum(1 for s in lab["serves"] if s["target"] == t) for t in ct.TARGETS}
        called[""] = sum(1 for s in lab["serves"] if not s["target"])
    if tg.is_mock(raw):
        print(f"Targets in {a.file} (ASSUMED (MOCK): made-up zones, not measured):")
    else:
        print(f"Targets in {a.file} (ASSUMED: zones you set, not measured):")
    for line in tg.check_lines(zones, side, called):
        print(f"  {line}")
    if mock_labels:
        print("MOCK: the serve counts come from made-up labels.")
    if side is not None:
        tg.check_side(zones, side)
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    out = io.out_folder(a.out)
    table = _read_table(a.table)
    tape = io.read_tape(a.tape)
    rep = rp.landing_check(table, tape)
    if not rep["n_scored"]:
        raise NotEnoughDataError("no tape mark matches a serve with a clicked landing: check the serve ids")
    full = lb.stamp(rep, table["label"])
    md = rp.check_md(rep, table["label"])
    for p in _write(out, "landing_check", full, md):
        print(f"wrote {p}")
    print(md)
    return 0


def cmd_mock(a: argparse.Namespace) -> int:
    from serve import mock

    out = io.out_folder(a.out)
    folder = io.new_name(out, f"mock{'_targets' if a.targets else ''}_seed{a.seed}", "")
    if a.targets:
        s = mock.target_session(seed=a.seed, n_damp=a.damp, gap_s=a.gap_s)
    else:
        s = mock.make(n_first=a.first, n_second=a.second, n_flat=a.flat, n_damp=a.damp, gap_s=a.gap_s, seed=a.seed)
    paths = mock.write(s, folder)
    print(f"MOCK session written to {folder}: " + ", ".join(p.name for p in paths.values()))
    if not a.run:
        return 0
    common = ["--out", str(folder / "out")]
    zones = ["--targets", str(paths["session"])] if "session" in paths else []
    steps = [["calibrate", "--labels", str(paths["labels"])],
             ["table", "--labels", str(paths["labels"]), "--pose", str(paths["pose"]), "--watch", str(paths["watch"]),
              *zones]]
    if zones:
        code = main(["targets", str(paths["session"]), "--labels", str(paths["labels"])])
        if code:
            return code
    for step in steps:
        code = main(step + common)
        if code:
            return code
    table = sorted((folder / "out").glob("table*.json"))[-1]
    for step in (["report", "--table", str(table)], ["check", "--table", str(table), "--tape", str(paths["tape"])]):
        code = main(step + common)
        if code:
            return code
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m serve", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, help_: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_)
        p.add_argument("--out", default=None, help="output folder (default data/processed/frontier/serve/)")
        return p

    p = add("calibrate", "the court homography from clicked corners")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--labels", help="the label page's click log (.jsonl) or snapshot (.json)")
    g.add_argument("--points", help="a json with size and points (name: [x, y] or null)")
    p.add_argument("--side", default="deuce", choices=ct.SIDES)
    p = add("label", "the label page")
    p.add_argument("--clip")
    p.add_argument("--session")
    p.add_argument("--side", default="deuce", choices=ct.SIDES)
    p.add_argument("--hand", default="right", choices=("right", "left"))
    p.add_argument("--port", type=int, default=8774)
    p.add_argument("--no-open", action="store_true")
    p.add_argument("--mock", action="store_true", help="a drawn MOCK court instead of a clip")
    p.add_argument("--seed", type=int, default=0)
    p = add("table", "the serve table")
    p.add_argument("--labels", required=True)
    p.add_argument("--calibration", help="a calibration json (default: the court points in the labels)")
    p.add_argument("--pose", help="a pose json written by an earlier table run")
    p.add_argument("--clip", help="the clip, to run pose on each serve (with --pose-model)")
    p.add_argument("--pose-model", help="MediaPipe pose_landmarker_heavy.task")
    p.add_argument("--watch", help="the watch export (folder or .zip)")
    p.add_argument("--sync", help="sync.json from python -m sync.run <clip> <watch export>")
    p.add_argument("--click-sd-px", type=float, default=tb.BOUNCE_CLICK_SD_PX, help="ASSUMED bounce click error")
    p.add_argument("--bounce-speed", type=float, default=tb.BOUNCE_SPEED_MPS, help="ASSUMED ball speed at the bounce")
    p.add_argument("--target-wide", help="side_m,depth_m of the wide target in the box (default 3.615,5.4)")
    p.add_argument("--target-t", help="side_m,depth_m of the T target in the box (default 0.5,5.4)")
    p.add_argument("--targets", help="the serve session's config (YAML or JSON) with a targets: map, a zone per "
                                     "target (serve/targets.py; the /ghost/target/serve page writes it)")
    p = add("report", "aim map, effort ladder and miss finder")
    p.add_argument("--table", action="append", required=True, help="a serve table json; give two for the pass rule")
    p.add_argument("--n-boot", type=int, default=rp.N_BOOT)
    p = add("check", "damp-ball landing check")
    p.add_argument("--table", required=True)
    p.add_argument("--tape", required=True, help="csv or json: serve_id, from_centre_m, from_service_line_m")
    p = sub.add_parser("targets", help="each block's target zone in plain words")
    p.add_argument("file", help="the serve session's config (YAML or JSON) with a targets: map")
    p.add_argument("--labels", help="the click log: also checks the side and counts the serves called per target")
    p = add("mock", "a MOCK session (labels, pose, watch export, tape)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--first", type=int, default=60)
    p.add_argument("--second", type=int, default=10)
    p.add_argument("--flat", type=int, default=10)
    p.add_argument("--damp", type=int, default=20)
    p.add_argument("--gap-s", type=float, default=20.0)
    p.add_argument("--run", action="store_true", help="also run calibrate, table, report and check on it")
    p.add_argument("--targets", action="store_true", help="the target-mode MOCK session: three blocks, a zone each "
                                                          "(mock.target_session; --first, --second, --flat unused)")
    return ap


COMMANDS = {"calibrate": cmd_calibrate, "label": cmd_label, "table": cmd_table, "report": cmd_report,
            "check": cmd_check, "targets": cmd_targets, "mock": cmd_mock}


def main(argv: list[str] | None = None) -> int:
    try:
        a = parser().parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2
    try:
        return COMMANDS[a.cmd](a)
    except NotEnoughDataError as exc:
        print(f"Not enough data: {exc}", file=sys.stderr)
        return 3
    except (ServeError, ValueError) as exc:
        print(f"Cannot do that: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"Cannot read or write that: {exc}", file=sys.stderr)
        return 2
    except (KeyError, TypeError, IndexError, AttributeError) as exc:  # a file of the wrong shape
        print(f"Cannot do that: an input file has an unexpected shape ({type(exc).__name__}: {exc}); give the "
              "file serve or sync.run wrote", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
