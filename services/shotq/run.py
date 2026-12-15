"""The three commands (label, reel, contrast): read a session, apply the rule, write the reports. Owner: aryan.

Every report says "report_only": true, which rule made it, and the label of every number. Exit codes: 0 done,
2 bad input (shotq.io.ShotqIOError, an unreadable or mismatched file, a place shotq will not write), 3 not enough
data (no drive rows; no good or bad shot for the reel; too few of either for the contrast).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from shotq import calibration as cb
from shotq import contrast as ct
from shotq import io
from shotq import outcomes as oc
from shotq import reel as rl
from shotq import rule as ru
from shotq import wallcal as wc

EXIT_OK, EXIT_BAD_INPUT, EXIT_NOT_ENOUGH = 0, 2, 3


class NotEnoughData(ValueError):
    """Too little to do the job honestly. Exit code 3."""


@dataclass
class Ctx:
    session_folder: Path
    session_raw: dict[str, Any]
    session: str
    hits_path: Path
    bounces_path: Path | None
    mock: bool
    target: ru.Target
    rule: str
    outcomes: list[ru.Outcome]
    infos: list[oc.HitInfo]
    labels: list[ru.ShotLabel]
    note: dict[str, Any]
    temperature_c: float | None
    body_present: tuple[str, ...]
    calibration_path: Path | None = None
    wall_calibration_path: Path | None = None


def load_calibration(path: Path, sessions: set[str], eye: dict[str, Any] | None = None) -> cb.Calibration:
    """A bounce-calibration-v1 file (bounce.courttest's calibration.json), checked against the contract and the
    session, and (when it carries the optional map_hash and eye is given) against the session's floor_px now; a file
    that breaks any of these is refused (exit 2)."""
    try:
        cal = cb.check(io.read_calibration(path), sessions, str(path))
        if eye is not None:
            cb.check_map(cal, eye)
        return cal
    except cb.CalibrationError as exc:
        raise io.ShotqIOError(f"{path}: {exc}") from exc


def load_wall_calibration(path: Path, sessions: set[str], eye: dict[str, Any]) -> wc.WallCalibration:
    """A wall-calibration-v1 file (mapclick.walltest's wall-calibration.json), checked against the contract, the
    session and the session's wall_px now (map_hash); a file that breaks any of these is refused (exit 2)."""
    try:
        cal = wc.check(io.read_calibration(path), sessions, str(path))
        wc.check_map(cal, eye)
        return cal
    except wc.WallCalibrationError as exc:
        raise io.ShotqIOError(f"{path}: {exc}") from exc


def load(session_folder: Path, hits_path: Path, bounces_path: Path | None, wall_predicted: bool = False,
         rule: str | None = None, wall_hand_clicked: bool = False,
         bounce_calibration: Path | None = None, wall_calibration: Path | None = None) -> Ctx:
    raw = io.read_session(session_folder)
    name = io.safe_name(oc.session_name(raw, session_folder.name))
    rows = io.read_hits(hits_path)
    if not rows:
        raise NotEnoughData(f"{hits_path}: the hit table has no rows")
    bounces = io.read_bounces(bounces_path) if bounces_path is not None else None
    eye = io.read_eye(session_folder)
    rule_name = rule or ("full" if bounces is not None else "wall")
    if rule_name == "full" and bounces is None:
        raise io.ShotqIOError("the full rule needs --bounces <bounces.json>")
    if bounce_calibration is not None and bounces is None:
        raise io.ShotqIOError("--bounce-calibration needs --bounces <bounces.json>: it widens bounces.json's "
                              "uncertainties")
    names = {name, session_folder.name}
    cal = load_calibration(bounce_calibration, names, eye) if bounce_calibration else None
    wcal = load_wall_calibration(wall_calibration, names, eye) if wall_calibration else None
    try:
        oc.check_session(name, rows)
        mock = oc.is_mock(raw, io.read_summary_label(hits_path), rows, bounces)
        target = oc.target_from(raw)
        present = tuple(m for m in ct.MEASURES if any(m in r for r in rows))
        outs, infos, note = oc.build(raw, rows, bounces, eye, mock, wall_predicted, present, wall_hand_clicked,
                                     use_bounce_times=rule_name == "full", calibration=cal,
                                     wall_calibration=wcal)
    except oc.OutcomeError as exc:
        raise io.ShotqIOError(str(exc)) from exc
    if not outs:
        raise NotEnoughData("no drive rows for this session's player in the hit table")
    if note.get("bounce_calibration") is not None:
        note["bounce_calibration"]["used_by_the_rule"] = rule_name == "full"
        if rule_name != "full":
            note["bounce_calibration"]["unused_note"] = "the wall rule scores no bounce, so no label uses it"
    labels = [ru.label_shot(o, target, rule_name, mock) for o in outs]
    return Ctx(session_folder, raw, name, hits_path, bounces_path, mock,
               target, rule_name, outs, infos, labels, note, ru.finite(raw.get("temperature_c")), present,
               bounce_calibration, wall_calibration)


def _head(ctx: Ctx, what: str) -> dict[str, Any]:
    data_labels = sorted({lb.data_label for lb in ctx.labels})
    return {"report_only": True, "what": what, "session": ctx.session, "mock": ctx.mock,
            "label": ru.worst_label(data_labels) if not ctx.mock else "MOCK",
            "label_note": "a shot's label is the worst of its inputs' labels (MOCK > PREDICTED > MEASURED)",
            "rule": ru.rule_text() | {"applied": ctx.rule, "components": list(ru.RULES[ctx.rule])},
            "target": {"from_forehand_wall_m": ctx.target.x_m, "height_m": ctx.target.y_m,
                       "source": ctx.target.source},
            "inputs": {"hits": str(ctx.hits_path), "bounces": str(ctx.bounces_path) if ctx.bounces_path else None,
                       "bounce_calibration": str(ctx.calibration_path) if ctx.calibration_path else None,
                       "wall_calibration": str(ctx.wall_calibration_path) if ctx.wall_calibration_path else None,
                       "session_folder": str(ctx.session_folder)},
            "labels_how": ctx.note,
            "ball_warmth": {"temperature_c": ctx.temperature_c,
                            "minutes_since_warmup_known": sum(i.minutes_since_warmup is not None for i in ctx.infos),
                            "note": "recorded as a confounder; a warmer ball bounces higher and travels further"}}


def _counts(labels: list[ru.ShotLabel]) -> dict[str, int]:
    return {k: sum(lb.label == k for lb in labels) for k in (ru.GOOD, ru.BAD, ru.UNCERTAIN, ru.UNLABELLED)}


def label_report(ctx: Ctx) -> dict[str, Any]:
    shots = []
    for lb, o, inf in zip(ctx.labels, ctx.outcomes, ctx.infos):
        d = asdict(lb)
        d["outcome"] = asdict(o)
        d["pace"] = {"speed_launch_mps": inf.speed_launch_mps, "flight_time_s": inf.flight_time_s,
                     "label": inf.pace_label, "scored": False}
        d["block"], d["order"], d["minutes_since_warmup"] = inf.block, inf.order, inf.minutes_since_warmup
        if inf.bounce_calibration is not None:
            d["bounce_unc_calibration"] = inf.bounce_calibration
        if inf.wall_calibration is not None:
            d["wall_unc_calibration"] = inf.wall_calibration
        shots.append(d)
    unl: dict[str, int] = {}
    for lb in ctx.labels:
        if lb.label == ru.UNLABELLED:
            unl[lb.why] = unl.get(lb.why, 0) + 1
    return _head(ctx, "each drive's outcome label by the pre-registered rule") | {
        "counts": _counts(ctx.labels), "unlabelled_why": unl, "shots": shots}


def _md_table(rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _f(x: Any, nd: int = 2) -> str:
    v = ru.finite(x)
    return "" if v is None else f"{v:.{nd}f}"


def label_markdown(rep: dict[str, Any]) -> str:
    c = rep["counts"]
    lines = [f"# shotq labels: {rep['session']} ({rep['label']}, report only)", "",
             f"Rule {rep['rule']['rule_id']}, applied as `{rep['rule']['applied']}` "
             f"({', '.join(rep['rule']['components'])}). Target {rep['target']['height_m']:.2f} m high, "
             f"{rep['target']['from_forehand_wall_m']:.2f} m from the forehand side wall ({rep['target']['source']}).",
             "", f"good {c['good']}, bad {c['bad']}, uncertain {c['uncertain']}, unlabelled {c['unlabelled']}.", "",
             calibration_line(rep["labels_how"].get("bounce_calibration"), rep["rule"]["applied"]), "",
             wall_calibration_line(rep["labels_how"].get("wall_calibration")), ""]
    rows = [["hit", "label", "data", "score", "wall y", "wall x", "wall unc", "bounce y", "bounce x", "why"]]
    for s in rep["shots"]:
        o = s["outcome"]
        rows.append([s["hit_id"], s["label"], s["data_label"], _f(s["score"]), _f(o["wall_y_m"]), _f(o["wall_x_m"]),
                     _f(o["wall_unc_m"], 3), _f(o["bounce_y_m"]), _f(o["bounce_x_m"]), s["why"]])
    lines.append(_md_table(rows))
    if rep["unlabelled_why"]:
        lines += ["", "Unlabelled, why:"] + [f"- {k}: {v}" for k, v in rep["unlabelled_why"].items()]
    lines += ["", "Numbers are in metres. Pace is reported in labels.json and never scored. Report only."]
    return "\n".join(lines) + "\n"


def calibration_line(cal: dict[str, Any] | None, rule: str) -> str:
    """One plain line on the bounce calibration used, for labels.md."""
    if cal is None:
        return ("No bounce calibration: bounce's stated uncertainty is used as it is (it is not measured on court; "
                "SHOTQ.md limit 6).")
    sc = cal["image_scale"]
    mp = cal["map_scale"]
    n = cal["bounces"]
    line = (f"Bounce calibration {cal['source']} ({cal['label']}, session {cal['session']}, {cal['n_scored']} "
            f"scored hits): image_scale across x{sc['across']:.3g}, along x{sc['along']:.3g}; map_scale "
            + (f"across x{mp['across']:.3g}, along x{mp['along']:.3g}" if mp else "null (map part as stated)")
            + f". Bounces widened from parts_cm {n['from_parts_cm']}, by the largest scale {n['by_largest_scale']}"
            f" (parts_cm missing or not adding up), not applied {n['not_applied']}.")
    if rule != "full":
        line += " The wall rule scores no bounce, so no label uses it."
    return line


def wall_calibration_line(cal: dict[str, Any] | None) -> str:
    """One plain line on the wall calibration used, for labels.md."""
    if cal is None:
        return ("No wall calibration: the wall point's stated wall_unc_m is used as it is (it is not measured on "
                "court; SHOTQ.md limit 6).")
    sc, n = cal["image_scale"], cal["wall_points"]
    line = (f"Wall calibration {cal['source']} ({cal['label']}, session {cal['session']}, spot {cal['spot']}, "
            f"{cal['n_scored']} scored hits): image_scale across x{sc['across']:.3g} (aim), up x{sc['up']:.3g} "
            f"(height). Wall points widened {n['widened']}, not applied {n['not_applied']}, other spot "
            f"{n['other_spot']}. Its wall_px map is the session's now (map_hash).")
    return line


def cmd_label(ctx: Ctx, out: Path) -> int:
    rep = label_report(ctx)
    io.write_json(io.new_file(out, "labels.json"), rep)
    io.write_new(io.new_file(out, "labels.md"), label_markdown(rep))
    c = rep["counts"]
    cal = ctx.note.get("bounce_calibration")
    wcal = ctx.note.get("wall_calibration")
    print(f"shotq label: {ctx.session}: good {c['good']}, bad {c['bad']}, uncertain {c['uncertain']}, "
          f"unlabelled {c['unlabelled']} ({rep['label']}, report only"
          + (f"; bounce unc widened by {ctx.calibration_path}" if cal else "")
          + (f"; wall unc widened by {ctx.wall_calibration_path}" if wcal else "") + f") -> {out}")
    for x in (cal, wcal):
        if x and x.get("warning"):
            print(f"shotq label: note: {x['warning']}")
    return EXIT_OK


def contrast_report(ctx: Ctx, seed: int = 0, n_boot: int = ct.BOOT) -> dict[str, Any]:
    ci = ct.build_input(ctx.labels, ctx.infos, ctx.body_present)
    rep = ct.contrast(ci, seed=seed, n_boot=n_boot)
    used = [lb for lb in ctx.labels if lb.label in (ru.GOOD, ru.BAD)]
    outcome_label = "MOCK" if ctx.mock else ru.worst_label([lb.data_label for lb in used]) if used else "PREDICTED"
    rep["confounders"]["temperature_c"] = ctx.temperature_c
    rep["confounders"]["temperature_note"] = ("one session has one temperature: it cannot separate good from bad "
                                              "here, but it changes the ball, so compare sessions with care")
    return _head(ctx, "within-player good vs bad shots on body measures") | {
        "counts": _counts(ctx.labels), "outcome_label": outcome_label,
        "body_label": "MOCK" if ctx.mock else "MEASURED (as the hit table's measuring code wrote them)",
        "body_columns_in_table": list(ctx.body_present)} | rep


def contrast_markdown(rep: dict[str, Any]) -> str:
    lines = [f"# shotq contrast: {rep['session']} (outcomes {rep['outcome_label']}, report only)", "",
             f"Status: {rep['status']}. Good {rep['n_good']}, bad {rep['n_bad']}. "
             f"Held-out units: {rep['holdout_units']}.", "",
             "Detectable d with these groups: " + (f"{rep['detectable_d_all_labelled']:.2f}"
                                                   if rep["n_good"] >= 2 and rep["n_bad"] >= 2 else
                                                   "not defined (a group has fewer than 2 shots)")
             + f" ({rep['rule_of_thumb']}).", "", rep["multiple_comparisons"], ""]
    rows = [["measure", "n good", "n bad", "d", "CI", "block-centred d", "held-out agree", "detectable d",
             "verdict"]]
    for m in rep["measures"]:
        ho = m.get("held_out") or {}
        ci = f"{_f(m.get('ci_low'))} to {_f(m.get('ci_high'))}" if m.get("ci_low") is not None else ""
        agree = f"{_f(ho.get('agree_share'))} of {ho.get('counted')}" if ho else ""
        rows.append([m["measure"], str(m.get("n_good", "")), str(m.get("n_bad", "")), _f(m.get("d")), ci,
                     _f(m.get("d_block_centred")), agree, _f(m.get("detectable_d")),
                     m["verdict"] + (f" ({m['why']})" if m.get("why") else "")])
    lines.append(_md_table(rows))
    conf = rep["confounders"]
    lines += ["", "Confounders (shown, not adjusted away):",
              f"- place in session: good mean {_f(conf['place_in_session']['mean_good'], 1)}, bad mean "
              f"{_f(conf['place_in_session']['mean_bad'], 1)}, d {_f(conf['place_in_session']['d'])}",
              f"- minutes since warm-up: d {_f(conf['minutes_since_warmup']['d'])}",
              f"- ball temperature: {conf['temperature_c']} C ({conf['temperature_note']})",
              f"- blocks: {conf['blocks']}"]
    lines += [f"- WARNING: {w}" for w in conf["warnings"]]
    lines += ["", "A 'separates' is a lead for a court test, never a cause and never a coaching instruction. "
              "Report only."]
    return "\n".join(lines) + "\n"


def cmd_contrast(ctx: Ctx, out: Path, seed: int = 0) -> int:
    rep = contrast_report(ctx, seed)
    io.write_json(io.new_file(out, "contrast.json"), rep)
    io.write_new(io.new_file(out, "contrast.md"), contrast_markdown(rep))
    sep = [m["measure"] for m in rep["measures"] if m["verdict"] == ct.SEPARATES]
    print(f"shotq contrast: {ctx.session}: {rep['status']}; good {rep['n_good']}, bad {rep['n_bad']}; "
          f"separates: {', '.join(sep) or 'none'} (report only) -> {out}")
    return EXIT_OK if rep["status"] == "ok" else EXIT_NOT_ENOUGH


def cmd_reel(ctx: Ctx, out: Path, k: int = rl.K) -> int:
    order = {i.hit_id: i.order for i in ctx.infos}
    picks = rl.pick(ctx.labels, order, k)
    infos = {i.hit_id: i for i in ctx.infos}
    outs = {o.hit_id: o for o in ctx.outcomes}
    head = _head(ctx, f"the player's {k} best and {k} worst labelled drives, cut from the clip")
    if not picks:
        rep = head | {"status": "not enough data", "why": "no shot is labelled good or bad", "cuts": []}
        io.write_json(io.new_file(out, "reel.json"), rep)
        print(f"shotq reel: {ctx.session}: no good or bad shot to show -> {out}")
        return EXIT_NOT_ENOUGH
    by_clip: dict[str, list[rl.Pick]] = {}
    for p in picks:
        by_clip.setdefault(infos[p.label.hit_id].clip, []).append(p)
    files: dict[tuple[str, int], Path] = {}
    cuts_all: list[dict[str, Any]] = []
    size = None
    for clip_name, ps in by_clip.items():
        clip = io.find_clip(ctx.session_folder, clip_name)
        if clip is None:
            for p in ps:
                cuts_all.append({"kind": p.kind, "rank": p.rank, "hit_id": p.label.hit_id, "clip": clip_name,
                                 "file": None, "why_empty": "clip not found in the session folder"})
            continue
        times, clock = io.frame_times(clip, ctx.mock)
        fps = float(1.0 / np.median(np.diff(times)))
        cuts = rl.plan(ps, infos, times, fps)
        size = _write_cuts(clip, cuts, ps, outs, infos, ctx, out, files, fps) or size
        for c in cuts:
            c["clock"] = clock
            c["fps"] = round(fps, 3)
            c["slow_down"] = round(fps / rl.step_for(fps) / rl.OUT_FPS, 2)
            f = files.get((c["kind"], c["rank"]))
            c["file"] = f.name if f else None
            c["frames"] = [c["frames"][0], c["frames"][-1], len(c["frames"])] if c["frames"] else []
            cuts_all.append(c)
    counts = {"written": 0, "dropped": 0}
    reel_file = _assemble(picks, files, size, ctx, out, k, counts) if files and size else None
    status = "ok" if reel_file else "no cut could be made"
    rep = head | {"status": status, "reel": reel_file.name if reel_file else None, "out_fps": rl.OUT_FPS,
                  "reel_cut_frames_written": counts["written"], "reel_cut_frames_dropped": counts["dropped"],
                  "frames_dropped_total": counts["dropped"] + sum(int(c.get("frames_dropped") or 0) for c in cuts_all),
                  "frames_note": "frames: [first, last, count] on the clip's frame numbers",
                  "n_best": sum(p.kind == "best" for p in picks), "n_worst": sum(p.kind == "worst" for p in picks),
                  "cuts": cuts_all,
                  "captions": {f"{p.kind}-{p.rank}": rl.caption(p, outs[p.label.hit_id], ctx.target,
                                                                sum(q.kind == p.kind for q in picks),
                                                                (infos[p.label.hit_id].speed_launch_mps,
                                                                 infos[p.label.hit_id].pace_label)) for p in picks}}
    io.write_json(io.new_file(out, "reel.json"), rep)
    print(f"shotq reel: {ctx.session}: {rep['n_best']} best, {rep['n_worst']} worst, {status} -> {out}")
    return EXIT_OK if reel_file else EXIT_NOT_ENOUGH


def _write_cuts(clip: Path, cuts: list[dict[str, Any]], ps: list[rl.Pick], outs: dict[str, ru.Outcome],
                infos: dict[str, oc.HitInfo], ctx: Ctx, out: Path, files: dict[tuple[str, int], Path],
                fps: float) -> tuple[int, int] | None:
    """Decode the clip once and write each cut's mp4 as its frames arrive."""
    owners: dict[int, list[int]] = {}
    for j, c in enumerate(cuts):
        for f in c["frames"]:
            owners.setdefault(f, []).append(j)
    if not owners:
        return None
    last = {j: c["frames"][-1] for j, c in enumerate(cuts) if c["frames"]}
    n_kind = {kind: sum(p.kind == kind for p in ps) for kind in ("best", "worst")}
    caps = [rl.caption(p, outs[p.label.hit_id], ctx.target, n_kind[p.kind],
                       (infos[p.label.hit_id].speed_launch_mps, infos[p.label.hit_id].pace_label)) for p in ps]
    writers: dict[int, io.VideoOut] = {}
    written: dict[int, int] = {}
    size = None
    step = rl.step_for(fps)
    try:
        for i, img, scale in io.read_frames(clip, set(owners), rl.OUT_W):
            for j in owners[i]:
                c, p = cuts[j], ps[j]
                frame = img.copy()
                px = infos[p.label.hit_id].bounce_px
                if px is not None and c["bounce_frame"] is not None and abs(i - c["bounce_frame"]) <= step:
                    rl.ring(frame, px, scale)
                canvas = rl.panel(frame, caps[j], p.label.data_label)
                if j not in writers:
                    size = (canvas.shape[1], canvas.shape[0])
                    name = f"{p.kind}-{p.rank}-{_safe(p.label.hit_id)}.mp4"
                    writers[j] = io.VideoOut(io.new_file(out, name), rl.OUT_FPS, size)
                    files[(p.kind, p.rank)] = writers[j].path
                writers[j].write(canvas)
                written[j] = written.get(j, 0) + 1
                if i == last[j]:
                    writers.pop(j).close()
    finally:
        for w in writers.values():
            w.close()
    for j, c in enumerate(cuts):  # a frame the decoder could not give is dropped: say so (after review)
        c["frames_written"] = written.get(j, 0)
        c["frames_dropped"] = len(c["frames"]) - written.get(j, 0)
    return size


def _safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s)[:80]


def _assemble(picks: list[rl.Pick], files: dict[tuple[str, int], Path], size: tuple[int, int], ctx: Ctx,
              out: Path, k: int, counts: dict[str, int]) -> Path:
    label = "MOCK" if ctx.mock else ru.worst_label([p.label.data_label for p in picks])
    w = io.VideoOut(io.new_file(out, "reel.mp4"), rl.OUT_FPS, size)
    try:
        for kind, word in (("best", "best"), ("worst", "worst")):
            mine = [p for p in picks if p.kind == kind]
            title = [f"Your {len(mine)} {word} drives by ball outcome" if mine else f"No {word} drives to show",
                     f"rule {ru.RULE_ID} ({ctx.rule}) | {label} | report only",
                     "orange = what you did" if mine else
                     "no shot is labelled " + ("good" if kind == "best" else "bad")]
            card = rl.title_card(size, title)
            for _ in range(int(rl.TITLE_S * rl.OUT_FPS)):
                w.write(card)
            for p in mine:
                f = files.get((p.kind, p.rank))
                if f is None:
                    continue
                for img in io.read_video(f):
                    if (img.shape[1], img.shape[0]) == size:
                        w.write(img)
                        counts["written"] += 1
                    else:  # another clip's frame size (a mixed session): left out of the reel, and counted
                        counts["dropped"] += 1
    finally:
        w.close()
    return w.path
