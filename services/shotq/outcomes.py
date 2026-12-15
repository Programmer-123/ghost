"""Each hit's ball outcome, with a label per input, from the hit table, bounces.json and session.yaml. Owner: aryan.

Pure functions on what io read (dicts and lists); no file is opened here.

Labels (CLAUDE.md product rules; a shot's label is the worst of its inputs'):
- Mock session: session.yaml mock: true, a MOCK summary.json beside the hit table, any drive row whose flags say
  MOCK, or a bounces.json labelled MOCK. Then every label is MOCK.
- Front-wall point: PREDICTED by default (after review). shotq cannot verify that pilot_eye.yaml's wall clicks were
  made by a person, so MEASURED needs all of: src_wall_point "auto" or "hand"; the user's statement that a person
  clicked this session's wall_px (wall_hand_clicked, --wall-hand-clicked); a wall_px block in the session's own
  pilot_eye.yaml that maps the wall for the hit's phone spot (measure.fixes.wall_map); and no source, clicked_by or
  note in that block (or at the top of wall_px), and no comment line in pilot_eye.yaml, naming a machine
  (MACHINE_WORDS: a fit, an agent, Claude, autocal, a suggestion, a script, scratch, mock, "not hand"). The word
  check is deliberately broad: a false match only costs a PREDICTED label, with the reason in labels_how.
  wall_predicted (--wall-predicted) always forces PREDICTED.
- Floor bounce: the worst of the hit's label in bounces.json, the file's label, and the floor map's: the floor map
  counts as MEASURED only when floor_map.source is "clicks", floor_map.label is "clicked floor map" (bounce's
  floor.MEASURED_OK) and floor_map.provenance's source and clicked_by name no machine (bounce's own rule); a missing
  floor_map is PREDICTED. With a bounce calibration (--bounce-calibration, shotq.calibration, added 14 Dec) the
  calibration's label joins that worst-of, and each found bounce's unc is widened by it (never narrowed).
- Wall calibration (--wall-calibration, shotq.wallcal, added 15 Dec): for each wall point of the calibration's phone
  spot, the image part of its uncertainty is widened per axis (never narrowed) and its label is capped at the
  calibration's label (a MEASURED one changes no label). Wall points of another spot are left as stated.
- Pace (reported, never scored): PREDICTED whenever the hit's flags say the speed uses the taped hitting spot or
  assumes the target (every stock-phone row today), else the wall point's label; MOCK for a mock session.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from shotq import calibration as cb
from shotq import wallcal as wc
from shotq.rule import Outcome, Target, finite, worst_label

WALL_SOURCES = ("auto", "hand")
PROVENANCE_KEYS = ("source", "clicked_by", "note")
# bounce's floor.MACHINE_WORDS, plus the words a stand-in wall fit uses. Matched as substrings of the lower-cased text.
MACHINE_WORDS = ("autocal", "agent", "claude", "suggest", "mock", "synthetic", "auto", "predicted", "script",
                 "machine", "fit", "scratch", "stand-in", "standin", "code", "not hand", "estimate")
FLOOR_MEASURED_OK = "clicked floor map"  # bounce's floor.MEASURED_OK
PACE_PREDICTED_FLAGS = ("taped hitting spot", "assumes")
EYE_COMMENTS = "_shotq_comments"  # not a pilot_eye.yaml key: io.read_eye puts the file's comment text here


class OutcomeError(ValueError):
    """Inputs that do not belong together (a bounces.json for another session, a target off the wall)."""


@dataclass
class HitInfo:
    """What the contrast and the reel need about a hit besides its outcome."""
    hit_id: str
    order: int  # 0, 1, ... in hit order
    block: str
    clip: str
    t_contact_s: float | None
    t_wall_s: float | None
    t_bounce_s: float | None
    bounce_px: tuple[float, float] | None
    minutes_since_warmup: float | None
    speed_launch_mps: float | None
    flight_time_s: float | None
    pace_label: str
    body: dict[str, float | None]
    bounce_calibration: dict[str, Any] | None = None  # the bounce unc before and after a calibration, and how
    wall_calibration: dict[str, Any] | None = None  # the wall unc before and after a wall calibration, and how


def is_mock(session_raw: dict[str, Any], summary_label: str | None = None, rows: list[dict[str, Any]] | None = None,
            bounces: dict[str, Any] | None = None) -> bool:
    """A mock session: session.yaml says mock: true, the build's summary.json is labelled MOCK, any row's flags say
    MOCK, or bounces.json is labelled MOCK."""
    if bool(session_raw.get("mock")) or str(summary_label or "").upper() == "MOCK":
        return True
    if any("MOCK" in str(r.get("flags") or "") for r in rows or []):
        return True
    return bounces is not None and str(bounces.get("label") or "").upper() == "MOCK"


def machine_words(block: Any) -> str:
    """Why a block's own words say it is not a person's clicks ('' when nothing says so)."""
    if not isinstance(block, dict):
        return ""
    for k in PROVENANCE_KEYS:
        if block.get(k) is None:
            continue
        text = f" {str(block[k]).lower()} "
        hit = next((w for w in MACHINE_WORDS if w in text), None)
        if hit:
            return f"{k} says {str(block[k])!r} (not a person's clicks)"
    return ""


def floor_map_label(bounces: dict[str, Any]) -> tuple[str, str]:
    """(MEASURED or PREDICTED, why) for bounces.json's floor_map, by bounce's own rule (module doc)."""
    fm = bounces.get("floor_map")
    if not isinstance(fm, dict):
        return "PREDICTED", "bounces.json has no floor_map"
    if str(fm.get("source")) != "clicks":
        return "PREDICTED", f"floor_map source is {fm.get('source')!r}, not clicks"
    if str(fm.get("label")) != FLOOR_MEASURED_OK:
        return "PREDICTED", f"floor_map label is {fm.get('label')!r}, not {FLOOR_MEASURED_OK!r}"
    why = machine_words({k: v for k, v in (fm.get("provenance") or {}).items() if k in ("source", "clicked_by")}
                        if isinstance(fm.get("provenance"), dict) else {})
    if why:
        return "PREDICTED", "floor_map provenance " + why
    return "MEASURED", "clicked floor map from the session, by a person as far as its provenance says"


def session_name(session_raw: dict[str, Any], folder_name: str) -> str:
    return str(session_raw.get("session") or folder_name)


def check_session(name: str, rows: list[dict[str, Any]]) -> None:
    """The hit table's session must be exactly the session folder's (session.yaml's session, else its name)."""
    found = {str(r.get("session") or "") for r in rows}
    if found != {name}:
        raise OutcomeError(f"the hit table is for session(s) {sorted(found)} but --session is {name!r}: give the "
                           "session folder the hit table was built from")


def target_from(session_raw: dict[str, Any]) -> Target:
    """The aim point from session.yaml (acoustic.geometry's default, the service line 0.8 m from the side wall,
    when the session gives none)."""
    from acoustic.geometry import DEFAULT_TARGET

    tg = session_raw.get("target")
    source = "session.yaml target"
    if not isinstance(tg, dict):
        tg, source = DEFAULT_TARGET, "default target (service line, 0.8 m from the side wall): ASSUMED"
    x, y = finite(tg.get("from_forehand_wall_m")), finite(tg.get("height_m"))
    if x is None or y is None or not (0.0 <= x <= 6.40) or not (0.0 < y <= 4.57):
        raise OutcomeError(f"session.yaml target {tg} is not a point on the front wall (from_forehand_wall_m 0 to "
                           "6.40, height_m above 0 and up to the out line, 4.57)")
    return Target(x, y, source)


def drive_rows(rows: list[dict[str, Any]], player: str) -> list[dict[str, Any]]:
    """This player's drive rows in hit order (coach.hits.for_player drops a reference player's REF blocks)."""
    from coach.hits import HitTableError, for_player

    try:
        mine = for_player(rows, player, "hit table")
    except HitTableError as exc:
        raise OutcomeError(str(exc)) from exc
    drives = [r for r in mine if str(r.get("event") or "drive") == "drive"]

    def key(r: dict[str, Any]) -> tuple:
        n, t = finite(r.get("hit_no")), finite(r.get("t_contact_s"))
        return (n if n is not None else float("inf"), t if t is not None else float("inf"), str(r.get("hit_id")))
    return sorted(drives, key=key)


def wall_map_ok(eye: dict[str, Any], spot: str | None) -> tuple[bool, str]:
    """(True, how) when pilot_eye.yaml's wall_px maps the front wall for this phone spot and no word in it says a
    machine made it. True does not prove a person clicked it: that is the user's statement (--wall-hand-clicked)."""
    from measure.fixes import wall_map

    if not eye:
        return False, "no pilot_eye.yaml in the session folder"
    wm, why = wall_map(eye, None if spot is None else str(spot).strip().upper())
    if wm is None:
        return False, why
    clicks = eye.get("wall_px") if isinstance(eye.get("wall_px"), dict) else {}
    block = {str(k).strip().upper(): v for k, v in clicks.items()}.get(str(spot).strip().upper())
    machine = machine_words(block) or machine_words(clicks)
    if machine:
        return False, f"pilot_eye.yaml wall_px {spot}: {machine}"
    for line in eye.get(EYE_COMMENTS) or []:
        if machine_words({"note": line}):
            return False, f"a pilot_eye.yaml comment says {line!r} (not a person's clicks)"
    return True, wm.basis + " (shotq cannot verify that a person clicked them)"


def _flags(row: dict[str, Any]) -> str:
    return str(row.get("flags") or "")


def _wall_why(row: dict[str, Any]) -> str:
    for part in _flags(row).split(";"):
        p = part.strip()
        if p.startswith("wall point"):
            return p
    src = row.get("src_wall_point")
    return f"src_wall_point {src!r}" if src else "no wall point in the hit table"


def build(session_raw: dict[str, Any], rows: list[dict[str, Any]], bounces: dict[str, Any] | None,
          eye: dict[str, Any], mock: bool, wall_predicted: bool = False,
          body_columns: tuple[str, ...] = (), wall_hand_clicked: bool = False,
          use_bounce_times: bool = True,
          calibration: cb.Calibration | None = None,
          wall_calibration: wc.WallCalibration | None = None) -> tuple[list[Outcome], list[HitInfo], dict[str, Any]]:
    """Outcomes, per-hit info and a note of how each label was decided, for this session's drives. A calibration
    widens each found bounce's unc and caps its label (shotq.calibration); it needs a bounces.json. A wall
    calibration does the same for the wall points of its phone spot (shotq.wallcal)."""
    if calibration is not None and bounces is None:
        raise OutcomeError("a bounce calibration needs a bounces.json: it widens bounces.json's uncertainties")
    player = str(session_raw.get("player") or "player1")
    drives = drive_rows(rows, player)
    spot_default = (session_raw.get("phone") or {}).get("spot") if isinstance(session_raw.get("phone"), dict) else None
    by_hit: dict[str, dict[str, Any]] = {}
    bounce_label_file = None
    fm_label, fm_why = "PREDICTED", "no bounces.json"
    if bounces is not None:
        fm_label, fm_why = floor_map_label(bounces)
        b_session = str(bounces.get("session") or "")
        sessions = {str(r.get("session") or "") for r in drives} - {""}
        if b_session and sessions and b_session not in sessions:
            raise OutcomeError(f"bounces.json is for session {b_session!r} but the hit table is {sorted(sessions)}")
        by_hit = {str(b["hit_id"]): b for b in bounces.get("bounces", [])}
        bounce_label_file = str(bounces.get("label") or "PREDICTED").upper()
        unknown = [h for h in by_hit if h not in {str(r.get("hit_id")) for r in drives}]
        if by_hit and len(unknown) == len(by_hit):
            raise OutcomeError("no hit_id in bounces.json matches the hit table: they are from different builds")
    maps: dict[str, tuple[bool, str]] = {}
    outs: list[Outcome] = []
    infos: list[HitInfo] = []
    widened: list[cb.Widened] = []
    wall_widened: list[wc.WallWidened] = []
    wall_other_spot = 0
    for i, r in enumerate(drives):
        hid = str(r.get("hit_id"))
        spot = r.get("cam_spot") or spot_default
        skey = str(spot)
        if skey not in maps:
            maps[skey] = wall_map_ok(eye, spot)
        o = Outcome(hit_id=hid)
        wall_rec: dict[str, Any] | None = None
        src = str(r.get("src_wall_point") or "")
        if src in WALL_SOURCES and finite(r.get("wall_x_m")) is not None and finite(r.get("wall_y_m")) is not None:
            o.wall_x_m, o.wall_y_m = finite(r.get("wall_x_m")), finite(r.get("wall_y_m"))
            o.wall_unc_m = finite(r.get("wall_unc_m"))
            if o.wall_unc_m is None:
                o.wall_why = "wall point has no wall_unc_m"
            if mock:
                o.wall_label = "MOCK"
            elif wall_predicted or not wall_hand_clicked or not maps[skey][0]:
                o.wall_label = "PREDICTED"
            else:
                o.wall_label = "MEASURED"
            if wall_calibration is not None:
                if str(spot).strip().upper() == wall_calibration.spot:
                    ww = wc.widen(o.wall_unc_m, wall_calibration)
                    o.wall_unc_x_m, o.wall_unc_y_m = ww.unc_x_m, ww.unc_y_m
                    wall_widened.append(ww)
                    wall_rec = ww.record()
                    if not mock:
                        o.wall_label = worst_label([o.wall_label, wall_calibration.label])
                else:
                    wall_other_spot += 1
                    wall_rec = {"how": wc.NOT_APPLIED, "why": f"filmed from spot {spot!r}, not the calibration's "
                                f"{wall_calibration.spot!r}: the wall_unc_m is as stated"}
        else:
            o.wall_why = _wall_why(r)
        b = by_hit.get(hid)
        t_bounce, px = None, None
        cal_rec = None
        if bounces is not None:
            if b is None:
                o.bounce_why = "hit not in bounces.json"
            elif not b.get("found"):
                o.bounce_why = str(b.get("why") or "not found")
            else:
                o.bounce_x_m, o.bounce_y_m = finite(b.get("bounce_x_m")), finite(b.get("bounce_y_m"))
                o.bounce_unc_x_m, o.bounce_unc_y_m = finite(b.get("unc_x_m")), finite(b.get("unc_y_m"))
                cal_label = []
                if calibration is not None:
                    w = cb.widen(o.bounce_unc_x_m, o.bounce_unc_y_m, b.get("parts_cm"), calibration)
                    o.bounce_unc_x_m, o.bounce_unc_y_m = w.unc_x_m, w.unc_y_m
                    widened.append(w)
                    cal_rec = w.record()
                    cal_label = [calibration.label]
                o.bounce_label = "MOCK" if mock else worst_label(
                    [str(b.get("label") or "PREDICTED").upper(), bounce_label_file, fm_label] + cal_label)
                if use_bounce_times:  # the wall rule never draws or times a bounce it does not score
                    t_bounce = finite(b.get("t_bounce_s"))
                    p = b.get("px")
                    if isinstance(p, (list, tuple)) and len(p) == 2 and all(finite(v) is not None for v in p):
                        px = (float(p[0]), float(p[1]))
        else:
            o.bounce_why = "no bounces.json given"
        outs.append(o)
        if mock:
            pace = "MOCK"
        else:
            parts = [o.wall_label] if o.wall_label else []
            if any(w in _flags(r) for w in PACE_PREDICTED_FLAGS) or not parts:
                parts.append("PREDICTED")
            pace = worst_label(parts)
        infos.append(HitInfo(hid, i, str(r.get("block") or ""), str(r.get("clip") or ""),
                             finite(r.get("t_contact_s")), finite(r.get("t_wall_s")), t_bounce, px,
                             finite(r.get("minutes_since_warmup")), finite(r.get("speed_launch_mps")),
                             finite(r.get("flight_time_s")), pace,
                             {c: finite(r.get(c)) for c in body_columns}, cal_rec, wall_rec))
    note = {"player": player, "drives": len(drives),
            "wall_label_rule": "PREDICTED by default. MEASURED only for src_wall_point auto or hand, when the user "
                               "states a person clicked this session's wall_px (--wall-hand-clicked), the session's "
                               "pilot_eye.yaml wall_px maps the wall, and no source/clicked_by/note in it (nor any "
                               "comment line in the file) names a machine. shotq cannot verify that clicks were made "
                               "by a person.",
            "wall_maps": {k: {"usable_clicks": v[0], "how": v[1]} for k, v in maps.items()},
            "wall_hand_clicked_stated_by_user": bool(wall_hand_clicked),
            "wall_predicted_by_caller": bool(wall_predicted),
            "bounce_label_rule": "worst of the hit's label, the file's label and the floor map's (MEASURED only for "
                                 "source clicks, label 'clicked floor map', provenance naming no machine)",
            "bounce_file_label": bounce_label_file, "floor_map_label": fm_label, "floor_map_why": fm_why,
            "bounce_unc_convention": str((bounces or {}).get("what") or "") or None,
            "bounce_unc_convention_ok": bounces is None or "2.5 sd" in str(bounces.get("what") or ""),
            "bounce_times_used": bool(use_bounce_times),
            "bounce_calibration": cb.describe(calibration, widened) if calibration is not None else None,
            "wall_calibration": (wc.describe(wall_calibration, wall_widened, wall_other_spot)
                                 if wall_calibration is not None else None)}
    return outs, infos, note
