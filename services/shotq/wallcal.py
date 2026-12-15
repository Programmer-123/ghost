"""Check and apply a front-wall calibration measured on court (contract wall-calibration-v1). Owner: aryan.

Why: shotq trusts the wall point's stated uncertainty (wall_unc_m, plus an ASSUMED map error in quadrature), and like
bounce's it cannot be checked from the data it labels. `python -m mapclick.walltest` measures it on court (a person's
clicks of the ball at each front-wall impact against measure.wall_point's found points, through the same wall map)
and writes wall-calibration.json in the fixed contract wall-calibration-v1 (frontier-specs/wall-calibration-v1.md).
shotq only reads that file as data (mapclick is never imported). It cannot make one. Added 15 Dec 2026.

Applied per wall point of the calibration's phone spot, per axis (across = wall_x_m for the aim, up = wall_y_m for
the height): the image part becomes image_scale x wall_unc_m, and the rule adds its map part in quadrature as before
(shotq.rule.wall_unc). The image scale is at least 1 (a file with one below 1 is refused), so the result is never
narrower. A calibration labelled PREDICTED or MOCK caps every wall label that uses it at that label (outcomes.build).
The file must name this session, and its map_hash must be the hash of the session's pilot_eye.yaml wall_px block for
that spot now (shotq.maphash), or it is refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from shotq import maphash as mh
from shotq.rule import LABELS, finite

SCHEMA = "wall-calibration-v1"
MADE_BY = "mapclick.walltest"
KEYS = ("schema", "session", "made_by", "report_only", "created_utc", "label", "n_visible", "n_found", "n_scored",
        "cover_k", "image_scale", "coverage_before", "coverage_after", "bars", "verdict", "note", "map_hash")
AXES = ("across", "up")  # wall_x_m (aim), wall_y_m (height)
COVER_K = 2.5  # the contract's reading of wall_unc_m: 2.5 sd per axis
VERDICTS = ("PASS", "FAIL", "NOT RUN")
APPLIED, NOT_APPLIED = "image_scale x wall_unc_m", "not applied"


class WallCalibrationError(ValueError):
    """A wall calibration file that does not keep the wall-calibration-v1 contract, or is for another session or
    another wall map."""


@dataclass(frozen=True)
class WallCalibration:
    """A checked wall calibration: the scales per axis (across, up), its label, spot and map."""
    session: str
    label: str
    image_scale: tuple[float, float]
    n_scored: int
    spot: str
    map_hash: dict[str, str]
    source: str
    fields: dict[str, Any] = field(default_factory=dict)  # the file's contract fields, for the output


@dataclass(frozen=True)
class WallWidened:
    """One wall point's image uncertainty before and after the calibration, per axis."""
    unc_x_m: float | None
    unc_y_m: float | None
    stated_m: float | None
    how: str
    why: str = ""

    def record(self) -> dict[str, Any]:
        return {"stated_wall_unc_m": self.stated_m, "used_wall_unc_m": [self.unc_x_m, self.unc_y_m],
                "axes": list(AXES), "how": self.how, "why": self.why}


def _bad(msg: str) -> WallCalibrationError:
    return WallCalibrationError(f"wall calibration refused: {msg}")


def _number(v: Any) -> float | None:
    return None if isinstance(v, bool) or not isinstance(v, (int, float)) else finite(v)


def _count(data: dict[str, Any], key: str) -> int:
    x = _number(data.get(key))
    if x is None or x < 0 or not float(x).is_integer():
        raise _bad(f"{key} is {data.get(key)!r}, not a count (a whole number, 0 or more)")
    return int(x)


def check(data: Any, sessions: set[str], source: str = "wall-calibration.json") -> WallCalibration:
    """The calibration, once it keeps the contract and belongs to one of these session names; else
    WallCalibrationError in plain words. The map_hash is checked for its shape here; against the session's
    pilot_eye.yaml by check_map."""
    if not isinstance(data, dict):
        raise _bad(f"{source} is not a JSON object")
    if data.get("schema") != SCHEMA:
        raise _bad(f"{source} has schema {data.get('schema')!r}, not {SCHEMA!r}: give the wall-calibration.json that "
                   "python -m mapclick.walltest wrote")
    missing = [k for k in KEYS if k not in data]
    if missing:
        raise _bad(f"{source} has no {', '.join(missing)} ({SCHEMA} needs all of: {', '.join(KEYS)})")
    if data["made_by"] != MADE_BY:
        raise _bad(f"made_by is {data['made_by']!r}, not {MADE_BY!r}: only the wall court test makes one")
    if data["report_only"] is not True:
        raise _bad(f"report_only is {data['report_only']!r}, not true")
    session = data["session"]
    if not isinstance(session, str) or not session:
        raise _bad(f"session is {session!r}, not a session name")
    if session not in sessions:
        raise _bad(f"it is for session {session!r} but this is {' / '.join(sorted(sessions))}: a calibration "
                   "measures one session's wall points, so give that session's own wall-calibration.json")
    label = str(data["label"]).upper() if isinstance(data["label"], str) else ""
    if label not in LABELS:
        raise _bad(f"label is {data['label']!r}, not one of {', '.join(LABELS)}")
    for key in ("created_utc", "note"):
        if not isinstance(data[key], str):
            raise _bad(f"{key} is {data[key]!r}, not text")
    if _number(data["cover_k"]) != COVER_K:
        raise _bad(f"cover_k is {data['cover_k']!r}, not {COVER_K}: the scales mean nothing at another k")
    n_visible, n_found, n_scored = (_count(data, k) for k in ("n_visible", "n_found", "n_scored"))
    if not n_scored <= n_found <= n_visible:
        raise _bad(f"the counts do not add up (n_scored {n_scored} <= n_found {n_found} <= n_visible {n_visible})")
    if n_scored < 1:
        raise _bad("n_scored is 0: no marked impact was scored, so image_scale measures nothing")
    for key in ("coverage_before", "coverage_after", "bars", "verdict"):
        if not isinstance(data[key], dict):
            raise _bad(f"{key} is {data[key]!r}, not an object")
    if data["verdict"].get("A") not in VERDICTS:
        raise _bad(f"verdict.A is {data['verdict'].get('A')!r}, not one of {', '.join(VERDICTS)}")
    if data["verdict"]["A"] == "NOT RUN":
        raise _bad("verdict.A is NOT RUN: the test did not run, so image_scale measures nothing")
    sc = data["image_scale"]
    if not isinstance(sc, dict):
        raise _bad(f"image_scale is {sc!r}; it must be {{\"across\": number, \"up\": number}}")
    scales = []
    for ax in AXES:
        x = _number(sc.get(ax))
        if x is None:
            raise _bad(f"image_scale.{ax} is {sc.get(ax)!r}, not a finite number")
        if x < 1.0:
            raise _bad(f"image_scale.{ax} is {x}, below 1.0: a calibration may only widen an uncertainty, never "
                       "narrow it (the contract floors every scale at 1.0)")
        scales.append(float(x))
    try:
        stored = mh.parse(data["map_hash"], "wall_px")
    except mh.MapHashError as exc:
        raise _bad(str(exc)) from exc
    return WallCalibration(session, label, (scales[0], scales[1]), n_scored, stored["spot"], stored, source,
                           {k: data[k] for k in KEYS})


def check_map(cal: WallCalibration, eye: dict[str, Any]) -> None:
    """Refuse the calibration when the session's wall_px block for its spot is not the one it was made with."""
    why = mh.mismatch(cal.map_hash, eye)
    if why:
        raise _bad(why)


def widen(wall_unc_m: Any, cal: WallCalibration) -> WallWidened:
    """One wall point's image uncertainty per axis with the calibration applied (module doc). Never narrower."""
    u = finite(wall_unc_m)
    if u is None or u < 0:
        return WallWidened(None, None, u, NOT_APPLIED, "the stated wall_unc_m is not usable, so the rule leaves the "
                           "shot unlabelled with or without a calibration")
    return WallWidened(max(u, u * cal.image_scale[0]), max(u, u * cal.image_scale[1]), u, APPLIED,
                       f"wall_unc_m x image_scale (across x{cal.image_scale[0]:.3g}, up x{cal.image_scale[1]:.3g}); "
                       "the rule adds its map part in quadrature")


def describe(cal: WallCalibration, records: list[WallWidened], other_spots: int = 0) -> dict[str, Any]:
    """What the output says about the wall calibration used."""
    out: dict[str, Any] = {
        "source": cal.source, "schema": SCHEMA, "session": cal.session, "label": cal.label, "spot": cal.spot,
        "image_scale": dict(zip(AXES, cal.image_scale)), "n_scored": cal.n_scored,
        "map_hash": dict(cal.map_hash), "map_hash_check": f"matches the session's pilot_eye.yaml wall_px spot "
                                                          f"{cal.spot} now",
        "applied_to": "each wall point of the calibration's spot: the aim's uncertainty uses image_scale.across, the "
                      "height's image_scale.up, times wall_unc_m, with the rule's map part in quadrature; never "
                      "narrower than stated",
        "label_rule": "a wall label is at most the calibration's label (PREDICTED or MOCK caps it)",
        "wall_points": {"widened": sum(r.how == APPLIED for r in records),
                        "not_applied": sum(r.how == NOT_APPLIED for r in records), "other_spot": other_spots},
        "contract_fields": cal.fields}
    if other_spots:
        out["warning"] = (f"{other_spots} wall point(s) were filmed from another spot than {cal.spot}: the calibration "
                          "is not applied to them and their uncertainty is as stated")
    return out
