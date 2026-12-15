"""Check and apply a bounce calibration measured on court (contract bounce-calibration-v1). Owner: aryan.

Why: shotq trusts bounce's stated uncertainty (unc = 2.5 sd per axis), and that cannot be checked from inside: a bias
every bounce shares leaves no trace in the fit's residuals (bounce's 14 Dec finding: its MOCK renderer's half-pixel
offset was invisible to the fit). The only honest correction is one measured on court, independently of the fit.
`python -m bounce.courttest` makes it (Metric A: found bounces against a person's marks; Metric B: held-out floor
points against the floor map) and writes calibration.json in the fixed contract bounce-calibration-v1. shotq only
reads that file as data (bounce is never imported). It cannot make one.

Applied per found bounce and per axis (across = unc_x_m, from the side wall; along = unc_y_m, from the front wall),
with parts_cm's sd parts (centimetres, [across, along]):

    unc = 2.5 x sqrt((s_img x fit)^2 + (s_img x time)^2 + (s_img x registration)^2 + (s_map x map)^2)

s_img = image_scale and s_map = map_scale for that axis; s_map = 1 when map_scale is null (no held-out floor point was
clicked, so the map part stays as bounce stated it). When parts_cm is missing, or its parts do not give back the stated
unc (to ADD_UP_TOL_M + ADD_UP_REL of it), the stated unc is multiplied by the largest scale that applies to that axis
(an upper bound), and the hit's record says so. Never narrower: every scale is at least 1 (a file with one below 1 is
refused) and the result is at least the stated unc. A calibration labelled PREDICTED or MOCK caps every bounce label
that uses it at that label (outcomes.build).

map_hash (optional, added 15 Dec 2026): bounce.courttest may write the map-hash-v1 of the session's pilot_eye.yaml
floor_px block its floor map was fitted from (shotq.maphash). A file without it is read as before; a file with one
whose hash differs from the session's floor_px for that spot now is refused (shotq.run.load_calibration).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from shotq import maphash as mh
from shotq.rule import LABELS, finite

SCHEMA = "bounce-calibration-v1"
MADE_BY = "bounce.courttest"
KEYS = ("schema", "session", "made_by", "report_only", "created_utc", "label", "n_visible", "n_found", "n_scored",
        "image_scale", "map_scale", "coverage_before", "coverage_after", "bars", "verdict", "note")
OPTIONAL_KEYS = ("map_hash",)  # added 15 Dec 2026: may be absent (every file made before then has none)
AXES = ("across", "along")  # parts_cm's columns, and unc_x_m, unc_y_m
PARTS = ("fit", "time", "registration", "map")  # bounce's finder.PARTS (not imported)
IMAGE_PARTS = ("fit", "time", "registration")  # scaled by image_scale; "map" by map_scale
COVER_K = 2.5  # bounce's convention: unc = 2.5 sd per axis (bounce.fit.COVER_K, not imported)
ADD_UP_TOL_M = 0.002  # bounce rounds unc to 1 mm and parts to 0.1 mm, so its parts give back its unc within this
ADD_UP_REL = 0.02
VERDICTS = ("PASS", "FAIL", "NOT RUN")
FROM_PARTS, LARGEST, NOT_APPLIED = "from parts_cm", "largest scale", "not applied"


class CalibrationError(ValueError):
    """A calibration file that does not keep the bounce-calibration-v1 contract, or is for another session."""


@dataclass(frozen=True)
class Calibration:
    """A checked calibration: the scales per axis (across, along), its label and where it came from."""
    session: str
    label: str
    image_scale: tuple[float, float]
    map_scale: tuple[float, float] | None
    n_scored: int
    source: str
    fields: dict[str, Any] = field(default_factory=dict)  # the file's contract fields, for the output
    map_hash: dict[str, str] | None = None  # the floor_px map it was made with, when the file says (map-hash-v1)


@dataclass(frozen=True)
class Widened:
    """One bounce's uncertainty before and after the calibration, and how it was worked out."""
    unc_x_m: float | None
    unc_y_m: float | None
    stated_x_m: float | None
    stated_y_m: float | None
    how: str  # FROM_PARTS, LARGEST or NOT_APPLIED
    why: str = ""

    def record(self) -> dict[str, Any]:
        return {"stated_unc_m": [self.stated_x_m, self.stated_y_m], "used_unc_m": [self.unc_x_m, self.unc_y_m],
                "how": self.how, "why": self.why}


def _bad(msg: str) -> CalibrationError:
    return CalibrationError(f"bounce calibration refused: {msg}")


def _number(v: Any) -> float | None:
    return None if isinstance(v, bool) or not isinstance(v, (int, float)) else finite(v)


def _count(data: dict[str, Any], key: str) -> int:
    v = data.get(key)
    x = _number(v)
    if x is None or x < 0 or not float(x).is_integer():
        raise _bad(f"{key} is {v!r}, not a count (a whole number, 0 or more)")
    return int(x)


def _scales(data: dict[str, Any], key: str, may_be_null: bool) -> tuple[float, float] | None:
    v = data.get(key)
    if v is None and may_be_null:
        return None
    if not isinstance(v, dict):
        raise _bad(f"{key} is {v!r}; it must be {{\"along\": number, \"across\": number}}"
                   + (" or null" if may_be_null else ""))
    out = []
    for ax in AXES:
        x = _number(v.get(ax))
        if x is None:
            raise _bad(f"{key}.{ax} is {v.get(ax)!r}, not a finite number")
        if x < 1.0:
            raise _bad(f"{key}.{ax} is {x}, below 1.0: a calibration may only widen an uncertainty, never narrow it "
                       "(the contract floors every scale at 1.0)")
        out.append(float(x))
    return out[0], out[1]


def check(data: Any, sessions: set[str], source: str = "calibration.json") -> Calibration:
    """The calibration, once it keeps the contract and belongs to one of these session names; else CalibrationError
    with what is wrong in plain words."""
    if not isinstance(data, dict):
        raise _bad(f"{source} is not a JSON object")
    if data.get("schema") != SCHEMA:
        raise _bad(f"{source} has schema {data.get('schema')!r}, not {SCHEMA!r}: give the calibration.json that "
                   "python -m bounce.courttest wrote")
    missing = [k for k in KEYS if k not in data]
    if missing:
        raise _bad(f"{source} has no {', '.join(missing)} ({SCHEMA} needs all of: {', '.join(KEYS)})")
    if data["made_by"] != MADE_BY:
        raise _bad(f"made_by is {data['made_by']!r}, not {MADE_BY!r}: only bounce's court test makes a calibration")
    if data["report_only"] is not True:
        raise _bad(f"report_only is {data['report_only']!r}, not true")
    session = data["session"]
    if not isinstance(session, str) or not session:
        raise _bad(f"session is {session!r}, not a session name")
    if session not in sessions:
        raise _bad(f"it is for session {session!r} but this is {' / '.join(sorted(sessions))}: a calibration "
                   "measures one session's camera and floor map, so give that session's own calibration.json")
    label = str(data["label"]).upper() if isinstance(data["label"], str) else ""
    if label not in LABELS:
        raise _bad(f"label is {data['label']!r}, not one of {', '.join(LABELS)}")
    for key in ("created_utc", "note"):
        if not isinstance(data[key], str):
            raise _bad(f"{key} is {data[key]!r}, not text")
    n_visible, n_found, n_scored = (_count(data, k) for k in ("n_visible", "n_found", "n_scored"))
    if not n_scored <= n_found <= n_visible:
        raise _bad(f"the counts do not add up (n_scored {n_scored} <= n_found {n_found} <= n_visible {n_visible})")
    if n_scored < 1:
        raise _bad("n_scored is 0: no marked bounce was scored, so image_scale measures nothing. Run without "
                   "--bounce-calibration, or calibrate on a session with marked bounces")
    for key in ("coverage_before", "coverage_after", "bars", "verdict"):
        if not isinstance(data[key], dict):
            raise _bad(f"{key} is {data[key]!r}, not an object")
    verdict = data["verdict"]
    for part in ("A", "B"):
        if verdict.get(part) not in VERDICTS:
            raise _bad(f"verdict.{part} is {verdict.get(part)!r}, not one of {', '.join(VERDICTS)}")
    if verdict["A"] == "NOT RUN":
        raise _bad("verdict.A is NOT RUN: Metric A did not run, so image_scale measures nothing")
    image = _scales(data, "image_scale", False)
    assert image is not None
    stored = None
    if "map_hash" in data:
        try:
            stored = mh.parse(data["map_hash"], "floor_px")
        except mh.MapHashError as exc:
            raise _bad(f"{exc} (it is optional: a file may leave it out, but not give a broken one)") from exc
    fields = {k: data[k] for k in KEYS + OPTIONAL_KEYS if k in data}
    return Calibration(session, label, image, _scales(data, "map_scale", True), n_scored, source, fields, stored)


def check_map(cal: Calibration, eye: dict[str, Any]) -> None:
    """Refuse the calibration when it names the floor_px map it was made with and the session's is not that one now.
    A calibration without map_hash (made before 15 Dec, or from a floor file or autocal map) is not checked."""
    if cal.map_hash is None:
        return
    why = mh.mismatch(cal.map_hash, eye)
    if why:
        raise _bad(why)


def _parts(parts_cm: Any) -> tuple[dict[str, tuple[float, float]] | None, str]:
    """parts_cm's sd parts in metres, or None and why they cannot be used."""
    if not isinstance(parts_cm, dict) or not any(p in parts_cm for p in PARTS):
        return None, "no parts_cm"
    got: dict[str, tuple[float, float]] = {}
    for name in PARTS:
        if name not in parts_cm:
            continue
        v = parts_cm[name]
        pair = [_number(x) for x in v] if isinstance(v, (list, tuple)) and len(v) == 2 else [None, None]
        if any(x is None or x < 0 for x in pair):
            return None, f"parts_cm {name} is {v!r}, not [across, along] in cm"
        got[name] = (float(pair[0]) / 100.0, float(pair[1]) / 100.0)  # type: ignore[arg-type]
    if not any(n in got for n in IMAGE_PARTS):
        return None, "parts_cm has no fit, time or registration part"
    return got, ""


def factors(cal: Calibration) -> dict[str, tuple[float, float]]:
    """Each part's scale per axis: image_scale for fit, time and registration, map_scale (1 when null) for map."""
    mp = cal.map_scale or (1.0, 1.0)
    return {p: (cal.image_scale if p in IMAGE_PARTS else mp) for p in PARTS}


def largest(cal: Calibration) -> tuple[float, float]:
    """The largest scale that applies to each axis (the upper bound used when parts_cm cannot be)."""
    mp = cal.map_scale or (1.0, 1.0)
    return max(cal.image_scale[0], mp[0]), max(cal.image_scale[1], mp[1])


def widen(unc_x_m: Any, unc_y_m: Any, parts_cm: Any, cal: Calibration) -> Widened:
    """One bounce's uncertainty with the calibration applied (module doc). Never narrower than the stated one."""
    sx, sy = finite(unc_x_m), finite(unc_y_m)
    if sx is None or sy is None or sx <= 0 or sy <= 0:
        return Widened(sx, sy, sx, sy, NOT_APPLIED, "the stated unc is not usable, so the rule leaves the shot "
                       "unlabelled with or without a calibration")
    stated = (sx, sy)
    parts, why = _parts(parts_cm)
    if parts is not None:
        sd0 = [math.sqrt(sum(p[a] ** 2 for p in parts.values())) for a in (0, 1)]
        off = [abs(COVER_K * sd0[a] - stated[a]) for a in (0, 1)]
        if all(off[a] <= ADD_UP_TOL_M + ADD_UP_REL * stated[a] for a in (0, 1)):
            f = factors(cal)
            new = [COVER_K * math.sqrt(sum((f[n][a] * p[a]) ** 2 for n, p in parts.items())) for a in (0, 1)]
            return Widened(max(sx, new[0]), max(sy, new[1]), sx, sy, FROM_PARTS,
                           f"2.5 sd from parts_cm ({', '.join(parts)}) with each part's scale")
        why = (f"parts_cm give {COVER_K * sd0[0]:.3f}, {COVER_K * sd0[1]:.3f} m, not the stated {sx:.3f}, {sy:.3f} m "
               "(another convention or a stale file)")
    k = largest(cal)
    return Widened(sx * k[0], sy * k[1], sx, sy, LARGEST,
                   f"{why}: the stated unc times the largest scale that applies (across x{k[0]:.3g}, along "
                   f"x{k[1]:.3g}), an upper bound")


def describe(cal: Calibration, records: list[Widened]) -> dict[str, Any]:
    """What the output says about the calibration used."""
    n = {h: sum(r.how == h for r in records) for h in (FROM_PARTS, LARGEST, NOT_APPLIED)}
    out: dict[str, Any] = {
        "source": cal.source, "schema": SCHEMA, "session": cal.session, "label": cal.label,
        "image_scale": dict(zip(AXES, cal.image_scale)),
        "map_scale": dict(zip(AXES, cal.map_scale)) if cal.map_scale else None, "n_scored": cal.n_scored,
        "applied_to": "each found bounce's unc_x_m (across) and unc_y_m (along): image_scale on parts_cm's fit, time "
                      "and registration, map_scale on map (1 when null), 2.5 sd in quadrature; never narrower than "
                      "stated",
        "label_rule": "a bounce label is at most the calibration's label (PREDICTED or MOCK caps it)",
        "bounces": {"from_parts_cm": n[FROM_PARTS], "by_largest_scale": n[LARGEST], "not_applied": n[NOT_APPLIED]},
        "map_hash": dict(cal.map_hash) if cal.map_hash else None,
        "map_hash_check": (f"matches the session's pilot_eye.yaml floor_px spot {cal.map_hash['spot']} now"
                           if cal.map_hash else "not checked: the file has no map_hash (optional)"),
        "contract_fields": cal.fields}
    if cal.map_scale is None:
        out["map_note"] = "map_scale is null (no held-out floor point clicked): the map part is as bounce stated it"
    if n[LARGEST]:
        out["warning"] = (f"{n[LARGEST]} bounce(s) had no usable parts_cm: their stated unc was multiplied by the "
                          "largest scale that applies, an upper bound (see each shot's bounce_unc_calibration)")
    return out
