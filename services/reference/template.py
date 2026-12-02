"""The reference template: what the reference player's clean hits look like, feature by feature (Prompt 14, item 3).

    template = build_template(rows, skeletons)             # refuses fewer than 15 clean reference hits
    template = build_template(rows, skeletons, min_hits=12) # an override: recorded in the template
    swing = template_swing(template, your_swing)            # the reference drawn at your size, on your timing

For each feature in the fixed list (reference/features.py): the median and the 10th to 90th percentile band
over the clean reference hits, with the values themselves (compare.py bootstraps from them). For each phase
mark (top, forward, contact, finish): the elbow, the wrist and the shoulder turn, the same way. Medians and
percentiles, not means, so one odd swing cannot drag the template.

The template skeleton: in phase time (reference/normalise.py), the median direction of every bone across the
reference swings, which carries the median joint angles in the court's frame. template_swing() lays those
directions end to end from the hips with YOUR bone lengths (forward kinematics), at the phase time of each of
your frames, so the reference is drawn at your size and moves on your timing. Its numbers are the reference
player's, MEASURED, and it is labelled REFERENCE.

Clean = the hit table's clean flag. A hit whose skeleton is missing or won't normalise still gives its
hit-table numbers; the skeleton features and the template skeleton use the others, and each says how many.

    python -m reference.template <session> [--player ID] [--min N]

writes data/processed/sessions/<session>/reference/template-<player>.json (git-ignored) and prints the counts.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import PROCESSED_SESSIONS
from physics.metrics import elbow_angle, shoulder_yaw, wrist_angle
from physics.skeleton import L_HIP, L_SH, R_HIP, R_SH, to_array, up_vector
from proshape import PHASES
from reference.features import FEATURES, UP, hit_features
from reference.mirror import SWAP
from reference.normalise import PHASE_GRID, NormalSwing, NormaliseError, normalise, normalise_row, warp

MIN_HITS = 15
MIN_FLOOR = 5  # a 10-90% band from fewer hits than this says nothing
BAND_PCT = (10.0, 90.0)
REFERENCE = "REFERENCE"

# Virtual joints at the root of the body's tree.
HIP_MID, SH_MID = -1, -2
# (parent, child) in an order where every parent comes before its children.
BONES: tuple[tuple[int, int], ...] = (
    (HIP_MID, L_HIP), (HIP_MID, R_HIP), (HIP_MID, SH_MID), (SH_MID, L_SH), (SH_MID, R_SH), (SH_MID, 0),
    *((0, k) for k in range(1, 11)),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
)


class TemplateError(ValueError):
    """The template can't be built: too few clean reference hits, or a bad minimum."""


def _point(Q: np.ndarray, j: int) -> np.ndarray:
    if j == HIP_MID:
        return (Q[..., L_HIP, :] + Q[..., R_HIP, :]) / 2
    if j == SH_MID:
        return (Q[..., L_SH, :] + Q[..., R_SH, :]) / 2
    return Q[..., j, :]


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1e-9, v / n, np.nan)


def bone_directions(Q: np.ndarray) -> np.ndarray:
    """(..., bones, 3) unit vectors parent -> child for BONES; NaN where a point is missing."""
    return np.stack([_unit(_point(Q, b) - _point(Q, a)) for a, b in BONES], axis=-2)


def bone_lengths(Q: np.ndarray) -> np.ndarray:
    """(bones,) median length of each of BONES over the frames of Q (frames, 35, 3); NaN when never seen."""
    out = np.full(len(BONES), np.nan)
    for k, (a, b) in enumerate(BONES):
        d = np.linalg.norm(_point(Q, b) - _point(Q, a), axis=-1)
        d = d[np.isfinite(d)]
        if len(d):
            out[k] = float(np.median(d))
    return out


def forward_kinematics(directions: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """(..., 35, 3) points from bone directions (..., bones, 3) and lengths (bones,), the mid-hip at the origin."""
    shape = directions.shape[:-2]
    pts: dict[int, np.ndarray] = {HIP_MID: np.zeros(shape + (3,))}
    for k, (a, b) in enumerate(BONES):
        pts[b] = pts[a] + lengths[k] * directions[..., k, :]
    out = np.full(shape + (35, 3), np.nan)
    for j, p in pts.items():
        if j >= 0:
            out[..., j, :] = p
    return out


def _band(values: list[float]) -> dict[str, Any]:
    v = np.asarray(values, dtype=float)
    return {"n": int(len(v)), "median": float(np.median(v)), "p10": float(np.percentile(v, BAND_PCT[0])),
            "p90": float(np.percentile(v, BAND_PCT[1]))}


def mark_angles(norm: NormalSwing) -> dict[str, dict[str, float | None]]:
    """The elbow, wrist and shoulder turn (coiled +, as features.shoulder_turn_top_deg) at each phase mark."""
    el, wr = elbow_angle(norm.P, "R"), wrist_angle(norm.P, "R")
    yaw = shoulder_yaw(norm.P, UP)
    out: dict[str, dict[str, float | None]] = {}
    for p in PHASES:
        i = norm.marks[p]
        vals = {"elbow_deg": float(el[i]), "wrist_deg": float(wr[i]),
                "shoulder_turn_deg": -float((yaw[i] + 180.0) % 360.0 - 180.0)}
        out[p] = {k: (v if np.isfinite(v) else None) for k, v in vals.items()}
    return out


def build_template(rows: list[dict[str, Any]], skeletons: dict[str, dict] | None = None, min_hits: int = MIN_HITS,
                   *, hands: dict[str, str] | None = None, roll_ranges: dict[str, float] | None = None,
                   label: str = "MEASURED", player: str | None = None, session: str | None = None) -> dict[str, Any]:
    """The template from a reference set's rows (right-hand space, reference/rows.py) and skeletons by hit id.

    hands: hit id -> the hand that hit it (session.yaml's hand for the block); default each swing's own.
    roll_ranges: hit id -> forearm_roll_range_150ms_deg, when it was worked out from the watch.
    min_hits below MIN_HITS is an override and is recorded in the template. Raises TemplateError.
    """
    if isinstance(min_hits, bool) or not isinstance(min_hits, int) or min_hits < MIN_FLOOR:
        raise TemplateError(f"the minimum must be a whole number of hits, at least {MIN_FLOOR}, not {min_hits!r}")
    skeletons, hands, roll_ranges = skeletons or {}, hands or {}, roll_ranges or {}
    clean = [r for r in rows if r.get("clean") is True]
    if len(clean) < min_hits:
        raise TemplateError(
            f"only {len(clean)} clean reference hits (of {len(rows)}); the template needs at least {min_hits}. "
            f"Hit more, or build it from fewer with --min {max(len(clean), MIN_FLOOR)} (the override is recorded).")
    players = sorted({str(r.get("player_id")) for r in clean})
    left_out: dict[str, list[str]] = {"no skeleton": [], "skeleton would not normalise": []}
    values: dict[str, list[float]] = {f.name: [] for f in FEATURES}
    hit_ids: dict[str, list[str]] = {f.name: [] for f in FEATURES}
    norms: list[NormalSwing] = []
    angles: dict[str, dict[str, list[float]]] = {p: {} for p in PHASES}
    for row in clean:
        hid = str(row.get("hit_id"))
        norm = None
        swing = skeletons.get(hid)
        if swing is None:
            left_out["no skeleton"].append(hid)
        else:
            try:
                norm = normalise_row(row, swing, hands.get(hid))
            except NormaliseError:
                left_out["skeleton would not normalise"].append(hid)
        feats = hit_features(row, norm, roll_ranges.get(hid))
        for name, v in feats.items():
            if v is not None:
                values[name].append(float(v))
                hit_ids[name].append(hid)
        if norm is not None:
            norms.append(norm)
            for p, vals in mark_angles(norm).items():
                for k, v in vals.items():
                    if v is not None:
                        angles[p].setdefault(k, []).append(v)

    features: dict[str, Any] = {}
    for f in FEATURES:
        entry: dict[str, Any] = {**f.info(), "values": [round(v, 6) for v in values[f.name]], "hits": hit_ids[f.name]}
        if values[f.name]:
            entry.update(_band(values[f.name]))
        else:
            entry.update({"n": 0, "median": None, "p10": None, "p90": None})
        entry["enough"] = entry["n"] >= min_hits
        if not entry["enough"]:
            entry["why"] = (f"{entry['n']} of the clean reference hits have it; the template needs {min_hits}"
                            + ("" if f.name != "forearm_roll_range_150ms_deg" or entry["n"] else
                               ": it comes from the watch's own samples, which were not given"))
        features[f.name] = entry

    phases = {p: {k: _band(v) for k, v in angles[p].items()} for p in PHASES}
    skeleton: dict[str, Any] | None = None
    why_no_skeleton = None
    if len(norms) >= min_hits:
        dirs = np.stack([bone_directions(warp(n, PHASE_GRID)) for n in norms])  # (swings, grid, bones, 3)
        count = np.isfinite(dirs).all(axis=-1).sum(axis=0)  # (grid, bones)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices: no swing reaches that phase
            med = _unit(np.nanmedian(dirs, axis=0))
        med[count < max(MIN_FLOOR, (min_hits + 1) // 2)] = np.nan
        skeleton = {"phase": PHASE_GRID.tolist(), "bones": [list(b) for b in BONES],
                    "directions": np.round(np.nan_to_num(med, nan=0.0), 5).tolist(),
                    "n": count.astype(int).tolist(), "swings": len(norms)}
    else:
        why_no_skeleton = (f"only {len(norms)} clean reference hits have a skeleton that normalises; "
                           f"the template skeleton needs {min_hits}")

    override = None
    if min_hits < MIN_HITS:
        override = {"min_hits": min_hits, "default": MIN_HITS,
                    "note": f"built from {len(clean)} clean hits with the minimum lowered from {MIN_HITS} to {min_hits}"}
    return {
        "kind": "reference template",
        "label": label,
        "shown_as": REFERENCE,
        "player_id": player or (players[0] if len(players) == 1 else players),
        "session": session,
        "blocks": sorted({str(r.get("block")) for r in clean}),
        "clean_hits": len(clean),
        "of_hits": len(rows),
        "min_hits": min_hits,
        "override": override,
        "left_out": {k: v for k, v in left_out.items() if v},
        "features": features,
        "phases": phases,
        "skeleton": skeleton,
        "why_no_skeleton": why_no_skeleton,
        "contact_rule": "sound",
        "band": "the 10th to 90th percentile of the clean reference hits",
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def template_span(template: dict[str, Any]) -> tuple[float, float]:
    """(first, last) phase time at which the template skeleton has every bone."""
    sk = template.get("skeleton")
    if not sk:
        raise TemplateError(template.get("why_no_skeleton") or "this template has no skeleton")
    grid = np.asarray(sk["phase"], dtype=float)
    whole = (np.linalg.norm(np.asarray(sk["directions"], dtype=float), axis=-1) > 0).all(axis=1)
    if not whole.any():
        raise TemplateError("the template skeleton has no phase time with every bone")
    return float(grid[whole][0]), float(grid[whole][-1])


def template_directions(template: dict[str, Any], phase: np.ndarray) -> np.ndarray:
    """(len(phase), bones, 3) the template's bone directions at the given phase times; NaN outside its grid."""
    sk = template.get("skeleton")
    if not sk:
        raise TemplateError(template.get("why_no_skeleton") or "this template has no skeleton")
    grid = np.asarray(sk["phase"], dtype=float)
    dirs = np.asarray(sk["directions"], dtype=float)
    dirs[np.linalg.norm(dirs, axis=-1) == 0] = np.nan
    ph = np.atleast_1d(np.asarray(phase, dtype=float))
    out = np.full((len(ph), dirs.shape[1], 3), np.nan)
    inside = (ph >= grid[0]) & (ph <= grid[-1])
    for k in range(dirs.shape[1]):
        for d in range(3):
            out[inside, k, d] = np.interp(ph[inside], grid, dirs[:, k, d])
    return _unit(out)


def template_swing(template: dict[str, Any], target: dict, *, hand: str | None = None,
                   t_contact_s: float | None = None, contact_rule: str = "sound") -> dict:
    """The template skeleton as a Swing beside `target`: the target's frames and coordinates, its bone lengths,
    each frame at the target's own phase time, following the target's hips. Labelled REFERENCE. Frames
    outside the template's phase span hold its first or last pose (metadata.held_frames counts them)."""
    tnorm = normalise(target, hand=hand, t_contact_s=t_contact_s, contact_rule=contact_rule)
    lengths = bone_lengths(tnorm.P)
    if not np.isfinite(lengths).all():
        missing = [f"{a}-{b}" for (a, b), L in zip(BONES, lengths) if not np.isfinite(L)]
        raise TemplateError(f"your swing never shows these bones, so the reference can't be drawn at your size: "
                            f"{', '.join(missing)}")
    lo, hi = template_span(template)
    # Before (after) the phase times the reference swings reach, the reference holds its first (last) pose.
    phase = np.clip(tnorm.phase, lo, hi)
    held = {"before": int(np.sum(tnorm.phase < lo)), "after": int(np.sum(tnorm.phase > hi))}
    pose = forward_kinematics(template_directions(template, phase), lengths)  # right-hand court axes
    P0 = to_array(target)
    s = up_vector(P0)[1]
    pose = pose * np.array([-s, s, -1.0])  # court axes back to the target's own (court_axes is its own inverse)
    if tnorm.mirrored:
        pose = pose[:, list(SWAP) + [33, 34]] * np.array([-1.0, 1.0, 1.0])
    pose = pose + ((P0[:, L_HIP] + P0[:, R_HIP]) / 2)[:, None, :]
    frames = []
    for i, f in enumerate(target["frames"]):
        J = np.nan_to_num(pose[i, :33], nan=0.0)
        frames.append({"t": f["t"], "joints": np.round(J, 5).tolist()})
    return {
        "id": f"reference-{target.get('id')}",
        "fps": target.get("fps"),
        "contactFrame": target.get("contactFrame"),
        "frames": frames,
        "metadata": {
            "hand": tnorm.hand, "label": REFERENCE, "data_label": template.get("label"),
            "player_id": template.get("player_id"), "clean_hits": template.get("clean_hits"),
            "how": "the reference player's median bone directions at the same phase time, laid end to end with "
                   "your bone lengths (forward kinematics)",
            "phase_span": [lo, hi],
            "held_frames": {**held, "why": "your frames outside the phase times the reference swings reach show "
                                           "the reference holding its first or last pose"},
        },
    }


def template_path(session: str, player: str, sessions_dir: Path = PROCESSED_SESSIONS) -> Path:
    return sessions_dir / session / "reference" / f"template-{player}.json"


def load_template(session: str, player: str, sessions_dir: Path = PROCESSED_SESSIONS) -> dict[str, Any] | None:
    path = template_path(session, player, sessions_dir)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    from reference.normalise import load_skeleton
    from reference.rows import load_reference

    ap = argparse.ArgumentParser(description="Build the reference template from a session's REF blocks.")
    ap.add_argument("session", nargs="?", help="session folder name (default: the newest; MOCK when none)")
    ap.add_argument("--player", help="the reference player's id (needed when the session has two)")
    ap.add_argument("--min", type=int, default=MIN_HITS, dest="min_hits",
                    help=f"the fewest clean hits to build from (default {MIN_HITS}; lower is recorded as an override)")
    ap.add_argument("--out", type=Path, help="where to write the template JSON")
    args = ap.parse_args(argv)
    ref = load_reference(args.session, args.player)
    skeletons = {}
    if not ref.mock:
        for r in ref.rows:
            sk = load_skeleton(ref.session, str(r["hit_id"]))
            if sk is not None:
                skeletons[str(r["hit_id"])] = sk
    else:
        skeletons = ref.mock_skeletons()
    try:
        template = build_template(ref.rows, skeletons, args.min_hits, hands=ref.hands_by_hit(),
                                  label=ref.label, player=ref.player, session=ref.session)
    except TemplateError as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 2
    out = args.out or template_path(ref.session, ref.player)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(template, indent=1) + "\n", encoding="utf-8")
    print(f"{ref.label} reference template for {ref.player} in {ref.session}: {template['clean_hits']} clean hits "
          f"of {template['of_hits']}" + (f" (minimum lowered to {args.min_hits})" if template["override"] else ""))
    for name, f in template["features"].items():
        band = "not enough hits" if not f["enough"] else f"{f['median']:.3g} ({f['p10']:.3g} to {f['p90']:.3g}) {f['unit']}"
        print(f"  {name}: n={f['n']}, {band}")
    for why, hits in template["left_out"].items():
        print(f"  left out of the skeleton features ({why}): {len(hits)}")
    print(f"Wrote {out}")
    return 0


__all__ = ["BAND_PCT", "BONES", "MIN_FLOOR", "MIN_HITS", "REFERENCE", "TemplateError", "bone_directions",
           "bone_lengths", "build_template", "forward_kinematics", "load_template", "mark_angles", "template_directions",
           "template_path", "template_span", "template_swing"]


if __name__ == "__main__":
    raise SystemExit(main())
