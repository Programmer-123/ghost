"""Made-up sessions, clearly MOCK: forehands for the tennis pack and overhead clears for the badminton pack.
Owner: aryan.

Every number here is drawn from a seeded generator and labelled MOCK; no number measures a real player.

Tennis: 60 forehands in three blocks by a club player (semi-Western grip, open stance, topspin). One difference
is planted: the deeper drives meet the ball further in front of the front hip. Kit: a phone and a watch, so the
face angle and racket speed (racket tape) and ball speed (radar) are NOT MEASURED, even though the file holds a
made-up ball speed for some strikes.

Badminton: 48 overhead clears in two blocks with feather shuttles (standing, right-handed, reach typed as 2.45 m).
One difference is planted: clears that land in the back metre meet the shuttle further in front. The watch times
each contact; a few strikes have no watch time (the sound or video takes over) and a few have a late video time.
The watch's timing measures are whole samples (10 ms). Kit: a phone and a watch, so the racket face at prep
(tape) is NOT MEASURED.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from packdemo import packs

MOCK = "MOCK"


def _r(x: float, nd: int = 4) -> float:
    return round(float(x), nd)


def tennis(seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    strikes, t = [], 0.0
    for i in range(60):
        t += float(rng.uniform(4.0, 7.0))
        cif = rng.normal(0.25, 0.12)
        short = 3.2 - 7.0 * (cif - 0.25) + rng.normal(0, 0.9)
        landed = rng.random() > 0.12
        ms: dict[str, float | None] = {
            "contact_in_front": _r(cif), "contact_height_vs_hip": _r(rng.normal(0.10, 0.08)),
            "elbow_angle_contact": _r(rng.normal(115, 8), 2), "swing_path_angle": _r(rng.normal(30, 5), 2),
            "face_angle_contact": _r(rng.normal(2, 2), 2), "peak_order": _r(rng.normal(70, 12), 1),
            "load_knee_flex": _r(rng.normal(35, 7), 2), "head_travel": _r(abs(rng.normal(0.06, 0.02))),
            "unit_turn_lead": _r(rng.normal(250, 60), 1), "racket_speed": _r(rng.normal(22, 2), 2),
            "landing_short_of_baseline": _r(max(0.05, short), 3) if landed else None}
        if i % 3 == 0:
            ms["ball_speed"] = _r(rng.normal(28, 3), 2)
        evs = [{"kind": "external_reference", "time_s": _r(t), "sources": ["video", "sound"],
                "agreed": ["video", "sound"], "what": "bounce"},
               {"kind": "impact", "time_s": _r(t + 0.42), "sources": ["video", "sound", "watch"],
                "agreed": ["video", "sound", "watch"]}]
        strikes.append({"id": f"f{i + 1:03d}", "block": f"b{i // 20 + 1}", "events": evs, "measures": ms})
    return {"kind": "packdemo_session", "pack": packs.TENNIS, "label": MOCK, "report_only": True,
            "session": "mock-2026-12-22-court", "day": "2026-12-22",
            "player": {"level": "club", "style": {"grip": "semi_western", "stance": "open", "handedness": "right",
                                                  "spin": "topspin"}},
            "kit": ["phone", "watch"], "strikes": strikes}


def _samples(ms: float) -> float:
    return float(max(0.0, 10.0 * round(ms / 10.0)))  # whole watch samples (10 ms at 100 Hz)


def badminton(seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    strikes, t = [], 0.0
    for i in range(48):
        t += float(rng.uniform(5.0, 9.0))
        cif = rng.normal(0.15, 0.12)
        short = 1.6 - 5.0 * (cif - 0.15) + rng.normal(0, 0.5)
        landed = rng.random() > 0.08
        ms: dict[str, float | None] = {
            "roll_rate_peak_time": _samples(rng.normal(10, 5)), "pronation_onset": _samples(rng.normal(40, 10)),
            "trunk_angle_prep": _r(rng.normal(75, 10), 2), "contact_height_ratio": _r(rng.normal(1.12, 0.04)),
            "contact_in_front": _r(cif), "com_travel": _r(rng.normal(0.35, 0.08)),
            "racket_speed": _r(rng.normal(38, 3), 2), "face_at_prep": _r(rng.normal(10, 6), 2),
            "launch_speed": _r(rng.normal(40, 3), 2), "launch_angle": _r(rng.normal(48, 4), 2),
            "landing_short_of_back_line": _r(max(0.02, short), 3) if landed else None}
        contact: dict[str, float] = {"watch": _r(t), "sound": _r(t + rng.normal(0, 0.003)),
                                     "video": _r(t + rng.normal(0, 0.004))}
        if i in (7, 21, 40):
            del contact["watch"]  # the watch missed it: the sound takes over
        if i in (3, 15, 30, 44):
            contact["video"] = _r(t + 0.021)  # the blurred shuttle: video a couple of frames late
        evs = [{"kind": "external_reference", "time_s": _r(t + 2.6), "sources": ["video"], "what": "landing"}]
        strikes.append({"id": f"c{i + 1:03d}", "block": f"b{i // 24 + 1}", "events": evs, "contact": contact,
                        "measures": ms})
    return {"kind": "packdemo_session", "pack": packs.BADMINTON, "label": MOCK, "report_only": True,
            "session": "mock-2026-12-23-hall", "day": "2026-12-23", "shuttle": "feather",
            "player": {"level": "club", "reach_m": 2.45, "style": {"handedness": "right", "jump": "standing"}},
            "kit": ["phone", "watch"], "strikes": strikes}


def session(name: str, seed: int = 0) -> dict[str, Any]:
    if name == packs.TENNIS:
        return tennis(seed)
    if name == packs.BADMINTON:
        return badminton(seed)
    raise ValueError(f"pack {name!r}: {' or '.join(packs.PACKS)}")


__all__ = ["MOCK", "badminton", "session", "tennis"]
