"""Made-up sessions, clearly MOCK: release events and deliveries for bowling, shots and outcomes for batting.
Owner: aryan.

Every number here is drawn from a seeded generator and labelled MOCK; no number measures a real player. The
bowling mock is a 15-year-old's day of three spells (30, 30 and 12 deliveries: the ECB limits for that age are 5
overs a spell and 12 a day) after two earlier days in the week, with a planted drift through the day (release
height down, front knee less straight, more side-bend). Its kit is a phone and a watch, so release speed (radar)
is NOT MEASURED. The batting mock is a 16-year-old against a machine at a typed 110 km/h with a hard ball, then
throw-downs (a different feed, never pooled), with a planted stride difference: good drives land the front foot
nearer the pitch of the ball. Its kit is a phone, so bat speed and impact location (bat sensor) are NOT MEASURED.
"""

from __future__ import annotations

from typing import Any

import numpy as np

MOCK = "MOCK"


def _ev(kind: str, t: float, **detail: Any) -> dict[str, Any]:
    return {"kind": kind, "time_s": round(t, 4), "sources": ["video", "watch"], "agreed": ["video", "watch"], **detail}


def bowling(seed: int = 0, bowltarget: str | None = None) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    spells = [("s1", 30), ("s2", 30), ("s3", 12)]
    total = sum(n for _, n in spells)
    dels, k, t = [], 0, 0.0
    for name, n in spells:
        t += 600.0
        for _ in range(n):
            f = k / max(total - 1, 1)
            t += float(rng.uniform(40.0, 55.0))
            ms = {"release_height": 2.12 - 0.04 * f + rng.normal(0, 0.025),
                  "front_knee_ffc_release": 168.0 - 6.0 * f + rng.normal(0, 3.5),
                  "trunk_lat_flex_release": 34.0 + 5.0 * f + rng.normal(0, 3.0),
                  "arm_angle_ffc": 95.0 + rng.normal(0, 6.0),
                  "com_speed_drop_ffc": 1.9 + rng.normal(0, 0.25),
                  "ffc_shock": 8.5 + rng.normal(0, 1.2),
                  "hip_shoulder_sep_bfc": 18.0 + rng.normal(0, 6.0),
                  "counter_rotation": 16.0 + rng.normal(0, 5.0)}
            k += 1
            dels.append({"id": f"d{k:03d}", "spell": name,
                         "events": [_ev("foot_strike", t, foot="back"), _ev("foot_strike", t + 0.11, foot="front"),
                                    _ev("release", t + 0.21)],
                         "measures": {m: round(float(v), 4) for m, v in ms.items()}})
    s: dict[str, Any] = {"kind": "cricket_session", "sport": "bowling", "label": MOCK, "report_only": True,
                         "session": "mock-2026-12-20-nets", "day": "2026-12-20",
                         "player": {"age": 15, "level": "club", "style": {"bowling_arm": "right",
                                                                          "action_type": "semi_open"}},
                         "kit": ["phone", "watch"],
                         "history": [{"day": "2026-12-16", "deliveries": 36}, {"day": "2026-12-18", "deliveries": 42}],
                         "deliveries": dels}
    if bowltarget:
        s["bowltarget"] = bowltarget
    return s


# batting: (length band share, shot choices with weights) per band, and P(good | shot, band)
LENGTH_M = {"full": (2.5, 4.8), "good": (5.2, 7.8), "short": (8.3, 10.5)}
CHOICE = {"full": (("front_foot_drive", 0.8), ("front_foot_defence", 0.2)),
          "good": (("front_foot_defence", 0.5), ("front_foot_drive", 0.4), ("leave", 0.1)),
          "short": (("pull", 0.5), ("back_foot_defence", 0.3), ("leave", 0.2))}
P_GOOD = {("front_foot_drive", "full"): 0.7, ("front_foot_drive", "good"): 0.35, ("front_foot_defence", "full"): 0.2,
          ("front_foot_defence", "good"): 0.15, ("pull", "short"): 0.6, ("back_foot_defence", "short"): 0.1}
P_SAFE_NOT_GOOD = {"front_foot_defence": 0.9, "back_foot_defence": 0.85, "leave": 1.0}


def _delivery(rng: np.random.Generator, i: int, block: str, feed: dict[str, Any], band: str, t: float
              ) -> dict[str, Any]:
    shots, w = zip(*CHOICE[band])
    shot = str(rng.choice(shots, p=np.array(w) / sum(w)))
    good = bool(rng.random() < P_GOOD.get((shot, band), 0.0))
    if good:
        runs, false_shot, out = int(rng.choice([1, 2, 4], p=[0.5, 0.3, 0.2])), 0, 0
    else:
        safe = bool(rng.random() < P_SAFE_NOT_GOOD.get(shot, 0.5))
        runs, false_shot = 0, 0 if safe else 1
        out = int(not safe and rng.random() < 0.3)
    lo, hi = LENGTH_M[band]
    line = float(rng.normal(0.12, 0.2))
    ms: dict[str, float] = {"head_offset": float(rng.normal(0.08, 0.04)),
                            "early_commit": float(rng.normal(-0.02, 0.05))}
    if shot.startswith("front_foot"):
        ms["stride_to_pitch"] = float(rng.normal(0.35 if good else 0.55, 0.12))
    evs = [_ev("external_reference", t, what="feed_release"), _ev("external_reference", t + 0.36, what="bounce")]
    if shot != "leave":
        evs.append(_ev("impact", t + 0.47))
    return {"id": f"b{i:03d}", "block": block, "feed": feed, "events": evs,
            "zone": {"length_m": round(float(rng.uniform(lo, hi)), 3), "line_m": round(line, 3)},
            "shot": shot, "runs": runs, "false_shot": false_shot, "dismissed": out,
            "measures": {k: round(v, 4) for k, v in ms.items()}}


def batting(seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    machine = {"type": "machine", "ball": "hard", "speed_kph": 110}
    throw = {"type": "throw_down", "ball": "hard"}
    plan = [("m1", machine, "full", 24), ("m1", machine, "good", 20), ("m1", machine, "short", 16),
            ("t1", throw, "full", 10), ("t1", throw, "good", 10)]
    dels, i, t = [], 0, 0.0
    for block, feed, band, n in plan:
        bands = [band] * n
        for b in bands:
            i += 1
            t += float(rng.uniform(20.0, 30.0))
            dels.append(_delivery(rng, i, block, feed, b, t))
    order = rng.permutation(len([d for d in dels if d["block"] == "m1"]))
    m1 = [d for d in dels if d["block"] == "m1"]
    dels = [m1[j] for j in order] + [d for d in dels if d["block"] != "m1"]
    return {"kind": "cricket_session", "sport": "batting", "label": MOCK, "report_only": True,
            "session": "mock-2026-12-21-nets", "day": "2026-12-21",
            "player": {"age": 16, "level": "club", "style": {"hand": "right"}},
            "kit": ["phone"], "deliveries": dels}


def session(sport: str, seed: int = 0, bowltarget: str | None = None) -> dict[str, Any]:
    if sport == "bowling":
        return bowling(seed, bowltarget)
    if sport == "batting":
        return batting(seed)
    raise ValueError(f"sport {sport!r}: bowling or batting")


__all__ = ["MOCK", "batting", "bowling", "session"]
