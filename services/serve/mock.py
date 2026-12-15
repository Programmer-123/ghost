"""A MOCK serve session: made-up clicks, pose, watch traces and tape marks, so every command runs end to end.
Owner: aryan.

Nothing here is a claim about real serving. The made-up world: a phone on the back fence (camera.mock_camera), a
right-handed server on the deuce side, the planned session (60 first serves, 30 wide and 30 T in blocks of five,
10 second serves, 10 flat out; 20 damp-ball serves among the first serves). Each serve has true swing numbers
(SWING), a landing scattered around its target (SCATTER_M by type), and one planted link: a toss further towards the
hitting arm sends the ball deeper and wider (PLANT_M_PER_SD per SD of toss_side_m), so long serves miss. The other
five measures are unrelated to the outcome, by construction. The clicks carry what real clicks carry: a few pixels
of click error, some serves with no contact or apex click, and one of two bounce clickers (bounce_click):

- "nearest" (the default): the bottom of the ball clicked on the frame nearest the bounce. On that frame the ball is
  in the air (coming down before the bounce, going up after it), and the ground homography maps a ball in the air
  LONG, by about 7 x its height with the planned phone. This is the one-way long bias a hurried 60 fps click makes.
- "model": the bounce clicks drawn from exactly the error model the table states (table.py: an ASSUMED 2 px click,
  and the frame timing on the ground, within half a frame of travel at the ASSUMED 25 m/s). In this world
  landing_unc_m should be honest, so the known-answer check L1 uses it.

The watch is a 100 Hz trace on its own clock (an offset and a drift) with a knock at each impact, written as a
Sensor Logger Apple Watch export through sync.synth so the repo's own reader loads it. The impact time is where the
knock's rising edge crosses half its height, which is how sync.watch times a knock. MockFrames draws the court and
the ball for the label page.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from serve import camera as cm
from serve import court as ct
from serve import labels as lb

G = 9.80665
SWING = {  # MOCK true swing numbers: mean, SD (per serve type where it differs)
    "toss_side_m": (0.30, 0.12), "toss_height_m": (3.20, 0.15), "contact_height_m": (2.30, 0.05),
    "toss_to_impact_s": (1.05, 0.08), "shock_g": (11.0, 1.5),
}
ARM_SPEED_DPS = {"second": (1150.0, 80.0), "first": (1450.0, 80.0), "flat": (1750.0, 80.0)}  # MOCK
BALL_SPEED_MPS = {"second": (22.0, 1.5), "first": (30.0, 1.5), "flat": (36.0, 1.5)}  # MOCK average over the flight
SCATTER_M = {"second": (0.45, 0.60), "first": (0.55, 0.75), "flat": (0.75, 1.00)}  # MOCK SD (side, depth)
PLANT_MEASURE = "toss_side_m"
PLANT_M_PER_SD = (0.20, 0.55)  # MOCK: (side, depth) metres per SD of toss_side_m
CLICK_SD_PX = 1.5  # MOCK click error (court corners, toss apex)
BOUNCE_CLICK_SD_PX = 2.0  # MOCK: a moving ball is harder to click (the same as the table's ASSUMED value)
BOUNCE_KEEP = 0.75  # MOCK: the ball's speed along the court at the bounce, as a share of its flight average
DESCENT_DEG = {"second": 18.0, "first": 14.0, "flat": 11.0}  # MOCK: the ball's angle below level as it lands
BOUNCE_OUT = (0.70, 0.75)  # MOCK: after the bounce, the share of the speed kept (along the court, upwards)
BALL_RADIUS_M = 0.033
BOUNCE_CLICKS = ("nearest", "model")
KNOCK_RISE_S = 0.008  # MOCK: the knock's rise; it starts half a rise before the impact (half height at the impact)
POSE_SD_PX = 1.0
WATCH_OFFSET_S, WATCH_DRIFT_PPM = 41.3, 25.0  # MOCK: the watch was started before the phone
APEX_AFTER_RELEASE_S = 0.35
TOSS_HAND_PEAK_M = 2.05
NET_SHARE = 0.04


@dataclass
class Session:
    meta: dict[str, Any]
    camera: cm.Camera
    court_points: dict[str, list[float] | None]
    serves: list[dict[str, Any]]  # the label records
    truth: list[dict[str, Any]]
    pose: dict[str, dict[str, Any]]
    watch: Any  # wrist.load.Recording (MOCK)
    tape: list[dict[str, Any]]
    seed: int
    extra: dict[str, Any] = field(default_factory=dict)


def plan(n_first: int = 60, n_second: int = 10, n_flat: int = 10, block: int = 5) -> list[tuple[str, str]]:
    """(type, target) per serve: first serves in blocks of wide then T, then second, then flat out."""
    out = [("first", "wide" if (i // block) % 2 == 0 else "T") for i in range(n_first)]
    out += [("second", ct.TARGETS[i % 2]) for i in range(n_second)]
    out += [("flat", ct.TARGETS[i % 2]) for i in range(n_flat)]
    return out


def _body(x_s: float, y_s: float, t: np.ndarray, t_c: float, t_rel: float, h_c: float) -> np.ndarray:
    """(n, 33, 3) MOCK court points of a right-handed server behind the baseline."""
    n = len(t)
    P = np.zeros((n, 33, 3))
    P[:] = [x_s, y_s, 0.95]
    for idx, dx in ((11, -0.2), (12, 0.2)):
        P[:, idx] = [x_s + dx, y_s, 1.45]
    P[:, 0] = [x_s, y_s, 1.70]
    for idx, dx in ((23, -0.12), (24, 0.12)):
        P[:, idx] = [x_s + dx, y_s, 0.95]
    for left, dx in ((True, -0.15), (False, 0.15)):
        a, h, f = (27, 29, 31) if left else (28, 30, 32)
        P[:, a] = [x_s + dx, y_s, 0.08]
        P[:, h] = [x_s + dx, y_s - 0.05, 0.03]
        P[:, f] = [x_s + dx, y_s + 0.15, 0.02]
    toss = 1.0 + (TOSS_HAND_PEAK_M - 1.0) * np.exp(-0.5 * ((t - t_rel) / 0.25) ** 2)
    P[:, 15] = np.column_stack([np.full(n, x_s - 0.25), np.full(n, y_s + 0.3), toss])
    hit = 1.2 + (h_c - 1.2) * np.exp(-0.5 * ((t - t_c) / 0.12) ** 2)
    P[:, 16] = np.column_stack([np.full(n, x_s + 0.3), np.full(n, y_s + 0.3), hit])
    return P


def ball_seen(land: np.ndarray, fdir: np.ndarray, typ: str, v_avg: float, dt: float) -> np.ndarray:
    """MOCK court point (x, y, z) of the ball's bottom dt seconds after its bounce (dt < 0: before it), as the
    "nearest" clicker clicks it: coming down at DESCENT_DEG before the bounce, going up after it."""
    v_in = BOUNCE_KEEP * v_avg
    vz_in = v_in * np.tan(np.radians(DESCENT_DEG[typ]))
    if dt < 0:
        along, z = v_in * dt, -vz_in * dt
    else:
        along, z = BOUNCE_OUT[0] * v_in * dt, BOUNCE_OUT[1] * vz_in * dt - 0.5 * G * dt * dt
    xy = land + fdir * along
    return np.array([xy[0], xy[1], max(z, 0.0)])


def make(n_first: int = 60, n_second: int = 10, n_flat: int = 10, n_damp: int = 20, gap_s: float = 20.0,
         seed: int = 0, fps: float = 60.0, cam: cm.Camera | None = None, session: str = "mock-serve",
         watch_tail_s: float = 5.0, bounce_click: str = "nearest", order: list[tuple[str, str]] | None = None,
         aims: dict[str, tuple[float, float]] | None = None, scatter: dict[str, tuple[float, float]] | None = None,
         plant: tuple[float, float] | None = None) -> Session:
    """A whole MOCK session in memory. bounce_click is "nearest" or "model" (see the module's docstring). order
    (type, target per serve) replaces plan(n_first, n_second, n_flat); aims (target to the box spot the MOCK
    landings scatter around), scatter (type to SD) and plant (side, depth metres per SD of the toss offset)
    replace court.TARGET_BOX, SCATTER_M and PLANT_M_PER_SD."""
    from serve.table import BOUNCE_SPEED_MPS
    from sync.synth import knock
    from wrist.load import Recording

    if bounce_click not in BOUNCE_CLICKS:
        raise ValueError(f"bounce_click must be one of {', '.join(BOUNCE_CLICKS)}")
    rng = np.random.default_rng(seed)
    cam = cam or cm.mock_camera()
    size = [cam.width, cam.height]
    side = "deuce"
    pts3 = np.array([[x, y, 0.0] for x, y in ct.POINTS.values()])
    uv = cam.project(pts3)
    court_points: dict[str, list[float] | None] = {}
    for name, p in zip(ct.POINTS, uv):
        ok = np.isfinite(p).all() and 0 <= p[0] < cam.width and 0 <= p[1] < cam.height
        court_points[name] = (p + rng.normal(0, CLICK_SD_PX, 2)).round(2).tolist() if ok else None

    order = plan(n_first, n_second, n_flat) if order is None else list(order)
    aims = {**ct.TARGET_BOX, **(aims or {})}
    scatter = scatter or SCATTER_M
    plant_m = np.array(plant if plant is not None else PLANT_M_PER_SD)
    firsts = [i for i, (typ, _) in enumerate(order) if typ == "first"]
    damp = set(np.array(firsts)[np.linspace(0, len(firsts) - 1, min(n_damp, len(firsts))).round().astype(int)]
               .tolist()) if firsts else set()
    nets = set(rng.choice(len(order), size=max(1, int(round(NET_SHARE * len(order)))), replace=False).tolist())
    nets -= damp
    no_contact = set(rng.choice(len(order), size=max(1, len(order) // 12), replace=False).tolist())
    no_apex = set(rng.choice(len(order), size=max(1, len(order) // 20), replace=False).tolist())
    mu_toss, sd_toss = SWING[PLANT_MEASURE]

    serves, truth, pose, tape = [], [], {}, []
    impacts_w, arm, shock = [], [], []
    for i, (typ, target) in enumerate(order):
        sid = f"s{i + 1:03d}"
        t_c = 8.0 + i * gap_s + float(rng.uniform(-0.25, 0.25)) * gap_s
        x_s, y_s = 0.8 + rng.normal(0, 0.1), -0.3 + rng.normal(0, 0.05)
        sw = {k: float(rng.normal(*v)) for k, v in SWING.items()}
        sw["contact_height_m"] += 0.03 if typ == "flat" else 0.0
        sw["peak_arm_speed_dps"] = float(rng.normal(*ARM_SPEED_DPS[typ]))
        z = (sw[PLANT_MEASURE] - mu_toss) / sd_toss
        aim = np.array(aims[target])
        land_box = aim + rng.normal(0, 1, 2) * np.array(scatter[typ]) + z * plant_m
        land = ct.from_box(land_box[None, :], side)[0]
        is_net = i in nets
        inside = bool(ct.is_in(land, side)[0]) and not is_net
        call = "net" if is_net else ("in" if inside else "out")
        v_avg = float(rng.normal(*BALL_SPEED_MPS[typ]))
        dist = float(np.linalg.norm(land - np.array([x_s, y_s])))
        t_b = t_c + dist / v_avg
        f_c, f_b = int(round(t_c * fps)), int(round(t_b * fps))
        fdir = (land - np.array([x_s, y_s])) / dist
        if bounce_click == "nearest":  # the ball's bottom on the frame nearest the bounce, in the air
            seen = ball_seen(land, fdir, typ, v_avg, f_b / fps - t_b)
        else:  # the table's own error model: on the ground, within half a frame of travel at the ASSUMED speed
            seen = np.array([*(land + fdir * float(rng.uniform(-0.5, 0.5)) * BOUNCE_SPEED_MPS / fps), 0.0])
        bounce_px = cam.project(seen[None, :])[0] + rng.normal(0, BOUNCE_CLICK_SD_PX, 2)
        t_rel = t_c - sw["toss_to_impact_s"]
        t_apex = t_rel + APEX_AFTER_RELEASE_S
        apex3 = np.array([[x_s + sw["toss_side_m"], y_s + 0.4, sw["toss_height_m"]]])
        apex_px = cam.project(apex3)[0] + rng.normal(0, CLICK_SD_PX, 2)
        serves.append({"kind": "serve", "id": sid,
                       "bounce": None if is_net else {"frame": f_b, "xy": bounce_px.round(2).tolist()},
                       "contact_frame": None if i in no_contact else f_c,
                       "apex": None if i in no_apex else {"frame": int(round(t_apex * fps)),
                                                          "xy": apex_px.round(2).tolist()},
                       "target": target, "type": typ, "call": call, "damp": i in damp, "note": "MOCK"})
        truth.append({"serve_id": sid, "type": typ, "target": target, "t_contact_s": t_c, "t_bounce_s": t_b,
                      "landing_xy_m": land.round(4).tolist(), "in": inside, "net": is_net,
                      "server_xy_m": [x_s, y_s], "ball_speed_avg_mps": v_avg, "bounce_click": bounce_click,
                      "clicked_xyz_m": seen.round(4).tolist(), **sw})
        if i in damp and not is_net:
            box_xy = ct.to_box(land[None, :], side)[0] + rng.normal(0, 0.01, 2)  # MOCK tape error 1 cm
            tape.append({"serve_id": sid, "from_centre_m": round(float(box_xy[0]), 3),
                         "from_service_line_m": round(float(ct.SERVICE_FROM_NET_M - box_xy[1]), 3)})
        tw = np.arange(int(np.floor((t_c - 2.2) * fps)), int(np.ceil((t_c + 0.3) * fps)) + 1) / fps
        P = _body(x_s, y_s, tw, t_c, t_rel, sw["contact_height_m"])
        img = cam.project(P.reshape(-1, 3)).reshape(len(tw), 33, 2) + rng.normal(0, POSE_SD_PX, (len(tw), 33, 2))
        pose[sid] = {"t": tw.round(5).tolist(), "img": img.round(2).tolist(), "vis": np.full((len(tw), 33), 0.95)
                     .tolist()}
        impacts_w.append(WATCH_OFFSET_S + (1 + WATCH_DRIFT_PPM * 1e-6) * t_c)
        arm.append(sw["peak_arm_speed_dps"])
        shock.append(sw["shock_g"])

    # the watch, on its own clock (MOCK)
    rate = 100.0
    t = np.arange(0.0, max(impacts_w) + watch_tail_s, 1.0 / rate)
    acc = np.zeros((t.size, 3))
    acc[:, 2] = G
    gyro = np.zeros((t.size, 3))
    for w, a_dps, s_g in zip(impacts_w, arm, shock):
        m = np.abs(t - w) < 1.0
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        acc[m] += (s_g * G) * knock(t[m], w - KNOCK_RISE_S / 2, KNOCK_RISE_S, 0.015)[:, None] * d
        acc[m, 1] -= 3.0 * G * np.exp(-0.5 * ((t[m] - w) / 0.12) ** 2)
        gyro[m, 2] += np.radians(a_dps) * np.exp(-0.5 * ((t[m] - (w - 0.01)) / 0.05) ** 2)
    acc += rng.normal(0, 0.02 * G, acc.shape)
    gyro += rng.normal(0, np.radians(2.0), gyro.shape)
    watch = Recording(t=t, acc=acc, gyro=gyro, quat=None, rate_hz=rate, orientation="none", mock=True,
                      source="serve mock watch (MOCK)", device="watch")
    n_frames = int(np.ceil((max(x["t_bounce_s"] for x in truth) + 5.0) * fps))
    meta = {"clip": "MOCK (no clip)", "fps": fps, "size": size, "n_frames": n_frames, "session": session,
            "side": side, "hand": "right", "label": lb.MOCK}
    return Session(meta=meta, camera=cam, court_points=court_points, serves=serves, truth=truth, pose=pose,
                   watch=watch, tape=tape, seed=seed,
                   extra={"watch_offset_s": WATCH_OFFSET_S, "watch_drift_ppm": WATCH_DRIFT_PPM,
                          "bounce_click": bounce_click,
                          "plant": {"measure": PLANT_MEASURE, "m_per_sd": list(PLANT_M_PER_SD)}})


def log_records(s: Session) -> list[dict[str, Any]]:
    """The session as the label page would have logged it."""
    recs: list[dict[str, Any]] = [dict(s.meta, kind="meta")]
    recs += [{"kind": "court", "name": k, "xy": v, "frame": 0} for k, v in s.court_points.items()]
    return recs + s.serves


def write(s: Session, folder: Path) -> dict[str, Path]:
    """Write the session's files into a NEW folder (refused if it exists)."""
    import json

    from serve import io
    from sync.synth import write_watch_export

    folder = io.check_out(folder)
    if folder.exists():
        raise ValueError(f"{folder} exists: the mock writes only into a new folder")
    folder.mkdir(parents=True)
    paths = {"labels": folder / "labels.jsonl", "pose": folder / "pose.json", "watch": folder / "watch",
             "tape": folder / "tape.csv", "truth": folder / "truth.json"}
    if s.extra.get("targets"):  # target mode: the serve session's config, with its targets: map
        import yaml

        paths["session"] = folder / "session.yaml"
        io.write_text(paths["session"], "# MOCK serve session (serve/mock.py target_session): made-up zones\n" +
                      yaml.safe_dump({"session": s.meta["session"], "mock": True, "side": s.meta["side"],
                                      "targets": s.extra["targets"]}, sort_keys=False))
    io.write_text(paths["labels"], "".join(json.dumps(io.plain(r)) + "\n" for r in log_records(s)))
    io.write_json(paths["pose"], lb.stamp({"kind": "serve_pose", "fps": s.meta["fps"], "size": s.meta["size"],
                                           "source": "MOCK", "serves": s.pose}, lb.MOCK))
    write_watch_export(paths["watch"], s.watch)
    io.write_text(paths["tape"], io.csv_text(s.tape, ["serve_id", "from_centre_m", "from_service_line_m"]))
    io.write_json(paths["truth"], lb.stamp({"kind": "serve_mock_truth", "seed": s.seed, "camera": {
        "f_px": s.camera.f, "position_m": s.camera.C.tolist()}, **s.extra, "serves": s.truth}, lb.MOCK))
    return paths


class MockFrames:
    """MOCK frames for the label page: the court and each serve's ball, drawn on demand."""

    def __init__(self, s: Session, scale: float = 0.5):
        self.s = s
        c = s.camera
        self.cam = cm.Camera(f=c.f * scale, cx=(c.cx + 0.5) * scale - 0.5, cy=(c.cy + 0.5) * scale - 0.5, R=c.R,
                             C=c.C, width=int(round(c.width * scale)), height=int(round(c.height * scale)))
        self.info = {"fps": s.meta["fps"], "n_frames": s.meta["n_frames"], "size": [self.cam.width, self.cam.height],
                     "clip": "MOCK (no clip)"}

    def _ball(self, t: float) -> np.ndarray | None:
        for tr in self.s.truth:
            if tr["net"] or not tr["t_contact_s"] <= t <= tr["t_bounce_s"] + 0.25:
                continue
            a = np.array([*tr["server_xy_m"], tr["contact_height_m"] + 0.5])
            b = np.array([*tr["landing_xy_m"], 0.0])
            u = (t - tr["t_contact_s"]) / (tr["t_bounce_s"] - tr["t_contact_s"])
            if u <= 1.0:
                p = a + u * (b - a)
            else:  # after the bounce: on along the line, rising
                p = b + (u - 1.0) * (b - a) * 0.75
                p[2] = 0.0
            p[2] = max(p[2], 0.0) + (0.0 if u <= 1.0 else (u - 1.0) * 6.0) + 0.033
            return p
        return None

    def frame(self, i: int) -> np.ndarray:
        import cv2

        w, h = self.cam.width, self.cam.height
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = (88, 120, 60)
        for x0, y0, x1, y1 in ct.LINES:
            n = 40
            seg = np.column_stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n), np.zeros(n)])
            uv = self.cam.project(seg)
            ok = np.isfinite(uv).all(axis=1)
            if ok.sum() >= 2:
                cv2.polylines(img, [uv[ok].round().astype(np.int32)], False, (235, 235, 235), max(1, w // 960))
        p = self._ball(i / self.info["fps"])
        if p is not None:
            uv = self.cam.project(p[None, :])[0]
            if np.isfinite(uv).all():
                r = max(2, int(round(self.cam.f * 0.033 / max(float((p - self.cam.C) @ self.cam.R[2]), 1.0))))
                cv2.circle(img, (int(round(uv[0])), int(round(uv[1]))), r, (60, 230, 230), -1)
        cv2.putText(img, f"MOCK frame {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return img

    def close(self) -> None:
        pass


def quick_rows(n: int, seed: int, types: tuple[str, ...] = ("first",)) -> list[dict[str, Any]]:
    """MOCK table rows with only the six measures and the outcome, drawn from the same made-up world as make()
    (no clicks, pose or watch), for the miss finder's known-answer and power checks."""
    rng = np.random.default_rng(seed)
    mu_toss, sd_toss = SWING[PLANT_MEASURE]
    rows = []
    for i in range(n):
        typ = types[i % len(types)]
        target = ct.TARGETS[(i // 5) % 2]
        sw = {k: float(rng.normal(*v)) for k, v in SWING.items()}
        sw["peak_arm_speed_dps"] = float(rng.normal(*ARM_SPEED_DPS[typ]))
        z = (sw[PLANT_MEASURE] - mu_toss) / sd_toss
        land_box = (np.array(ct.TARGET_BOX[target]) + rng.normal(0, 1, 2) * np.array(SCATTER_M[typ])
                    + z * np.array(PLANT_M_PER_SD))
        inside = bool(ct.is_in(ct.from_box(land_box[None, :], "deuce"), "deuce")[0])
        rows.append({"serve_id": f"q{i:04d}", "type": typ, "target": target, "in_out": "in" if inside else "out", **sw})
    return rows


# ---- target mode (serve/targets.py): a MOCK session in three blocks, each with its own zone ----------------------
TARGET_SESSION = "mock-serve-targets"
TARGET_ZONES = {  # MOCK settings, as the /ghost/target/serve page writes them
    "wide": {"side": "deuce", "from_centre_m": 3.6, "from_net_m": 5.4, "half_width_m": 0.5, "half_depth_m": 0.75},
    "T": {"side": "deuce", "from_centre_m": 0.4, "from_net_m": 5.4, "half_width_m": 0.3, "half_depth_m": 0.5},
    "body": {"side": "deuce", "from_centre_m": 2.06, "from_net_m": 5.4, "half_width_m": 0.5, "half_depth_m": 0.75},
}
TARGET_PLAN = [("first", "wide")] * 40 + [("first", "T")] * 20 + [("first", "body")] * 12 + [("second", "body")] * 6
TARGET_AIMS = {"wide": (3.5, 5.9), "T": (0.45, 5.4), "body": (2.0, 5.3)}  # MOCK: where the serves really scatter
TARGET_SCATTER = {"first": (0.25, 0.30), "second": (0.25, 0.30), "flat": (0.55, 0.75)}  # MOCK SD (side, depth)
TARGET_PLANT_M_PER_SD = (0.10, 0.45)  # MOCK: the toss link, smaller across and a little smaller in depth


def target_session(seed: int = 0, n_damp: int = 20, gap_s: float = 20.0, cam: cm.Camera | None = None) -> Session:
    """The MOCK target-mode session: 40 first serves at a wide zone, 20 at a tight T zone, then 12 first and 6
    second serves at a body zone, from the deuce side. This made-up server is steadier than make()'s
    (TARGET_SCATTER) and lands its wide serves deeper than the zone, so with the planted toss link (a toss further
    towards the hitting arm goes deeper and wider) the in-zone wide serves have a smaller toss offset than the
    misses; the tight T zone gets too few serves in for the test. The bounce clicks follow the table's own error
    model (bounce_click "model"), so too close to call is honest here. Everything is MOCK; the zones go into
    session.yaml beside the labels."""
    s = make(n_damp=n_damp, gap_s=gap_s, seed=seed, cam=cam, session=TARGET_SESSION, bounce_click="model",
             order=TARGET_PLAN, aims=TARGET_AIMS, scatter=TARGET_SCATTER, plant=TARGET_PLANT_M_PER_SD)
    s.extra["targets"] = {k: dict(v) for k, v in TARGET_ZONES.items()}
    return s
