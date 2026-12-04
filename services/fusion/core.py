"""fuse(): one estimate of a swing from everything known about it, with error bars. Owner: aryan.

The most probable motion of 12 joints through a swing, given the pose model's joints (noisy, worst in depth),
bone lengths that never change, motion that is smooth in time and, when a watch window is given, the gyro on
the racket forearm. It is one least-squares problem over every frame at once (a factor graph), solved by
Gauss-Newton (fusion/solver.py). The curvature of the cost at the answer gives a covariance (the Laplace
approximation), and every number read off the estimate gets a standard deviation from it by the delta method.

    result = fuse(times, joints, visibility=None, watch=None, hand="R", config=FusionConfig())
    result.read_off(t_contact)["elbow_angle_deg"]   ->   (141.2, 2.1, "deg")

The output is REPORT ONLY: nothing in Ghost's coach, trial runner or hit table reads it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fusion import noise, readoff, skeleton, so3
from fusion.config import (ARM, BONE_NAMES, L_HIP, MEASURED, MOCK, N_LANDMARKS, PREDICTED, R_HIP, REPORT_ONLY, SLOT,
                           SOLVED, FusionConfig, FusionError, WatchWindow, fused_label)
from fusion.layout import BlockSpec, FactorSource, Layout, State
from fusion.solver import Problem, Solution, solve
from fusion.sources.bones import BoneSource
from fusion.sources.camera import CameraSource
from fusion.sources.gyro import GyroSource
from fusion.sources.motion import MotionSource, bridge_covariance, hermite, hermite_rate

N_SOLVED = 12
STEP = {"p": 1e-6, "v": 1e-5, "L": 1e-6, "R": 1e-6}  # the delta method's difference steps (m, m/s, m, rad)
OUTLIER_WEIGHT = 0.5  # a camera joint whose Huber weight ends below this is counted as an outlier


@dataclass
class FusionResult:
    """What fuse() returns. Every array is in the swing file's frame: metres, hip-centred, y up, z depth."""

    times: np.ndarray  # (K,) the frames' times, s
    joints: np.ndarray  # (K, 33, 3) all landmarks: the 12 solved joints with exact bone lengths, the rest carried
    velocities: np.ndarray  # (K, 33, 3) m/s for the 12 solved joints; NaN for the carried landmarks
    bone_lengths: np.ndarray  # (12,) m, in the order of config.BONES
    forearm_R: np.ndarray | None  # (K, 3, 3) the racket forearm's rotation in each frame; None without a watch
    mounting_R: np.ndarray | None  # (3, 3) watch axes to forearm axes
    gyro_bias: np.ndarray | None  # (3,) rad/s
    diagnostics: dict[str, Any]
    hand: str = "R"
    label: str = MOCK  # the result's own label: PREDICTED for recorded inputs (it is an estimate), MOCK if simulated
    inputs_label: str = MOCK  # the inputs' label as given: MEASURED for real recordings, MOCK when made up
    report_only: bool = REPORT_ONLY
    _layout: Layout | None = field(default=None, repr=False)
    _solution: Solution | None = field(default=None, repr=False)
    _q: np.ndarray | None = field(default=None, repr=False)
    _raw: np.ndarray | None = field(default=None, repr=False)

    # ---- the state between frames ---------------------------------------------------------------------------

    def _gap(self, t: float) -> tuple[int, float, float]:
        """(the frame before t, the gap to the next frame, how far into the gap t is as a fraction)."""
        times = self.times
        if not np.isfinite(t) or t < times[0] or t > times[-1]:
            raise FusionError(f"t = {t!r} s is outside the swing's frames ({times[0]:.4f} to {times[-1]:.4f} s)")
        k = int(min(np.searchsorted(times, t, side="right") - 1, len(times) - 2))
        dt = float(times[k + 1] - times[k])
        return k, dt, float((t - times[k]) / dt)

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """(joints (12, 3) with exact bone lengths, velocities (12, 3)) at any time t inside the swing: the cubic
        the motion prior draws between the two frames around t."""
        k, dt, s = self._gap(t)
        st = self._solution.state
        K = len(self.times)
        P, V = st["p"].reshape(K, N_SOLVED, 3), st["v"].reshape(K, N_SOLVED, 3)
        Pt, Vt = _between(P[k], V[k], P[k + 1], V[k + 1], dt, s)
        return skeleton.project(Pt, st["L"][:, 0]), Vt

    # ---- numbers with error bars ----------------------------------------------------------------------------

    def read_off(self, t: float, rigid: bool = True) -> dict[str, tuple[Any, float, str]]:
        """The read-offs at time t (s, on the frames' clock), each as (value, standard deviation, unit).

        The standard deviation is the delta method's: the read-off's numerical Jacobian in the two frames around
        t and the bone lengths, times their covariance from the Laplace approximation, plus what the motion prior
        leaves unknown between two frames. rigid=False reads the joints as solved, without the last exact step
        onto the bone lengths (for a check in a made-up world that has no bones)."""
        lay, sol = self._layout, self._solution
        k, dt, s = self._gap(t)
        st = sol.state
        K = lay.K
        P, V = st["p"].reshape(K, N_SOLVED, 3), st["v"].reshape(K, N_SOLVED, 3)
        with_R = self.forearm_R is not None
        hand = self.hand
        base = {"pa": P[k], "va": V[k], "pb": P[k + 1], "vb": V[k + 1], "L": st["L"][:, 0]}
        steps = {"pa": STEP["p"], "va": STEP["v"], "pb": STEP["p"], "vb": STEP["v"], "L": STEP["L"]}
        if with_R:
            base.update(Ra=st["R"][k], Rb=st["R"][k + 1])
            steps.update(Ra=STEP["R"], Rb=STEP["R"])
        sizes = {name: (3 if name in ("Ra", "Rb") else value.size) for name, value in base.items()}
        n_local = sum(sizes.values())
        stack = {name: np.broadcast_to(value, (1 + 2 * n_local,) + value.shape).copy() for name, value in base.items()}
        row, h = 1, np.zeros(n_local)
        for name, size in sizes.items():
            for c in range(size):
                for sign in (1.0, -1.0):
                    if name in ("Ra", "Rb"):
                        d = np.zeros(3)
                        d[c] = sign * steps[name]
                        stack[name][row] = base[name] @ so3.exp(d)
                    else:
                        stack[name][row].flat[c] += sign * steps[name]
                    row += 1
                h[(row - 2) // 2] = steps[name]
        Pt, Vt = _between(stack["pa"], stack["va"], stack["pb"], stack["vb"], dt, s)
        values = readoff.scalars(skeleton.project(Pt, stack["L"]) if rigid else Pt, Vt, hand)
        if with_R:
            roll = readoff.roll_rate_dps(stack["Ra"], stack["Rb"], dt, hand)
            values = np.concatenate([values, roll[:, None]], axis=1)
        f0 = values[0]
        G = (values[1::2] - values[2::2]) / (2.0 * h[:, None])  # (n_local, n_values)
        # Scatter the local Jacobian into the solver's vector: two frames of the band, and the shared border.
        first = k * lay.m
        Gx, Gs = np.zeros((2 * lay.m, G.shape[1])), np.zeros((lay.ns, G.shape[1]))
        joints = np.arange(N_SOLVED)
        where = {"pa": lay.index("p", k * N_SOLVED + joints), "va": lay.index("v", k * N_SOLVED + joints),
                 "pb": lay.index("p", (k + 1) * N_SOLVED + joints), "vb": lay.index("v", (k + 1) * N_SOLVED + joints),
                 "L": lay.index("L", np.arange(len(base["L"])))}
        if with_R:
            where.update(Ra=lay.index("R", np.array([k])), Rb=lay.index("R", np.array([k + 1])))
        local: dict[str, np.ndarray] = {}
        offset = 0
        for name, size in sizes.items():
            local[name] = G[offset:offset + size]
            places = where[name].ravel()
            if name == "L":
                Gs[places - lay.nb] = local[name]
            else:
                Gx[places - first] = local[name]
            offset += size
        cov = sol.system.covariance(Gx, Gs, first)
        if 1e-9 < s < 1.0 - 1e-9:  # what the prior leaves unknown between the two frames
            h00, _, _, _ = hermite(np.array(s))
            g00, _, _, _ = hermite_rate(np.array(s))
            Jp = local["pa"] + local["pb"]  # d(value) / d(position at t), (36, n_values)
            Jv = (local["pa"] - h00 * Jp) * dt / g00  # d(value) / d(velocity at t)
            between = bridge_covariance(np.array(s * dt), np.array(dt))  # (2, 2) for q = 1
            q = np.repeat(self._q, 3)[:, None, None]
            J = np.stack([Jp, Jv], axis=1)  # (36, 2, n_values)
            cov = cov + np.einsum("cav,cab,cbw->vw", J, q * between, J)
        sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        names = readoff.SCALARS
        out: dict[str, tuple[Any, float, str]] = {}
        for name in ("elbow_angle_deg", "shoulder_past_hip_deg", "wrist_speed_mps", "wrist_height_m",
                     "forearm_cross_rate_dps"):
            i = names.index(name)
            out[name] = (float(f0[i]), float(sd[i]), readoff.UNITS[name])
        i = names.index("forearm_dir_x")
        angle_sd = float(np.degrees(np.sqrt(max(float(np.trace(cov[i:i + 3, i:i + 3])), 0.0))))
        out["forearm_direction"] = (f0[i:i + 3].copy(), angle_sd, readoff.UNITS["forearm_direction"])
        if with_R:
            out["forearm_roll_rate_dps"] = (float(f0[-1]), float(sd[-1]), readoff.UNITS["forearm_roll_rate_dps"])
        return out

    def shared_sd(self, name: str) -> np.ndarray:
        """The standard deviation of each number of a shared block ("L" bone lengths in m, "Rm" mounting and
        "bg" gyro bias in rad and rad/s, "toff" clock offset in s), from the Laplace approximation."""
        lay = self._layout
        if not lay.is_shared(name):
            raise FusionError(f"{name!r} is not a shared block of this swing ({sorted(lay._shared)})")
        places = lay.index(name, np.arange(lay.spec(name).count)).ravel() - lay.nb
        Gs = np.zeros((lay.ns, len(places)))
        Gs[places, np.arange(len(places))] = 1.0
        cov = self._solution.system.covariance(np.zeros((0, len(places))), Gs, lay.nb)
        return np.sqrt(np.clip(np.diag(cov), 0.0, None))

    def block(self, name: str) -> np.ndarray:
        """The solved values of one block of unknowns, as a copy: "p", "v", "L", the gyro's "R", "Rm" and "bg", or
        a block that a source of your own declared (a sensor's bias, say)."""
        state = self._solution.state
        if name not in state:
            raise FusionError(f"{name!r} is not a block of this swing's unknowns ({sorted(state)})")
        return state[name].copy()

    # ---- output for the web stage ---------------------------------------------------------------------------

    def to_swing_json(self, base_swing: dict[str, Any]) -> dict[str, Any]:
        """A copy of `base_swing` (the swing dict the frames came from) with the fused joints in place of the raw
        ones, in the format the web stage draws (lib/ghost/types.ts). Racket points ride with the forearm."""
        frames = base_swing.get("frames") if isinstance(base_swing, dict) else None
        if not isinstance(frames, list) or len(frames) != len(self.times):
            raise FusionError(f"base_swing must be the swing these {len(self.times)} frames came from; it has "
                              f"{len(frames) if isinstance(frames, list) else 'no'} frames")
        out = copy.deepcopy(base_swing)
        el, wr = SLOT[ARM[self.hand]["el"]], SLOT[ARM[self.hand]["wr"]]
        solved = list(SOLVED)
        for k, frame in enumerate(out["frames"]):
            J = self.joints[k]
            frame["joints"] = [[round(float(x), 5) for x in row] if np.isfinite(row).all() else [0.0, 0.0, 0.0]
                               for row in J]
            raw = self._raw[k][solved] if self._raw is not None else None
            for key in ("racketTip", "racketThroat"):
                point = frame.get(key)
                if raw is None or not isinstance(point, list) or len(point) != 3:
                    continue
                if not np.isfinite(raw[[el, wr]]).all():
                    continue
                turn = skeleton.smallest_turn(_unit(raw[wr] - raw[el]), _unit(J[solved][wr] - J[solved][el]))
                moved = J[solved][wr] + turn @ (np.asarray(point, dtype=float) - raw[wr])
                frame[key] = [round(float(x), 5) for x in moved]
        meta = out.setdefault("metadata", {})
        meta["fusion"] = {
            "label": self.label, "inputs_label": self.inputs_label, "report_only": True, "hand": self.hand,
            "bone_lengths_m": {name: round(float(v), 5) for name, v in zip(BONE_NAMES, self.bone_lengths)},
            "converged": bool(self.diagnostics.get("converged")), "noise": self.diagnostics.get("noise"),
            "note": "joints replaced by fusion.core.fuse(); report only, not used by the coach or the hit table",
        }
        if "id" in out:
            out["id"] = f"{out['id']}-fused"
        return out


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _between(pa: np.ndarray, va: np.ndarray, pb: np.ndarray, vb: np.ndarray, dt: float, s: float
             ) -> tuple[np.ndarray, np.ndarray]:
    """(positions, velocities) a fraction s of the way through a gap dt, from the states at its two ends."""
    h00, h10, h01, h11 = hermite(np.array(s))
    g00, g10, g01, g11 = hermite_rate(np.array(s))
    return (h00 * pa + h10 * dt * va + h01 * pb + h11 * dt * vb, (g00 * pa + g01 * pb) / dt + g10 * va + g11 * vb)


def _inputs(times: np.ndarray, joints: np.ndarray, visibility: np.ndarray | None, hand: str
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    times = np.asarray(times, dtype=float)
    raw = np.array(joints, dtype=float)
    if hand not in ("R", "L"):
        raise FusionError(f"hand must be 'R' or 'L', not {hand!r}")
    if times.ndim != 1 or len(times) < 4:
        raise FusionError("times must be a list of at least 4 frame times in seconds")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise FusionError("frame times must be finite and increasing; sort the frames by time first")
    if raw.ndim != 3 or raw.shape[0] != len(times) or raw.shape[1] < N_LANDMARKS or raw.shape[2] != 3:
        raise FusionError(f"joints must have shape ({len(times)}, 33, 3): MediaPipe's 33 landmarks for each frame, "
                          f"not {raw.shape}")
    raw = raw[:, :N_LANDMARKS].copy()
    raw[np.all(raw == 0.0, axis=2) | ~np.isfinite(raw).all(axis=2)] = np.nan  # a swing file writes missing as 0, 0, 0
    vis = None
    if visibility is not None:
        vis = np.asarray(visibility, dtype=float)
        if vis.shape[0] != len(times) or vis.ndim != 2 or vis.shape[1] < N_LANDMARKS:
            raise FusionError(f"visibility must have shape ({len(times)}, 33), not {vis.shape}")
        vis = vis[:, :N_LANDMARKS]
    return times, raw, vis


def fuse(times: np.ndarray, joints: np.ndarray, visibility: np.ndarray | None = None,
         watch: WatchWindow | None = None, hand: str = "R", config: FusionConfig = FusionConfig(), *,
         sources: tuple[FactorSource, ...] | list[FactorSource] = (), label: str = MOCK) -> FusionResult:
    """The most probable swing given everything known about it.

    times: (K,) frame times in seconds (uneven gaps are fine). joints: (K, 33, 3) MediaPipe's landmarks in the
    swing file's frame; a missing joint is NaN or [0, 0, 0]. visibility: (K, 33) the pose model's confidence, when
    it gave one. watch: the gyro window around the swing, or None for the camera alone. hand: the racket hand.
    sources: extra FactorSource objects (a second camera, a depth sensor, ...), added without touching the solver.
    label: the inputs' label. Say MEASURED when they are real recordings; the default, MOCK, never claims a
    measurement. The result is the estimator's output, so its own label is PREDICTED for MEASURED inputs (see
    config.fused_label) and the inputs' label is kept beside it as inputs_label. A MOCK watch makes both MOCK."""
    times, raw, vis = _inputs(times, joints, visibility, hand)
    if label not in (MEASURED, PREDICTED, MOCK):
        raise FusionError(f"label must be MEASURED, PREDICTED or MOCK, not {label!r}")
    if watch is not None and watch.mock:
        label = MOCK
    inputs_label, label = label, fused_label(label)
    K = len(times)
    solved = list(SOLVED)
    z = raw[:, solved]
    seen = np.isfinite(z).all(axis=2)
    scale = np.ones((K, N_SOLVED))
    if vis is not None:
        scale = 1.0 + config.visibility_gain * (1.0 - np.clip(np.nan_to_num(vis[:, solved], nan=1.0), 0.0, 1.0))
    # Joints re-centred on their own hip centre give the two hips one shared error, not two.
    lh, rh = SLOT[L_HIP], SLOT[R_HIP]
    both = seen[:, lh] & seen[:, rh]
    recentred = bool(both.any() and np.max(np.abs(z[both, lh] + z[both, rh])) < 1e-6)
    if recentred:
        scale = scale.copy()
        scale[:, [lh, rh]] *= np.sqrt(2.0)
    scales, P0, V0 = noise.estimate(times, z, seen, scale, config)
    scales = noise.NoiseScales(**{**scales.__dict__, "recentred": recentred})
    q = scales.q_per_joint()
    lengths = skeleton.raw_bone_lengths(z)
    with np.errstate(all="ignore"):
        prior = np.nanmedian(lengths, axis=0)
    prior = np.where(np.isfinite(prior), prior, np.median(skeleton.raw_bone_lengths(P0), axis=0))
    sd = scale[..., None] * np.array([scales.sd_plane, scales.sd_plane, scales.sd_depth])
    built: list[FactorSource] = [
        CameraSource(z, sd, huber=config.huber_k, depth_bias_sd=scales.depth_bias_sd,
                     depth_bias_tau_s=scales.depth_bias_tau_s),
        BoneSource(prior, sd=config.bone_sd, prior_sd=config.bone_prior_sd, hip_centre_sd=config.hip_centre_sd),
        MotionSource(q),
    ]
    gyro = None
    if watch is not None:
        gyro = GyroSource(watch, hand, config)
        built.append(gyro)
    built += list(sources)
    specs = [BlockSpec("p", P0.reshape(-1, 3), per_frame=N_SOLVED),
             BlockSpec("v", V0.reshape(-1, 3), per_frame=N_SOLVED)]
    start: State = {s.name: s.init for s in specs}
    for source in built:
        for spec in source.blocks(times, start):
            specs.append(spec)
            start[spec.name] = spec.init
    layout = Layout(times, specs, {"q": q, "hand": hand, "config": config})
    factors = [f for source in built for f in source.factors(layout)]
    problem = Problem(layout, factors)
    solution = solve(problem, layout.start(), config.max_iterations, config.cost_tol)
    st = solution.state
    L = st["L"][:, 0]
    P = skeleton.project(st["p"].reshape(K, N_SOLVED, 3), L)
    velocities = np.full((K, N_LANDMARKS, 3), np.nan)
    velocities[:, solved] = st["v"].reshape(K, N_SOLVED, 3)
    camera_norm = solution.norms.get("camera", np.zeros(0))
    diagnostics: dict[str, Any] = {
        "cost": float(solution.cost), "iterations": int(solution.iterations), "converged": bool(solution.converged),
        "outliers": int(np.sum(camera_norm > config.huber_k / OUTLIER_WEIGHT)), "saturated_s": 0.0,
        "noise": scales.as_dict(), "frames": K, "unknowns": int(layout.n), "bandwidth": int(problem.u),
        "factors": {f.name: int(f.size) for f in problem.factors},
        "numerical_jacobians": list(solution.numerical), "sources": [s.name for s in built],
        "label": label, "inputs_label": inputs_label, "report_only": True,
    }
    result = FusionResult(times=times, joints=skeleton.carry(raw, P), velocities=velocities, bone_lengths=L.copy(),
                          forearm_R=None, mounting_R=None, gyro_bias=None, diagnostics=diagnostics, hand=hand,
                          label=label, inputs_label=inputs_label, _layout=layout, _solution=solution, _q=q,
                          _raw=raw)
    if gyro is not None:
        result.forearm_R = st["R"].copy()
        result.mounting_R = st["Rm"][0].copy()
        result.gyro_bias = st["bg"][0].copy()
        diagnostics["saturated_s"] = float(gyro.gaps.saturated_s)
        diagnostics["gyro_gaps_used"] = int(np.sum(gyro.gaps.usable))
        diagnostics["gyro_gaps"] = int(K - 1)
        if "toff" in st:
            diagnostics["clock_offset_s"] = float(st["toff"][0, 0])
            diagnostics["clock_offset_sd_s"] = float(result.shared_sd("toff")[0])
    return result


__all__ = ["FusionResult", "fuse"]
