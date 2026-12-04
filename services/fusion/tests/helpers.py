"""Small builders the fusion tests share. Owner: aryan."""

from __future__ import annotations

from typing import Any

import numpy as np

from fusion import checks, synth
from fusion.config import ARM, SOLVED, FusionConfig
from fusion.layout import BlockSpec, Factor, FactorSource, Layout, State
from fusion.sources import BoneSource, CameraSource, GyroSource, MotionSource, Range


def assemble(times: np.ndarray, P: np.ndarray, V: np.ndarray, sources: list[FactorSource], config: FusionConfig,
             q: np.ndarray, hand: str = "R") -> tuple[Layout, list[Factor]]:
    """The layout and factors of a problem, put together the way fuse() does it."""
    specs = [BlockSpec("p", P.reshape(-1, 3), per_frame=12), BlockSpec("v", V.reshape(-1, 3), per_frame=12)]
    start: State = {s.name: s.init for s in specs}
    for source in sources:
        for spec in source.blocks(times, start):
            specs.append(spec)
            start[spec.name] = spec.init
    layout = Layout(times, specs, {"q": q, "hand": hand, "config": config})
    return layout, [f for source in sources for f in source.factors(layout)]


def swing_problem(seed: int = 3, gyro: bool = True, estimate_offset: bool = False, depth_bias_sd: float = 0.03,
                  frames: slice = slice(None), extras: bool = True) -> tuple[Layout, list[Factor], State]:
    """A simulated swing as a problem with every shipped source in it, and a state near the truth but not on it."""
    swing = synth.make_swing(seed)
    rng = np.random.default_rng([seed, 100])
    times, rel = swing.times[frames], swing.rel[frames]
    K = len(times)
    P = swing.motion.joints(rel) + rng.normal(size=(K, 12, 3)) * 0.01
    V = swing.motion.velocities(rel) + rng.normal(size=(K, 12, 3)) * 0.1
    config = FusionConfig(estimate_offset=estimate_offset)
    q = np.full(12, 50.0)
    z = swing.joints[frames][:, list(SOLVED)]
    sd = np.broadcast_to(np.array([0.015, 0.015, 0.06]), z.shape)
    sources: list[FactorSource] = [
        CameraSource(z, sd, huber=2.5, depth_bias_sd=depth_bias_sd, depth_bias_tau_s=0.05),
        BoneSource(swing.motion.bone_lengths), MotionSource(q)]
    if gyro:
        sources.append(GyroSource(swing.watch, swing.hand, config))
    if extras:
        wrist = ARM[swing.hand]["wr"]
        when = times[2:-2:5] + 0.001
        origin = np.array([0.5, 1.0, -2.0])
        distance = np.linalg.norm(swing.motion.joints(when - swing.t_contact)[:, list(SOLVED).index(wrist)] - origin,
                                  axis=1)
        sources += [checks.arm_points(swing), Range(when, np.full(len(when), wrist), origin, distance, 0.01)]
    layout, factors = assemble(times, P, V, sources, config, q, swing.hand)
    state = layout.retract(layout.start(), rng.normal(size=layout.n) * 0.01)
    return layout, factors, state


def swing_dict(swing: synth.SynthSwing) -> dict[str, Any]:
    """The simulated swing as the dict a swing file holds (lib/ghost/types.ts), with racket points. MOCK."""
    wrist, elbow = ARM[swing.hand]["wr"], ARM[swing.hand]["el"]
    frames = []
    for t, J in zip(swing.times, swing.joints):
        reach = J[wrist] - J[elbow]
        lost = bool(np.isnan(reach).any())
        frames.append({"t": float(t),
                       "joints": [[0.0, 0.0, 0.0] if np.isnan(p).any() else [float(x) for x in p] for p in J],
                       "racketTip": None if lost else [float(x) for x in J[wrist] + 2.0 * reach],
                       "racketThroat": None if lost else [float(x) for x in J[wrist] + 0.5 * reach]})
    return {"id": f"sim-{swing.seed}", "fps": 240, "frames": frames,
            "metadata": {"t_hit_s": float(swing.t_contact), "hand": "right" if swing.hand == "R" else "left",
                         "mock": True, "full_rate_frames": list(swing.full_rate)}}
