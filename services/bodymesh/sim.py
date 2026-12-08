"""The MOCK world: a known swing, a stand-in mesh output, 240 fps 2D joints, a MediaPipe-style 3D. Owner: aryan.

    World                  every planted size, ASSUMED (validate prints them all)
    make_clip(seed, world) one simulated hit: the smoother's inputs, the truth and the MediaPipe-style baseline

The true swing is fusion.synth's (a merged package, imported, not copied): a right-hander's forehand with fixed
bones, known at every instant, plus the watch's gyro from fusion.synth.make_watch. Here it is put in front of a
pinhole camera behind the player, feet planted on the floor. Then:

- the stand-in mesh model runs on every `mesh_every`-th frame. Its joints are the truth, hip-centred, with the
  depth offsets from the hip squeezed by `mesh_depth_scale`, per-joint noise (white, or correlated from one mesh
  frame to the next with `mesh_rho`), an optional fixed per-joint depth offset the 2D joints cannot see, the
  whole body placed `mesh_root_bias` too far along each sight line, and left and right swapped on a share of
  its frames (both groups, the arms only or the legs only);
- the 2D joints are the true joints through the camera, with pixel noise, a few thrown points and a few missing;
- the MediaPipe-style 3D is the truth, hip-centred, with noise across the image, depth noise that wanders from
  frame to frame (first-order Markov), whole-body left-right swaps on a share of frames, and a few missing.

Every array here is MOCK. Nothing is a measurement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from bodymesh.core import CAM_TO_SWING, GROUP_NAMES, JOINTS, MOCK, N_JOINTS, Intrinsics, root, swap_permutation
from bodymesh.refine import Clip


@dataclass(frozen=True)
class World:
    """The planted sizes. Every one is ASSUMED; BODYMESH.md section 3 says where each level comes from."""

    name: str = "main"
    rate_hz: float = 240.0
    window_s: tuple[float, float] = (-0.30, 0.12)  # frames kept around contact, all at the full rate
    mesh_every: int = 8  # the mesh model runs on every 8th frame (30 a second at 240 fps): the spec's MOCK
    mesh_sd: float = 0.025  # m per axis, hip-centred mesh joint noise
    mesh_rho: float = 0.0  # correlation of a joint's mesh noise between neighbouring mesh frames
    mesh_depth_scale: float = 0.85  # depth offsets from the hip, squeezed (a monocular model's flat depth)
    mesh_offset_depth_sd: float = 0.0  # m, a fixed depth offset per joint and clip (a joint-definition mismatch)
    mesh_root_bias: float = 0.08  # the whole mesh body placed 8% too far along its sight lines
    mesh_swap_rate: float = 0.05  # share of mesh frames with left and right swapped
    swap_split: tuple[float, float, float] = (0.5, 0.25, 0.25)  # both groups, arms only, legs only
    uv_sd_px: float = 4.5  # 2D noise per axis, pixels
    uv_outliers: float = 0.02  # share of 2D joints thrown off ...
    uv_outlier_px: float = 40.0  # ... by this far
    uv_missing: float = 0.03
    uv_swap_rate: float = 0.0  # share of frames whose 2D joints have the whole body's left and right swapped (X3)
    # MediaPipe-style noise: fusion/synth.py's brief sizes (1.5 cm across, 6 cm depth) times k = 0.386, the factor
    # that gives FUSION.md's measured 5.06% median bone wobble on raw pose output (tune.calibrate_mp, dev seeds)
    mp_sd_plane: float = 0.0058  # m, across the image
    mp_sd_depth: float = 0.0232  # m, along the lens axis ...
    mp_rho: float = 0.9  # ... first-order Markov, this correlation between frames 1/240 s apart
    mp_swap_rate: float = 0.02  # share of frames with the whole body's left and right swapped
    mp_missing: float = 0.03
    focal_px: float = 1400.0  # 1920 x 1080 frame, about 69 degrees across
    distance_m: tuple[float, float] = (4.0, 5.5)  # camera to hips
    side_m: float = 0.3  # hips up to this far left or right of the lens axis
    camera_above_hips_m: float = 0.25
    watch: bool = True


WORLD = World()
# Registered before any result was seen (the mismatch worlds, REPORT rows): what M1 rests on.
MISMATCH_CORRELATED = replace(WORLD, name="X1 correlated mesh noise", mesh_rho=0.9)
MISMATCH_HIDDEN_DEPTH = replace(WORLD, name="X2 hidden depth offsets", mesh_offset_depth_sd=0.04)
# Added after the review (a REPORT row): the 2D joints themselves swap left and right, at the baseline's rate.
SWAPPED_2D = replace(WORLD, name="X3 2D left-right swaps", uv_swap_rate=0.02)
# The MediaPipe-style baseline at fusion's brief sizes, before the calibration to the measured bone wobble.
BRIEF_MP = replace(WORLD, name="MediaPipe-style at the brief's sizes", mp_sd_plane=0.015, mp_sd_depth=0.06)


@dataclass(frozen=True)
class SimClip:
    """One simulated hit. Everything is MOCK."""

    seed: int
    world: World
    clip: Clip  # what the smoother sees
    truth: np.ndarray  # (T, N_JOINTS, 3) camera frame
    mp: np.ndarray  # (T, N_JOINTS, 3) MediaPipe-style, the swing file's frame (hip-centred, y up); NaN missing
    mp_swapped: np.ndarray  # (T,) bool
    planted: np.ndarray  # (M, 2) bool: arms, legs swapped on each mesh frame
    contact: int  # frame of contact
    lengths: np.ndarray  # (len(BONES),) true bone lengths
    label: str = MOCK


def _ar1(rng: np.random.Generator, n: int, shape: tuple[int, ...], rho: float, sd: float) -> np.ndarray:
    white = rng.normal(size=(n,) + shape) * sd
    if rho <= 0:
        return white
    out = np.empty_like(white)
    out[0] = white[0]
    for k in range(1, n):
        out[k] = rho * out[k - 1] + np.sqrt(1.0 - rho * rho) * white[k]
    return out


def make_clip(seed: int, world: World = WORLD) -> SimClip:
    """One simulated hit. The same seed and world always give the same clip; worlds that differ only in their
    planted sizes share the swing, the camera and the base noise of a seed."""
    from fusion.synth import SynthConfig, make_motion, make_watch

    streams = [np.random.default_rng([seed, 19, i]) for i in range(6)]
    cfg = SynthConfig(hand="R", window_s=world.window_s)
    motion = make_motion(streams[0], cfg)
    n = int(round((world.window_s[1] - world.window_s[0]) * world.rate_hz)) + 1
    times = world.window_s[0] + np.arange(n) / world.rate_hz
    contact = int(np.argmin(np.abs(times)))
    sw = motion.landmarks(times)[:, list(JOINTS)]  # (T, J, 3) swing frame, hip-centred, y up
    # the camera: hips ahead along the lens axis, feet planted (the hips move over them)
    rc = streams[1]
    r0 = np.array([rc.uniform(-world.side_m, world.side_m), world.camera_above_hips_m,
                   rc.uniform(*world.distance_m)])
    feet = 0.5 * (sw[:, JOINTS.index(27)] + sw[:, JOINTS.index(28)])
    root_cam = r0 - CAM_TO_SWING * (feet - feet[0])
    truth = sw * CAM_TO_SWING + root_cam[:, None, :]
    K = Intrinsics(fx=world.focal_px, fy=world.focal_px, cx=960.0, cy=540.0)
    # 2D joints
    r2 = streams[2]
    uv = K.project(truth) + r2.normal(size=(n, N_JOINTS, 2)) * world.uv_sd_px
    out = r2.random((n, N_JOINTS)) < world.uv_outliers
    ang = r2.uniform(0, 2 * np.pi, size=(n, N_JOINTS))
    uv[out] += world.uv_outlier_px * np.stack([np.cos(ang), np.sin(ang)], axis=-1)[out]
    uv[r2.random((n, N_JOINTS)) < world.uv_missing] = np.nan
    if world.uv_swap_rate > 0:  # X3, added after the review: its own stream, so the other worlds are unchanged
        uv_sw = np.random.default_rng([seed, 19, 6]).random(n) < world.uv_swap_rate
        uv[uv_sw] = uv[uv_sw][:, swap_permutation(list(GROUP_NAMES))]
    # the stand-in mesh model
    rm = streams[3]
    phase = int(rm.integers(0, world.mesh_every))
    mf = np.arange(phase, n, world.mesh_every)
    M = len(mf)
    rel = truth[mf] - root(truth[mf])[:, None, :]
    rel[..., 2] *= world.mesh_depth_scale
    noise = _ar1(rm, M, (N_JOINTS, 3), world.mesh_rho, world.mesh_sd)
    offsets = rm.normal(size=N_JOINTS) * world.mesh_offset_depth_sd
    rel = rel + noise
    rel[..., 2] += offsets[None, :]
    mesh = rel + (root(truth[mf]) * (1.0 + world.mesh_root_bias))[:, None, :]
    planted = np.zeros((M, len(GROUP_NAMES)), dtype=bool)
    swap = rm.random(M) < world.mesh_swap_rate
    kinds = rm.choice(3, size=M, p=np.asarray(world.swap_split) / np.sum(world.swap_split))
    for m in np.flatnonzero(swap):
        groups = [("arms", "legs"), ("arms",), ("legs",)][int(kinds[m])]
        mesh[m] = mesh[m][swap_permutation(list(groups))]
        planted[m] = [g in groups for g in GROUP_NAMES]
    # the MediaPipe-style 3D
    rp = streams[4]
    mp = sw.copy()
    mp[..., :2] += rp.normal(size=(n, N_JOINTS, 2)) * world.mp_sd_plane
    mp[..., 2] += _ar1(rp, n, (N_JOINTS,), world.mp_rho, world.mp_sd_depth)
    mp_sw = rp.random(n) < world.mp_swap_rate
    perm = swap_permutation(list(GROUP_NAMES))
    mp[mp_sw] = mp[mp_sw][:, perm]
    mp = mp - root(mp)[:, None, :]
    mp[rp.random((n, N_JOINTS)) < world.mp_missing] = np.nan
    watch = make_watch(streams[5], motion, 0.0, cfg)[0] if world.watch else None
    from bodymesh.core import BONES, SLOT

    lengths = np.array([np.linalg.norm(truth[0, SLOT[a]] - truth[0, SLOT[b]]) for a, b in BONES])
    clip = Clip(times=times, uv=uv, mesh_frames=mf, mesh=mesh, intrinsics=K, hand="R", watch=watch, label=MOCK)
    return SimClip(seed=seed, world=world, clip=clip, truth=truth, mp=mp, mp_swapped=mp_sw, planted=planted,
                   contact=contact, lengths=lengths)


def planted_sizes(world: World = WORLD) -> dict[str, Any]:
    """Every planted size of a world, for the printed S rows and the JSON."""
    return asdict(world)


__all__ = ["MISMATCH_CORRELATED", "MISMATCH_HIDDEN_DEPTH", "SWAPPED_2D", "SimClip", "WORLD", "World", "make_clip",
           "planted_sizes"]
