"""Body metrics for one player, from their swing files and session.yaml, each with its own uncertainty. Owner: aryan.

The population model's z_p: (1, height, arm length, forearm share of the arm, shoulder width, torso length, hand).

- Lengths come from the swing files measure/hit_files.py writes (hip-centred, y up, metres). Their joints are
  already scaled by the file's metadata.scale, so a length here is a length in that file's metres. For each
  clean hit the median over its frames is taken (a joint at [0, 0, 0] is missing), then the median over hits.
- The uncertainty of each metric is the bootstrap sd of that median over hits (resampling hits). When a file's
  scale_source is "assumed" (no height in session.yaml, so measure.body scaled every skeleton to an assumed
  torso), every length also carries ASSUMED_SCALE_SD of relative scale uncertainty and is labelled ASSUMED,
  and the torso length is the assumed one by construction, so it says nothing about the player.
- Height and hand come from session.yaml when it gives them (player_height_m, hand). Otherwise height is the
  ankle-knee-hip-shoulder-nose chain over measure.body.CHAIN_PER_HEIGHT, labelled like the lengths.
- The hand is +1 for a right-hander and -1 for a left-hander; it has no uncertainty when session.yaml gives it.

Simulated swing files (metadata.mock) give MOCK metrics. Pure functions on dicts; file reading is in io.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from measure.body import CHAIN_PER_HEIGHT
from physics.skeleton import L_ANKLE, L_EL, L_HIP, L_KNEE, L_SH, L_WR, NOSE, R_ANKLE, R_EL, R_HIP, R_KNEE, R_SH, R_WR

METRICS: tuple[str, ...] = ("height_m", "arm_m", "forearm_share", "shoulder_width_m", "torso_m", "hand")
ASSUMED_SCALE_SD = 0.10  # ASSUMED: relative sd of a skeleton's scale when no height fixed it
BOOTSTRAPS = 200
MIN_HITS = 3  # fewer clean swing files than this and the lengths are not read


class BodyError(ValueError):
    """Body metrics can't be read from these files; the message says what to change."""


@dataclass
class BodyMetrics:
    """One player's body metrics: value, sd and label of each, in METRICS order."""

    player: str
    value: dict[str, float]
    sd: dict[str, float]
    label: dict[str, str]  # MEASURED, STATED (typed into session.yaml), ASSUMED or MOCK per metric
    hits: int  # clean swing files read
    notes: list[str] = field(default_factory=list)

    def vector(self) -> np.ndarray:
        """(len(METRICS),) the values; nan where a metric could not be read."""
        return np.array([self.value.get(m, math.nan) for m in METRICS], dtype=float)


def _joints(swing: dict[str, Any]) -> np.ndarray:
    """(frames, 33, 3) with missing joints ([0, 0, 0] or not finite) as nan."""
    frames = swing.get("frames") or []
    if not frames:
        raise BodyError(f"swing {swing.get('id')!r} has no frames")
    J = np.array([f.get("joints") for f in frames], dtype=float)
    if J.ndim != 3 or J.shape[1] < 33 or J.shape[2] != 3:
        raise BodyError(f"swing {swing.get('id')!r}: joints should be (frames, 33, 3), got {J.shape}")
    J = J[:, :33].copy()
    J[(np.abs(J).sum(axis=2) == 0) | ~np.isfinite(J).all(axis=2)] = np.nan
    return J


def _dist(J: np.ndarray, a: int | np.ndarray, b: int | np.ndarray) -> np.ndarray:
    pa = J[:, a] if isinstance(a, int) else a
    pb = J[:, b] if isinstance(b, int) else b
    return np.linalg.norm(pa - pb, axis=-1)


def _nanmedian(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else math.nan


def swing_lengths(swing: dict[str, Any], hand: str = "R") -> dict[str, float]:
    """One swing file's lengths in metres (median over its frames): the hitting arm, its forearm share, the
    shoulder width, the torso and the standing chain. nan where a joint is missing in every frame."""
    J = _joints(swing)
    right = str(hand).upper().startswith("R")
    sh, el, wr = (R_SH, R_EL, R_WR) if right else (L_SH, L_EL, L_WR)
    upper, fore = _dist(J, sh, el), _dist(J, el, wr)
    hip_c, sh_c = (J[:, L_HIP] + J[:, R_HIP]) / 2.0, (J[:, L_SH] + J[:, R_SH]) / 2.0
    torso = _dist(J, sh_c, hip_c)
    both = np.stack([_dist(J, L_ANKLE, L_KNEE) + _dist(J, L_KNEE, L_HIP),
                     _dist(J, R_ANKLE, R_KNEE) + _dist(J, R_KNEE, R_HIP)])
    seen = np.isfinite(both)
    legs = np.where(seen.any(axis=0), np.where(seen, both, 0.0).sum(axis=0) / np.maximum(seen.sum(axis=0), 1), math.nan)
    chain = legs + torso + _dist(J, NOSE, sh_c)
    arm = upper + fore
    return {"arm_m": _nanmedian(arm), "forearm_share": _nanmedian(fore / arm),
            "shoulder_width_m": _nanmedian(_dist(J, L_SH, R_SH)), "torso_m": _nanmedian(torso),
            "chain_m": _nanmedian(chain)}


def _hand_sign(hand: Any) -> float | None:
    if hand is None:
        return None
    h = str(hand).strip().lower()
    if h in ("r", "right"):
        return 1.0
    if h in ("l", "left"):
        return -1.0
    raise BodyError(f"hand must be right or left, got {hand!r}")


def body_metrics(player: str, swings: list[dict[str, Any]], session_info: dict[str, Any] | None = None,
                 seed: int = 0, bootstraps: int = BOOTSTRAPS) -> BodyMetrics:
    """The player's metrics from their clean hits' swing files and their session.yaml (as a dict, or None)."""
    info = session_info or {}
    hand_yaml = _hand_sign(info.get("hand"))
    hand_files = {_hand_sign((s.get("metadata") or {}).get("hand")) for s in swings} - {None}
    if hand_yaml is None and len(hand_files) > 1:
        raise BodyError(f"player {player}: the swing files disagree on the hand ({sorted(hand_files)}) and "
                        "session.yaml gives none; add hand: right or left to session.yaml")
    hand = hand_yaml if hand_yaml is not None else (hand_files.pop() if hand_files else None)
    mock = any((s.get("metadata") or {}).get("mock") for s in swings)
    sources = {str((s.get("metadata") or {}).get("scale_source") or "unknown") for s in swings}
    scale_known = sources == {"height"}
    length_label = "MOCK" if mock else ("MEASURED" if scale_known else "ASSUMED")
    value: dict[str, float] = {}
    sd: dict[str, float] = {}
    label: dict[str, str] = {}
    notes: list[str] = []
    per_hit = [swing_lengths(s, "R" if (hand or 1.0) > 0 else "L") for s in swings]
    keys = ("arm_m", "forearm_share", "shoulder_width_m", "torso_m", "chain_m")
    if len(per_hit) < MIN_HITS:
        notes.append(f"{len(per_hit)} clean swing files (need {MIN_HITS}): no lengths read")
        table = np.full((0, len(keys)), math.nan)
    else:
        table = np.array([[h[k] for k in keys] for h in per_hit])
    rng = np.random.default_rng(seed)
    est: dict[str, tuple[float, float]] = {}
    for j, k in enumerate(keys):
        col = table[:, j][np.isfinite(table[:, j])] if table.size else np.zeros(0)
        if col.size < MIN_HITS:
            est[k] = (math.nan, math.nan)
            continue
        boot = np.median(col[rng.integers(0, col.size, size=(bootstraps, col.size))], axis=1)
        est[k] = (float(np.median(col)), float(boot.std(ddof=1)))
    for k in ("arm_m", "shoulder_width_m", "torso_m"):
        v, s = est[k]
        rel = 0.0 if scale_known else ASSUMED_SCALE_SD
        value[k], sd[k], label[k] = v, float(math.hypot(s, rel * v)) if math.isfinite(v) else math.nan, length_label
    value["forearm_share"], sd["forearm_share"] = est["forearm_share"]
    label["forearm_share"] = "MOCK" if mock else "MEASURED"  # a ratio of two lengths: the scale cancels
    if not scale_known:
        notes.append("scale_source is not 'height' in every file: lengths carry an ASSUMED scale; the torso length "
                     "is the assumed one by construction")
    h_yaml = info.get("player_height_m")
    if h_yaml is not None:
        value["height_m"], sd["height_m"] = float(h_yaml), 0.01  # ASSUMED: a stated height is good to about 1 cm
        label["height_m"] = "MOCK" if mock or info.get("mock") else "STATED"  # typed in, not code-measured
    else:
        v, s = est["chain_m"]
        value["height_m"] = v / CHAIN_PER_HEIGHT if math.isfinite(v) else math.nan
        rel = 0.0 if scale_known else ASSUMED_SCALE_SD
        sd["height_m"] = math.hypot(s / CHAIN_PER_HEIGHT, rel * value["height_m"]) if math.isfinite(v) else math.nan
        label["height_m"] = "MOCK" if mock else "ASSUMED"
        notes.append("height from the skeleton's chain over CHAIN_PER_HEIGHT (no player_height_m in session.yaml)")
    value["hand"] = math.nan if hand is None else float(hand)
    sd["hand"] = 0.0 if hand_yaml is not None else (math.nan if hand is None else 0.0)
    label["hand"] = "MOCK" if mock else ("STATED" if hand_yaml is not None else "ASSUMED")
    return BodyMetrics(player=player, value=value, sd=sd, label=label, hits=len(per_hit), notes=notes)


@dataclass(frozen=True)
class ZScaler:
    """Standardises body metrics across the players it was fitted on (the training fold only)."""

    keep: tuple[int, ...]  # the metric columns that vary across those players and are finite for all
    mean: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, M: np.ndarray) -> "ZScaler":
        """M: (players, metrics). A metric missing for any player, or the same for all, is dropped."""
        M = np.asarray(M, float)
        ok = np.isfinite(M).all(axis=0)
        sd = np.where(ok, np.nanstd(np.where(np.isfinite(M), M, 0.0), axis=0), 0.0)
        keep = tuple(int(j) for j in np.flatnonzero(ok & (sd > 1e-9)))
        return cls(keep, M[:, list(keep)].mean(axis=0) if keep else np.zeros(0),
                   sd[list(keep)] if keep else np.zeros(0))

    def z(self, M: np.ndarray) -> np.ndarray:
        """(..., 1 + kept metrics): a leading 1, then the kept metrics standardised."""
        M = np.atleast_2d(np.asarray(M, float))
        zs = (M[:, list(self.keep)] - self.mean) / self.sd if self.keep else np.zeros((len(M), 0))
        return np.concatenate([np.ones((len(M), 1)), zs], axis=1)


__all__ = ["ASSUMED_SCALE_SD", "BOOTSTRAPS", "BodyError", "BodyMetrics", "METRICS", "MIN_HITS", "ZScaler",
           "body_metrics", "swing_lengths"]
