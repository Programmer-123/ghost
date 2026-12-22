"""Scores, ranges from resampling whole channels, and the frozen pass bars. Owner: aryan."""

from __future__ import annotations

import numpy as np

BARS = {"Y1_top1": 0.60, "Y1_over_common": 0.15, "Y2_gain": 0.05, "Y3_auc": 0.65, "Y3_gain": 0.03, "Y4_rows": 200,
        "Y4_auc": 0.65, "Y5_right": 0.80, "Y6_hit": 0.15, "K1_body": 0.01, "K1_fault": 0.01}


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Chance that a random fault scores above a random fix. Ties count half."""
    pos, neg = int(y.sum()), int((1 - y).sum())
    if not pos or not neg:
        return float("nan")
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    mid = np.cumsum(cnt) - (cnt - 1) / 2.0
    return float((mid[inv][y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


class Resample:
    """The same resampled channels for every comparison, so two models are always compared on the same rows."""

    def __init__(self, groups: np.ndarray, times: int = 1000, seed: int = 11):
        self.members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
        rng = np.random.default_rng(seed)
        n = len(self.members)
        self.draws = [rng.integers(0, n, n) for _ in range(times)]

    def range(self, stat) -> list[float]:
        vals = [stat(np.concatenate([self.members[i] for i in d])) for d in self.draws]
        vals = [v for v in vals if np.isfinite(v)]
        return [round(float(v), 4) for v in np.percentile(vals, (2.5, 97.5))] if vals else [float("nan")] * 2


def tenth_right(score: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """Of the tenth of clips most strongly called a fault, the share that are one."""
    n = max(1, len(y) // 10)
    top = np.argsort(-score, kind="stable")[:n]
    return float(y[top].mean()), n


def ten_cues(gain: np.ndarray, rows: list[int], place: np.ndarray, group: np.ndarray, seed: int = 5,
             k: int = 10) -> np.ndarray:
    """Chance that each row's own cue comes first among k cues for the same sport and stroke.

    gain[i, j] says how much row i's movement speaks for cue type j; `place` holds each row's sport-and-stroke code
    and each row's cue type is gain's column index given by `rows`. The other cues come from other channels in the
    same test fold. Ties are shared equally, so a method that ignores the movement scores exactly 1 / k.
    Rows with fewer than k - 1 other cues to choose from are NaN.
    """
    rng, out = np.random.default_rng(seed), np.full(len(rows), np.nan)
    kind = np.asarray(rows)
    for i in range(len(kind)):
        others = np.flatnonzero((place == place[i]) & (group != group[i]))
        if len(others) < k - 1:
            continue
        pick = rng.choice(others, k - 1, replace=False)
        g = gain[i, np.r_[kind[i], kind[pick]]]
        out[i] = (g[0] >= g.max() - 1e-12) / max(1, int((g >= g.max() - 1e-12).sum()))
    return out


def verdict(s: dict) -> dict:
    """The frozen bars, applied to the pick's scores. None means too few rows to tell."""
    b = BARS
    out = {
        "Y1": s["sport"]["top1"] >= b["Y1_top1"] and s["sport"]["top1"] - s["sport"]["common"] >= b["Y1_over_common"],
        "Y2": s["body"]["gain"] >= b["Y2_gain"] and s["body"]["gain_range"][0] > 0,
        "Y2b": s["body_playing"]["gain"] > 0 and s["body_playing"]["gain_range"][0] > 0,
        "Y3": s["fault"]["auc"] >= b["Y3_auc"] and s["fault"]["gain"] >= b["Y3_gain"]
        and s["fault"]["gain_range"][0] > 0,
        "Y4": None if s["fault_learners"]["rows"] < b["Y4_rows"] else s["fault_learners"]["auc"] >= b["Y4_auc"],
        "Y5": s["fault"]["surest_tenth_right"] >= b["Y5_right"],
        "Y6": None if s["ten_cues"]["hit"] is None
        else s["ten_cues"]["hit"] >= b["Y6_hit"] and s["ten_cues"]["range"][0] > 0.10,
        "network_needed_body": s["k1"]["body"]["gain"] >= b["K1_body"] and s["k1"]["body"]["range"][0] > 0,
        "network_needed_fault": s["k1"]["fault"]["gain"] >= b["K1_fault"] and s["k1"]["fault"]["range"][0] > 0,
    }
    out = {k: None if v is None else bool(v) for k, v in out.items()}
    speak = bool(out["Y3"] and out["Y4"] and out["Y5"])
    order = bool(out["Y2"] and out["Y2b"] and out["Y6"])
    out["may_speak_to_a_player"], out["may_order_checks"] = speak, order
    out["words"] = ("good enough to speak to a player" if speak else "good enough to order what gets checked first"
                    if order else "not good enough to help a player yet")
    return out
