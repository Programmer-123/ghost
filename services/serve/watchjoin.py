"""The watch on the video's clock, and the watch's numbers at each serve's impact. Owner: aryan.

The clock line (watch seconds = offset + (1 + drift) x video seconds) comes from the repo's own sync code, never a
new one:

- `--sync sync.json`: the file `python -m sync.run <clip> <watch export>` writes (claps and racket sounds heard by
  the phone matched to the watch's knocks), rebuilt with measure.watch.clock_fit_from_sync. Best: do two sharp
  claps with the watch hand at the start and at the end of the session, in view of the camera.
- otherwise, the serves' clicked contact frames matched to the watch's racket knocks with sync.clocks.fit_clocks
  (the same coarse match and robust line), searching the whole recording. It needs at least 3 contact frames.

Video seconds are frame / fps; the clip's sound and frames are taken to start together (ASSUMED, within a frame on
an iPhone). Each serve's impact is the watch knock (sync.watch.watch_events, kind "swing": a knock with the forearm
turning fast) nearest the contact frame mapped onto the watch clock, within KNOCK_TOL_S. Then:

- peak_arm_speed_dps: the fastest turn of the wrist, any axis, from 150 ms before the impact to 100 ms after, as
  measure.watch and wrist.metrics read it. At about 100 samples a second a short peak can fall between samples,
  so it is a lower bound.
- shock_g: the largest |acceleration| (gravity removed) within 30 ms of the impact, in g. Coarse (see
  labels.SHOCK_NOTE); flagged when the sensor saturated (wrist.impact.clip_levels).
- impact_video_s: the knock's time on the video clock, used for toss_to_impact_s.

A serve whose window touches a gap in the recording gets none of them, with the reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from serve.errors import BadInputError, NotEnoughDataError

KNOCK_TOL_S = 0.10  # a knock this close to the mapped contact frame is that serve's impact
KNOCK_TOL_NO_CONTACT_S = 0.35  # with only a bounce-based guess of the contact time
SPEED_WINDOW_S = (0.15, 0.10)
SHOCK_WINDOW_S = 0.03
MIN_CONTACTS_FOR_FIT = 3


@dataclass
class WatchJoin:
    rec: Any  # wrist.load.Recording
    fit: Any  # sync.clocks.ClockFit, watch seconds from video seconds
    basis: str
    knocks: list[Any] = field(default_factory=list)  # sync.watch.WatchEvent, kind "swing"
    fit_report: dict[str, Any] = field(default_factory=dict)

    def unc_ms(self, video_s: float) -> float:
        from sync.interp import time_unc_s

        return float(np.asarray(time_unc_s(self.fit, video_s)).ravel()[0]) * 1000.0


def knocks_of(rec: Any) -> list[Any]:
    from sync.watch import watch_events

    return watch_events(rec, kinds=("swing",))


def join_from_sync(rec: Any, sync: dict[str, Any]) -> WatchJoin:
    """The clock line from a sync.run result (claps and impact sounds)."""
    from measure.watch import clock_fit_from_sync

    if not isinstance(sync, dict):
        raise BadInputError("the sync file is not a sync.run result (it should be a JSON object): run python -m "
                            "sync.run <clip> <watch export> --json sync.json")
    try:
        fit = clock_fit_from_sync(sync)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise BadInputError(f"the sync file is not a sync.run result ({exc}): run python -m sync.run <clip> "
                            "<watch export> --json sync.json") from exc
    return WatchJoin(rec=rec, fit=fit, basis="sync.json from python -m sync.run (claps and impact sounds)",
                     knocks=knocks_of(rec), fit_report={"n_pairs": int(fit.n), "sigma_ms": float(fit.sigma_s) * 1e3})


def join_from_contacts(rec: Any, contact_video_s: list[float]) -> WatchJoin:
    """The clock line from the clicked contact frames matched to the watch's racket knocks."""
    from sync.clocks import SyncFitError, fit_clocks

    knocks = knocks_of(rec)
    if len(contact_video_s) < MIN_CONTACTS_FOR_FIT:
        raise NotEnoughDataError(f"only {len(contact_video_s)} contact frames are clicked: click at least "
                                 f"{MIN_CONTACTS_FOR_FIT} (key c), or give --sync sync.json")
    if len(knocks) < MIN_CONTACTS_FOR_FIT:
        raise NotEnoughDataError(f"the watch export shows only {len(knocks)} racket knocks: is it the right export?")
    try:
        res = fit_clocks(contact_video_s, [k.t for k in knocks], guess=0.0, window=None)
    except SyncFitError as exc:
        raise NotEnoughDataError(f"the contact frames do not line up with the watch's knocks ({exc}): give --sync "
                                 "sync.json from python -m sync.run") from exc
    fit = res["fit"]
    return WatchJoin(rec=rec, fit=fit, basis="clicked contact frames matched to the watch's racket knocks "
                     "(sync.clocks.fit_clocks)", knocks=knocks,
                     fit_report={"n_pairs": int(fit.n), "rms_ms": res["rms_ms"], "worst_ms": res["worst_ms"],
                                 "ambiguous": bool(res["coarse"].get("ambiguous", False)),
                                 "dropped": len(res["dropped"])})


def numbers(join: WatchJoin, contact_video_s: float | None, guess_video_s: float | None) -> tuple[dict, dict]:
    """(values, reasons) of the watch columns for one serve. contact_video_s is the clicked contact frame's
    time; guess_video_s a rougher guess (from the bounce) used only when there is no click."""
    from wrist.impact import G, clip_levels

    names = ("peak_arm_speed_dps", "shock_g", "impact_video_s")
    vals: dict[str, Any] = {k: None for k in names}
    why: dict[str, str] = {}
    t_v = contact_video_s if contact_video_s is not None else guess_video_s
    if t_v is None:
        return vals, {k: "no contact frame and no bounce to place the serve on the watch clock" for k in names}
    tol = KNOCK_TOL_S if contact_video_s is not None else KNOCK_TOL_NO_CONTACT_S
    t_w = float(join.fit.to_watch(t_v))
    rec = join.rec
    near = [k for k in join.knocks if abs(k.t - t_w) <= tol]
    if near:
        knock = min(near, key=lambda k: abs(k.t - t_w))
        t_i = float(knock.t_peak)
        vals["impact_video_s"] = float(join.fit.to_phone(knock.t))
    else:
        knock = None
        why["impact_video_s"] = f"no racket knock on the watch within {tol * 1000:.0f} ms of the contact"
        why["shock_g"] = why["impact_video_s"]
        if contact_video_s is None:
            why["peak_arm_speed_dps"] = "no contact frame clicked and no knock found"
            return vals, why
        t_i = t_w
    a, b = t_i - SPEED_WINDOW_S[0], t_i + SPEED_WINDOW_S[1]
    gap = rec.gap_overlapping(a, b)
    if gap is not None or a < rec.t[0] or b > rec.t[-1]:
        msg = "the serve falls in a gap in the watch recording" if gap else "the serve is outside the watch recording"
        return {k: None for k in names}, {k: msg for k in names}
    sel = (rec.t >= a) & (rec.t <= b)
    vals["peak_arm_speed_dps"] = float(np.degrees(np.linalg.norm(rec.gyro[sel], axis=1)).max())
    if knock is not None:
        s = (rec.t >= t_i - SHOCK_WINDOW_S) & (rec.t <= t_i + SHOCK_WINDOW_S)
        vals["shock_g"] = float(np.linalg.norm(rec.acc[s], axis=1).max() / G)
        levels = clip_levels(rec)
        if np.isfinite(levels).any() and (np.abs(rec.acc[s]) >= 0.995 * levels).any():
            why["shock_g_flag"] = "the accelerometer saturated: shock_g is only a floor"
    return vals, why
