"""Rows, columns, missing, flags and labels. Owner: aryan.

One row per delivery the picture tracked (a chain on this pitch). A delivery whose pitch the picture did not find still
has a row, with a reason in `missing` for each empty cell. Labels (rallytrack's rule, `label_for` copied from
services/rallytrack/table.py): MOCK for any synthetic session; MEASURED only for a real recording with a person's
clicks on this session's own file (at least 6 named points, no machine word in source or clicked_by), an unmoved
camera and a pitch the picture shows on both sides ("cusp"); PREDICTED for every other row, with the reason.

Times are on the phone's audio clock (the master) through the setting's clock: with sound off its d_clip is the
prior's (0, SD 30 ms), and the time SDs say so. Time SDs are not inflated; pitch_cov is COVER_K^2 (more for a pitch
not seen on both sides) times the fit and considered covariance, and pace_sd_kph is SPEED_K times its own.

Columns beyond the brief's list: t_contact_s (the bat contact instant, when one is called), release_anchor ("watch" or
"picture"), sound_used and watch_used (the setting's switches: whether the sound and the watch were allowed, not
whether one of their events was matched to this delivery), pitch_cov_track (without the camera's part), t_video_s
(the pitch instant on the video clock: the frames' own stamps), missing.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import core
from . import fit as ft
from . import pitch as pt
from . import uncert as uc

COLUMNS = (
    "delivery_id", "t_s", "pitch_x_m", "pitch_y_m", "length_m", "off_m", "sd_x_m", "sd_y_m", "batter", "pace_kph",
    "pitch_cov", "t_release_s", "t_release_sd_s", "pace_sd_kph", "t_pitch_sd_s", "speed_at_pitch_kph", "contact",
    "pitch_method", "zone_call", "label", "why_predicted", "flags",
    "t_contact_s", "release_anchor", "sound_used", "watch_used", "pitch_cov_track", "t_video_s", "missing",
)
PITCH_COLS = ("t_s", "t_video_s", "pitch_x_m", "pitch_y_m", "length_m", "off_m", "sd_x_m", "sd_y_m", "pitch_cov",
              "t_pitch_sd_s", "speed_at_pitch_kph", "pitch_method", "zone_call", "pitch_cov_track")
RELEASE_COLS = ("pace_kph", "pace_sd_kph", "t_release_s", "t_release_sd_s")
SOURCES = {
    "cusp": "the picture shows both sides of the pitch; joint flight fit on the clicked pitch map",
    "one_side+sound": "one side seen; the instant from a matched sound, the place on the seen flight's track",
    "one_side": "one side seen; the instant and place lean on the flight model",
    "sound+arc": "neither side seen near the pitch; the instant from a matched sound",
    "arc": "neither side seen near the pitch; instant and place from the flight model alone",
}


def label_for(inputs: Any, method: str | None, failed: bool) -> tuple[str, str]:
    """(label, why_predicted) by rallytrack's SPEC 3.4 rule."""
    if getattr(inputs, "label", "MOCK") == core.MOCK:
        return core.MOCK, ""
    why = []
    clicks = inputs.clicks
    words = f"{clicks.source} {clicks.clicked_by}".lower()
    if clicks.n_points < 6:
        why.append("the pitch map has fewer than 6 clicked named points")
    if any(w in words for w in core.MACHINE_WORDS):
        why.append("the pitch clicks name a machine, not a person")
    if getattr(inputs, "clicks_other_file", False):
        why.append("the pitch clicks were made on another file")
    if getattr(inputs, "camera_moved", False):
        why.append("the camera moved since the clicks")
    if method != "cusp":
        why.append("the pitch was placed by sound or by the flight model, not seen on both sides")
    if failed:
        why.append("the joint solve failed; start values")
    if why:
        return core.PREDICTED, "; ".join(why)
    return core.MEASURED, ""


def _blank(tr: Any, inputs: Any) -> dict[str, Any]:
    r: dict[str, Any] = {c: None for c in COLUMNS}
    r.update(delivery_id=f"{inputs.name}-{tr.k}", batter=inputs.batter, missing={}, flags=list(tr.flags))
    return r


def row_unsolved(tr: Any, inputs: Any, sw: Any, reason: str | None = None) -> dict[str, Any]:
    r = _blank(tr, inputs)
    why = reason or ("no pitch found on the tracked flight" if tr.start is None else "the joint solve failed")
    for c in PITCH_COLS + RELEASE_COLS:
        r["missing"][c] = why
    r["contact"] = tr.contact_pic
    r["sound_used"], r["watch_used"] = bool(sw.sound), bool(sw.watch)
    lab, w = label_for(inputs, None, True)
    r["label"], r["why_predicted"] = lab, w
    return r


def row_solved(sv: ft.Solved, tr: Any, pri: dict[str, Any], inputs: Any, sw: Any, clock: Any, Sc: np.ndarray,
               sport: Any) -> dict[str, Any]:
    r = _blank(tr, inputs)
    th = sv.th
    # the pitch method from the samples left after the solve's drop
    method = ft.method_of(sv.t_in, sv.t_out, float(th[2]), pri.get("sound_tb") is not None)
    cov = uc.inflate(sv.P_total[0:2, 0:2], method)
    cov_tr = uc.inflate(sv.P_track[0:2, 0:2], method)
    x, y = float(th[0]), float(th[1])
    sdx, sdy = math.sqrt(max(cov[0, 0], 0.0)), math.sqrt(max(cov[1, 1], 0.0))
    e_tb, e_tr, e_d = np.zeros(ft.NP), np.zeros(ft.NP), np.zeros(15)
    e_tb[2], e_tr[13], e_d[11] = 1.0, 1.0, 1.0
    r.update(
        t_s=float(th[2]) + clock.d_clip, t_video_s=float(th[2]), pitch_x_m=x, pitch_y_m=y, length_m=y,
        off_m=float(pt.off_m(x, inputs.batter)),
        sd_x_m=sdx, sd_y_m=sdy, pace_kph=3.6 * sv.speed_mps, pitch_cov=cov.tolist(),
        t_release_s=float(th[13]) + clock.d_clip, t_release_sd_s=math.sqrt(max(sv.var(e_tr, e_d), 0.0)),
        pace_sd_kph=3.6 * uc.SPEED_K * math.sqrt(max(sv.speed_var_total, 0.0)),
        t_pitch_sd_s=math.sqrt(max(sv.var(e_tb, e_d), 0.0)), speed_at_pitch_kph=3.6 * sv.speed_at_pitch_mps,
        pitch_method=method, zone_call=uc.zone_call(y, sdy), pitch_cov_track=cov_tr.tolist(),
        release_anchor="watch" if pri.get("watch_tr") is not None else "picture",
        sound_used=bool(sw.sound), watch_used=bool(sw.watch))
    # the contact
    contact = tr.contact_pic
    t_c = None
    if pri.get("bat_sound") is not None:
        contact = "bat"
        t_c = float(pri["bat_sound"])
    elif contact == "bat" and tr.t_contact_stamp is not None:
        t_c = tr.t_contact_stamp + clock.t_ro * tr.row_contact + clock.d_clip
    r["contact"], r["t_contact_s"] = contact, t_c
    if not pt.on_pitch(x, y):
        r["flags"].append("pitched_off_the_pitch")
    r["flags"] += sv.flags + list(pri.get("flags", []))
    if sv.dropped:
        r["flags"].append(f"dropped_{sv.dropped}_samples")
    if not sw.sound:
        r["flags"].append("sound_off: times carry the clock prior's 30 ms")
    lab, why = label_for(inputs, method, "solve_failed" in sv.flags)
    r["label"], r["why_predicted"] = lab, why
    return r

