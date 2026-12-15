"""One session end to end: camera, candidates, chains, the pitch, the four settings, rows. Owner: aryan.

`analyse(inputs, settings)` is the estimator: it reads `Inputs` only (never `Truth`). The candidates, pieces, chains,
each delivery's samples and its picture-only solve are made once and shared by every setting (BARS.md: the four
settings share one set of candidates). Per setting only the clock, the sound and watch priors and the joint solve
change. `main_run` is the command line's `run`: `--mock` (a MOCK session) or a real session read through io.py.

Per delivery (a chain whose lowest point maps on or near this pitch):
1. The pitch: of the junctions between the chain's pieces, the earliest whose bounce start (rallytrack's trick: a
   touch-down instant scanned, two arcs fitted) obeys the bounce rules below; else one scan over the whole chain.
2. The samples: before the pitch, every chain sample; after it, the next piece's samples up to POST_S.
3. The picture's contact: the track after the pitch kinks again (a next piece that is not the same flight) with the
   ball in the bat zone: bat; the same flight goes on past the stumps: none; else unknown (sound may say bat).
4. The joint solve (fit.py) with no priors from sound or watch and the clock's prior numbers: the picture solve. It is
   the "both off" setting, the warm start of the others, and its release instant is what a watch peak must match.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import camera as cm
from . import core
from . import detect as dt
from . import events as evm
from . import fit as ft
from . import link as lk
from . import pitch as pt
from . import table as tb
from . import uncert as uc
from .sport import CRICKET, Sport, Surface

ACCEPT_X_M = 2.2  # a chain is this pitch's ball when its lowest point maps within these (the next net is 3.05 m off)
ACCEPT_Y_M = (-3.0, 22.5)
PITCH_X_M = 2.2  # a pitch start must land within these
PITCH_Y_M = (-1.0, 21.0)
POST_S = 0.35  # samples after the pitch used in the solve
VZ_IN_MAX = -1.0  # m/s: the ball falls onto the pitch at least this fast
VZ_OUT_MIN = 0.5  # ... and rises off it at least this fast
VY_IN_MAX = -5.0  # ... moving towards the batter
KEEP_MAX = 1.05  # a pitch never speeds the ball up along the pitch
KEEP_MIN = 0.3
E_RANGE = (0.15, 1.0)
TURN_MAX_DEG = 20.0
START_RMS_PX = 3.0
SCAN_EDGE_S = 0.04
CONTACT_T_SD_S = 0.008  # the picture's contact instant (two tracks' closest time; dev seeds: about 7 ms)
SAME_TOL_PX = 4.0  # a later piece lies on the post-pitch flight within this (plus the flight's growing error)
SAME_ACC_ERR = 3.0
BAT_MARGIN_M = 0.4
ONE_SIDE_N = 5  # a pitch seen on one side needs this many samples on it (rallytrack's) ...
ONE_SIDE_ARC_S = 0.25  # ... from this long before the gap (rallytrack's)
EXT_S = 0.45  # a chain is extended this far each way with every candidate, the dropped ones too (set on dev seeds)
SOUND_GATE_K = 4.0  # a pitch sound further than this many SDs from the picture's own pitch instant is not used


@dataclass
class Track:
    """One delivery's picture side, shared by every setting."""

    k: int
    idx_in: np.ndarray
    idx_out: np.ndarray
    start: ft.Start | None
    row_pitch: float = 0.0
    dist_pitch: float = 0.0
    contact_pic: str = "unknown"
    t_contact_stamp: float | None = None  # stamp clock (no d_clip, no row term)
    row_contact: float = 0.0
    dist_contact: float = 0.0
    bat_window: tuple[float, float] | None = None  # stamp clock: the post-pitch flight in the bat zone
    pic: ft.Solved | None = None
    flags: list[str] = field(default_factory=list)


@dataclass
class Shared:
    pm: cm.PitchMap
    stamps: np.ndarray
    t_prior: np.ndarray
    row: np.ndarray
    uv: np.ndarray
    sd: np.ndarray
    keep: np.ndarray
    tracks: list[Track]
    prior: evm.Clock
    fdt: float
    counts: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0


def _row_of(cam: cm.Camera, X: np.ndarray, H: int) -> float:
    uv = cam.project(np.atleast_2d(X))[0]
    return float(uv[1] / H - 0.5) if np.all(np.isfinite(uv)) else 0.0


def extend(ch: lk.Chain, f: np.ndarray, u: np.ndarray, v: np.ndarray, stamps: np.ndarray, ppm: np.ndarray
           ) -> lk.Chain:
    """The chain with pieces made from every candidate (the drop rule's too) within EXT_S of its ends, joined where
    their extensions meet (link.meet). The drop rule (one ball width round a player box) hides the ball in front of
    the batter, where a full ball pitches; a candidate in a box is only used when it continues this ball's track."""
    have = set(np.concatenate([p.idx for p in ch.pieces]).tolist())
    ts = stamps[f]
    out = list(ch.pieces)
    for forward in (True, False):
        edge = out[-1].t1 if forward else out[0].t0
        lo, hi = (edge - 0.05, edge + EXT_S) if forward else (edge - EXT_S, edge + 0.05)
        sel = np.flatnonzero((ts >= lo) & (ts <= hi))
        sel = np.array([q for q in sel if q not in have], int)
        if len(sel) < 3:
            continue
        ps = lk.pieces(f[sel], u[sel], v[sel], stamps, ppm[sel])
        for p in ps:
            p.idx = sel[p.idx]
        ps.sort(key=lambda P: P.t0, reverse=not forward)
        for p in ps:
            if forward and p.t0 >= out[-1].t1 - 1e-9 and lk.meet(out[-1], p)[0]:
                out.append(p)
            elif not forward and p.t1 <= out[0].t0 + 1e-9 and lk.meet(p, out[0])[0]:
                out.insert(0, p)
    return lk.Chain(out, int(sum(len(p) for p in out)), dict(ch.dropped))


def _is_ours(cam: cm.Camera, chain: lk.Chain, r: float) -> bool:
    for p in chain.pieces:
        k = int(np.argmax(p.uv[:, 1]))
        X = cam.on_plane(p.uv[k:k + 1], r)
        if np.all(np.isfinite(X)) and abs(X[0, 0]) <= ACCEPT_X_M and ACCEPT_Y_M[0] <= X[0, 1] <= ACCEPT_Y_M[1]:
            return True
    return False


def is_pitch(s: ft.Start | None, sport: Sport) -> bool:
    """The bounce rules for a delivery's pitch (ASSUMED, set before any validate run)."""
    if s is None or s.n_in < 2 or s.n_out < 2 or s.n_in + s.n_out < 6:
        return False
    vi, vo = s.vin, s.vout
    if not (vi[2] <= VZ_IN_MAX and vo[2] >= VZ_OUT_MIN and vi[1] <= VY_IN_MAX):
        return False
    e = vo[2] / -vi[2]
    ni, no = float(np.hypot(*vi[:2])), float(np.hypot(*vo[:2]))
    if not (E_RANGE[0] <= e <= E_RANGE[1]) or not (KEEP_MIN <= no / ni <= KEEP_MAX):
        return False
    if float(vi[:2] @ vo[:2]) < math.cos(math.radians(TURN_MAX_DEG)) * ni * no:
        return False
    if float(np.linalg.norm(vi)) > sport.top_speed_mps:
        return False
    if abs(float(s.bxy[0])) > PITCH_X_M or not (PITCH_Y_M[0] <= float(s.bxy[1]) <= PITCH_Y_M[1]):
        return False
    return s.rms_px <= START_RMS_PX


def is_pitch_one_side(s: ft.Start | None, sport: Sport) -> bool:
    """A pitch seen on the incoming side only (the ball lost in front of the batter, or behind him): at least
    ONE_SIDE_N samples before it and none after, falling onto this pitch, the arc good to START_RMS_PX."""
    if s is None or s.n_in < ONE_SIDE_N or s.n_out != 0:
        return False
    vi = s.vin
    if not (vi[2] <= VZ_IN_MAX and vi[1] <= VY_IN_MAX) or float(np.linalg.norm(vi)) > sport.top_speed_mps:
        return False
    if abs(float(s.bxy[0])) > PITCH_X_M or not (PITCH_Y_M[0] <= float(s.bxy[1]) <= PITCH_Y_M[1]):
        return False
    return s.rms_px <= START_RMS_PX


def _closest_time(a_t, a_uv, b_t, b_uv, lo: float, hi: float) -> float:
    ts = np.linspace(lo, hi, max(3, int((hi - lo) / 0.001) + 1))
    na, nb = min(5, len(a_t)), min(5, len(b_t))
    pa = lk._quad(a_t[-na:], a_uv[-na:], ts)
    pb = lk._quad(b_t[:nb], b_uv[:nb], ts)
    return float(ts[int(np.argmin(np.hypot(*(pa - pb).T)))])


def _on_flight(cam: cm.Camera, s: ft.Start, t: np.ndarray, uv: np.ndarray, sport: Sport, surf: Surface) -> bool:
    X = ft.start_flight(s, t, "out", sport, surf)
    P = cam.project(X)
    if not np.all(np.isfinite(P)):
        return False
    d = np.hypot(*(P - uv).T)
    ppm = cam.f / np.maximum(cam.depth(X), 1.0)
    tol = SAME_TOL_PX + 0.5 * SAME_ACC_ERR * (t - s.tb) ** 2 * ppm
    return bool(np.median(d / tol) <= 1.0)


def _track(k: int, chain: lk.Chain, t_s: np.ndarray, row: np.ndarray, uv: np.ndarray, sd: np.ndarray,
           cam: cm.Camera, sport: Sport, surf: Surface, fdt: float, H: int) -> Track:
    segs = [p.idx for p in chain.pieces]
    best: tuple[int, ft.Start] | None = None
    for j in range(len(segs) - 1):
        a, b = segs[j], segs[j + 1]
        ab = np.r_[a, b]
        st = ft.start_bounce(cam, t_s[ab], uv[ab], sd[ab], float(t_s[a].max()) - 1.5 * fdt,
                             float(t_s[b].min()) + 0.5 * fdt, fdt, sport, surf)
        if is_pitch(st, sport):
            best = (j, st)
            break
    flags: list[str] = []
    allidx = np.concatenate(segs)
    allidx = allidx[np.argsort(t_s[allidx], kind="stable")]
    if best is None:
        lo, hi = float(t_s[allidx].min()) + SCAN_EDGE_S, float(t_s[allidx].max()) - SCAN_EDGE_S
        st = ft.start_bounce(cam, t_s[allidx], uv[allidx], sd[allidx], lo, hi, fdt, sport, surf) if hi > lo else None
        if is_pitch(st, sport):
            after = allidx[t_s[allidx] > st.tb]
            jb = next((j for j, s in enumerate(segs) if len(after) and after[0] in set(s.tolist())), len(segs) - 1)
            flags.append("pitch_inside_piece")
            best = (jb - 1, st)
    if best is None:
        # seen on the incoming side only: the pitch half a frame after a piece's last sample (rallytrack's one-side
        # rule); the joint solve then moves it along the flight
        for j in range(len(segs)):
            upto = np.concatenate(segs[:j + 1])
            t0 = float(t_s[segs[j]].max()) + 0.5 * fdt
            st = ft.start_bounce(cam, t_s[upto], uv[upto], sd[upto], t0, t0, fdt, sport, surf, arc_s=ONE_SIDE_ARC_S)
            if is_pitch_one_side(st, sport):
                flags.append("pitch_seen_one_side")
                tr = Track(k, upto[np.argsort(t_s[upto], kind="stable")], np.zeros(0, int), st, flags=flags)
                X = np.array([st.bxy[0], st.bxy[1], sport.radius_m])
                tr.row_pitch = _row_of(cam, X, H)
                tr.dist_pitch = float(np.linalg.norm(X - cam.C))
                return tr
        return Track(k, allidx, np.zeros(0, int), None, flags=["no_pitch_found"])
    j, st = best
    idx_in = allidx[t_s[allidx] < st.tb]
    b = segs[j + 1] if j + 1 < len(segs) else np.zeros(0, int)
    b = b[(t_s[b] > st.tb) & (t_s[b] <= st.tb + POST_S)]
    tr = Track(k, idx_in, b, st)
    r = sport.radius_m
    X = np.array([st.bxy[0], st.bxy[1], r])
    tr.row_pitch = _row_of(cam, X, H)
    tr.dist_pitch = float(np.linalg.norm(X - cam.C))
    # the bat zone: when the post-pitch start flight is between the bat lengths
    ts = st.tb + np.arange(0.0, 0.8, 0.002)
    Xo = ft.start_flight(st, ts, "out", sport, surf)
    inz = (Xo[:, 1] <= evm.BAT_Y_M[1]) & (Xo[:, 1] >= evm.BAT_Y_M[0])
    if inz.any():
        tr.bat_window = (float(ts[inz].min()), float(ts[inz].max()))
    # the picture's contact
    full_b = segs[j + 1] if j + 1 < len(segs) else np.zeros(0, int)
    if len(full_b):
        t_end = float(t_s[full_b].max())
        y_end = float(ft.start_flight(st, np.array([t_end]), "out", sport, surf)[0, 1])
        nxt = segs[j + 2] if j + 2 < len(segs) else None
        if nxt is not None and float(t_s[nxt].min()) - t_end <= 0.5:
            near = nxt[np.argsort(t_s[nxt])[:8]]
            if _on_flight(cam, st, t_s[near], uv[near], sport, surf):
                y_n = float(ft.start_flight(st, np.array([float(t_s[near].max())]), "out", sport, surf)[0, 1])
                tr.contact_pic = "none" if y_n < evm.BAT_Y_M[0] else "unknown"
            else:
                tc = _closest_time(t_s[full_b], uv[full_b], t_s[nxt], uv[nxt], t_end, float(t_s[nxt].min()))
                Xc = ft.start_flight(st, np.array([tc]), "out", sport, surf)[0]
                if evm.BAT_Y_M[0] - BAT_MARGIN_M <= Xc[1] <= evm.BAT_Y_M[1] + BAT_MARGIN_M:
                    tr.contact_pic = "bat"
                    tr.row_contact = _row_of(cam, Xc, H)
                    tr.dist_contact = float(np.linalg.norm(Xc - cam.C))
                    tr.t_contact_stamp = tc  # prior clock here; the row term comes out in shared()
        elif y_end < evm.BAT_Y_M[0]:
            tr.contact_pic = "none"
    else:
        flags.append("nothing_after_pitch")
    tr.flags = flags
    return tr


def shared(inputs: Any, sport: Sport = CRICKET, surf: Surface | None = None, pm: cm.PitchMap | None = None) -> Shared:
    t0 = time.perf_counter()
    surf = surf or sport.surface()
    if pm is None:
        pm = cm.solve(inputs.clicks, inputs.hfov_deg)
    cam = pm.cam
    W, H = inputs.size
    c = inputs.cand
    bx = inputs.boxes
    keep, dropped = dt.drop_rule(cam, c["f"], c["u"], c["v"], bx["f"], bx["rect"])
    stamps = np.asarray(inputs.stamps, float)
    fdt = float(np.median(np.diff(stamps)))
    prior = evm.clock_prior(1.0 / inputs.render_fps, inputs.temp_c)
    uv = np.column_stack([c["u"], c["v"]])
    sd = dt.blob_sd(c["area"], c["length"])
    row = c["v"] / H - 0.5
    t_prior = stamps[c["f"]] + prior.t_ro * row
    kk = np.flatnonzero(keep)
    ppm = dt.px_per_m(cam)(c["u"][kk], c["v"][kk])
    ps = lk.pieces(c["f"][kk], c["u"][kk], c["v"][kk], stamps, ppm)
    for p in ps:
        p.idx = kk[p.idx]
    ppm_all = dt.px_per_m(cam)(c["u"], c["v"])

    def ext(ch: lk.Chain) -> lk.Chain:
        return extend(ch, c["f"], c["u"], c["v"], stamps, ppm_all)

    ours, chain_drop = lk.chains(ps, accept=lambda ch: _is_ours(cam, ext(ch), sport.radius_m))
    ours = [ext(ch) for ch in ours]
    tracks = []
    for k, ch in enumerate(ours):
        tracks.append(_track(k, ch, t_prior, row, uv, sd, cam, sport, surf, fdt, H))
    # contact instants from the prior clock back to the stamp clock (the row term out)
    for tr in tracks:
        if tr.contact_pic == "bat" and tr.t_contact_stamp is not None:
            tr.t_contact_stamp = tr.t_contact_stamp - prior.t_ro * tr.row_contact
        if tr.bat_window is not None:
            tr.bat_window = (tr.bat_window[0] - prior.t_ro * tr.row_pitch, tr.bat_window[1] - prior.t_ro * tr.row_pitch)
    counts = {"candidates": int(len(c["f"])), "dropped_by_rule": dropped, "pieces": len(ps), "chains": len(ours),
              "chain_drop": chain_drop, "no_pitch": sum(1 for t in tracks if t.start is None)}
    sh = Shared(pm, stamps, t_prior, row, uv, sd, keep, tracks, prior, fdt, counts)
    cand_stamp = stamps[c["f"]]
    for tr in tracks:
        if tr.start is None:
            continue
        model = _model(tr, sh, cand_stamp, prior, sport, surf, evm.Switches(False, False), None, None)
        th0 = _theta0(tr, sh, sport, surf)
        try:
            tr.pic = ft.solve(model, th0, _sigma_c(sh, prior, 0.0, sport, surf))
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:  # a broken solve is a flagged row
            tr.flags.append(f"picture_solve_failed: {type(exc).__name__}")
    sh.seconds = time.perf_counter() - t0
    return sh


def _theta0(tr: Track, sh: Shared, sport: Sport, surf: Surface) -> np.ndarray:
    st = tr.start
    first = float(sh.t_prior[tr.idx_in].min()) if len(tr.idx_in) else st.tb - 0.3
    vy = min(float(st.vin[1]), -5.0)
    tr0 = st.tb - (pt.RELEASE_Y_M - float(st.bxy[1])) / -vy
    tr0 = min(tr0, first - 0.005)
    return ft.start_theta(st, tr0)


def _samples(idx: np.ndarray, sh: Shared, cand_stamp: np.ndarray) -> ft.Samples:
    return ft.Samples(cand_stamp[idx], sh.row[idx], sh.uv[idx], sh.sd[idx], idx)


def _sigma_c(sh: Shared, clock: evm.Clock, tie_sd: float, sport: Sport, surf: Surface) -> np.ndarray:
    return uc.sigma_c(sh.pm.cov, sport.k_drag, sport.cd_sd / sport.cd, surf.tc_sd_s, clock.cov, tie_sd)


def _model(tr: Track, sh: Shared, cand_stamp: np.ndarray, clock: evm.Clock, sport: Sport, surf: Surface,
           sw: evm.Switches, watch_tr: tuple[float, float] | None, sound_tb: tuple[float, float] | None
           ) -> ft.DeliveryModel:
    fx = ft.Fixed(cam=sh.pm.cam, t_ro=clock.t_ro, kd=sport.k_drag, kl=sport.k_lift, tc=surf.tc_s, r=sport.radius_m,
                  surf=surf, lift_sd=(sport.lift_sd_vertical, sport.lift_sd_lateral))
    pri = ft.Priors(watch_tr=watch_tr, sound_tb=sound_tb, sound_dist_m=tr.dist_pitch)
    return ft.DeliveryModel(_samples(tr.idx_in, sh, cand_stamp), _samples(tr.idx_out, sh, cand_stamp), fx, pri)


# ---- one setting's clock and priors ------------------------------------------------------------------------------

def setting_priors(inputs: Any, sh: Shared, sw: evm.Switches) -> tuple[evm.Clock, dict[int, dict[str, Any]],
                                                                       dict[str, Any]]:
    """The clock, and per track: the sound prior on the pitch instant, the watch prior on the release instant, the
    bat sound (all on the video clock), for one setting."""
    prior = sh.prior
    clock = prior
    diag: dict[str, Any] = {"setting": sw.name}
    on_t = np.asarray(inputs.onsets["t"], float) if sw.sound else np.zeros(0)
    on_sd = np.asarray(inputs.onsets["unc"], float) if sw.sound else np.zeros(0)
    pic: list[dict[str, Any]] = []
    for tr in sh.tracks:
        if tr.pic is None:
            continue
        tb_stamp = float(tr.pic.th[2]) - prior.t_ro * tr.row_pitch
        pic.append({"track": tr.k, "kind": "pitch", "t_vid": tb_stamp + evm.PITCH_DELAY_S, "row": tr.row_pitch,
                    "dist": tr.dist_pitch, "pic_sd": math.hypot(evm.CUSP_T_SD_S, evm.PITCH_DELAY_SD_S)})
        if tr.contact_pic == "bat" and tr.t_contact_stamp is not None:
            pic.append({"track": tr.k, "kind": "bat", "t_vid": tr.t_contact_stamp, "row": tr.row_contact,
                        "dist": tr.dist_contact, "pic_sd": CONTACT_T_SD_S})
    aligned = False
    if sw.sound and len(on_t) and pic:
        arr = np.array([p["t_vid"] + prior.t_ro * p["row"] + p["dist"] * prior.invc for p in pic])
        sds = np.array([math.hypot(p["pic_sd"], 0.0008) for p in pic])
        d0, n_sup = evm.vote_offset(on_t, arr, sds, [p["kind"] for p in pic])
        diag["d_coarse"], diag["coarse_support"] = d0, n_sup
        if d0 is not None:
            cov = prior.cov.copy()
            cov[0, 0] = 0.003 ** 2
            clock = evm.Clock(d0, prior.t_ro, prior.invc, cov, 0, "coarse")
            aligned = True
    if sw.sound and not aligned:
        diag["sound_not_aligned"] = True
    out: dict[int, dict[str, Any]] = {tr.k: {} for tr in sh.tracks}
    duals: list[dict[str, Any]] = []
    matched: dict[int, int] = {}
    if aligned:
        matched = evm.match_onsets(on_t, on_sd, pic, clock)
        for k, j in matched.items():
            p = pic[k]
            duals.append({"obs": float(on_t[j]), "t_vid": p["t_vid"], "row": p["row"], "dist": p["dist"],
                          "sd": math.hypot(float(on_sd[j]), p["pic_sd"]), "key": (p["track"], p["kind"])})
        if duals:
            clock = evm.fit_clock(prior, duals)
            # a dual more than 4 of its SDs off the fitted clock was a wrong match: out, and fit again
            bad = [k for k, d in enumerate(duals) if abs(d["obs"] - (d["t_vid"] + clock.d_clip + clock.t_ro * d["row"]
                                                                       + d["dist"] * clock.invc)) > 4 * d["sd"]]
            if bad:
                keys = {duals[k]["key"] for k in bad}
                duals = [d for k, d in enumerate(duals) if k not in bad]
                matched = {k: j for k, j in matched.items() if (pic[k]["track"], pic[k]["kind"]) not in keys}
                clock = evm.fit_clock(prior, duals) if duals else clock
                diag["duals_dropped"] = len(bad)
    diag["n_dual"] = len(duals)
    loo: dict[tuple[int, str], float] = {}
    for k, d in enumerate(duals):
        c2 = evm.fit_clock(prior, duals, exclude=k)
        loo[d["key"]] = (clock.d_clip - c2.d_clip) + (clock.t_ro - c2.t_ro) * d["row"] - d["dist"] * (c2.invc -
                                                                                                    clock.invc)
    for k, j in matched.items():
        p = pic[k]
        key = (p["track"], p["kind"])
        t_on = float(on_t[j]) + loo.get(key, 0.0)
        if p["kind"] == "pitch":
            # video clock: onset - pitch delay - travel - d_clip
            v = t_on - evm.PITCH_DELAY_S - p["dist"] * clock.invc - clock.d_clip
            s = math.sqrt(float(on_sd[j]) ** 2 + evm.PITCH_DELAY_SD_S ** 2 +
                          (p["dist"] * evm.INVC_REL_SD * clock.invc) ** 2)
            out[p["track"]]["sound_tb"] = (v, s)
        else:
            out[p["track"]]["bat_sound"] = float(on_t[j]) - p["dist"] * clock.invc
    # a bat sound the picture did not see: an onset in the post-pitch flight's bat window
    if aligned:
        used = set(matched.values())
        for tr in sh.tracks:
            if tr.pic is None or tr.contact_pic == "bat" or tr.bat_window is None:
                continue
            lo = tr.bat_window[0] + clock.d_clip + clock.t_ro * tr.row_pitch + tr.dist_pitch * clock.invc - 0.01
            hi = tr.bat_window[1] + clock.d_clip + clock.t_ro * tr.row_pitch + tr.dist_pitch * clock.invc + 0.01
            js = [j for j in np.flatnonzero((on_t >= lo) & (on_t <= hi)) if j not in used]
            if js and tr.contact_pic == "unknown":
                j = int(js[0])
                used.add(j)
                out[tr.k]["bat_sound"] = float(on_t[j]) - tr.dist_pitch * clock.invc
                out[tr.k]["bat_from"] = "sound"
    # the watch: one peak per delivery, nearest first
    tie = 0.0
    if sw.watch:
        wi = evm.watch_contacts(inputs.watch, inputs.sync)
        diag["watch_reason"] = wi.reason
        tie = wi.tie_sd
        pairs = []
        for tr in sh.tracks:
            if tr.pic is None or not len(wi.t):
                continue
            t_rel = float(tr.pic.th[13]) + clock.d_clip
            cand = wi.t - evm.WHIP_OFFSET_S
            for j in np.argsort(np.abs(cand - t_rel))[:2]:
                if wi.window is not None and not (wi.window[0] <= wi.t[j] <= wi.window[1]):
                    continue
                s = math.sqrt(float(wi.sd[j]) ** 2 + evm.WHIP_OFFSET_SD_S ** 2 + evm.RELEASE_PIC_SD_S ** 2 +
                              clock.cov[0, 0])
                gap = abs(float(cand[j]) - t_rel)
                if gap <= max(evm.MATCH_K * s, evm.WHIP_GATE_S):
                    pairs.append((gap, tr.k, int(j)))
        pairs.sort()
        ut, uj = set(), set()
        for gap, k, j in pairs:
            if k in ut or j in uj:
                continue
            ut.add(k)
            uj.add(j)
            v = float(wi.t[j]) - evm.WHIP_OFFSET_S - clock.d_clip
            out[k]["watch_tr"] = (v, math.hypot(float(wi.sd[j]), evm.WHIP_OFFSET_SD_S))
        diag["watch_matched"] = len(ut)
        diag["watch_peaks"] = int(len(wi.t))
    diag["watch_tie_sd"] = tie
    diag["clock"] = {"d_clip": clock.d_clip, "t_ro": clock.t_ro, "invc": clock.invc, "fitted": clock.fitted}
    return clock, out, diag


def analyse(inputs: Any, settings: tuple[evm.Switches, ...] = (evm.SETTINGS[0],), sport: Sport = CRICKET,
            surf: Surface | None = None, sh: Shared | None = None, pm: cm.PitchMap | None = None) -> dict[str, Any]:
    """The estimator on one session: rows per setting (Inputs only)."""
    surf = surf or sport.surface()
    if sh is None:
        sh = shared(inputs, sport, surf, pm)
    cand_stamp = sh.stamps[inputs.cand["f"]]
    res: dict[str, Any] = {"shared": sh, "settings": {}}
    for sw in settings:
        t0 = time.perf_counter()
        clock, pri, diag = setting_priors(inputs, sh, sw)
        Sc = _sigma_c(sh, clock, diag["watch_tie_sd"], sport, surf)
        rows = []
        for tr in sh.tracks:
            if tr.pic is None:
                rows.append(tb.row_unsolved(tr, inputs, sw))
                continue
            p = pri.get(tr.k, {})
            if not sw.sound and not sw.watch:
                sv = tr.pic
            else:
                snd = p.get("sound_tb")
                if snd is not None:
                    tb_pic = float(tr.pic.th[2]) + (clock.t_ro - sh.prior.t_ro) * tr.row_pitch
                    gate = SOUND_GATE_K * math.sqrt(snd[1] ** 2 + tr.pic.P[2, 2] + clock.cov[0, 0])
                    if abs(snd[0] - tb_pic) > gate:
                        snd = None
                        p = dict(p, sound_tb=None, flags=p.get("flags", []) + ["sound_rejected"])
                model = _model(tr, sh, cand_stamp, clock, sport, surf, sw, p.get("watch_tr"), snd)
                th0 = tr.pic.th.copy()
                th0[2] += (clock.t_ro - sh.prior.t_ro) * tr.row_pitch
                if p.get("watch_tr") is not None:
                    th0[13] = min(p["watch_tr"][0], th0[13] + 0.02)
                try:
                    sv = ft.solve(model, th0, Sc)
                except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                    rows.append(tb.row_unsolved(tr, inputs, sw, "the joint solve failed"))
                    continue
            rows.append(tb.row_solved(sv, tr, p, inputs, sw, clock, Sc, sport))
        res["settings"][sw.name] = {"rows": rows, "clock": diag["clock"], "diag": diag,
                                    "seconds": time.perf_counter() - t0}
    return res


# ---- a real session (UNTESTED: no real cricket recording exists; the code path is exercised by no test on a clip) -

BG_EVERY = 8  # rallytrack's: the background median is made again every this many seen frames (sliding, sub-sampled)
BG_SUB = 3
SHIFT_PATCH_PX = 64
SHIFT_MAX_PX = 0.5
SHIFT_FRAMES = 15


def real_candidates(clip: Any, cam: cm.Camera, seen_fps: float, every: int = 4) -> tuple[np.ndarray, dict[str, Any],
                                                                                         dict[str, Any]]:
    """Candidates and player boxes from a clip's frames, streamed in chunks (rallytrack's, with the white ball's
    brightness channel). Returns the seen frames' numbers, the candidates (f = index into the seen frames), boxes."""
    from collections import deque

    from . import io as dio

    rt = dt.rates(seen_fps)
    half = max(1, rt.frames(dt.BACKGROUND_S / 2.0))
    ball_px = dt.court_ball_px(cam)
    ppm = dt.px_per_m(cam)
    cand: dict[str, list] = {k: [] for k in ("f", "u", "v", "strength", "area", "length", "angle")}
    boxes: dict[str, list] = {"f": [], "rect": []}
    nums: list[int] = []
    buf: deque = deque()
    state = {"bg": None, "since": BG_EVERY, "next": 0}

    def process(k: int) -> None:
        if state["since"] >= BG_EVERY or state["bg"] is None:
            stack = np.stack([b[1] for b in list(buf)[::BG_SUB]]).astype(np.float32) / 2.0
            state["bg"] = dt.background(stack)
            state["since"] = 0
        state["since"] += 1
        ch = next(b[1] for b in buf if b[0] == k).astype(np.float32) / 2.0
        diff = ch - state["bg"]
        found = dt.detect(diff, dt.row_noise(diff), ball_px, rt.dt, ppm)
        for name in ("u", "v", "strength", "area", "length", "angle"):
            cand[name] += list(getattr(found, name))
        cand["f"] += [k] * len(found.u)
        for bx in found.boxes:
            boxes["f"].append(k)
            boxes["rect"].append([float(x) for x in bx])

    k = 0
    for fnos, frames in dio.iter_frames(clip, every=every):
        for fno, img in zip(fnos, frames):
            nums.append(int(fno))
            buf.append((k, np.rint(2.0 * dt.brightness(img)).astype(np.int16)))
            k += 1
            while len(buf) > 2 * half + 1:
                buf.popleft()
            while state["next"] <= k - 1 - half:
                process(state["next"])
                state["next"] += 1
    while state["next"] < k:
        process(state["next"])
        state["next"] += 1
    as_arr = {name: np.asarray(v, int if name == "f" else float) for name, v in cand.items()}
    bx_arr = {"f": np.asarray(boxes["f"], int), "rect": np.asarray(boxes["rect"], float).reshape(-1, 4)}
    return np.asarray(nums, int), as_arr, bx_arr


def camera_shift(click_img: np.ndarray, clip_median: np.ndarray, clicks: cm.Clicks) -> tuple[float, float] | None:
    """rallytrack's: the clip's median picture against the click frame on up to 8 patches round named points."""
    import cv2

    a = cv2.cvtColor(click_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(clip_median, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = a.shape
    h = SHIFT_PATCH_PX // 2
    shifts = []
    for name in list(clicks.points)[:8]:
        u, v = (int(round(x)) for x in clicks.points[name])
        if h <= u < W - h and h <= v < H - h:
            (du, dv), _ = cv2.phaseCorrelate(a[v - h:v + h, u - h:u + h], b[v - h:v + h, u - h:u + h])
            shifts.append((du, dv))
    if not shifts:
        return None
    s = np.median(np.asarray(shifts), axis=0)
    return float(s[0]), float(s[1])


def _median_picture(clip: Any, n: int) -> np.ndarray | None:
    from . import io as dio

    frames = []
    for _, chunk in dio.iter_frames(clip, every=1, chunk=8):
        frames += chunk
        if len(frames) >= 4 * n:
            break
    if not frames:
        return None
    return np.median(np.stack(frames[::4][:n]), axis=0).astype(np.uint8)


def real_inputs(folder: Any, take: Any, clicks: cm.Clicks, hfov_deg: float, temp_c: float | None,
                sw: evm.Switches, session: str, batter: str, arm: str) -> tuple[Any, dict[str, Any]]:
    """Inputs for one real clip, read through io.py, and the provenance that goes into the JSON."""
    from . import io as dio
    from . import synth as sy

    pm = cm.solve(clicks, hfov_deg)
    clock = dio.frame_clock(take.clip, take.sidecar)
    every = max(1, int(round(clock.fps / 60.0)))  # BARS.md: the tracker sees every 4th frame of a 240 fps clip
    nums, cand, boxes = real_candidates(take.clip, pm.cam, clock.fps / every, every)
    if len(nums) < 2:
        raise core.InputError(f"{take.clip.name}: fewer than 2 frames could be read")
    first = dio.read_frame(take.clip, 0)
    size = (int(first.shape[1]), int(first.shape[0]))
    if size != tuple(clicks.size):
        raise core.InputError(f"{take.clip.name}: the clip is {size[0]} x {size[1]} but the clicks were made on "
                              f"{clicks.size[0]} x {clicks.size[1]}")
    prov: dict[str, Any] = {"clip": take.clip.name, "frame_clock": clock.source, "fps": clock.fps,
                            "seen_every": every}
    moved = False
    if clicks.frame is not None and clicks.clip:
        click_clip = next((p for p in (take.clip.parent / clicks.clip, folder / clicks.clip) if p.is_file()), None)
        med = _median_picture(take.clip, SHIFT_FRAMES)
        if click_clip is not None and med is not None:
            s = camera_shift(dio.read_frame(click_clip, clicks.frame), med, clicks)
            prov["camera_shift_px"] = s
            moved = s is not None and math.hypot(*s) > SHIFT_MAX_PX
    onsets, sound_note = dio.read_onsets(take.clip) if sw.sound else (
        {"t": np.zeros(0), "unc": np.zeros(0), "level": np.zeros(0)}, "sound switched off")
    watch, watch_note = dio.read_watch(take) if sw.watch else (None, "watch switched off")
    sync, sync_note = dio.read_sync(session, take.clip) if sw.watch else (None, "watch switched off")
    prov.update(sound=sound_note or "acoustic.onsets on the clip's sound", watch=watch_note or str(take.watch),
                sync=sync_note or "sync.json", camera_moved=moved,
                clicks_other_file=bool(clicks.clip) and clicks.clip != take.clip.name)
    inputs = sy.Inputs(name=take.clip.stem, label="REAL", clicks=clicks, hfov_deg=hfov_deg, size=size,
                       stamps=np.asarray(clock.t, float)[nums], seen_fps=clock.fps / every, render_fps=clock.fps,
                       seen_every=every, cand=cand, boxes=boxes, onsets=onsets, watch=watch, sync=sync,
                       temp_c=temp_c, batter=pt.check(batter, pt.BATTERS, "batter"),
                       bowler_arm=pt.check(arm, pt.ARMS, "bowler_arm"), world="real")
    inputs.camera_moved = moved  # read by table.label_for
    inputs.clicks_other_file = prov["clicks_other_file"]
    return inputs, prov


def assumed_constants() -> dict[str, Any]:
    from . import sport as sp_mod

    return {"sport_table": sp_mod.assumed_rows(), "hfov_deg_default": cm.HFOV_DEG,
            "click_sd_px_default": cm.CLICK_SD_PX,
            "detector": {"k_sigma": dt.K_SIGMA, "floor": dt.FLOOR, "background_s": dt.BACKGROUND_S,
                         "sd_law": dict(dt.SD_LAW), "sd_floor_px": dt.SD_FLOOR_PX},
            "clock_priors": {"d_clip_sd_s": evm.D_CLIP_SD_S, "t_ro_prior": evm.T_RO_PRIOR, "t_ro_sd": evm.T_RO_SD,
                             "invc_rel_sd": evm.INVC_REL_SD, "default_temp_c": evm.DEFAULT_TEMP_C},
            "cricket": {"pitch_delay_s": evm.PITCH_DELAY_S, "pitch_delay_sd_s": evm.PITCH_DELAY_SD_S,
                        "whip_offset_s": evm.WHIP_OFFSET_S, "whip_offset_sd_s": evm.WHIP_OFFSET_SD_S,
                        "release_y_prior_m": list(ft.RELEASE_Y), "release_z_prior_m": list(ft.RELEASE_Z),
                        "bat_y_m": list(evm.BAT_Y_M)},
            "inflation": {"COVER_K": uc.COVER_K, "EXTRAP_K": uc.EXTRAP_K, "SPEED_K": uc.SPEED_K},
            "side_s": ft.SIDE_S, "link_gates": dict(lk.GATES)}


def main_run(session: str | None, clip: str | None = None, sound: bool = True, watch: bool = True,
             json_path: str | None = None, air_temp_c: float | None = None, hfov_deg: float = cm.HFOV_DEG,
             mock: bool = False, seed: int = 0, quiet: bool = False, batter: str = "right",
             arm: str = "right") -> tuple[int, dict[str, Any]]:
    """`run <session>` or `run --mock`: rows and JSON. Errors are DeliveryError (exit 2)."""
    from dataclasses import replace

    from . import io as dio
    from . import synth as sy

    if json_path is not None:
        dio.check_new(json_path)
    sw = evm.Switches(sound, watch)
    out: dict[str, Any] = {"package": "deliverytrack", "switches": {"sound": sound, "watch": watch}}
    if mock:
        inputs, _ = sy.make_session(sy.VERDICT, core.session_seed(core.TEST_BASE, 1, "mock", int(seed)),
                                    f"mock-{int(seed)}", int(seed))
        if air_temp_c is not None:
            inputs = replace(inputs, temp_c=air_temp_c)
        res = analyse(inputs, settings=(sw,))
        rows = res["settings"][sw.name]["rows"]
        out.update(label=core.MOCK, provenance={"mock_seed": int(seed), "world": "verdict (MOCK)",
                                                "clicks": "MOCK clicks", "temperature_c": inputs.temp_c},
                   map_table=cm.map_table(res["shared"].pm), rows=rows, counts=res["shared"].counts,
                   clock=res["settings"][sw.name]["clock"], assumed=assumed_constants())
        stem = f"mock-{int(seed)}"
    else:
        if not session:
            raise core.InputError("run needs a session (a name under data/raw/sessions or a folder), or --mock")
        folder = dio.session_folder(session)
        cp = dio.find_file(folder, dio.CLICKS_FILE)
        if cp is None:
            raise core.InputError(f"session {session!r}: no {dio.CLICKS_FILE}; click the pitch's named points first")
        clicks = dio.read_pitch_clicks(cp)
        tks, note = dio.takes(folder)
        if clip is not None:
            tks = [t for t in tks if t.clip.name == clip or t.clip.stem == clip]
            if not tks:
                raise core.InputError(f"session {session!r}: no clip named {clip!r}")
        if not tks:
            raise core.InputError(f"session {session!r}: no clips (.mov, .mp4 or .m4v) in {folder}")
        all_rows, provs, counts = [], [], []
        pm = None
        for take in tks:
            inputs, prov = real_inputs(folder, take, clicks, hfov_deg, air_temp_c, sw, session, batter, arm)
            res = analyse(inputs, settings=(sw,))
            pm = res["shared"].pm
            all_rows += res["settings"][sw.name]["rows"]
            provs.append(prov)
            counts.append(res["shared"].counts)
        out.update(label="REAL: rows carry MEASURED or PREDICTED (the real path is untested)", rows=all_rows,
                   counts=counts, provenance={"session": session, "clicks": {
                       "file": cp.name, "source": clicks.source, "clicked_by": clicks.clicked_by, "clip": clicks.clip,
                       "frame": clicks.frame}, "clips": provs, "note": note, "temperature_c": air_temp_c},
                   map_table=cm.map_table(pm) if pm is not None else [],
                   map_warnings=pm.warnings if pm is not None else [], assumed=assumed_constants())
        stem = f"run-{folder.name}"
    p = dio.write_json(out, json_path, stem=stem)
    if not quiet:
        rows = out["rows"]
        npt = sum(1 for r in rows if r.get("pitch_x_m") is not None)
        print(f"deliverytrack run: {len(rows)} delivery rows, {npt} with a pitching point; label {out['label']}; "
              f"report only.")
        for r in rows:
            if r.get("pitch_x_m") is not None:
                print(f"  {r['delivery_id']}: {r['label']} pitch length {r['length_m']:.2f} m (sd {r['sd_y_m']:.2f}),"
                      f" off {r['off_m']:+.2f} m, pace {r['pace_kph']:.1f} km/h (sd {r['pace_sd_kph']:.1f}) "
                      f"{r['zone_call']} {r['pitch_method']} contact {r['contact']}")
            else:
                print(f"  {r['delivery_id']}: {r['label']} no pitching point ({'; '.join(r['flags'])})")
        print(f"wrote {p}")
    return core.EXIT_PASS, out
