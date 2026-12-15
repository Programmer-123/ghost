"""One session end to end: read, camera, candidates, chain, solve, uncertainty, calls, rows (SPEC 8.4). Owner: aryan.

`analyse(inputs, settings)` is the estimator: it takes `Inputs` only (never `Truth`) and computes candidates, pieces
and chains once, shared by every setting (SPEC 4.8). `main_run` is the command line's `run`: a real session read
through io.py, or `--mock`, a rendered session labelled MOCK.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import camera as cm
from . import core
from . import court as ct
from . import detect as dt
from . import events as evm
from . import fit as ft
from . import link as lk
from . import table as tb
from . import uncert as uc
from .sport import Sport, Surface


@dataclass
class Shared:
    """What every setting shares: the map, the candidates, the chains and the start values."""

    cmap: cm.CourtMap
    stamps: np.ndarray
    t_prior: np.ndarray  # each candidate's time with the clock's prior numbers
    uv: np.ndarray
    sd: np.ndarray
    keep: np.ndarray
    starts: list[evm.RallyStart]
    prior: evm.Clock
    fdt: float
    counts: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0


def _row_of(cam: cm.Camera, X: np.ndarray, H: int) -> float:
    uv = cam.project(np.atleast_2d(X))[0]
    return float(uv[1] / H - 0.5) if np.all(np.isfinite(uv)) else 0.0


def _is_ours(cam: cm.Camera, chain: lk.Chain, r: float) -> bool:
    """A chain is this court's ball when the lowest point of one of its pieces maps inside the court's hull."""
    for p in chain.pieces:
        k = int(np.argmax(p.uv[:, 1]))
        X = cam.on_plane(p.uv[k:k + 1], r)
        if np.all(np.isfinite(X)) and ct.in_hull(X[:, :2])[0]:
            return True
    return False


def shared(inputs: Any, sport: Sport, surf: Surface, cmap: cm.CourtMap | None = None) -> Shared:
    t0 = time.perf_counter()
    if cmap is None:
        cmap = cm.solve(inputs.clicks, inputs.hfov_deg)
    cam = cmap.cam
    W, H = inputs.size
    c = inputs.cand
    bx = inputs.boxes
    boxes = np.column_stack([bx["u0"], bx["v0"], bx["u1"], bx["v1"]]) if len(bx["f"]) else np.zeros((0, 4))
    keep, dropped = dt.drop_rule(cam, c["f"], c["u"], c["v"], bx["f"], boxes)
    stamps = np.asarray(inputs.stamps, float)
    fdt = float(np.median(np.diff(stamps)))
    prior = evm.clock_prior(1.0 / inputs.rec_fps, inputs.temp_c)
    uv = np.column_stack([c["u"], c["v"]])
    sd = dt.blob_sd(c["area"], c["length"])
    t_prior = stamps[c["f"]] + prior.d_clip + prior.t_ro * (c["v"] / H - 0.5)
    k = np.flatnonzero(keep)
    ppm = dt.px_per_m(cam)(c["u"][k], c["v"][k])
    ps = lk.pieces(c["f"][k], c["u"][k], c["v"][k], stamps, ppm)
    # pieces index into the kept subset: back to all candidates
    for p in ps:
        p.idx = k[p.idx]
    ours, chain_drop = lk.chains(ps, accept=lambda ch: _is_ours(cam, ch, sport.radius_m))
    chs = ours
    starts = []
    for ch in ours:
        rs = evm.rally_start(ch, t_prior, uv, sd, cam, sport, surf, fdt)
        evm.place_inserted(rs, t_prior, uv, sd, cam, sport, surf, fdt)
        starts.append(rs)
    counts = {"candidates": int(len(c["f"])), "dropped_by_rule": dropped, "pieces": len(ps),
              "rallies": len(ours), "chain_drop": chain_drop}
    return Shared(cmap, stamps, t_prior, uv, sd, keep, starts, prior, fdt, counts, time.perf_counter() - t0)


def _picture_events(sh: Shared, sport: Sport, surf: Surface, H: int) -> list[dict[str, Any]]:
    """Seen bounces (both sides) and hits with their video-clock instant, row, distance to the lens."""
    cam = sh.cmap.cam
    out = []
    for ri, rs in enumerate(sh.starts):
        for i, e in enumerate(rs.events):
            if e.kind == "bounce" and e.start is not None and not e.inserted:
                X = np.array([e.start.bxy[0], e.start.bxy[1], sport.radius_m])
                row = _row_of(cam, X, H)
                out.append({"rally": ri, "i": i, "kind": "bounce", "t_vid": e.start.tb - sh.prior.t_ro * row,
                            "row": row, "dist": float(np.linalg.norm(X - cam.C)), "pic_sd": evm.CUSP_T_SD_S})
            elif e.kind == "hit" and not e.info.get("first"):
                X = evm.hit_point_guess(rs, i, sport, surf)
                if X is None:
                    continue
                row = _row_of(cam, X, H)
                out.append({"rally": ri, "i": i, "kind": "hit", "t_vid": e.t - sh.prior.t_ro * row, "row": row,
                            "dist": float(np.linalg.norm(X - cam.C)), "pic_sd": evm.HIT_T_SD_S})
    return out


def setting_priors(inputs: Any, sh: Shared, sw: evm.Switches, sport: Sport, surf: Surface
                   ) -> tuple[evm.Clock, list[list[ft.Event]], list[list[dict[str, Any]]], dict[str, Any]]:
    """For one setting: the clock, each rally's events carrying their sound and watch priors, the hits."""
    H = inputs.size[1]
    cam = sh.cmap.cam
    pic = _picture_events(sh, sport, surf, H)
    clock = sh.prior
    diag: dict[str, Any] = {"setting": sw.name}
    on_t = np.asarray(inputs.onsets["t"], float) if sw.sound else np.zeros(0)
    on_sd = np.asarray(inputs.onsets["unc"], float) if sw.sound else np.zeros(0)
    watch = evm.watch_contacts(inputs.watch, inputs.sync) if sw.watch else None
    # coarse offset: sound first, else the watch
    d0 = None
    if sw.sound and len(on_t):
        arr = np.array([p["t_vid"] + clock.t_ro * p["row"] + p["dist"] * clock.invc for p in pic])
        d0 = evm.coarse_offset(on_t, arr)
    if d0 is None and watch is not None and len(watch.t):
        arr = np.array([p["t_vid"] + clock.t_ro * p["row"] for p in pic if p["kind"] == "hit"])
        d0 = evm.coarse_offset(watch.t, arr)
    if d0 is not None:
        cov = clock.cov.copy()
        cov[0, 0] = (0.003) ** 2
        clock = evm.Clock(d0, clock.t_ro, clock.invc, cov, 0, "coarse")
    diag["d_coarse"] = d0
    # sound matching of seen events
    sound_of: dict[tuple[int, int], tuple[float, float]] = {}
    duals: list[dict[str, Any]] = []
    if sw.sound and len(on_t):
        m = evm.match_onsets(on_t, on_sd, pic, clock)
        for k, j in m.items():
            p = pic[k]
            sound_of[(p["rally"], p["i"])] = (float(on_t[j]), float(on_sd[j]))
            duals.append({"obs": float(on_t[j]), "t_vid": p["t_vid"], "row": p["row"], "dist": p["dist"],
                          "sd": math.sqrt(float(on_sd[j]) ** 2 + p["pic_sd"] ** 2), "key": (p["rally"], p["i"]),
                          "src": "sound"})
    # watch matching of hits (who hit)
    hits = []
    for ri, rs in enumerate(sh.starts):
        for i, e in enumerate(rs.events):
            if e.kind != "hit":
                continue
            X = evm.hit_point_guess(rs, i, sport, surf)
            row = _row_of(cam, X, H) if X is not None else 0.0
            t_vid = e.t - sh.prior.t_ro * row
            hits.append({"rally": ri, "i": i, "t": t_vid + clock.d_clip + clock.t_ro * row, "t_vid": t_vid, "row": row,
                         "t_sd": evm.HIT_T_SD_S, "end": ct.hit_end(float(X[1])) if X is not None else "unknown",
                         "X": X})
    evm.who_hit(hits, watch, sw.watch)
    for h in hits:
        if h.get("watch") is not None and not sh.starts[h["rally"]].events[h["i"]].info.get("first"):
            duals.append({"obs": h["watch"][0], "t_vid": h["t_vid"], "row": h["row"], "dist": 0.0,
                          "sd": math.sqrt(h["watch"][1] ** 2 + evm.HIT_T_SD_S ** 2), "key": (h["rally"], h["i"]),
                          "src": "watch"})
    # the clock fit (an event's own sound prior is placed with the clock fitted without it)
    if duals:
        clock = evm.fit_clock(sh.prior, duals)
    diag["n_dual"] = len(duals)
    diag["clock"] = {"d_clip": clock.d_clip, "t_ro": clock.t_ro, "invc": clock.invc, "fitted": clock.fitted}
    loo: dict[tuple[int, int, str], float] = {}
    for k, d in enumerate(duals):
        c2 = evm.fit_clock(sh.prior, duals, exclude=k)
        shift = (clock.d_clip - c2.d_clip) + (clock.t_ro - c2.t_ro) * d["row"] - d["dist"] * (c2.invc - clock.invc)
        loo[(d["key"][0], d["key"][1], d["src"])] = shift
    # each rally's events with this setting's priors
    out_events: list[list[ft.Event]] = []
    hit_by = {(h["rally"], h["i"]): h for h in hits}
    w_tie = watch.tie_sd if watch is not None else 0.0
    for ri, rs in enumerate(sh.starts):
        evs = [copy.copy(e) for e in rs.events]
        for i, e in enumerate(evs):
            e.flags = list(e.flags)
            e.info = dict(e.info)
            e.onset, e.watch = None, None
            key = (ri, i)
            travel_sd = 0.0
            if key in sound_of:
                t_on, s_on = sound_of[key]
                p = next(p for p in pic if p["rally"] == ri and p["i"] == i)
                travel_sd = p["dist"] * evm.INVC_REL_SD * clock.invc
                e.onset = (t_on + loo.get((ri, i, "sound"), 0.0), math.sqrt(s_on ** 2))
                e.info["sound_matched"] = True
            h = hit_by.get(key)
            if h is not None and h.get("watch") is not None:
                e.watch = (h["watch"][0] + loo.get((ri, i, "watch"), 0.0), h["watch"][1])
            del travel_sd
        # missed bounces: the onset nearest the flight's own touch-down inside the allowed interval
        if sw.sound and len(on_t):
            used = {v[0] for v in sound_of.values()}
            for i, e in enumerate(evs):
                if e.kind != "bounce" or not e.inserted or e.start is None:
                    continue
                X = np.array([e.start.bxy[0], e.start.bxy[1], sport.radius_m])
                row = _row_of(cam, X, H)
                dist = float(np.linalg.norm(X - cam.C))
                t_pred = e.start.tb - sh.prior.t_ro * row + clock.d_clip + clock.t_ro * row
                arr = t_pred + dist * clock.invc
                lo = evs[i - 1].t + clock.d_clip + dist * clock.invc
                hi = (evs[i + 1].t if i + 1 < len(evs) else rs.t_last) + clock.d_clip + dist * clock.invc
                cand = np.flatnonzero((on_t > lo) & (on_t < hi))
                cand = np.array([j for j in cand if float(on_t[j]) not in used], int)
                if not len(cand):
                    continue
                j = int(cand[np.argmin(np.abs(on_t[cand] - arr))])
                sd = math.sqrt(on_sd[j] ** 2 + evm.INSERT_T_SD_S ** 2)
                if abs(on_t[j] - arr) <= evm.MATCH_K * sd:
                    e.onset = (float(on_t[j]), float(on_sd[j]))
                    e.info["sound_matched"] = True
                    used.add(float(on_t[j]))
                else:
                    e.flags.append("sound_rejected")
        # the prior SD of a sound: the onset's own, the clock at that place and row, the travel
        for e in evs:
            if e.onset is not None:
                if e.kind == "bounce" and e.start is not None:
                    X = np.array([e.start.bxy[0], e.start.bxy[1], sport.radius_m])
                else:
                    X = None
                dist = float(np.linalg.norm(X - cam.C)) if X is not None else 10.0
                e.onset = (e.onset[0], math.sqrt(e.onset[1] ** 2 + (dist * evm.INVC_REL_SD * clock.invc) ** 2))
        out_events.append(evs)
    diag["watch_tie_sd"] = w_tie
    diag["watch_reason"] = watch.reason if watch is not None else "watch switched off"
    return clock, out_events, [[h for h in hits if h["rally"] == ri] for ri in range(len(sh.starts))], diag


def analyse(inputs: Any, sport: Sport, surf: Surface, settings: tuple[evm.Switches, ...] = (evm.SETTINGS[0],),
            sh: Shared | None = None, cmap: cm.CourtMap | None = None) -> dict[str, Any]:
    """The estimator on one session: rows per setting (Inputs only)."""
    if sh is None:
        sh = shared(inputs, sport, surf, cmap)
    H = inputs.size[1]
    cam = sh.cmap.cam
    res: dict[str, Any] = {"shared": sh, "settings": {}}
    first: dict[int, ft.Solved] = {}
    for sw in settings:
        t0 = time.perf_counter()
        clock, evs_all, hits_all, diag = setting_priors(inputs, sh, sw, sport, surf)
        ck = {"d_clip": clock.d_clip, "t_ro": clock.t_ro, "invc": clock.invc, "d_prior": sh.prior.d_clip}
        rows = []
        for ri, rs in enumerate(sh.starts):
            solved = ft.solve_rally(evs_all[ri], rs.idx, sh.stamps[inputs.cand["f"]], sh.uv, sh.sd, H, cam, sport,
                                    surf, ck, sh.fdt, rs.t_last, warm=first.get(ri))
            if solved is not None and ri not in first:
                first[ri] = solved
            if solved is None:
                rows += tb.rows_unsolved(rs, ri, hits_all[ri], inputs, sw)
                continue
            kd = sport.k_drag
            Jc = ft._considered_jac(solved.model, solved.theta, ft.Overrides(
                kd=kd, tc=surf.tc_s, d_clip=clock.d_clip, t_ro=clock.t_ro, invc=clock.invc), kd, surf.tc_s)
            Sc = uc.sigma_c(sh.cmap.cov, kd, sport.cd_sd / sport.cd, surf.tc_sd_s, clock.cov, diag["watch_tie_sd"])
            solved.P_total, solved.P_track = uc.total(solved.P, solved.J, Jc, Sc)
            rows += tb.rows_solved(solved, rs, ri, hits_all[ri], inputs, sw, sport, surf, clock, sh, cam)
        res["settings"][sw.name] = {"rows": rows, "clock": ck, "diag": diag, "seconds": time.perf_counter() - t0}
    return res
