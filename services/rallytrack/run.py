"""One session end to end: read, camera, candidates, chain, solve, uncertainty, calls, rows (SPEC 8.4). Owner: aryan.

`analyse(inputs, settings)` is the estimator: it takes `Inputs` only (never `Truth`) and computes candidates, pieces
and chains once, shared by every setting (SPEC 4.8). `main_run` is the command line's `run`: a real session read
through io.py, or `--mock`, a rendered session labelled MOCK.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field, replace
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


# A piece whose own one-flight fit (fit.flight_ls) puts it far off this court is another court's ball (a linking
# gate, set on development seeds): beyond the far baseline by more than 12 m, behind the near one by 12 m, or more
# than 12 m to a side. Only pieces of at least 0.15 s whose fit is good to 5 SDs are judged.
FOREIGN_Y_M = (-12.0, 36.0)
FOREIGN_X_M = 12.0
FOREIGN_MIN_S = 0.15
FOREIGN_MAX_RMS = 5.0


def _foreign(cam: cm.Camera, t: np.ndarray, uv: np.ndarray, sd: np.ndarray, sport: Sport) -> bool:
    if len(t) < 6 or float(t.max() - t.min()) < FOREIGN_MIN_S:
        return False
    o = ft.flight_ls(cam, t, uv, sd, 0.5 * float(t.min() + t.max()), sport.k_drag)
    if o is None or o[1] > FOREIGN_MAX_RMS:
        return False
    x, y = float(o[0][0]), float(o[0][1])
    return not (FOREIGN_Y_M[0] <= y <= FOREIGN_Y_M[1] and abs(x) <= FOREIGN_X_M)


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
    n_pieces = len(ps)
    ps = [p for p in ps if not _foreign(cam, t_prior[p.idx], uv[p.idx], sd[p.idx], sport)]
    ours, chain_drop = lk.chains(ps, accept=lambda ch: _is_ours(cam, ch, sport.radius_m))
    chs = ours
    starts = []
    for ch in ours:
        rs = evm.rally_start(ch, t_prior, uv, sd, cam, sport, surf, fdt)
        evm.place_inserted(rs, t_prior, uv, sd, cam, sport, surf, fdt)
        starts.append(rs)
    counts = {"candidates": int(len(c["f"])), "dropped_by_rule": dropped, "pieces": n_pieces,
              "foreign_pieces": n_pieces - len(ps),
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


# ---- a real session ----------------------------------------------------------------------------------------------

BG_EVERY = 8  # the background median is made again every this many seen frames (sliding, sub-sampled)
BG_SUB = 3  # ... from every third frame of the 0.5 s round the frame
SHIFT_PATCH_PX = 64  # camera moved: phase correlation on patches this big round named points
SHIFT_MAX_PX = 0.5  # a shift over this is applied to the map and flagged, and the clip's rows are PREDICTED
SHIFT_FRAMES = 15  # frames in a clip's median picture for the check


def real_candidates(clip: Any, cam: cm.Camera, seen_fps: float, every: int = 4) -> tuple[np.ndarray, dict[str, Any],
                                                                                         dict[str, Any]]:
    """Candidates and player boxes from a clip's frames, streamed in chunks (SPEC 4.2). Returns the seen frames'
    numbers, the candidates (f = index into the seen frames) and the boxes."""
    from collections import deque

    from . import io as rio

    rates = dt.rates(seen_fps)
    half = max(1, rates.frames(dt.BACKGROUND_S / 2.0))
    ball_px = dt.court_ball_px(cam)
    ppm = dt.px_per_m(cam)
    cand: dict[str, list] = {k: [] for k in ("f", "u", "v", "strength", "area", "length", "angle")}
    boxes: dict[str, list] = {k: [] for k in ("f", "u0", "v0", "u1", "v1")}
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
        found = dt.detect(diff, dt.row_noise(diff), ball_px, rates.dt, ppm)
        for name in ("u", "v", "strength", "area", "length", "angle"):
            cand[name] += list(getattr(found, name))
        cand["f"] += [k] * len(found.u)
        for bx in found.boxes:
            boxes["f"].append(k)
            for name, val in zip(("u0", "v0", "u1", "v1"), bx):
                boxes[name].append(float(val))

    k = 0
    for fnos, frames in rio.iter_frames(clip, every=every):
        for fno, img in zip(fnos, frames):
            nums.append(int(fno))
            buf.append((k, np.rint(2.0 * dt.yellowness(img)).astype(np.int16)))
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
    bx_arr = {name: np.asarray(v, int if name == "f" else float) for name, v in boxes.items()}
    return np.asarray(nums, int), as_arr, bx_arr


def camera_shift(click_img: np.ndarray, clip_median: np.ndarray, clicks: cm.Clicks) -> tuple[float, float] | None:
    """The clip's median picture against the click frame on up to 8 patches round named points (phase correlation):
    the median shift in px, or None when no patch fits inside the frame."""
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
    from . import io as rio

    frames = []
    for _, chunk in rio.iter_frames(clip, every=1, chunk=8):
        frames += chunk
        if len(frames) >= 4 * n:
            break
    if not frames:
        return None
    return np.median(np.stack(frames[::4][:n]), axis=0).astype(np.uint8)


def real_inputs(folder: Any, take: Any, clicks: cm.Clicks, cmap: cm.CourtMap, hfov_deg: float,
                temp_c: float | None, sw: evm.Switches, session: str) -> tuple[Any, dict[str, Any]]:
    """Inputs for one real clip, read through io.py, and the provenance that goes into the JSON."""
    from . import io as rio
    from . import synth as sy

    clock = rio.frame_clock(take.clip, take.sidecar)
    every = max(1, int(round(clock.fps / 60.0)))  # SPEC 8.2: the tracker sees every 4th frame of a 240 fps clip
    nums, cand, boxes = real_candidates(take.clip, cmap.cam, clock.fps / every, every)
    if len(nums) < 2:
        raise core.InputError(f"{take.clip.name}: fewer than 2 frames could be read")
    first = rio.read_frame(take.clip, 0)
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
            s = camera_shift(rio.read_frame(click_clip, clicks.frame), med, clicks)
            prov["camera_shift_px"] = s
            if s is not None and math.hypot(*s) > SHIFT_MAX_PX:
                moved = True
    onsets, sound_note = rio.read_onsets(take.clip) if sw.sound else (
        {"t": np.zeros(0), "unc": np.zeros(0), "level": np.zeros(0)}, "sound switched off")
    watch, watch_note = rio.read_watch(take) if sw.watch else (None, "watch switched off")
    sync, sync_note = rio.read_sync(session, take.clip) if sw.watch else (None, "watch switched off")
    prov.update(sound=sound_note or "acoustic.onsets on the clip's sound", watch=watch_note or str(take.watch),
                sync=sync_note or "sync.json", camera_moved=moved,
                clicks_other_file=bool(clicks.clip) and clicks.clip != take.clip.name)
    inputs = sy.Inputs(name=take.clip.stem, world="real", size=size, rec_fps=clock.fps,
                       stamps=clock.t[nums], frame_no=nums, cand=cand, boxes=boxes, clicks=clicks, hfov_deg=hfov_deg,
                       temp_c=temp_c, onsets=onsets, watch=watch, sync=sync, label="REAL")
    inputs.camera_moved = moved  # read by table.label_for
    inputs.clicks_other_file = prov["clicks_other_file"]
    return inputs, prov


def assumed_constants(sport: Sport | None = None, surface: str = "hard") -> dict[str, Any]:
    from . import camera as cam_mod
    from . import sport as sp_mod

    return {"sport_table": sp_mod.assumed_rows(sport or sp_mod.TENNIS, surface), "hfov_deg_default": cam_mod.HFOV_DEG,
            "click_sd_px_default": cam_mod.CLICK_SD_PX,
            "detector": {"k_sigma": dt.K_SIGMA, "floor": dt.FLOOR, "background_s": dt.BACKGROUND_S,
                         "sd_law": dict(dt.SD_LAW), "sd_floor_px": dt.SD_FLOOR_PX},
            "clock_priors": {"d_clip_sd_s": evm.D_CLIP_SD_S, "t_ro_prior": evm.T_RO_PRIOR, "t_ro_sd": evm.T_RO_SD,
                             "invc_rel_sd": evm.INVC_REL_SD, "default_temp_c": evm.DEFAULT_TEMP_C},
            "inflation": {"COVER_K": uc.COVER_K, "EXTRAP_K": uc.EXTRAP_K}, "side_s": ft.SIDE_S,
            "mic_within_m_of_lens": 0.1}


def main_run(session: str | None, clip: str | None = None, sound: bool = True, watch: bool = True,
             json_path: str | None = None, surface: str = "hard", air_temp_c: float | None = None,
             hfov_deg: float = cm.HFOV_DEG, mock: bool = False, seed: int = 0, quiet: bool = False,
             sport_name: str = "tennis") -> tuple[int, dict[str, Any]]:
    """`run <session>` or `run --mock`: rows and JSON. Errors are RallyError (exit 2)."""
    from . import io as rio
    from . import sport as sp_mod
    from . import synth as sy

    if json_path is not None:
        rio.check_write(json_path)
    sport = sp_mod.get(sport_name)
    surf = sport.surface(surface)
    sw = evm.Switches(sound, watch)
    out: dict[str, Any] = {"sport": sport.name, "surface": surface, "switches": {"sound": sound, "watch": watch}}
    if mock:
        inputs, _ = sy.make_sessions(sy.VERDICT, [core.session_seed(core.TEST_BASE, 1, "verdict", int(seed))],
                                     names=[f"mock-{int(seed)}"])[0]
        if air_temp_c is not None:
            inputs = replace(inputs, temp_c=air_temp_c)
        res = analyse(inputs, sport, surf, settings=(sw,))
        rows = res["settings"][sw.name]["rows"]
        out.update(label=core.MOCK, provenance={"mock_seed": int(seed), "world": "verdict (MOCK)",
                                                "clicks": "MOCK clicks", "temperature_c": inputs.temp_c},
                   map_table=cm.map_table(res["shared"].cmap), rows=rows, counts=res["shared"].counts,
                   assumed=assumed_constants(sport, surface))
        stem = f"mock-{int(seed)}"
    else:
        if not session:
            raise core.InputError("run needs a session (a name under data/raw/sessions or a folder), or --mock")
        folder = rio.session_folder(session)
        cp = rio.find_file(folder, rio.CLICKS_FILE)
        if cp is None:
            raise core.InputError(f"session {session!r}: no {rio.CLICKS_FILE} (SPEC 4.1); click the court first")
        clicks = rio.read_clicks(cp)
        cmap = cm.solve(clicks, hfov_deg)
        tks, note = rio.takes(folder)
        if clip is not None:
            tks = [t for t in tks if t.clip.name == clip or t.clip.stem == clip]
            if not tks:
                raise core.InputError(f"session {session!r}: no clip named {clip!r}")
        if not tks:
            raise core.InputError(f"session {session!r}: no clips (.mov, .mp4 or .m4v) in {folder}")
        scale = rio.read_calibration(folder)
        all_rows, provs, counts = [], [], []
        for take in tks:
            inputs, prov = real_inputs(folder, take, clicks, cmap, hfov_deg, air_temp_c, sw, session)
            res = analyse(inputs, sport, surf, settings=(sw,), cmap=cmap)
            rows = res["settings"][sw.name]["rows"]
            if scale is not None:
                for r in rows:
                    if r.get("landing_cov") is not None:
                        r["landing_cov"] = uc.widen(np.asarray(r["landing_cov"]), scale).tolist()
            all_rows += rows
            provs.append(prov)
            counts.append(res["shared"].counts)
        out.update(label="REAL: rows carry MEASURED or PREDICTED", rows=all_rows, counts=counts,
                   provenance={"session": session, "clicks": {"file": cp.name, "source": clicks.source,
                                                              "clicked_by": clicks.clicked_by, "clip": clicks.clip,
                                                              "frame": clicks.frame},
                               "clips": provs, "note": note, "temperature_c": air_temp_c, "calibration": scale},
                   map_table=cm.map_table(cmap), map_warnings=cmap.warnings, assumed=assumed_constants(sport, surface))
        stem = f"run-{folder.name}"
    p = rio.write_json(out, json_path, stem=stem)
    if not quiet:
        rows = out["rows"]
        nb = sum(1 for r in rows if r.get("t_bounce_s") is not None)
        print(f"rallytrack run: {len(rows)} shot rows, {nb} with a first bounce; label {out['label']}; report only.")
        for r in rows:
            if r.get("landing_x_m") is not None:
                print(f"  {r['shot_id']}: {r['label']} landing ({r['landing_x_m']:.2f}, {r['landing_y_m']:.2f}) m "
                      f"+- ({r['landing_sd_x_m']:.2f}, {r['landing_sd_y_m']:.2f}) {r['in_out']} {r['bounce_method']}")
        print(f"wrote {p}")
    return core.EXIT_PASS, out
