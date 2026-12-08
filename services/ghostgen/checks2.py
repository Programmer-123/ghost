"""The checks behind `python -m ghostgen.validate2`: ghostgen v2's rows, with their bars from prereg.py. Owner: aryan.

Simulation rows (VS1 to VS4) run on MOCK players (v2synth.py): every number they print is MOCK, model outputs
included, and the generator's settings are ASSUMED. Real rows run on the pro clips (REFERENCE data; v2's numbers
on them are PREDICTED, never MEASURED), half by half (split.py):

    SCORE  V1 to V4, the pre-registered bars, judged here once
    TUNE   T1 to T4, the same numbers on the half every design choice was made on: "tuned on", REPORT only
    ALL    A1 to A4, the same on every usable swing: "a look, not a test" (the design saw v1's results on them)

A bar is never changed here to make a check pass. Rows reuse v1's Check record, statuses and line format.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ghostgen import ASSUMED, MOCK, PREDICTED, REFERENCE, body, evaluate, io, prodata, split, v2, v2synth
from ghostgen import prereg as pre
from ghostgen import prior as pr
from ghostgen import synthetic as syn
from ghostgen.basis import Basis
from ghostgen.checks import FAIL, NOT_RUN, PASS, REPORT, Check, near_max, near_range, not_run

SEED_STRIDE = 100000
HALF_LABEL = {split.SCORE: f"{PREDICTED} on {REFERENCE} pro clips, SCORE half",
              split.TUNE: f"{PREDICTED} on {REFERENCE} pro clips, TUNE half: tuned on",
              "ALL": f"{PREDICTED} on {REFERENCE} pro clips, all usable swings: a look, not a test"}
HALF_IDS = {split.SCORE: "V", split.TUNE: "T", "ALL": "A"}


def _mean(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def _p(a: np.ndarray, b: np.ndarray) -> float:
    return evaluate.paired_less(a, b)[0]


def signflip_p(means: np.ndarray, draws: int = 200000, seed: int = 0) -> float:
    """One-sided p that the cluster means are below 0, by sign flipping: the share of the 2^n sign patterns whose
    mean is at most the observed one (every pattern for n up to 20, else a seeded draw)."""
    m = np.asarray(means, dtype=float)
    m = m[np.isfinite(m)]
    n = len(m)
    if n == 0:
        return float("nan")
    if n <= 20:
        signs = 1.0 - 2.0 * ((np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1)
    else:
        signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(draws, n))
    return float(np.mean(signs @ m / n <= m.mean() + 1e-12))


def clustered(a: np.ndarray, b: np.ndarray, groups: np.ndarray) -> tuple[int, int, float]:
    """(clusters where a is below b on average, clusters, sign-flip p): the paired comparison with each player
    or clip counted once, so swings of one cluster are not treated as independent."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    g = np.asarray(groups)
    means = np.array([np.nanmean(d[g == k]) for k in dict.fromkeys(g.tolist())])
    return int(np.sum(means < 0)), len(means), signflip_p(means)


def _cl(a: np.ndarray, b: np.ndarray, groups: np.ndarray, what: str) -> tuple[str, dict[str, Any]]:
    k, n, p = clustered(a, b, groups)
    return f"{k} of {n} {what}, sign-flip p = {p:.2g}", {"below": k, "of": n, "p": p}


def _bone_mm(res: dict[str, Any]) -> float:
    b = res.get("bone_err_m")
    return float("nan") if b is None or not np.isfinite(b).any() else 1000.0 * float(np.nanmax(b))


def settings_row() -> Check:
    """S2: v2's settings, chosen by hand (ASSUMED), so the doc can quote them."""
    return Check("S2", "v2 settings (chosen by hand, fixed in the code)",
                 f"population basis and prior rank 1 to {pre.PRIOR_RANK_CAP} by {pr.FOLDS}-fold held-out PPCA "
                 f"likelihood, folds keeping clips whole; directions' pooling strength nu on {len(pr.NU_GRID)} values "
                 f"from {pr.NU_GRID[0]:g} to {pr.NU_GRID[-1]:g} and infinity; own directions 0 to {pr.MAX_OWN} by "
                 f"{pr.OWN_FOLDS}-fold held-out likelihood; feature noise on {v2.NOISE_SWINGS} training swings, floor "
                 f"0.5 deg, 5 mm, 0.05 m/s; blend weight on {len(v2.ALPHAS)} values 0 to 1 by {v2.INNER_FOLDS}-fold "
                 f"nested CV over clips ({v2.INNER_PER} swings of each inner player with {v2.INNER_MIN} or more); band "
                 f"at {100 * pre.BAND_LEVEL:.0f}%; a player needs {pre.MIN_UNIT} swings; a verdict needs "
                 f"{pre.MIN_VERDICT_SWINGS} held-out swings and {pre.MIN_VERDICT_PLAYERS} players", "none", REPORT,
                 ASSUMED, {"rank_cap": pre.PRIOR_RANK_CAP, "max_own": pr.MAX_OWN, "alphas": list(v2.ALPHAS),
                           "nu_grid": list(pr.NU_GRID), "noise_swings": v2.NOISE_SWINGS})


# ---- the rows of one half (or one MOCK population) ------------------------------------------------------------

def level_text(levels: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """What the population level chose in each fold: ranks (and cap hits), nu, rho and the blend weight."""
    ranks = [lv["rank"] for lv in levels.values()]
    caps = sum(bool(lv["cap_hit"]) for lv in levels.values())
    nus = [lv["nu"] for lv in levels.values()]
    rhos = [lv["rho"] for lv in levels.values()]
    alphas = [lv["alpha"] for lv in levels.values()]
    scales = [lv["band_scale"] for lv in levels.values()]
    nu_txt = ", ".join("inf" if not np.isfinite(v) else f"{v:.3g}" for v in nus)
    text = (f"prior rank {min(ranks)} to {max(ranks)} (cap {pre.PRIOR_RANK_CAP} hit in {caps} of {len(ranks)} "
            f"folds); nu {nu_txt}; carry-over rho {min(rhos):.3f} to {max(rhos):.3f}; blend weight on v2 "
            f"{', '.join(f'{a:g}' for a in alphas)}; band scale {min(scales):.2f} to {max(scales):.2f}")
    nums = {"ranks": ranks, "cap_hits": caps, "nu": nus, "rho": rhos, "alpha": alphas, "band_scale": scales}
    return text, nums


def half_rows(prefix: str, res: dict[str, Any], label: str, verdict: bool, what_scored: str) -> list[Check]:
    """The four bar rows (verdicts, or REPORT when verdict is False) and the REPORT rows of one half."""
    out: list[Check] = []
    n = int(len(res["v2"]))
    players = sorted(set(res["unit"].tolist()))
    tag = "" if verdict else " (REPORT only)"

    def status(ok: bool) -> str:
        return (PASS if ok else FAIL) if verdict else REPORT

    p_e1, p_eb = _p(res["edit"], res["v1_edit"]), _p(res["edit"], res["base"])
    ok1 = bool(p_e1 < pre.P_BAR and p_eb < pre.P_BAR)
    out.append(Check(f"{prefix}1", f"edit task{tag}: turn the player's previous swing into this one from this one's "
                     f"five contact features ({what_scored})",
                     f"v2 edit {_mean(res['edit']):.2f} cm, v1 model edit {_mean(res['v1_edit']):.2f} cm, base "
                     f"unchanged {_mean(res['base']):.2f} cm; p(v2 below v1 edit) = {p_e1:.2g}; p(v2 below base) = "
                     f"{p_eb:.2g}", "Wilcoxon p below 0.05 against v1's edit and against the base", status(ok1), label,
                     {"v2_edit_cm": _mean(res["edit"]), "v1_edit_cm": _mean(res["v1_edit"]),
                      "base_cm": _mean(res["base"]), "p_v1": p_e1, "p_base": p_eb, "swings": n},
                     bool(verdict and ok1 and max(p_e1, p_eb) >= 0.045),
                     "" if ok1 or not verdict else "Cause: see the d row (what each part adds)."))
    p2 = _p(res["blend"], res["knn"])
    ok2 = bool(p2 < pre.P_BAR)
    out.append(Check(f"{prefix}2", f"rebuild task{tag}: the whole swing from its five contact features, v2 (blend "
                     f"included) against the averaged ghost ({what_scored})",
                     f"v2 {_mean(res['blend']):.2f} cm, averaged ghost {_mean(res['knn']):.2f} cm; Wilcoxon p = "
                     f"{p2:.2g}", "Wilcoxon p below 0.05", status(ok2), label,
                     {"v2_cm": _mean(res["blend"]), "knn_cm": _mean(res["knn"]), "p": p2, "swings": n},
                     bool(verdict and ok2 and p2 >= 0.045),
                     "" if ok2 or not verdict else "Cause: see the d row (what each part adds)."))
    ratio = res["blend"] / res["mean"]
    med = float(np.nanmedian(ratio))
    by_player = {u: float(np.nanmedian(ratio[res["unit"] == u])) for u in players}
    worst = max(by_player, key=lambda u: by_player[u])
    ok3 = bool(med <= pre.V3_MEDIAN_MAX and by_player[worst] <= pre.V3_PLAYER_MAX)
    out.append(Check(f"{prefix}3", f"safety{tag}: v2's error over the mean swing's, median over swings and within "
                     "each player",
                     f"median {med:.3f}; worst player {worst} {by_player[worst]:.3f}; players over "
                     f"{pre.V3_PLAYER_MAX:g}: {sum(v > pre.V3_PLAYER_MAX for v in by_player.values())} of "
                     f"{len(players)}", f"median at most {pre.V3_MEDIAN_MAX:.2f}, every player at most "
                     f"{pre.V3_PLAYER_MAX:.2f}", status(ok3), label,
                     {"median": med, "by_player": by_player}, bool(verdict and ok3 and (
                         near_max(med, pre.V3_MEDIAN_MAX) or near_max(by_player[worst], pre.V3_PLAYER_MAX))),
                     "" if ok3 or not verdict else f"Cause: player {worst} (see the d row)."))
    cov = float(np.nansum(res["cov_in"]) / np.nansum(res["cov_all"]))
    cov_p = {u: float(np.nansum(res["cov_in"][res["unit"] == u]) / np.nansum(res["cov_all"][res["unit"] == u]))
             for u in players}
    ok4 = bool(pre.V4_LO <= cov <= pre.V4_HI)
    out.append(Check(f"{prefix}4", f"band{tag}: held-out body joint positions inside v2's {100 * pre.BAND_LEVEL:.0f}% "
                     "band (3-D ellipsoid)",
                     f"{100 * cov:.1f}% (by player {100 * min(cov_p.values()):.0f}% to "
                     f"{100 * max(cov_p.values()):.0f}%)", f"between {100 * pre.V4_LO:.0f}% and {100 * pre.V4_HI:.0f}%",
                     status(ok4), label, {"coverage": cov, "by_player": cov_p},
                     bool(verdict and ok4 and near_range(cov, pre.V4_LO, pre.V4_HI)),
                     "" if ok4 or not verdict else ("Cause: the band is too narrow for these swings."
                                                    if cov < pre.V4_LO else "Cause: the band is too wide.")))
    unit, clip = res["unit"], res.get("clip", res["unit"])
    gap = res["edit"] - res["v2"]
    corr = float(np.corrcoef(res["edit"], res["v2"])[0, 1]) if n > 2 else float("nan")
    pm_b, pm_e = _p(res["mean"], res["base"]), _p(res["mean"], res["v1_edit"])
    t_e, n_e = _cl(res["edit"], res["base"], unit, "players")
    out.append(Check(f"{prefix}1x", "behind the edit row: V1 passes but does not test editing. v2's edit against its "
                     "own rebuild from the features alone, and the player's plain mean swing (no features, no previous "
                     "swing) against the same base and v1's edit",
                     f"v2 edit minus v2 posterior {_mean(gap):+.2f} cm (correlation {corr:.3f}); mean swing "
                     f"{_mean(res['mean']):.2f} cm: p(mean swing below base) = {pm_b:.2g}, p(mean swing below v1 edit) "
                     f"= {pm_e:.2g}; v2 edit below the base: {t_e}", "none", REPORT, label,
                     {"edit_minus_posterior_cm": _mean(gap), "corr": corr, "p_mean_base": pm_b,
                      "p_mean_v1_edit": pm_e, "edit_vs_base_by_player": n_e}))
    t_bp, n_bp = _cl(res["blend"], res["knn"], unit, "players")
    t_bc, n_bc = _cl(res["blend"], res["knn"], clip, "clips")
    t_pp, n_pp = _cl(res["v2"], res["knn"], unit, "players")
    t_pc, n_pc = _cl(res["v2"], res["knn"], clip, "clips")
    t_xp, n_xp = _cl(res["blend"], res["v2"], unit, "players")
    out.append(Check(f"{prefix}2x", "behind the rebuild row, counting each player (tracker slot) and each clip once "
                     "(the swing-level Wilcoxon p in the rebuild row treats swings as independent): v2's blend against "
                     "the averaged ghost, v2's posterior alone against the averaged ghost, and the blend against the "
                     "posterior (what the averaged ghost adds inside the blend)",
                     f"blend below averaged ghost: {t_bp}; {t_bc}; posterior alone below averaged ghost "
                     f"{_mean(res['v2']):.2f} against {_mean(res['knn']):.2f} cm: {t_pp}; {t_pc}; blend below "
                     f"posterior: {t_xp}", "none", REPORT, label,
                     {"blend_by_player": n_bp, "blend_by_clip": n_bc, "posterior_by_player": n_pp,
                      "posterior_by_clip": n_pc, "blend_vs_posterior_by_player": n_xp}))
    ratio_all = res["blend"] / res["mean"]
    over5, over0 = float(np.nanmean(ratio_all > 1.05)), float(np.nanmean(ratio_all > 1.0))
    medians = {u: float(np.nanmedian(ratio_all[unit == u])) for u in players}
    out.append(Check(f"{prefix}3x", "behind the safety row: the bar is each player's median ratio, not every swing",
                     f"every player's median ratio at most {max(medians.values()):.3f}; swings with v2 more than 5% "
                     f"worse than the mean swing {100 * over5:.1f}%, worse at all {100 * over0:.1f}%", "none", REPORT,
                     label, {"max_player_median": max(medians.values()), "share_over_1_05": over5,
                             "share_over_1": over0}))
    cov_sorted = sorted(cov_p.values())
    out.append(Check(f"{prefix}4x", "behind the band row: the band is centred on v2's posterior, not on the blended "
                     "ghost the rebuild row scores; coverage of each player, lowest first",
                     ", ".join(f"{100 * c:.0f}%" for c in cov_sorted), "none", REPORT, label,
                     {"by_player_sorted": cov_sorted}))
    out.append(Check(f"{prefix}b", "the blend written on the player's own bones (ghost_frames) and scored the same "
                     "way, against the blend's curve before bone projection (what every other row scores)",
                     f"bone-fixed {_mean(res['bone_blend']):.2f} cm, before projection {_mean(res['blend']):.2f} cm",
                     "none", REPORT, label, {"bone_fixed_cm": _mean(res["bone_blend"]),
                                             "before_projection_cm": _mean(res["blend"])}))
    t_np, n_np = _cl(res["bone_blend"], res["bone_knn"], unit, "players")
    t_nc, n_nc = _cl(res["bone_blend"], res["bone_knn"], clip, "clips")
    out.append(Check(f"{prefix}bx", "the blend, the averaged ghost and the mean swing all written on the player's own "
                     "bones and scored the same way (added after the lead's review, so the b row is a fair "
                     "comparison); blend below averaged ghost on bones, each player and each clip counted once",
                     f"blend {_mean(res['bone_blend']):.2f} cm, averaged ghost {_mean(res['bone_knn']):.2f} cm, mean "
                     f"swing {_mean(res['bone_mean']):.2f} cm; blend below averaged ghost: {t_np}; {t_nc}", "none",
                     REPORT, label, {"bone_blend_cm": _mean(res["bone_blend"]), "bone_knn_cm": _mean(res["bone_knn"]),
                                     "bone_mean_cm": _mean(res["bone_mean"]), "by_player": n_np, "by_clip": n_nc}))
    p_post = _p(res["v2"], res["knn"])
    p_hand = _p(res["hand"], res["knn"])
    out.append(Check(f"{prefix}d", "what each part adds, mean error in cm: the player's pooled prior alone (no "
                     "features), the v2 posterior (features, soft), the blend, the hand position at contact instead of "
                     "the five features (closed form, a different input: the hitting wrist at contact is one of the "
                     "scored joints, so it hands the model part of the answer), the averaged ghost, the mean swing, "
                     "v1's model; then the same 0.2 s before contact",
                     f"prior {_mean(res['prior']):.2f}, posterior {_mean(res['v2']):.2f}, blend "
                     f"{_mean(res['blend']):.2f}, hand {_mean(res['hand']):.2f}, averaged ghost "
                     f"{_mean(res['knn']):.2f}, "
                     f"mean swing {_mean(res['mean']):.2f}, v1 {_mean(res['v1']):.2f}; at -0.2 s: posterior "
                     f"{_mean(res['v2_at']):.2f}, blend {_mean(res['blend_at']):.2f}, averaged ghost "
                     f"{_mean(res['knn_at']):.2f}, mean swing {_mean(res['mean_at']):.2f}, v1 "
                     f"{_mean(res['v1_at']):.2f}; "
                     f"p(posterior below averaged ghost) = {p_post:.2g}; p(hand below averaged ghost) = {p_hand:.2g}",
                     "none", REPORT, label,
                     {k + "_cm": _mean(res[k]) for k in ("prior", "v2", "blend", "hand", "knn", "mean", "v1", "v2_at",
                                                         "blend_at", "knn_at", "mean_at", "v1_at")}
                     | {"p_posterior": p_post, "p_hand": p_hand}))
    text, nums = level_text(res["levels"])
    q = res["own_q"]
    out.append(Check(f"{prefix}s", "settings learnt inside the training folds, and the players' own posteriors",
                     f"{text}; own directions outside the basis: mean {_mean(q):.2f}, at the cap of {pr.MAX_OWN} for "
                     f"{100 * float(np.mean(q >= pr.MAX_OWN)):.0f}% of held-out swings; share of the mean pooled "
                     f"{_mean(res['mean_pooled']):.2f}, of the directions {_mean(res['dir_pooled']):.2f}; posterior "
                     f"settled {100 * _mean(res['converged']):.1f}% (of which stalled, no step of the line search "
                     f"helped: {100 * _mean(res['stalled']):.1f}% of all; stopped by the tolerance "
                     f"{100 * (_mean(res['converged']) - _mean(res['stalled'])):.1f}%); own directions at the cap for "
                     f"{int(np.sum(q >= pr.MAX_OWN))} of {len(q)} swings; features measurable "
                     f"{100 * _mean(res['measured']):.1f}%; blended ghosts written on the player's own bones: "
                     f"largest bone error {_bone_mm(res):.2g} mm", "none", REPORT, label,
                     nums | {"own_q_mean": _mean(q), "own_q_cap_share": float(np.mean(q >= pr.MAX_OWN)),
                             "bone_err_mm": _bone_mm(res), "stalled": _mean(res["stalled"]),
                             "own_q_cap_count": int(np.sum(q >= pr.MAX_OWN)),
                             "mean_pooled": _mean(res["mean_pooled"]), "dir_pooled": _mean(res["dir_pooled"]),
                             "converged": _mean(res["converged"]), "levels": res["levels"]}))
    same = max(float(np.nanmax(np.abs(res["knn"] - res["v1_knn"]))), float(np.nanmax(np.abs(res["mean"] -
                                                                                              res["v1_mean"]))),
               float(np.nanmax(np.abs(res["base"] - res["v1_base"]))))
    out.append(Check(f"{prefix}c", "v2's averaged ghost, mean swing and base swing against v1's own on the same "
                     "swings (largest difference, cm; 0 means the baselines are v1's)", f"{same:.2g} cm", "none",
                     REPORT, label, {"max_diff_cm": same}))
    return out


# ---- simulation (MOCK) ------------------------------------------------------------------------------------------

def generator_row() -> Check:
    return Check("S3", "the MOCK players (chosen by hand, not measured)", v2synth.settings_text(), "none", REPORT,
                 ASSUMED, {"players": v2synth.PLAYERS, "swings": v2synth.SWINGS, "noise_m": v2synth.NOISE_M})


def synthetic(seed_set: int = 0, settings: v2synth.Settings = v2synth.Settings()) -> list[Check]:
    """VS1 to VS4 on MOCK players. Seed set k moves every seed by 100000 k."""
    base = SEED_STRIDE * int(seed_set)
    pl = syn.planted()
    basis = pl.basis
    out = [settings_row(), generator_row()]
    sw = v2synth.players("structured", 31 + base, pl, settings)
    res = v2.run_half(sw, basis, seed=int(seed_set), v1=True, min_unit=min(pre.MIN_UNIT, settings.swings))
    n = len(res["v2"])
    p1, p2 = _p(res["blend"], res["v1"]), _p(res["blend"], res["knn"])
    ok = bool(p1 < pre.P_BAR and p2 < pre.P_BAR)
    out.append(Check("VS1", f"planted shared and personal structure, rebuild ({n} held-out swings, "
                     f"{len(res['units'])} players): v2 (blend included) against v1 and the averaged ghost; favoured "
                     "by construction: the generator plants v2's own model (a shared basis plus personal directions)",
                     f"v2 {_mean(res['blend']):.3f} cm, v1 {_mean(res['v1']):.3f} cm, averaged ghost "
                     f"{_mean(res['knn']):.3f} cm; p(v2 below v1) = {p1:.2g}; p(v2 below averaged ghost) = {p2:.2g}",
                     "Wilcoxon p below 0.05 against each", PASS if ok else FAIL, MOCK,
                     {"v2_cm": _mean(res["blend"]), "v1_cm": _mean(res["v1"]), "knn_cm": _mean(res["knn"]),
                      "p_v1": p1, "p_knn": p2}, bool(ok and max(p1, p2) >= 0.045),
                     "" if ok else "Cause: see VS1d."))
    text, nums = level_text(res["levels"])
    out.append(Check("VS1d", "the same swings: v2 posterior alone, the pooled prior alone, the edit task (v2, v1, "
                     "base), the mean swing, and what the folds chose",
                     f"posterior {_mean(res['v2']):.3f}, prior {_mean(res['prior']):.3f}, mean swing "
                     f"{_mean(res['mean']):.3f} cm; edit v2 {_mean(res['edit']):.3f}, v1 {_mean(res['v1_edit']):.3f}, "
                     f"base {_mean(res['base']):.3f} cm; own directions mean {_mean(res['own_q']):.2f}; {text}", "none",
                     REPORT, MOCK, nums | {"posterior_cm": _mean(res["v2"]), "prior_cm": _mean(res["prior"]),
                                          "edit_cm": _mean(res["edit"]), "v1_edit_cm": _mean(res["v1_edit"])}))
    cov = float(np.nansum(res["cov_in"]) / np.nansum(res["cov_all"]))
    ok3 = pre.VS3_LO <= cov <= pre.VS3_HI
    out.append(Check("VS3", f"band coverage on VS1's held-out swings at its nominal {100 * pre.BAND_LEVEL:.0f}%",
                     f"{100 * cov:.1f}%", f"between {100 * pre.VS3_LO:.0f}% and {100 * pre.VS3_HI:.0f}%",
                     PASS if ok3 else FAIL, MOCK, {"coverage": cov}, bool(ok3 and near_range(cov, pre.VS3_LO,
                                                                                             pre.VS3_HI)),
                     "" if ok3 else ("Cause: the band is too narrow; the 3-D errors have heavier tails than the "
                                     "Gaussian band assumes, or the doubt in the learnt directions is left out."
                                     if cov < pre.VS3_LO else "Cause: the band is too wide.")))
    sw = v2synth.players("none", 32 + base, pl, settings)
    res0 = v2.run_half(sw, basis, seed=int(seed_set), v1=False, min_unit=min(pre.MIN_UNIT, settings.swings))
    med = float(np.nanmedian(res0["blend"] / res0["mean"]))
    med_post = float(np.nanmedian(res0["v2"] / res0["mean"]))
    ok2 = med <= pre.VS2_MEDIAN_MAX
    text0, nums0 = level_text(res0["levels"])
    out.append(Check("VS2", f"no shared direction (players identical; {len(res0['v2'])} held-out swings): "
                     "v2 (blend included) over the mean swing, median ratio",
                     f"{med:.3f} (posterior alone {med_post:.3f}; {text0})", f"at most {pre.VS2_MEDIAN_MAX:.2f}",
                     PASS if ok2 else FAIL, MOCK, nums0 | {"median": med, "median_posterior": med_post},
                     bool(ok2 and near_max(med, pre.VS2_MEDIAN_MAX)), "" if ok2 else "Cause: see the row's settings."))
    pooled = {}
    for sc, seed in (("nothing", 33), ("identical", 34)):
        swx = v2synth.players(sc, seed + base, pl, settings)
        x = np.stack([s.item.w for s in swx])
        g = np.array([s.unit for s in swx])
        pop = pr.fit(x, g, seed=int(seed_set))
        pers = [pr.personal(pop, x[g == u], join=False) for u in dict.fromkeys(g.tolist())]
        light = [pr.personal(pop, x[g == u], own=False, heavy=False, join=False) for u in dict.fromkeys(g.tolist())]
        best = max(pop.nu_table, key=lambda r: r[1]) if pop.nu_table else (float("inf"), 0.0)
        at_inf = pop.nu_table[-1][1] if pop.nu_table else 0.0
        pooled[sc] = {"mean": float(np.mean([p.mean_pooled for p in pers])),
                      "mean_light": float(np.mean([p.mean_pooled for p in light])),
                      "scaled_share": float(np.mean([p.scale > 1.0 for p in pers])),
                      "loglik_best_minus_inf": float(best[1] - at_inf),
                      "between_dirs": int(np.sum(np.diag(pop.T) > 1e-6 * np.mean(np.diag(pop.W)))),
                      "swings_per_player": int(np.median([p.n for p in pers])),
                      "dirs": float(np.mean([p.dir_pooled for p in pers])), "nu": pop.nu, "rank": pop.L,
                      "nu_table": pop.nu_table}
    a, b = pooled["nothing"], pooled["identical"]
    ok4 = bool(a["mean"] <= pre.VS4_NOTHING_MAX and a["dirs"] <= pre.VS4_NOTHING_MAX
               and b["mean"] >= pre.VS4_IDENTICAL_MIN and b["dirs"] >= pre.VS4_IDENTICAL_MIN)
    fails = [k for k, bad in (("nothing-shared mean", a["mean"] > pre.VS4_NOTHING_MAX),
                              ("nothing-shared directions", a["dirs"] > pre.VS4_NOTHING_MAX),
                              ("identical mean", b["mean"] < pre.VS4_IDENTICAL_MIN),
                              ("identical directions", b["dirs"] < pre.VS4_IDENTICAL_MIN)) if bad]
    nu_t = {k: ("inf" if not np.isfinite(v["nu"]) else f"{v['nu']:.3g}") for k, v in pooled.items()}
    lo_edge = 1.1 * pre.VS4_IDENTICAL_MIN  # within 10% of the bar, as v1's near_range
    marg = bool(near_max(a["mean"], pre.VS4_NOTHING_MAX) or near_max(a["dirs"], pre.VS4_NOTHING_MAX)
                or pre.VS4_IDENTICAL_MIN <= b["mean"] < lo_edge or pre.VS4_IDENTICAL_MIN <= b["dirs"] < lo_edge)
    out.append(Check("VS4", "empirical Bayes pooling: share of each player's mean and directions taken from the "
                     "population, when players share nothing and when they are identical",
                     f"nothing shared: mean {a['mean']:.3f}, directions {a['dirs']:.3f} (nu {nu_t['nothing']}, rank "
                     f"{a['rank']}); identical: mean {b['mean']:.3f}, directions {b['dirs']:.3f} (nu "
                     f"{nu_t['identical']}, rank {b['rank']})",
                     f"nothing shared at most {pre.VS4_NOTHING_MAX:.2f}; identical at least "
                     f"{pre.VS4_IDENTICAL_MIN:.2f}",
                     PASS if ok4 else FAIL, MOCK, pooled, bool(ok4 and marg),
                     "" if ok4 else f"FAIL on: {', '.join(fails)}; causes in VS4d."))
    out.append(Check("VS4d", "behind VS4: the mean's pooled share with the scale-up heuristic switched off, the share "
                     "of players whose scale is above 1, the marginal likelihood of nu at its best point minus at "
                     "infinity (no personal departure), the basis directions where empirical Bayes put the "
                     "between-player spread above zero, and swings per player (the directions' pooled share is "
                     "nu / (nu + swings - 1))",
                     f"nothing shared: {a['mean_light']:.3f}, {100 * a['scaled_share']:.0f}%, "
                     f"{a['loglik_best_minus_inf']:+.1f}, {a['between_dirs']} of {a['rank']}, "
                     f"{a['swings_per_player']}; identical: {b['mean_light']:.3f}, "
                     f"{100 * b['scaled_share']:.0f}%, {b['loglik_best_minus_inf']:+.1f}, {b['between_dirs']} of "
                     f"{b['rank']}, {b['swings_per_player']}", "none", REPORT, MOCK,
                     {"nothing": a, "identical": b}))
    return out


# ---- real data -------------------------------------------------------------------------------------------------

def pro_swings(root: Path, basis: Basis) -> tuple[list[v2.Swing], dict[str, int]]:
    data = prodata.load(root, basis)
    sw = [v2.Swing(evaluate.item(s.prep, s.feats), s.unit, s.clip, np.asarray(s.feats, dtype=float))
          for s in data.swings]
    return sw, {name: c["usable"] for name, c in data.counts.items() if c["usable"] > 0}


def real(root: Path = io.PRO_DIR, halves: tuple[str, ...] = (split.TUNE, split.SCORE, "ALL"), seed: int = 0,
         log: Any = None) -> list[Check]:
    """V1 to V4 on the SCORE half (verdicts), and the same numbers on TUNE and on all usable swings (REPORT)."""
    root = Path(root)
    L = HALF_LABEL[split.SCORE]
    bars = {"1": "Wilcoxon p below 0.05 against v1's edit and against the base", "2": "Wilcoxon p below 0.05",
            "3": "median at most 1.00, every player at most 1.05", "4": "between 70% and 90%"}
    whats = {"1": "edit task", "2": "rebuild task, v2 (blend included) against the averaged ghost",
             "3": "safety: v2 over the mean swing", "4": "band coverage"}
    if not (root / "swings.json").is_file():
        why = f"no pro swings at {root}; scored 0 of 0 usable swings"
        return [settings_row()] + [not_run(f"V{k}", whats[k], bars[k], why, L) for k in "1234"]
    basis = Basis()
    sw, usable = pro_swings(root, basis)
    assign = split.halves(list(usable))
    out = [settings_row()]
    counts = []
    for h in (split.TUNE, split.SCORE):
        names = split.clips_in(assign, h)
        part = [s for s in sw if s.clip in names]
        big = v2.units_of(part, pre.MIN_UNIT)
        counts.append(f"{h} {len(names)} clips, {len(part)} usable swings, {len(big)} players with {pre.MIN_UNIT} or "
                      f"more ({sum(len(v) for v in big.values())} swings)")
    out.append(Check("R5", "the fixed split (split.py, a hash of each clip's name)", "; ".join(counts) +
                     f"; of {len(sw)} usable swings in {len(usable)} clips", "none", REPORT,
                     f"{REFERENCE} pro clips, counts", {"split": assign}))
    for h in halves:
        part = sw if h == "ALL" else [s for s in sw if assign.get(s.clip) == h]
        units = v2.units_of(part, pre.MIN_UNIT)
        n_sw = sum(len(v) for v in units.values())
        label = HALF_LABEL[h]
        prefix = HALF_IDS[h]
        if n_sw < pre.MIN_VERDICT_SWINGS or len(units) < pre.MIN_VERDICT_PLAYERS:
            why = (f"{n_sw} held-out swings and {len(units)} players, under the {pre.MIN_VERDICT_SWINGS} swings and "
                   f"{pre.MIN_VERDICT_PLAYERS} players a verdict needs; scored 0 of {len(part)} usable swings")
            if h == split.SCORE:
                out += [not_run(f"V{k}", whats[k], bars[k], why, label) for k in "1234"]
            else:
                out.append(Check(f"{prefix}0", "no rows", f"NOT RUN: {why}", "none", REPORT, label))
            continue
        if log:
            log(f"{h}: {n_sw} swings of {len(units)} players")
        res = v2.run_half(part, basis, seed=seed, v1=True, log=log)
        scored = f"scored {len(res['v2'])} of {len(part)} usable swings, {len(units)} players"
        out += half_rows(prefix, res, label, h == split.SCORE, scored)
        if h == split.SCORE:
            out += score_extras(sw, assign, part, res, basis, seed, log)
    return out


# ---- REPORT rows added after review, printed on the SCORE half only ---------------------------------------------

PEOPLE = ("aitken", "asal", "binns", "coll", "elhammamy", "elias", "elsherbini", "elshorbagy", "elwelily", "farag",
          "gaultier", "gohar", "hesham", "massaro", "momen", "oncins", "sobhy")  # ASSUMED: surnames in clip names


def _people(clip: str) -> set[str]:
    return set(clip.split("-")) & set(PEOPLE)


def mix_errors(part: list[v2.Swing], basis: Basis) -> dict[str, np.ndarray]:
    """For every player with MIN_UNIT or more swings: (swings, len(ALPHAS)) errors, cm, of the model-free mix
    a x (the player's mean swing without the held-out one) + (1 - a) x (the averaged ghost), a in v2.ALPHAS."""
    out = {}
    for u, idx in v2.units_of(part, pre.MIN_UNIT).items():
        items = [part[i].item for i in idx]
        x = np.stack([it.w for it in items])
        scale_cm = 100.0 * float(np.median([it.torso_m for it in items]))
        rows = []
        for i, it in enumerate(items):
            own = [items[j] for j in range(len(items)) if j != i]
            wk, wm = v2.knn_weights(own, it.feats), np.delete(x, i, axis=0).mean(axis=0)
            phi = basis.phi(it.tau)
            rows.append([evaluate.error(body.rebuild(basis, a * wm + (1 - a) * wk, it.tau, phi), it, scale_cm)[0]
                         for a in v2.ALPHAS])
        out[u] = np.array(rows)
    return out


def score_extras(sw: list[v2.Swing], assign: dict[str, str], part: list[v2.Swing], res: dict[str, Any],
                 basis: Basis, seed: int = 0, log: Any = None) -> list[Check]:
    """V2m: the model-free mix of the mean swing and the averaged ghost, its weight chosen on TUNE. V2p: the SCORE
    run again with each clip's population fitted without the other clips that show the same named player."""
    L = HALF_LABEL[split.SCORE]
    order = list(dict.fromkeys(res["unit"].tolist()))
    tune = [s for s in sw if assign.get(s.clip) == split.TUNE]
    et = np.concatenate(list(mix_errors(tune, basis).values()))
    table = et.mean(axis=0)
    k = int(np.argmin(table))
    a = v2.ALPHAS[k]
    es = mix_errors(part, basis)
    mix = np.concatenate([es[u][:, k] for u in order])
    p_mix = _p(mix, res["knn"])
    t_bm, n_bm = _cl(res["blend"], mix, res["unit"], "players")
    rows = [Check("V2m", "a model-free mix, a x the player's mean swing + (1 - a) x the averaged ghost, a chosen on "
                  "TUNE (leave one swing out within each TUNE player), on the same SCORE swings: how low the rebuild "
                  "bar is, and whether v2 clears more than that",
                  f"a = {a:g}: mix {_mean(mix):.2f} cm, averaged ghost {_mean(res['knn']):.2f} cm, swing-level p(mix "
                  f"below averaged ghost) = {p_mix:.2g}; v2's blend {_mean(res['blend']):.2f} cm below the mix: {t_bm}",
                  "none", REPORT, L, {"alpha": a, "tune_table": table.tolist(), "mix_cm": _mean(mix),
                                      "p_mix_knn": p_mix, "blend_vs_mix_by_player": n_bm})]
    units = v2.units_of(part, pre.MIN_UNIT)
    by_clip: dict[str, list[str]] = {}
    for u in order:
        by_clip.setdefault(part[units[u][0]].clip, []).append(u)
    got: dict[str, dict[str, np.ndarray]] = {}
    dropped: dict[str, list[str]] = {}
    for clip, us in by_clip.items():
        drop = sorted({s.clip for s in part if s.clip != clip and _people(s.clip) & _people(clip)})
        train = [s for s in part if s.clip != clip and s.clip not in drop]
        level = v2.fit_level(train, basis, seed, True)
        dropped[clip] = drop
        for u in us:
            idx = units[u]
            got[u] = v2.score_unit(level, [part[i].item for i in idx], np.stack([part[i].feats for i in idx]), basis)
        if log:
            log(f"  person-disjoint {clip}: dropped {', '.join(drop) or 'nothing'}")
    blend = np.concatenate([got[u]["blend"] for u in order])
    post = np.concatenate([got[u]["v2"] for u in order])
    knn = np.concatenate([got[u]["knn"] for u in order])
    t_b, n_b = _cl(blend, knn, res["unit"], "players")
    p_b = _p(blend, knn)
    n_drop = sum(len(v) for v in dropped.values())
    rows.append(Check("V2p", "the same SCORE swings with each clip's population also fitted without the other "
                      "clips that show the same named player (names from the clip names, ASSUMED); folds and halves "
                      "otherwise split clips, not people",
                      f"{n_drop} clip drops over {len(dropped)} folds; blend {_mean(blend):.2f} cm, posterior "
                      f"{_mean(post):.2f} cm, averaged ghost {_mean(knn):.2f} cm; blend below averaged ghost: {t_b}; "
                      f"swing-level p = {p_b:.2g}", "none", REPORT, L,
                      {"dropped": dropped, "blend_cm": _mean(blend), "posterior_cm": _mean(post),
                       "knn_cm": _mean(knn), "by_player": n_b, "p_swing": p_b}))
    return rows


# ---- the court test (report only; not run in this build) --------------------------------------------------------

def heading(basis: Basis, w: np.ndarray) -> float:
    """The direction (radians, atan2(z, x)) of the hip line (half of right hip minus left hip) at contact."""
    from ghostgen import body

    h = body.rebuild(basis, w, np.array([0.0]))[0, body.HIP_POINT]
    return float(np.arctan2(h[2], h[0]))


def turn_weights(w: np.ndarray, k: int, angle: float) -> np.ndarray:
    """Weights of the same swing turned by angle (radians) about the vertical, in the floor plane (x, z)."""
    from ghostgen import body

    w3 = np.asarray(w, dtype=float).reshape(body.N_PTS, 3, k).copy()
    c, s = np.cos(angle), np.sin(angle)
    x, z = w3[:, 0].copy(), w3[:, 2].copy()
    w3[:, 0], w3[:, 2] = c * x - s * z, s * x + c * z
    return w3.reshape(-1)


def turned(basis: Basis, s: v2.Swing, target: float, hand: str, height: float | None) -> v2.Swing | None:
    """A court swing turned about the vertical so its hip line at contact points as the pro population's does
    (the pro clips have no court: each swing faces +z with the pelvis, prodata.py), its features re-measured in
    that frame. None when they can't be measured."""
    from ghostgen import model as gmodel

    angle = target - heading(basis, s.item.w)
    w = turn_weights(s.item.w, basis.k, angle)
    pts = s.item.points.copy()
    c, sn = np.cos(angle), np.sin(angle)
    pts[..., 0], pts[..., 2] = c * s.item.points[..., 0] - sn * s.item.points[..., 2], \
        sn * s.item.points[..., 0] + c * s.item.points[..., 2]
    f = gmodel.swing_features(basis, w, s.item.torso_m, hand, height)
    if not np.isfinite(f).all():
        return None
    it = evaluate.Item(s.item.id, w, s.item.tau, pts, s.item.torso_m, f[: len(evaluate.NAMES)], s.item.swing,
                       s.item.t_hit)
    return v2.Swing(it, s.unit, s.clip, f)


def court(train: str, test: str, sessions_dir: Path | None = None, pro_dir: Path = io.PRO_DIR,
          population: list[v2.Swing] | None = None, seed: int = 0) -> list[Check]:
    """The pre-registered court test for v2: the population level from the pro clips (REFERENCE), the player's
    own level from the training session, then every swing of the test session rebuilt from its five contact
    features and compared with the averaged ghost built from the training session."""
    from ghostgen import model as gmodel
    from ghostgen.checks import MIN_COURT_TEST

    basis = Basis()
    try:
        a, b = io.load_session(train, sessions_dir), io.load_session(test, sessions_dir)
    except io.GhostIOError as exc:
        return [not_run("C2", "the v2 court test", "v2's mean error below the averaged ghost's, Wilcoxon p below 0.05",
                        f"{exc}; scored 0 of 0 drives", PREDICTED)]
    hand, height = a["hand"], a["height_m"]
    mock = any(bool(s["table"].mock) or any((sw.get("metadata") or {}).get("synthetic")
                                            for sw, _ in s["swings"].values()) for s in (a, b))
    label = MOCK if mock or population is not None else PREDICTED

    def items(sess: dict[str, Any]) -> list[v2.Swing]:
        got = []
        for swing, t_hit in sess["swings"].values():
            try:
                p = body.prepare(swing, t_hit, basis, hand)
            except body.BodyError:
                continue
            f = gmodel.swing_features(basis, p.w, p.torso_m, hand, height)
            if np.isfinite(f).all():
                got.append(v2.Swing(evaluate.item(p, f, swing), "player", "player", f))
        return got

    if hand != "R":
        return [not_run("C2", "the v2 court test", "v2's mean error below the averaged ghost's, Wilcoxon p below 0.05",
                        "the pro population is right-handed (left-handers mirrored); a left-handed session needs the "
                        "player's swings mirrored first, which this build does not do", label)]
    tr, te = items(a), items(b)
    what = (f"train the player's own level on {train}, rebuild each swing of {test} from its five contact features: "
            "v2 (blend included) against the averaged ghost (8 nearest of the training swings)")
    bar = "v2's mean error below the averaged ghost's, Wilcoxon p below 0.05"
    counts = f"{len(tr)} of {len(a['swings'])} {train} drives and {len(te)} of {len(b['swings'])} {test} drives usable"
    if len(tr) < gmodel.MIN_SWINGS or len(te) < MIN_COURT_TEST:
        return [not_run("C2", what, bar, f"too few usable swings ({counts}; a verdict needs {gmodel.MIN_SWINGS} to "
                        f"train on and {MIN_COURT_TEST} to test)", label)]
    if population is None:
        if not (Path(pro_dir) / "swings.json").is_file():
            return [not_run("C2", what, bar, f"no pro swings at {pro_dir} to learn the prior from; {counts}", label)]
        population, _ = pro_swings(Path(pro_dir), basis)
    if len(population) < 8:
        return [not_run("C2", what, bar, f"no population to learn the prior from ({len(population)} pro swings at "
                        f"{pro_dir}); {counts}", label)]
    target = heading(basis, np.mean([s.item.w for s in population], axis=0))
    tr = [t for t in (turned(basis, s, target, hand, height) for s in tr) if t is not None]
    te = [t for t in (turned(basis, s, target, hand, height) for s in te) if t is not None]
    if len(tr) < gmodel.MIN_SWINGS or len(te) < MIN_COURT_TEST:
        return [not_run("C2", what, bar, f"too few swings measurable once turned to the pro heading ({len(tr)} and "
                        f"{len(te)}; {counts})", label)]
    level = v2.fit_level(population, basis, seed, True, hand, height)
    own_w = np.stack([s.item.w for s in tr])
    own = [s.item for s in tr]
    rig = v2.rig_for(basis, own, hand, height)
    torso = float(np.median([it.torso_m for it in own]))
    alpha = 1.0 if level.alpha is None else level.alpha
    e2, ek = [], []
    for s in te:
        it = s.item
        w2, _, _ = v2.rebuild(level, own_w, it.feats, rig)
        wk = v2.knn_weights(own, it.feats)
        phi = basis.phi(it.tau)
        e2.append(evaluate.error(body.rebuild(basis, alpha * w2 + (1 - alpha) * wk, it.tau, phi), it, 100 * torso)[0])
        ek.append(evaluate.error(body.rebuild(basis, wk, it.tau, phi), it, 100 * torso)[0])
    e2a, eka = np.array(e2), np.array(ek)
    p, n = evaluate.paired_less(e2a, eka)
    ok = bool(_mean(e2a) < _mean(eka) and p < pre.P_BAR)
    return [Check("C2", f"{what} ({counts}; population {len(population)} swings)",
                  f"v2 {_mean(e2a):.2f} cm, averaged ghost {_mean(eka):.2f} cm; Wilcoxon p = {p:.2g} over {n} swings",
                  bar, PASS if ok else FAIL, label, {"v2_cm": _mean(e2a), "knn_cm": _mean(eka), "p": p,
                                                     "alpha": alpha, "rank": level.pop.L, "train": len(tr),
                                                     "test": n})]
