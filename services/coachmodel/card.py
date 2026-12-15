"""The what-if card: one player, one candidate, the predicted chain body -> launch -> outcome, and the decision.
Owner: aryan.

Every number on a card is a forecast of the coach model (NET) for a SIMULATED player, so the card is labelled MOCK
and carries "report_only": true. The decision is the plain-code rule of decide.py, never the model's own.
"""

from __future__ import annotations

import numpy as np

from coachmodel import decide as D
from coachmodel import features as F
from coachmodel import metrics as M
from coachmodel import params as P
from coachmodel import tails


def instruction_text(cand: int) -> str:
    j, s, d = int(F.CAND_SLOT[cand]), float(F.CAND_SIGN[cand]), float(F.CAND_DOSE[cand])
    word = "more" if s > 0 else "less"
    return f"{P.SLOTS[j].replace('_', ' ')}: a little {word}, by {d:g} of your own shot-to-shot spread"


def _in_rate_change(shots: np.ndarray, prior, launch: np.ndarray) -> float:
    v, a, b = shots[:, 0], shots[:, 1], shots[:, 2]
    vm, am, bm = v.mean(), a.mean(), b.mean()
    base = tails.run(prior.physics, prior.geom, v, a, b).inn.mean()
    vv = vm * (1 + launch[0]) + (v - vm) * np.exp(launch[3])
    aa = am + launch[1] + (a - am) * np.exp(launch[4])
    bb = bm + launch[2] + (b - bm) * np.exp(launch[5])
    return float(tails.run(prior.physics, prior.geom, vv, aa, bb).inn.mean() - base)


def make_card(x, h: dict, i: int, cand: int, guards: dict, decision: str, truth_G: float | None = None) -> dict:
    """A card for player i of inputs x, candidate cand, from a NET forecast h (NetPredictor.forecast(x))."""
    j, s, d = int(F.CAND_SLOT[cand]), float(F.CAND_SIGN[cand]), float(F.CAND_DOSE[cand])
    lv = np.array([x.level[i]])
    mu, sd = float(h["mu"][i, cand]), float(max(h["sd"][i, cand], P.SD_FLOOR))
    ssd = float(x.score_sd[i])
    body, body_sd = h["body_mu"][i, cand], h["body_sd"][i, cand]
    lm = h["launch_mu"][i, cand]
    card = {
        "label": P.MOCK, "report_only": True,
        "player": {"level": P.LEVELS[int(x.level[i])], "observed_shots": int(len(x.shots[i]))},
        "instruction": instruction_text(cand),
        "candidate": {"slot": P.SLOTS[j], "sign": int(s), "dose_own_sd": d},
        "predicted_body_change_own_sd": {P.SLOTS[k]: round(float(body[k]), 3) for k in range(P.K)},
        "predicted_body_change_sd": {P.SLOTS[k]: round(float(body_sd[k]), 3) for k in range(P.K)},
        "predicted_launch_change": {"speed_pct": round(100 * float(lm[0]), 2), "elevation_deg": round(float(lm[1]), 3),
                                    "direction_deg": round(float(lm[2]), 3),
                                    "spread_ratio_speed": round(float(np.exp(lm[3])), 3),
                                    "spread_ratio_elevation": round(float(np.exp(lm[4])), 3),
                                    "spread_ratio_direction": round(float(np.exp(lm[5])), 3)},
        "predicted_outcome": {"tail_replay_gain_own_sd": round(float(h["tail_mean"][i, cand]), 3),
                              "gain_own_sd": round(mu, 3), "gain_pts": round(mu * ssd, 3),
                              "interval80_own_sd": [round(mu - P.Z80 * sd, 3), round(mu + P.Z80 * sd, 3)],
                              "interval80_pts": [round((mu - P.Z80 * sd) * ssd, 3), round((mu + P.Z80 * sd) * ssd, 3)],
                              "in_rate_change": round(_in_rate_change(x.shots[i], x.priors[i], lm), 3)},
        "p_better": round(float(M.p_better(np.array(mu), np.array(sd))), 3),
        "p_worse": round(float(M.p_worse(np.array(mu), np.array(sd))), 3),
        "executability": {"envelope_margin_own_sd": round(float(x.query[i, cand, F.QUERY_NAMES.index("margin")]), 3),
                          "predicted_achieved_to_target": round(float(body[j] / (s * d)), 3)},
        "change_size": {"dose_own_sd": d, "predicted_cued_shift_nu": round(float(body[j] * x.sd[i, j]), 3)},
        "guards": {k: bool(v[i, cand]) for k, v in guards.items()},
        "bars": {"try": bool(D.try_bar(h["mu"][i:i + 1], h["sd"][i:i + 1], lv)[0, cand]),
                 "full": bool(D.full_bar(h["mu"][i:i + 1], h["sd"][i:i + 1], lv)[0, cand])},
        "decision": decision,
    }
    if truth_G is not None:
        card["simulator_truth_G_mock"] = round(float(truth_G), 3)
    return card


def first_decision(x, h: dict, i: int, guards: dict) -> tuple[int, str]:
    """The loop's first move for player i: the allowed TRY candidate of highest utility, graded; or "no change"
    with the allowed candidate of highest utility shown for reference."""
    lv = np.array([x.level[i]])
    mu, sd = h["mu"][i:i + 1], np.maximum(h["sd"][i:i + 1], P.SD_FLOOR)
    allowed = guards["all"][i:i + 1]
    u = D.utility(mu, lv)
    ok = allowed & D.try_bar(mu, sd, lv)
    if ok.any():
        c = int(np.argmax(np.where(ok, u, -np.inf)[0]))
        g = D.grade(bool(D.full_bar(mu, sd, lv)[0, c]), bool(x.shared[i, F.CAND_SLOT[c]]), int(x.level[i]))
        return c, f"try ({g}): test one block of {P.TEST_SHOTS} shots against {P.TEST_SHOTS} control shots"
    c = int(np.argmax(np.where(allowed, u, -np.inf)[0])) if allowed.any() else int(np.argmax(u[0]))
    return c, "no change: no allowed candidate passes the TRY bar"
