"""Known-answer checks of the architecture zoo (ZOO.md 6), run by `python -m coachmodel.validate --synthetic`.
Owner: aryan.

numpy checks: the synergy projector recovers a planted quiet subspace; exact conditioning against a brute-force
joint Gaussian; `conj` on one observation is precision weighting; every Rho has unit diagonal and is positive
definite; with no blocks the update returns the prior. torch checks (SKIPPED without torch): the TWIN composition
against its formula on a hand example; the pair bias changes nothing when its last layer is zero; every option
off reproduces NET's initial weights and forward pass exactly. `zoo_results_rows` prints a zoo results file's bars.
The torch checks live in zoo_net.py (this module never imports torch). Every number is MOCK.
"""

from __future__ import annotations

import numpy as np

from coachmodel import io
from coachmodel import params as P
from coachmodel import synergy as Y
from coachmodel import update as U

SEED = P.SEED_DEFAULT


def _row(cid: str, what: str, value: str, bar: str, ok: bool | None) -> dict:
    return {"id": cid, "what": what, "value": value, "bar": bar,
            "status": "REPORT" if ok is None else ("PASS" if ok else "FAIL"), "label": P.MOCK}


def synergy_recovery(draws: int = 200, ratio: float = 0.1, n: int = 60) -> tuple[float, float, float]:
    """Largest principal angle (deg) between P_low's subspace and the planted one: median, 95th percentile, max."""
    r = np.random.default_rng([SEED, P.PURPOSE["validate"], 31])
    worst = []
    for _ in range(draws):
        x, u = Y.planted_shots(r, n, ratio)
        p = Y.low_projector(Y.correlation(x[None]))[0]
        est = np.linalg.eigh(p)[1][:, -2:]
        worst.append(float(Y.principal_angles_deg(est, u).max()))
    a = np.array(worst)
    return float(np.median(a)), float(np.percentile(a, 95)), float(a.max())


def random_problem(r: np.random.Generator, n: int, c: int = P.N_CAND, kind: str = "dense"):
    m, s = r.normal(0, 0.3, (n, c)), r.uniform(0.05, 0.5, (n, c))
    if kind == "dense":
        a = r.normal(0, 1, (n, c, 5))
        rho = U.normalise(np.einsum("nck,ndk->ncd", a, a) + np.eye(c)[None])
    else:
        rho = None
    cand = -np.ones((n, 3), int)
    for i in range(n):
        k = int(r.integers(0, 4))
        cand[i, :k] = r.choice(c, k, replace=False)
    return m, s, rho, cand, r.normal(0, 0.4, (n, 3)), r.uniform(0.1, 0.4, (n, 3)), r.choice(P.ZOO_PHI_GRID, n)


def conditioning_error(n: int = 40) -> float:
    r = np.random.default_rng([SEED, P.PURPOSE["validate"], 32])
    m, s, rho, cand, y, se, phi = random_problem(r, n)
    mu, sd = U.condition(m, s, cand, y, se, phi, rho)
    err = 0.0
    for i in range(n):
        t = [int(c) for c in cand[i] if c >= 0]
        if not t:
            err = max(err, float(np.abs(mu[i] - m[i]).max()), float(np.abs(sd[i] - s[i]).max()))
            continue
        k = len(t)
        rm, rs = U.conditioning_reference(m[i], s[i], rho[i], t, y[i, :k], (phi[i] * se[i, :k]) ** 2)
        err = max(err, float(np.abs(mu[i] - rm).max()), float(np.abs(sd[i] - rs).max()))
    return err


def conj_error() -> float:
    r = np.random.default_rng([SEED, P.PURPOSE["validate"], 33])
    err = 0.0
    for _ in range(50):
        m, s = r.normal(0, 0.3, (1, P.N_CAND)), r.uniform(0.05, 0.5, (1, P.N_CAND))
        t, y, se = int(r.integers(P.N_CAND)), float(r.normal()), float(r.uniform(0.1, 0.5))
        cand = np.array([[t, -1, -1]])
        mu, sd = U.condition(m, s, cand, np.array([[y, 0, 0]]), np.array([[se, 1, 1]]), np.ones(1))
        pm, ps = U.precision_weight(float(m[0, t]), float(s[0, t]), y, se)
        others = np.delete(np.arange(P.N_CAND), t)
        err = max(err, abs(mu[0, t] - pm), abs(sd[0, t] - ps), float(np.abs(mu[0, others] - m[0, others]).max()),
                  float(np.abs(sd[0, others] - s[0, others]).max()))
    return err


def rho_checks() -> tuple[float, float]:
    """Worst |diag - 1| and smallest eigenvalue over conj, emp, emp by relation class and kal on random inputs."""
    r = np.random.default_rng([SEED, P.PURPOSE["validate"], 34])
    mats = [np.eye(P.N_CAND)]
    e = r.normal(0, 1, (300, P.N_CAND)) + r.normal(0, 1, (300, 1))
    mats += [U.emp_rho(e), U.emp_rho_by_class(e)]
    nt = 20
    layers = [(r.normal(0, 0.3, (P.ZOO_KAL_HIDDEN, nt)), r.normal(0, 0.1, P.ZOO_KAL_HIDDEN)),
              (r.normal(0, 0.3, (P.ZOO_KAL_HIDDEN, P.ZOO_KAL_HIDDEN)), r.normal(0, 0.1, P.ZOO_KAL_HIDDEN)),
              (r.normal(0, 1.0, (P.ZOO_KAL_RANK, P.ZOO_KAL_HIDDEN)), r.normal(0, 0.1, P.ZOO_KAL_RANK))]
    kal = U.KalLoadings(np.zeros(nt), np.ones(nt), layers)
    mats += list(kal.rho(r.normal(0, 1, (3, P.N_CAND, nt))))
    diag = max(float(np.abs(np.diag(m) - 1.0).max()) for m in mats)
    lo = min(float(np.linalg.eigvalsh(0.5 * (m + m.T)).min()) for m in mats)
    return diag, lo


def no_blocks_error() -> float:
    r = np.random.default_rng([SEED, P.PURPOSE["validate"], 35])
    m, s = r.normal(0, 0.3, (5, P.N_CAND)), r.uniform(0.05, 0.5, (5, P.N_CAND))
    cand = -np.ones((5, 3), int)
    mu, sd = U.condition(m, s, cand, np.zeros((5, 3)), np.ones((5, 3)), np.ones(5), np.eye(P.N_CAND))
    return float(max(np.abs(mu - m).max(), np.abs(sd - s).max()))


def checks() -> list[dict]:
    med, p95, mx = synergy_recovery()
    rows = [_row("Z1", "synergy: P_low recovers a planted 2-D quiet subspace (n = 60, variance ratio 0.1, 200 draws)",
                 f"largest principal angle: median {med:.1f} deg, 95th percentile {p95:.1f}, max {mx:.1f}",
                 "95th percentile < 15 deg", p95 < 15.0)]
    e = conditioning_error()
    rows.append(_row("Z2", "exact update: conditioning against a brute-force joint Gaussian (40 players, dense Rho)",
                     f"max error {e:.1e}", "<= 1e-9", e <= 1e-9))
    e = conj_error()
    rows.append(_row("Z3", "conj on one observation is precision weighting; untested candidates keep the prior",
                     f"max error {e:.1e}", "<= 1e-12", e <= 1e-12))
    d, lo = rho_checks()
    rows.append(_row("Z4", "every Rho (conj, emp, emp by relation class, kal) has unit diagonal and is positive "
                     "definite", f"max |diag - 1| {d:.1e}; smallest eigenvalue {lo:.2e}", "<= 1e-12 and > 1e-6",
                     d <= 1e-12 and lo > 1e-6))
    e = no_blocks_error()
    rows.append(_row("Z5", "no blocks: the update returns the prior unchanged", f"max change {e:.1e}", "== 0",
                     e == 0.0))
    try:
        import importlib.util
        have_torch = importlib.util.find_spec("torch") is not None
    except ImportError:
        have_torch = False
    if not have_torch:
        for cid, what in (("Z6", "TWIN composition"), ("Z7", "pair bias zero"), ("Z8", "options off = NET")):
            rows.append({**_row(cid, what, "torch is not installed", "-", None), "status": "SKIPPED"})
        return rows
    from coachmodel import zoo_net as Z
    e = Z.check_twin_formula()
    rows.append(_row("Z6", "TWIN composition against its formula on a hand example (float32)", f"max error {e:.1e}",
                     "<= 1e-5", e <= 1e-5))
    e = Z.check_pair_bias_zero()
    rows.append(_row("Z7", "SYN pair bias with its last layer zero changes nothing", f"max change {e:.1e}", "<= 1e-6",
                     e <= 1e-6))
    same, e = Z.check_options_off()
    rows.append(_row("Z8", "every option off is NET: same initial weights from the same seed, same forward pass",
                     f"initial weights identical: {same}; max output difference {e:.1e}", "identical and == 0",
                     same and e == 0.0))
    return rows


def zoo_results_rows(path: str) -> list[dict]:
    res = io.read_json(path)
    rows = []
    if res.get("label") != P.MOCK or res.get("report_only") is not True:
        rows.append(_row("ZR0", "zoo results file is labelled MOCK and report only", "missing", "present", False))
    for b in res.get("bars", []):
        st = b["status"]
        rows.append({"id": b["id"], "what": f"zoo ({res.get('mode')}): {b['what']} [{b['where']}]",
                     "value": b["value"], "bar": b["bar"], "status": st if st in ("PASS", "FAIL") else "REPORT",
                     "label": P.MOCK})
    for k in res.get("kill_rules", []):
        rows.append({"id": k["id"], "what": f"zoo kill rule: {k.get('what', '')}", "value": k.get("value", ""),
                     "bar": "FIRED or NOT FIRED", "status": "REPORT", "label": P.MOCK, "kill": k["status"]})
    return rows


__all__ = ["checks", "conditioning_error", "conj_error", "no_blocks_error", "rho_checks", "synergy_recovery",
           "zoo_results_rows"]
