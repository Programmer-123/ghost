"""python -m coachmodel.validate --synthetic: known-answer checks of the simulator, features and decision rule.
Owner: aryan.

    python -m coachmodel.validate --synthetic [--json PATH] [--results PATH] [--zoo-results PATH] [--zoo-only]

One line per check: id, what it checks, the value measured, the bar, PASS or FAIL (REPORT where there is no bar).
Exit 1 if any check FAILs. With --results, the bar table of a bake-off results.json is printed as further rows
(a bar that FAILed there FAILs here too). There is no --real mode: the real-data test needs instructed blocks on
court that have not been recorded (see docs/frontier/COACHMODEL.md). Every number is MOCK. One thread, < 4 minutes.
Phase 2 adds the architecture zoo's known-answer checks Z1 to Z8 (zoo_checks.py) and, with --zoo-results, the bar
table of a zoo_results.json; --zoo-only runs only those.
"""

from __future__ import annotations

import argparse
import inspect
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy import integrate
from scipy.stats import norm

from coachmodel import data
from coachmodel import decide as D
from coachmodel import features as F
from coachmodel import io
from coachmodel import metrics as M
from coachmodel import params as P
from coachmodel import protocol as L
from coachmodel import sim
from coachmodel import tails
from coachmodel.packs import make_named_pack, make_random_pack

SEED = P.SEED_DEFAULT


def _row(cid: str, what: str, value: str, bar: str, ok: bool | None) -> dict:
    return {"id": cid, "what": what, "value": value, "bar": bar,
            "status": "REPORT" if ok is None else ("PASS" if ok else "FAIL"), "label": P.MOCK}


def _packs() -> list:
    return [make_named_pack(n) for n in P.NAMED_PACKS] + [make_random_pack(P.RANDOM_PACK_SEED0 + i) for i in range(6)]


def _players(n: int, world: str = "nominal", n_mc: int = 100):
    out = []
    for pi, pack in enumerate(_packs()):
        for i in range(n):
            pl, dr = sim.make_player(pack, (SEED, P.PURPOSE["validate"], pi, i), world, P.LEVELS[i % 3], n_mc)
            out.append((pack, pl, dr))
    return out


def slow_wall(v, a, b, geom, dt=2e-5):
    """Reference: step the flight in time until the ball reaches the plane (no closed form), interpolate there."""
    ar, br = np.radians(a), np.radians(b)
    vx, vz, vy = v * np.cos(ar) * np.cos(br), v * np.cos(ar) * np.sin(br), v * np.sin(ar)
    x = z = 0.0
    y = geom["y0"]
    while True:
        xn, zn, yn = x + vx * dt, z + vz * dt, y + vy * dt - 0.5 * P.G_ACC * dt * dt
        vy -= P.G_ACC * dt
        if xn >= geom["D"]:
            f = (geom["D"] - x) / (xn - x)
            return z + f * (zn - z), max(y + f * (yn - y), P.FLOOR_M)
        x, z, y = xn, zn, yn


def slow_box(v, a, b, geom, dt=2e-5):
    """Reference: step until the floor; record the height when the ball passes the net (floor if it never does)."""
    ar, br = np.radians(a), np.radians(b)
    vh, vy = v * np.cos(ar), v * np.sin(ar)
    vx, vz = vh * np.cos(br), vh * np.sin(br)
    x = z = 0.0
    y, h_net = geom["y0"], None
    while True:
        xn, zn, yn = x + vx * dt, z + vz * dt, y + vy * dt - 0.5 * P.G_ACC * dt * dt
        vy -= P.G_ACC * dt
        if h_net is None and xn >= geom["x_n"] and yn > 0.0:
            h_net = y + (yn - y) * (geom["x_n"] - x) / (xn - x)
        if yn <= 0.0:
            f = y / (y - yn)
            return x + f * (xn - x), z + f * (zn - z), (h_net if h_net is not None else P.FLOOR_M)
        x, z, y = xn, zn, yn


def check_simulator(n_players: int = 6) -> list[dict]:
    rows = []
    pls = _players(n_players)
    err = max(float(np.abs(pl.A_p @ pl.h + pl.o_p - pl.beta).max()) for _, pl, _ in pls)
    rows.append(_row("V1", "aim constraint A_p h + o_p = beta_p (compensated habit)", f"max error {err:.2e} deg",
                     "<= 1e-8", err <= 1e-8))
    grad_err = 0.0
    for pack, pl, _ in pls:
        gvec = pack.Q @ (pl.h_opt - pl.x_star)  # gradient of the efficiency exponent at h_opt
        null = np.linalg.svd(pl.A_p)[2][2:]  # directions that keep the aim fixed
        grad_err = max(grad_err, float(np.abs(null @ gvec).max()), float(np.abs(pl.A_p @ pl.h_opt + pl.o_p).max()))
    rows.append(_row("V2", "h_opt is the constrained optimum: no first-order gain along aim-preserving directions",
                     f"max {grad_err:.2e}", "<= 1e-8", grad_err <= 1e-8))
    nulls = _players(2, "null")
    gmax = max(float(np.abs(sim.truth(pk, pl, dr).G).max()) for pk, pl, dr in nulls)
    rows.append(_row("V3", "null world: every cue's true gain is exactly 0", f"max |G| {gmax:.1e}", "== 0",
                     gmax == 0.0))
    pack, pl, dr = pls[0]
    t1, t2 = sim.truth(pack, pl, dr), sim.truth(pack, pl, dr)
    base = sim.shots(pack, pl, dr)
    zero = sim.shots(pack, pl, dr, np.zeros((3, P.K)), np.zeros(3))
    crn = np.array_equal(t1.G, t2.G) and all(np.array_equal(zero[k][c], base[k][0])
                                             for k in ("v", "a") for c in range(3))
    rows.append(_row("V4", "common random numbers: the truth repeats exactly and a zero cue replays the baseline",
                     "identical" if crn else "differs", "identical", crn))
    lin = 0.0
    sat = 1.0
    bound = 0.0
    for pack, pl, _ in pls[:12]:
        big = sim.Player(**{**vars(pl), "R": np.full_like(pl.R, 1e9)})
        _, g = sim.cue_shifts(pack, big)
        want = F.CAND_SIGN * F.CAND_DOSE * pl.sd[F.CAND_SLOT] * pl.lam[F.CAND_SLOT]
        lin = max(lin, float(np.abs(g / want - 1.0).max()))
        _, g = sim.cue_shifts(pack, pl)
        R = pl.R[F.CAND_SLOT, (F.CAND_SIGN > 0).astype(int)]
        bound = max(bound, float((np.abs(g) / R).max()))
        _, gh = sim.cue_shifts(pack, pl, F.CAND_SLOT, F.CAND_SIGN, F.CAND_DOSE * 1e4)
        sat = min(sat, float((np.abs(gh) / R).min()))
    rows.append(_row("V5", "dose scaling: with an unlimited envelope the achieved shift is linear in dose",
                     f"max relative error {lin:.1e}", "<= 1e-6", lin <= 1e-6))
    rows.append(_row("V6", "envelope saturation: |g| <= R always, and |g| -> R for a huge dose",
                     f"max |g|/R {bound:.4f}; min |g|/R at dose x 1e4 {sat:.4f}", "<= 1 and >= 0.999",
                     bound <= 1.0 + 1e-12 and sat >= 0.999))
    miss = 0.0
    for pack, pl, dr in pls:
        vbar = float(sim.shots(pack, pl, dr, tau=np.zeros(2))["v"].mean())
        a0, b0 = tails.aim_angles(pack.physics, pack.geom, vbar)
        out = tails.run(pack.physics, pack.geom, np.array([vbar]), np.array([a0]), np.array([b0]))
        miss = max(miss, float(np.hypot(out.miss_u, out.miss_v)[0]))
    rows.append(_row("V7", "aim solver: the solved angles hit the target at the player's mean speed",
                     f"max miss {miss:.2e} m", "<= 1e-6", miss <= 1e-6))
    r = np.random.default_rng([SEED, P.PURPOSE["validate"], 99])
    werr = berr = 0.0
    wg = P.NAMED_SETTINGS["wall_drive"]["geom"]
    bg = P.NAMED_SETTINGS["net_serve"]["geom"]
    for _ in range(25):
        v, a, b = r.uniform(8, 45), r.uniform(-8, 20), r.uniform(-15, 15)
        x_ref, y_ref = slow_wall(v, a, b, wg)
        fast = tails.wall(np.array([v]), np.array([a]), np.array([b]), wg)
        werr = max(werr, abs(fast.miss_u[0] + wg["x_t"] - x_ref), abs(fast.miss_v[0] + wg["y_t"] - y_ref))
        v, a, b = r.uniform(25, 50), r.uniform(-10, 8), r.uniform(-6, 6)
        X, Z, hn = slow_box(v, a, b, bg)
        fast = tails.box(np.array([v]), np.array([a]), np.array([b]), bg)
        ar, br = np.radians(a), np.radians(b)
        t_n = bg["x_n"] / (v * np.cos(ar) * np.cos(br))
        h_fast = max(bg["y0"] + v * np.sin(ar) * t_n - 0.5 * P.G_ACC * t_n * t_n, P.FLOOR_M)
        berr = max(berr, abs(fast.miss_v[0] + bg["x_t"] - X), abs(fast.miss_u[0] + bg["z_t"] - Z), abs(h_fast - hn))
    rows.append(_row("V8", "tails against a slow time-stepping reference (wall; box landing point and net height)",
                     f"max error wall {werr:.1e} m, box {berr:.1e} m", "<= 0.01 m", werr <= 0.01 and berr <= 0.01))
    return rows


def check_features() -> list[dict]:
    src = Path(F.__file__).read_text(encoding="utf-8")
    imports_sim = bool(re.search(r"^\s*(from|import)\s+coachmodel(\.sim\b|\s+import\s+.*\bsim\b)", src, re.M)
                       or re.search(r"\bPlayer\b", src))
    allowed = {"ObsShots", "Observed", "PlayerFeatures", "PackPrior", "BlockRecord", "np.ndarray", "float", "int",
               "list[BlockRecord]", "list[tuple[ObsShots, ObsShots]]", "list[ObsShots]", "np.ndarray | None"}
    bad = []
    for name, fn in inspect.getmembers(F, inspect.isfunction):
        if fn.__module__ != F.__name__:
            continue
        for p in inspect.signature(fn).parameters.values():
            ann = p.annotation if isinstance(p.annotation, str) else getattr(p.annotation, "__name__", "")
            if ann and ann not in allowed:
                bad.append(f"{name}({p.name}: {ann})")
    pack = make_named_pack("wall_drive")
    pl, dr = sim.make_player(pack, (SEED, P.PURPOSE["validate"], 50, 0), "nominal", "club", 100)
    sh = sim.observed_baseline(pack, pl)
    from coachmodel.packs import prior
    obs = F.Observed(sh, pl.z, pl.level, sim.r_obs(pl), prior(pack))
    f1 = F.player_features(obs)
    other = sim.Player(**{**vars(pl), "kappa": 0.1, "x_star": pl.x_star + 5.0, "lam": pl.lam * 0.2, "rho": 0.0})
    f2 = F.player_features(F.Observed(sh, other.z, other.level, obs.R_obs, prior(pack)))
    same = all(np.array_equal(getattr(f1, k), getattr(f2, k)) for k in ("f_player", "f_sens", "f_slots"))
    ok = not imports_sim and not bad and same
    return [_row("V9", "features are functions of observed arrays and the pack prior only",
                 f"imports the simulator: {imports_sim}; non-observable arguments: {bad or 'none'}; "
                 f"hidden change alters features: {not same}", "no, none, no", ok)]


def check_guards() -> list[dict]:
    r = np.random.default_rng([SEED, P.PURPOSE["validate"], 7])
    n = 300
    g = D.GuardInputs(level=r.integers(0, 3, n), shared=r.random((n, P.K)) < 0.5,
                      forbidden=np.column_stack([r.integers(0, P.K, n), r.choice([-1, 1], n)]), band=np.ones(n),
                      mean=r.normal(0, 1.5, (n, P.K)), opt=r.normal(0, 0.3, (n, P.K)),
                      sd=r.uniform(0.2, 1.0, (n, P.K)), R_obs=r.uniform(0.5, 3.0, (n, P.K, 2)))
    a = D.guards(g)["all"]
    j, s, d = F.CAND_SLOT, F.CAND_SIGN, F.CAND_DOSE
    forb = a[(g.forbidden[:, 0:1] == j) & (g.forbidden[:, 1:2] == s)].any()
    bud = np.where(g.shared[:, j], np.array([3.0, 2.0, 1.0])[g.level][:, None],
                   np.array([1.0, 1.0, 0.5])[g.level][:, None])
    over = a[d[None] > bud].any()
    feas = a[d[None] * g.sd[:, j] > 0.9 * g.R_obs[:, j, (s > 0).astype(int)]].any()
    m = (g.mean - g.opt)[:, j]
    wrong = g.shared[:, j] & (np.abs(m) > 1.0) & (np.sign(m) == s)
    leave = g.shared[:, j] & (np.abs(m) <= 1.0) & (np.abs(m + s * d * g.sd[:, j]) > 1.0)
    dirn = a[wrong | leave].any()
    ok = not (forb or over or feas or dirn) and a.any()
    return [_row("V10", "decision guards: forbidden, budget by level, feasibility, shared-rule direction",
                 f"violations: forbidden {forb}, budget {over}, feasibility {feas}, direction {dirn}; "
                 f"{a.mean():.2f} of candidates allowed", "no violation", ok)]


def check_crps() -> list[dict]:
    err = 0.0
    for mu, sd, y in ((0.0, 1.0, 0.3), (0.4, 0.2, -0.1), (-1.0, 2.5, 3.0)):
        f = lambda t: (norm.cdf(t, mu, sd) - (t >= y)) ** 2  # noqa: E731
        num = integrate.quad(f, -40, y, limit=200)[0] + integrate.quad(f, y, 40, limit=200)[0]
        err = max(err, abs(num - float(M.crps_gauss(np.array(mu), np.array(sd), np.array(y)))))
    return [_row("V11", "Gaussian CRPS against numerical integration", f"max error {err:.1e}", "<= 1e-6",
                 err <= 1e-6)]


def check_m0_null(per_level: int = 100) -> list[dict]:
    sizes = {"test_per_level": per_level, "n_mc_test": 50}
    w = data.generate("validate_null", [make_named_pack("wall_drive")],
                      [(0, (SEED, P.PURPOSE["validate"], 77, i), lv) for i, lv in
                       enumerate(lv for lv in P.LEVELS for _ in range(sizes["test_per_level"]))],
                      "null", sizes["n_mc_test"], "test", True, procs=1)
    recs = L.run_m0(w)
    k = sum(r.kept >= 0 for r in recs)
    p, lo, hi = M.wilson(k, len(recs))
    return [_row("V12", "M0 false-keep rate in a small null world", f"{k}/{len(recs)} = {p:.3f} (95% {lo:.3f} to "
                 f"{hi:.3f})", f"<= {P.VALIDATE_M0_NULL_FALSE_KEEP}", p <= P.VALIDATE_M0_NULL_FALSE_KEEP)]


def check_results(path: str) -> list[dict]:
    res = io.read_json(path)
    rows = []
    if res.get("label") != P.MOCK or res.get("report_only") is not True:
        rows.append(_row("R0", "results file is labelled MOCK and report only", "missing", "present", False))
    for b in res.get("bars", []):
        st = b["status"]
        rows.append({"id": b["id"], "what": f"bake-off ({res.get('mode')}): {b['what']} [{b['where']}]",
                     "value": b["value"], "bar": b["bar"], "status": st if st in ("PASS", "FAIL") else "REPORT",
                     "label": P.MOCK})
    for k in res.get("kill_rules", []):
        rows.append({"id": k["id"], "what": f"kill rule: {k.get('what', '')}", "value": k.get("value", ""),
                     "bar": "FIRED or NOT FIRED", "status": "REPORT", "label": P.MOCK, "kill": k["status"]})
    return rows


def run(results: str | None = None, zoo_results: str | None = None, zoo_only: bool = False) -> list[dict]:
    from coachmodel import zoo_checks
    rows = [] if zoo_only else check_simulator() + check_features() + check_guards() + check_crps() + check_m0_null()
    if results:
        rows += check_results(results)
    rows += zoo_checks.checks()
    if zoo_results:
        rows += zoo_checks.zoo_results_rows(zoo_results)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coachmodel.validate")
    ap.add_argument("--synthetic", action="store_true", help="run the known-answer checks (the only mode)")
    ap.add_argument("--json")
    ap.add_argument("--results", help="a bake-off results.json whose bar table to print")
    ap.add_argument("--zoo-results", help="a zoo_results.json (python -m coachmodel zoo) whose bar table to print")
    ap.add_argument("--zoo-only", action="store_true", help="skip phase 1's checks; run the zoo's checks only")
    a = ap.parse_args(argv)
    if not a.synthetic:
        print("give --synthetic (there is no --real mode: see docs/frontier/COACHMODEL.md)", file=sys.stderr)
        return 2
    t0 = time.time()
    try:
        rows = run(a.results, a.zoo_results, a.zoo_only)
    except P.CoachModelError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print("coachmodel.validate --synthetic: simulated players, every number MOCK, constants ASSUMED (params.py)")
    for r in rows:
        extra = f" ({r['kill']})" if "kill" in r else ""
        print(f"{r['id']:4s} {r['status']:6s} {r['what']}: {r['value']} [bar {r['bar']}]{extra}")
    fails = sum(r["status"] == "FAIL" for r in rows)
    print(f"{'ALL PASS' if not fails else f'{fails} FAIL'} ({time.time() - t0:.0f} s)")
    if a.json:
        print(f"wrote {io.write_json(a.json, {'label': P.MOCK, 'report_only': True, 'checks': rows})}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
