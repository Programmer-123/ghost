"""The coach model (NET) and its direct-head ablation (NETD), in torch. Owner: aryan.

Stage 1: tokens are 1 player token (F_player + F_sens), 8 slot tokens (F_slots + a learned slot-id embedding) and up
to 3 test-block tokens. A self-attention encoder reads them; each candidate's query (F_query + its slot's id
embedding) reads the encoded context through cross-attention blocks. Heads per query: Gaussian (mean, log variance)
for 6 launch shifts and 8 body shifts, trained by beta-weighted negative log likelihood (beta 0.5, see _beta_nll) on
standardised targets. The body head is pairwise (query, encoded slot token i, S[i, j], "i is the cued slot"), so
slot i's shift is read from slot i's token. In training the slot ids are a random permutation per player, so an id
is a pointer (query to its slot token), not a slot name; vectors indexed by slot inside a token (S column, block
shifts) are permuted the same way. Stage 2: the code replays the player's own baseline shots through the pack's
tail with the predicted launch shifts (features.tail_replay), and a small MLP calibrator maps (tail mean, tail sd,
level, dose, shared, tested, F_sens) to the final (mean, sd) of G. It is trained on players held out from stage 1.
NETD: the same network with one extra direct head for G and no tail.
This is the only module that imports torch. Every output is MOCK.
"""

from __future__ import annotations

import io as _bytes_io
import math
import time

import numpy as np
import torch
from torch import nn

from coachmodel import features as F
from coachmodel import params as P
from coachmodel.baselines import Inputs, Predictor, make_inputs, split_idx
from coachmodel.data import World

NET_DEFAULT = {"d": 96, "layers": 3, "heads": 4, "cross": 2, "batch": 128, "queries": 32, "lr": 1e-3,
               "weight_decay": 1e-4, "max_epochs": 40, "patience": 5, "cal_hidden": 32, "cal_epochs": 60, "beta": 0.5}
NET_QUICK = {"d": 32, "layers": 1, "heads": 2, "cross": 1, "batch": 64, "queries": 16, "lr": 2e-3,
             "weight_decay": 1e-4, "max_epochs": 6, "patience": 2, "cal_hidden": 16, "cal_epochs": 15, "beta": 0.5}
LOGVAR_RANGE = (-9.0, 6.0)


def _mlp(n_in: int, d: int) -> nn.Module:
    return nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, d))


class CrossBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, q, ctx, mask):
        h = self.n1(q)
        q = q + self.att(h, ctx, ctx, key_padding_mask=mask, need_weights=False)[0]
        return q + self.ff(self.n2(q))


class CoachNet(nn.Module):
    def __init__(self, d: int, layers: int, heads: int, cross: int, direct: bool):
        super().__init__()
        self.player_in = _mlp(F.NP_ + F.NS_, d)
        self.slot_in = _mlp(F.NSL, d)
        self.block_in = _mlp(F.NB, d)
        self.query_in = _mlp(F.NQ, d)
        self.ids = nn.Embedding(P.K, d)
        self.types = nn.Embedding(3, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.cross = nn.ModuleList([CrossBlock(d, heads) for _ in range(cross)])
        self.norm = nn.LayerNorm(d)
        self.launch = nn.Linear(d, 12)
        self.body = nn.Sequential(nn.Linear(2 * d + 2, d), nn.GELU(), nn.Linear(d, 2))
        self.direct = nn.Linear(d, 2) if direct else None

    def forward(self, player, slots, slot_ids, blocks, block_ids, block_absent, query, query_ids, pair):
        b = player.shape[0]
        t = self.types.weight
        tok = torch.cat([(self.player_in(player) + t[0])[:, None], self.slot_in(slots) + self.ids(slot_ids) + t[1],
                         self.block_in(blocks) + self.ids(block_ids) + t[2]], dim=1)
        mask = torch.cat([torch.zeros(b, 1 + P.K, dtype=torch.bool), block_absent], dim=1)
        ctx = self.encoder(tok, src_key_padding_mask=mask)
        q = self.query_in(query) + self.ids(query_ids)
        for blk in self.cross:
            q = blk(q, ctx, mask)
        q = self.norm(q)
        nq = q.shape[1]
        st = ctx[:, 1:1 + P.K]  # encoded slot tokens, in slot order (ids only label them)
        pair_in = torch.cat([q[:, :, None].expand(-1, -1, P.K, -1), st[:, None].expand(-1, nq, -1, -1), pair], dim=-1)
        bh = self.body(pair_in)  # (B, Q, 8, 2)
        out = {"launch": self.launch(q), "body": torch.cat([bh[..., 0], bh[..., 1]], dim=-1)}
        if self.direct is not None:
            out["G"] = self.direct(q)
        return out


def _split_head(x: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    return x[..., :n], x[..., n:].clamp(*LOGVAR_RANGE)


def _nll(mu, logvar, y):
    return 0.5 * logvar + 0.5 * (y - mu) ** 2 * torch.exp(-logvar)


def _beta_nll(mu, logvar, y, beta: float):
    """Gaussian NLL with each element weighted by var^beta (gradient stopped; Seitzer et al. 2022). Plain NLL (beta 0)
    divides the mean's gradient by the predicted variance, so the large, hard targets (the cued slot) were never
    learned: validation MAE 0.98 against 0.27 with beta 0.5 (wall_drive, 3000 players, 600 steps)."""
    e = _nll(mu, logvar, y)
    return e * torch.exp(beta * logvar.detach()) if beta > 0 else e


class Norm:
    """Standardisation statistics, fitted on stage-1 training players only."""

    def __init__(self, x: Inputs, w: World, idx: np.ndarray):
        pl = np.concatenate([x.f_player, x.f_sens], 1)
        self.p = (pl.mean(0), _safe_sd(pl.std(0)))
        self.s = (x.f_slots.reshape(-1, F.NSL).mean(0), _safe_sd(x.f_slots.reshape(-1, F.NSL).std(0)))
        has = x.blk_cand.reshape(-1) >= 0
        bv = x.blk_vec.reshape(-1, F.NB)[has] if has.any() else np.zeros((2, F.NB))
        self.b = _pooled((bv.mean(0), _safe_sd(bv.std(0))), bv, F.B_SHIFT)
        qv = x.query.reshape(-1, F.NQ)
        self.q = _pooled((qv.mean(0), _safe_sd(qv.std(0))), qv, F.Q_SVEC)
        lt = w.launch[idx].reshape(-1, 6)
        self.launch = (lt.mean(0), _safe_sd(lt.std(0)))
        self.body_sd = float(max(w.body[idx].std(), 1e-6))
        self.g = (float(w.G[idx].mean()), float(max(w.G[idx].std(), 1e-6)))

    def state(self) -> dict:
        return {k: [np.asarray(v[0]).tolist(), np.asarray(v[1]).tolist()] if isinstance(v, tuple) else v
                for k, v in vars(self).items()}

    @classmethod
    def from_state(cls, st: dict) -> "Norm":
        n = cls.__new__(cls)
        for k, v in st.items():
            setattr(n, k, (np.array(v[0]), np.array(v[1])) if isinstance(v, list) else v)
        n.g = tuple(n.g) if isinstance(n.g, (list, tuple)) else n.g
        return n


def _pooled(st: tuple, v: np.ndarray, sl: slice) -> tuple:
    """Slot-indexed vectors are permuted into slot-id space in training, so all 8 positions share one scale."""
    mu, sd = st[0].copy(), st[1].copy()
    mu[sl], sd[sl] = v[:, sl].mean(), max(float(v[:, sl].std()), 1e-9)
    return mu, sd


def _safe_sd(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, float).copy()
    s[s < 1e-9] = 1.0
    return s


def _std(v: np.ndarray, st: tuple) -> np.ndarray:
    return np.clip((v - st[0]) / st[1], -8.0, 8.0).astype(np.float32)


def _tensors(x: Inputs, nm: Norm, perm: np.ndarray, qsel: np.ndarray | None = None) -> dict:
    """Model inputs for players x with slot-id permutation perm (N, 8): perm[i, j] = id given to slot j."""
    n = len(x)
    inv = np.argsort(perm, axis=1)
    q = x.query if qsel is None else np.take_along_axis(x.query, qsel[:, :, None], axis=1)
    cand = np.broadcast_to(np.arange(P.N_CAND), (n, P.N_CAND)) if qsel is None else qsel
    q = q.copy()
    q[:, :, F.Q_SVEC] = np.take_along_axis(q[:, :, F.Q_SVEC], inv[:, None, :].repeat(q.shape[1], 1), axis=2)
    bv = x.blk_vec.copy()
    bv[:, :, F.B_SHIFT] = np.take_along_axis(bv[:, :, F.B_SHIFT], inv[:, None, :].repeat(bv.shape[1], 1), axis=2)
    absent = x.blk_cand < 0
    bvs = _std(bv, nm.b)
    bvs[absent] = 0.0
    bslot = F.CAND_SLOT[np.where(absent, 0, x.blk_cand)]
    js = F.CAND_SLOT[cand]  # (N, Q)
    s_ij = np.transpose(np.take_along_axis(x.S, js[:, None, :].repeat(P.K, 1), axis=2), (0, 2, 1))  # S[i, j(q)]
    i0 = F.Q_SVEC.start
    cued = (np.arange(P.K)[None, None] == F.CAND_SLOT[cand][..., None]).astype(np.float32)
    pair = np.stack([((s_ij - nm.q[0][i0]) / nm.q[1][i0]).astype(np.float32), cued], axis=-1)
    return {"pair": torch.from_numpy(pair),
            "player": torch.from_numpy(_std(np.concatenate([x.f_player, x.f_sens], 1), nm.p)),
            "slots": torch.from_numpy(_std(x.f_slots, nm.s)),
            "slot_ids": torch.from_numpy(perm.astype(np.int64)),
            "blocks": torch.from_numpy(bvs),
            "block_ids": torch.from_numpy(np.take_along_axis(perm, bslot, axis=1).astype(np.int64)),
            "block_absent": torch.from_numpy(absent),
            "query": torch.from_numpy(_std(q, nm.q)),
            "query_ids": torch.from_numpy(np.take_along_axis(perm, F.CAND_SLOT[cand], axis=1).astype(np.int64))}


def _targets(w: World, idx: np.ndarray, nm: Norm, perm: np.ndarray, qsel: np.ndarray) -> dict:
    launch = np.take_along_axis(w.launch[idx], qsel[:, :, None], axis=1)
    body = np.take_along_axis(w.body[idx], qsel[:, :, None], axis=1)  # slot order: the pairwise head is in it
    G = np.take_along_axis(w.G[idx], qsel, axis=1)
    return {"launch": torch.from_numpy(_std(launch, nm.launch)),
            "body": torch.from_numpy(np.clip(body / nm.body_sd, -30, 30).astype(np.float32)),
            "G": torch.from_numpy(np.clip((G - nm.g[0]) / nm.g[1], -30, 30).astype(np.float32))}


def _loss(out: dict, tg: dict, direct: bool, beta: float) -> torch.Tensor:
    lm, lv = _split_head(out["launch"], 6)
    bm, bvv = _split_head(out["body"], P.K)
    loss = _beta_nll(lm, lv, tg["launch"], beta).mean() + _beta_nll(bm, bvv, tg["body"], beta).mean()
    if direct:
        gm, gv = _split_head(out["G"], 1)
        loss = loss + _beta_nll(gm[..., 0], gv[..., 0], tg["G"], beta).mean()
    return loss


def _identity(n: int) -> np.ndarray:
    return np.broadcast_to(np.arange(P.K), (n, P.K)).copy()


def _eval_loss(model: CoachNet, x: Inputs, w: World, idx: np.ndarray, nm: Norm, direct: bool, beta: float,
               batch: int = 256) -> float:
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            sl = np.arange(s, min(s + batch, len(idx)))
            xs = _sub(x, sl)
            perm = _identity(len(sl))
            qsel = np.broadcast_to(np.arange(P.N_CAND), (len(sl), P.N_CAND)).copy()
            out = model(**_tensors(xs, nm, perm, qsel))
            tot += float(_loss(out, _targets(w, idx[sl], nm, perm, qsel), direct, beta)) * len(sl)
    return tot / len(idx)


def _sub(x: Inputs, sl: np.ndarray) -> Inputs:
    vals = {}
    for k, v in vars(x).items():
        if isinstance(v, np.ndarray):
            vals[k] = v[sl]
        elif isinstance(v, list):
            vals[k] = [v[i] for i in sl]
        else:
            vals[k] = v
    return Inputs(**vals)


def train_stage1(w: World, idx_tr: np.ndarray, idx_va: np.ndarray, cfg: dict, seed: int, direct: bool,
                 log=print) -> tuple[CoachNet, Norm, dict]:
    torch.manual_seed(int(np.random.default_rng([seed, P.PURPOSE["net"], int(direct)]).integers(2 ** 31)))
    r = np.random.default_rng([seed, P.PURPOSE["net"], 100 + int(direct)])
    x_tr, x_va = make_inputs(w, idx_tr), make_inputs(w, idx_va)
    nm = Norm(x_tr, w, idx_tr)
    model = CoachNet(cfg["d"], cfg["layers"], cfg["heads"], cfg["cross"], direct)
    beta = float(cfg.get("beta", 0.0))
    steps_per_epoch = max(1, math.ceil(len(idx_tr) / cfg["batch"]))
    total = steps_per_epoch * cfg["max_epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.time()
    for ep in range(cfg["max_epochs"]):
        model.train()
        order = r.permutation(len(idx_tr))
        for s in range(0, len(order), cfg["batch"]):
            sl = order[s:s + cfg["batch"]]
            perm = np.stack([r.permutation(P.K) for _ in sl])
            qsel = np.stack([r.choice(P.N_CAND, cfg["queries"], replace=False) for _ in sl])
            out = model(**_tensors(_sub(x_tr, sl), nm, perm, qsel))
            loss = _loss(out, _targets(w, idx_tr[sl], nm, perm, qsel), direct, beta)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        val = _eval_loss(model, x_va, w, idx_va, nm, direct, beta)
        hist.append(val)
        log(f"    {'NETD' if direct else 'NET'} epoch {ep + 1}: validation loss {val:.4f} ({time.time() - t0:.0f} s)")
        if val < best - 1e-4:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, nm, {"epochs": len(hist), "best_epoch": int(np.argmin(hist)) + 1, "val_loss": hist,
                       "seconds": time.time() - t0}


def heads(model: CoachNet, nm: Norm, x: Inputs, batch: int = 256) -> dict:
    """De-standardised head outputs for every candidate: launch mean/sd (N, 64, 6), body mean/sd (N, 64, 8)."""
    outs = {"launch_mu": [], "launch_sd": [], "body_mu": [], "body_sd": [], "G_mu": [], "G_sd": []}
    model.eval()
    with torch.no_grad():
        for s in range(0, len(x), batch):
            sl = np.arange(s, min(s + batch, len(x)))
            out = model(**_tensors(_sub(x, sl), nm, _identity(len(sl))))
            lm, lv = _split_head(out["launch"], 6)
            bm, bv = _split_head(out["body"], P.K)
            outs["launch_mu"].append(lm.numpy() * nm.launch[1] + nm.launch[0])
            outs["launch_sd"].append(np.exp(0.5 * lv.numpy()) * nm.launch[1])
            outs["body_mu"].append(bm.numpy() * nm.body_sd)
            outs["body_sd"].append(np.exp(0.5 * bv.numpy()) * nm.body_sd)
            if "G" in out:
                gm, gv = _split_head(out["G"], 1)
                outs["G_mu"].append(gm.numpy()[..., 0] * nm.g[1] + nm.g[0])
                outs["G_sd"].append(np.exp(0.5 * gv.numpy()[..., 0]) * nm.g[1])
    return {k: np.concatenate(v) for k, v in outs.items() if v}


def replay(x: Inputs, h: dict) -> tuple[np.ndarray, np.ndarray]:
    tm, ts = np.zeros((len(x), P.N_CAND)), np.zeros((len(x), P.N_CAND))
    for i in range(len(x)):
        s = x.shots[i]
        sh = F.ObsShots(np.zeros((len(s), P.K)), s[:, 0], s[:, 1], s[:, 2], np.zeros(len(s)), s[:, 3],
                        np.zeros(len(s)), np.zeros(len(s)), np.zeros(len(s), bool))
        tm[i], ts[i] = F.tail_replay(sh, x.priors[i], h["launch_mu"][i], h["launch_sd"][i])
    return tm, ts


def _cal_features(x: Inputs, tm: np.ndarray, ts: np.ndarray) -> np.ndarray:
    n = len(x)
    lv = np.eye(3)[x.level]
    parts = [tm[..., None], np.log(ts + 1e-3)[..., None], np.broadcast_to(lv[:, None], (n, P.N_CAND, 3)),
             np.broadcast_to(F.CAND_DOSE[None, :, None], (n, P.N_CAND, 1)),
             x.shared[:, F.CAND_SLOT][..., None].astype(float), x.query[:, :, 27:28], x.query[:, :, 30:31],
             np.broadcast_to(x.f_sens[:, None], (n, P.N_CAND, F.NS_))]
    return np.concatenate(parts, axis=2).reshape(n * P.N_CAND, -1)


class Calibrator(nn.Module):
    def __init__(self, n_in: int, hidden: int):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                               nn.Linear(hidden, 2))

    def forward(self, z):
        return self.f(z)


def train_stage2(model: CoachNet, nm: Norm, w: World, idx2: np.ndarray, idx_va: np.ndarray, cfg: dict, seed: int,
                 log=print, heads_fn=None) -> tuple[Calibrator, tuple, dict]:
    """heads_fn (phase 2, optional): a function of Inputs giving the heads dict; default this module's heads()."""
    torch.manual_seed(int(np.random.default_rng([seed, P.PURPOSE["net"], 7]).integers(2 ** 31)))
    r = np.random.default_rng([seed, P.PURPOSE["net"], 8])
    sets = []
    for idx in (idx2, idx_va):
        x = make_inputs(w, idx)
        tm, ts = replay(x, heads(model, nm, x) if heads_fn is None else heads_fn(x))
        sets.append((_cal_features(x, tm, ts), tm.reshape(-1), w.G[idx].reshape(-1)))
    (Z, tm2, y2), (Zv, tmv, yv) = sets
    zst = (Z.mean(0), _safe_sd(Z.std(0)))
    Zt, Zvt = torch.from_numpy(_std(Z, zst)), torch.from_numpy(_std(Zv, zst))
    cal = Calibrator(Z.shape[1], cfg["cal_hidden"])
    opt = torch.optim.Adam(cal.parameters(), lr=2e-3)
    y_t, tm_t = torch.from_numpy(y2.astype(np.float32)), torch.from_numpy(tm2.astype(np.float32))
    yv_t, tmv_t = torch.from_numpy(yv.astype(np.float32)), torch.from_numpy(tmv.astype(np.float32))
    best, best_state, bad, hist = float("inf"), None, 0, []
    bs = 4096
    for ep in range(cfg["cal_epochs"]):
        cal.train()
        order = r.permutation(len(y2))
        for s in range(0, len(order), bs):
            sl = torch.from_numpy(order[s:s + bs])
            o = cal(Zt[sl])
            loss = _nll(tm_t[sl] + o[:, 0], o[:, 1].clamp(*LOGVAR_RANGE), y_t[sl]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        cal.eval()
        with torch.no_grad():
            o = cal(Zvt)
            val = float(_nll(tmv_t + o[:, 0], o[:, 1].clamp(*LOGVAR_RANGE), yv_t).mean())
        hist.append(val)
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in cal.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    cal.load_state_dict(best_state)
    cal.eval()
    log(f"    NET stage 2: {len(hist)} epochs, best validation NLL {best:.4f}")
    return cal, zst, {"epochs": len(hist), "val_nll": best}


class NetPredictor(Predictor):
    """NET: stage 1 heads, tail replay, calibrator."""
    name = "NET"

    def __init__(self, cfg: dict | None = None, log=print):
        self.cfg = dict(cfg or NET_DEFAULT)
        self.log = log

    def fit(self, w: World, seed: int) -> "NetPredictor":
        tr, s2, va = split_idx(w)
        self.model, self.norm, self.info = train_stage1(w, tr, va, self.cfg, seed, direct=False, log=self.log)
        self.cal, self.zst, self.info["stage2"] = train_stage2(self.model, self.norm, w, s2, va, self.cfg, seed,
                                                               log=self.log)
        return self

    def forecast(self, x: Inputs) -> dict:
        h = heads(self.model, self.norm, x)
        tm, ts = replay(x, h)
        with torch.no_grad():
            o = self.cal(torch.from_numpy(_std(_cal_features(x, tm, ts), self.zst))).numpy()
        h["tail_mean"], h["tail_sd"] = tm, ts
        h["mu"] = tm + o[:, 0].reshape(tm.shape)
        h["sd"] = np.exp(0.5 * np.clip(o[:, 1], *LOGVAR_RANGE)).reshape(tm.shape)
        return h

    def predict(self, x):
        h = self.forecast(x)
        return h["mu"], np.maximum(h["sd"], P.SD_FLOOR)

    def to_bytes(self) -> bytes:
        buf = _bytes_io.BytesIO()
        torch.save({"cfg": self.cfg, "model": self.model.state_dict(), "norm": self.norm.state(),
                    "cal": self.cal.state_dict(), "zst": [self.zst[0].tolist(), self.zst[1].tolist()],
                    "n_cal": int(len(self.zst[0]))}, buf)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "NetPredictor":
        st = torch.load(_bytes_io.BytesIO(data), weights_only=True)
        self = cls(st["cfg"])
        c = st["cfg"]
        self.model = CoachNet(c["d"], c["layers"], c["heads"], c["cross"], direct=False)
        self.model.load_state_dict(st["model"])
        self.model.eval()
        self.norm = Norm.from_state(st["norm"])
        self.cal = Calibrator(st["n_cal"], c["cal_hidden"])
        self.cal.load_state_dict(st["cal"])
        self.cal.eval()
        self.zst = (np.array(st["zst"][0]), np.array(st["zst"][1]))
        return self


class NetDirect(Predictor):
    """NETD: the same network with one extra direct head for G; no tail."""
    name = "NETD"

    def __init__(self, cfg: dict | None = None, log=print):
        self.cfg = dict(cfg or NET_DEFAULT)
        self.log = log

    def fit(self, w: World, seed: int) -> "NetDirect":
        tr, s2, va = split_idx(w)  # no stage 2, so it trains on every non-validation player
        self.model, self.norm, self.info = train_stage1(w, np.concatenate([tr, s2]), va, self.cfg, seed, direct=True,
                                                        log=self.log)
        return self

    def predict(self, x):
        h = heads(self.model, self.norm, x)
        return h["G_mu"], np.maximum(h["G_sd"], P.SD_FLOOR)


def set_threads(n: int) -> None:
    torch.set_num_threads(max(1, int(n)))
