"""The architecture zoo's networks (ZOO.md 4): one network class whose options, all off, ARE phase 1's NET.
Owner: aryan.

Options (each an idea with one hypothesis): `syn` (Z-SYN: synergy extras on the player and slot tokens, and a
learned per-head bias on slot-to-slot attention logits from the pair features of synergy.py), `twin` (Z-TWIN: the
launch forecast composed through a personal first-order map from body to ball, launch = J x body shift, with a
curvature and a dose cost on speed), `raw` (Z-RAW: one cross-attention block lets the player and slot tokens read
the 60 raw shots before the context encoder), `direct` (NETD's extra direct head for G). Every NET module is built
first and in NET's order, so with every option off the initial weights, the forward pass and the training are
NET's, bit for bit (tests/test_zoo_net.py). Also here: fine-tuning for Z-XPERT and the `kal` loadings MLP of the
exact update (update.py runs it in numpy). With net.py, the only module that imports torch. Every output is MOCK.
"""

from __future__ import annotations

import copy
import io as _bytes_io
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from coachmodel import features as F
from coachmodel import net as N
from coachmodel import params as P
from coachmodel import synergy as Y
from coachmodel import update as U
from coachmodel.baselines import Inputs, Predictor, make_inputs, split_idx

RAW_IN = 16  # per shot: 8 slots as own z-scores, c_obs, v, a, b, score, miss_u, miss_v as own z-scores, in flag
PAIR_HIDDEN = 16


@dataclass(frozen=True)
class ZooOpts:
    syn: bool = False
    twin: bool = False
    raw: bool = False
    direct: bool = False

    @property
    def any_encoder(self) -> bool:
        return self.syn or self.twin or self.raw


class ZooNet(nn.Module):
    """NET (net.CoachNet) plus options. The NET modules come first, in NET's order and with NET's names."""

    def __init__(self, d: int, layers: int, heads: int, cross: int, opts: ZooOpts):
        super().__init__()
        self.opts, self.n_heads = opts, heads
        self.player_in = N._mlp(F.NP_ + F.NS_ + (Y.N_PLAYER_EXTRA if opts.syn else 0), d)
        self.slot_in = N._mlp(F.NSL + (Y.N_SLOT_EXTRA if opts.syn else 0), d)
        self.block_in = N._mlp(F.NB, d)
        self.query_in = N._mlp(F.NQ, d)
        self.ids = nn.Embedding(P.K, d)
        self.types = nn.Embedding(3, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.cross = nn.ModuleList([N.CrossBlock(d, heads) for _ in range(cross)])
        self.norm = nn.LayerNorm(d)
        self.launch = nn.Linear(d, 12)
        self.body = nn.Sequential(nn.Linear(2 * d + 2, d), nn.GELU(), nn.Linear(d, 2))
        self.direct = nn.Linear(d, 2) if opts.direct else None
        if opts.syn:  # one small bias MLP per encoder layer: pair features (6) -> 16 -> one bias per head
            self.pair_bias = nn.ModuleList([nn.Sequential(nn.Linear(Y.N_PAIR, PAIR_HIDDEN), nn.GELU(),
                                                          nn.Linear(PAIR_HIDDEN, heads)) for _ in range(layers)])
        if opts.raw:
            self.shot_in = nn.Sequential(nn.Linear(RAW_IN, d), nn.GELU(), nn.Linear(d, d))
            self.shot_cross = N.CrossBlock(d, heads)
        if opts.twin:
            self.jac = nn.Linear(d, 6)  # per encoded slot token: 3 means and 3 log variances of J[:, i]
            self.curv = nn.Linear(d, 1)  # per encoded slot token: c_i (softplus)
            self.dose_cost = nn.Linear(d, 2)  # encoded player token: k1, k2 (softplus)
            self.spread = nn.Linear(d, 6)  # per query: the three log spread ratios, means and log variances

    def forward(self, player, slots, slot_ids, blocks, block_ids, block_absent, query, query_ids, pair,
                syn_pair=None, shots=None):
        b = player.shape[0]
        t = self.types.weight
        tok = torch.cat([(self.player_in(player) + t[0])[:, None], self.slot_in(slots) + self.ids(slot_ids) + t[1],
                         self.block_in(blocks) + self.ids(block_ids) + t[2]], dim=1)
        mask = torch.cat([torch.zeros(b, 1 + P.K, dtype=torch.bool), block_absent], dim=1)
        if self.opts.raw:  # the player and slot tokens read the 60 shot embeddings (residual inside CrossBlock)
            head = self.shot_cross(tok[:, :1 + P.K], self.shot_in(shots), None)
            tok = torch.cat([head, tok[:, 1 + P.K:]], dim=1)
        if self.opts.syn:
            ctx = tok
            n_tok, h = tok.shape[1], self.n_heads
            pad = torch.zeros(b, n_tok).masked_fill(mask, float("-inf"))
            for li, layer in enumerate(self.encoder.layers):
                bias = torch.zeros(b, h, n_tok, n_tok)
                bias[:, :, 1:1 + P.K, 1:1 + P.K] = self.pair_bias[li](syn_pair).permute(0, 3, 1, 2)
                ctx = layer(ctx, src_mask=(bias + pad[:, None, None, :]).reshape(b * h, n_tok, n_tok))
        else:
            ctx = self.encoder(tok, src_key_padding_mask=mask)
        q = self.query_in(query) + self.ids(query_ids)
        for blk in self.cross:
            q = blk(q, ctx, mask)
        q = self.norm(q)
        nq = q.shape[1]
        st = ctx[:, 1:1 + P.K]
        pair_in = torch.cat([q[:, :, None].expand(-1, -1, P.K, -1), st[:, None].expand(-1, nq, -1, -1), pair], dim=-1)
        bh = self.body(pair_in)
        out = {"launch": self.launch(q), "body": torch.cat([bh[..., 0], bh[..., 1]], dim=-1)}
        if self.direct is not None:
            out["G"] = self.direct(q)
        if self.opts.twin:
            out["twin"] = {"jac": self.jac(st), "curv": self.curv(st), "dose_cost": self.dose_cost(ctx[:, 0]),
                           "spread": self.spread(q)}
        return out


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def twin_compose(tw: dict, body_out: torch.Tensor, dose: torch.Tensor, launch_st: tuple,
                 body_sd: float) -> torch.Tensor:
    """Z-TWIN composition in physical units, returned as NET's 12 standardised launch outputs (6 means, 6 log vars).

        mean[k] = sum_i J[k, i] bm[i] - [k == speed] (0.5 sum_i c_i (bm[i]^2 + bv[i]) + k1 d + k2 d^2)
        var[k]  = sum_i (J[k, i]^2 bv[i] + bm[i]^2 vJ[k, i] + vJ[k, i] bv[i])

    bm, bv: the body forecast in own-SD. J, c, k1, k2 are read in units fixed by NET's launch scaler and the body
    scale (a constant rescaling of the head outputs, so the heads work near unit size)."""
    mu_l = torch.as_tensor(np.asarray(launch_st[0][:3]), dtype=torch.float32)
    sd_l = torch.as_tensor(np.asarray(launch_st[1][:3]), dtype=torch.float32)
    bm = body_out[..., :P.K] * body_sd  # (B, Q, 8)
    bv = torch.exp(body_out[..., P.K:].clamp(*N.LOGVAR_RANGE)) * body_sd ** 2
    unit = sd_l / body_sd  # launch units per own-SD
    jm = tw["jac"][..., :3] * unit  # (B, 8, 3)
    vj = torch.exp(tw["jac"][..., 3:].clamp(*N.LOGVAR_RANGE)) * unit ** 2
    c = nn.functional.softplus(tw["curv"][..., 0]) * sd_l[0] / body_sd ** 2  # (B, 8)
    k = nn.functional.softplus(tw["dose_cost"]) * sd_l[0]  # (B, 2)
    mean = torch.einsum("bik,bqi->bqk", jm, bm)
    cost = 0.5 * torch.einsum("bi,bqi->bq", c, bm * bm + bv) + k[:, :1] * dose + k[:, 1:] * dose * dose
    mean = torch.cat([mean[..., :1] - cost[..., None], mean[..., 1:]], dim=-1)
    var = (torch.einsum("bik,bqi->bqk", jm * jm, bv) + torch.einsum("bik,bqi->bqk", vj, bm * bm)
           + torch.einsum("bik,bqi->bqk", vj, bv))
    m_st = (mean - mu_l) / sd_l
    lv_st = torch.log(var / sd_l ** 2 + 1e-6)
    sp = tw["spread"]
    return torch.cat([m_st, sp[..., :3], lv_st, sp[..., 3:]], dim=-1)


def raw_inputs(x: Inputs) -> np.ndarray:
    """Z-RAW's per-shot inputs (N, 60, 16) from observed arrays only: slots, v, a, b, score, miss_u and miss_v as
    the player's own z-scores, c_obs as observed, and the in flag."""
    w = np.asarray(x.raw_w, float)
    zw = (w - x.mean[:, None]) / np.maximum(x.sd, 1e-6)[:, None]
    oth = np.concatenate([x.shots.astype(float), np.asarray(x.raw_miss, float)], axis=2)  # v, a, b, score, mu, mv
    mo, so = oth.mean(1, keepdims=True), oth.std(1, keepdims=True)
    zo = np.where(so > 1e-9, (oth - mo) / np.maximum(so, 1e-9), 0.0)
    z = np.concatenate([zw, np.asarray(x.raw_c, float)[..., None], zo, np.asarray(x.raw_in, float)[..., None]], 2)
    return np.clip(z, -8.0, 8.0).astype(np.float32)


class ZooNorm:
    """Standardisation of the option inputs, fitted on stage-1 training players only (slot-indexed vectors share
    one scale per channel, as in net.Norm)."""

    def __init__(self, x: Inputs | None, opts: ZooOpts):
        self.opts = opts
        if x is None or not opts.syn:
            return
        f = syn_raw(x)
        self.slot = (f["slot"].reshape(-1, Y.N_SLOT_EXTRA).mean(0), N._safe_sd(f["slot"].reshape(-1, 3).std(0)))
        self.player = (f["player"].mean(0), N._safe_sd(f["player"].std(0)))
        pr = f["pair"].reshape(-1, Y.N_PAIR)
        self.pair = (pr.mean(0), N._safe_sd(pr.std(0)))

    def state(self) -> dict:
        return {k: [np.asarray(v[0]).tolist(), np.asarray(v[1]).tolist()] for k, v in vars(self).items()
                if isinstance(v, tuple)} | {"opts": asdict(self.opts)}

    @classmethod
    def from_state(cls, st: dict) -> "ZooNorm":
        z = cls(None, ZooOpts(**st["opts"]))
        for k, v in st.items():
            if k != "opts":
                setattr(z, k, (np.array(v[0]), np.array(v[1])))
        return z


def syn_raw(x: Inputs) -> dict:
    return Y.features(x.raw_w, x.sd, np.stack([p.A for p in x.priors]), x.S)


def extras(x: Inputs, zn: ZooNorm) -> dict:
    """Precomputed option inputs of players x (numpy, standardised)."""
    out = {}
    if zn.opts.syn:
        f = syn_raw(x)
        out["slot_e"] = N._std(f["slot"], zn.slot)
        out["player_e"] = N._std(f["player"], zn.player)
        out["syn_pair"] = N._std(f["pair"], zn.pair)
    if zn.opts.raw:
        out["shots"] = raw_inputs(x)
    return out


def _take(ex: dict, sl: np.ndarray) -> dict:
    return {k: v[sl] for k, v in ex.items()}


def zoo_tensors(x: Inputs, nm: N.Norm, ex: dict, perm: np.ndarray, qsel: np.ndarray | None,
                opts: ZooOpts) -> tuple[dict, torch.Tensor]:
    """NET's tensors (net._tensors, unchanged) plus the option inputs; also the queries' doses for Z-TWIN."""
    t = N._tensors(x, nm, perm, qsel)
    if opts.syn:
        t["player"] = torch.cat([t["player"], torch.from_numpy(ex["player_e"])], dim=-1)
        t["slots"] = torch.cat([t["slots"], torch.from_numpy(ex["slot_e"])], dim=-1)
        t["syn_pair"] = torch.from_numpy(ex["syn_pair"])
    if opts.raw:
        t["shots"] = torch.from_numpy(ex["shots"])
    cand = np.broadcast_to(np.arange(P.N_CAND), (len(x), P.N_CAND)) if qsel is None else qsel
    return t, torch.from_numpy(F.CAND_DOSE[cand].astype(np.float32))


def _run(model: nn.Module, t: dict, dose: torch.Tensor, nm: N.Norm, opts: ZooOpts) -> dict:
    out = model(**t)
    if opts.twin:
        out["launch"] = twin_compose(out["twin"], out["body"], dose, nm.launch, nm.body_sd)
    return out


def _eval_loss(model, x: Inputs, ex: dict, w, idx: np.ndarray, nm: N.Norm, opts: ZooOpts, beta: float,
               batch: int = 256) -> float:
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            sl = np.arange(s, min(s + batch, len(idx)))
            perm = N._identity(len(sl))
            qsel = np.broadcast_to(np.arange(P.N_CAND), (len(sl), P.N_CAND)).copy()
            t, dose = zoo_tensors(N._sub(x, sl), nm, _take(ex, sl), perm, qsel, opts)
            out = _run(model, t, dose, nm, opts)
            tot += float(N._loss(out, N._targets(w, idx[sl], nm, perm, qsel), opts.direct, beta)) * len(sl)
    return tot / len(idx)


def train_stage1(w, idx_tr: np.ndarray, idx_va: np.ndarray, cfg: dict, seed: int, opts: ZooOpts, log=print,
                 init: nn.Module | None = None, trainable: tuple | None = None, norm: N.Norm | None = None,
                 znorm: ZooNorm | None = None, lr: float | None = None, max_epochs: int | None = None,
                 patience: int | None = None, tag: str = "ZOO") -> tuple[nn.Module, N.Norm, ZooNorm, dict]:
    """net.train_stage1 with options: the same seeds, draws, optimiser, schedule, epochs, patience and batches.

    init/trainable/norm/lr/max_epochs/patience: Z-XPERT fine-tuning (start from a trained network, train only the
    modules named in `trainable`, keep its standardisation)."""
    torch.manual_seed(int(np.random.default_rng([seed, P.PURPOSE["net"], int(opts.direct)]).integers(2 ** 31)))
    r = np.random.default_rng([seed, P.PURPOSE["net"], 100 + int(opts.direct)])
    x_tr, x_va = make_inputs(w, idx_tr), make_inputs(w, idx_va)
    nm = norm if norm is not None else N.Norm(x_tr, w, idx_tr)
    zn = znorm if znorm is not None else ZooNorm(x_tr, opts)
    ex_tr, ex_va = extras(x_tr, zn), extras(x_va, zn)
    model = ZooNet(cfg["d"], cfg["layers"], cfg["heads"], cfg["cross"], opts) if init is None else copy.deepcopy(init)
    params = list(model.parameters())
    if trainable is not None:
        for name, p in model.named_parameters():
            p.requires_grad_(name.split(".")[0] in trainable)
        params = [p for p in model.parameters() if p.requires_grad]
    beta = float(cfg.get("beta", 0.0))
    epochs = int(max_epochs or cfg["max_epochs"])
    pat = int(patience or cfg["patience"])
    steps_per_epoch = max(1, math.ceil(len(idx_tr) / cfg["batch"]))
    total = steps_per_epoch * epochs
    opt = torch.optim.AdamW(params, lr=lr or cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        order = r.permutation(len(idx_tr))
        for s in range(0, len(order), cfg["batch"]):
            sl = order[s:s + cfg["batch"]]
            perm = np.stack([r.permutation(P.K) for _ in sl])
            qsel = np.stack([r.choice(P.N_CAND, cfg["queries"], replace=False) for _ in sl])
            t, dose = zoo_tensors(N._sub(x_tr, sl), nm, _take(ex_tr, sl), perm, qsel, opts)
            loss = N._loss(_run(model, t, dose, nm, opts), N._targets(w, idx_tr[sl], nm, perm, qsel), opts.direct,
                           beta)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        val = _eval_loss(model, x_va, ex_va, w, idx_va, nm, opts, beta)
        hist.append(val)
        log(f"    {tag} epoch {ep + 1}: validation loss {val:.4f} ({time.time() - t0:.0f} s)")
        if val < best - 1e-4:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= pat:
                break
    model.load_state_dict(best_state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    return model, nm, zn, {"epochs": len(hist), "best_epoch": int(np.argmin(hist)) + 1, "val_loss": hist,
                           "seconds": time.time() - t0, "n_params": n_params(model)}


def heads(model: nn.Module, nm: N.Norm, zn: ZooNorm, x: Inputs, opts: ZooOpts, batch: int = 256) -> dict:
    """De-standardised head outputs for every candidate, as net.heads (with the options' inputs)."""
    ex = extras(x, zn)
    outs = {"launch_mu": [], "launch_sd": [], "body_mu": [], "body_sd": [], "G_mu": [], "G_sd": []}
    model.eval()
    with torch.no_grad():
        for s in range(0, len(x), batch):
            sl = np.arange(s, min(s + batch, len(x)))
            t, dose = zoo_tensors(N._sub(x, sl), nm, _take(ex, sl), N._identity(len(sl)), None, opts)
            out = _run(model, t, dose, nm, opts)
            lm, lv = N._split_head(out["launch"], 6)
            bm, bv = N._split_head(out["body"], P.K)
            outs["launch_mu"].append(lm.numpy() * nm.launch[1] + nm.launch[0])
            outs["launch_sd"].append(np.exp(0.5 * lv.numpy()) * nm.launch[1])
            outs["body_mu"].append(bm.numpy() * nm.body_sd)
            outs["body_sd"].append(np.exp(0.5 * bv.numpy()) * nm.body_sd)
            if "G" in out:
                gm, gv = N._split_head(out["G"], 1)
                outs["G_mu"].append(gm.numpy()[..., 0] * nm.g[1] + nm.g[0])
                outs["G_sd"].append(np.exp(0.5 * gv.numpy()[..., 0]) * nm.g[1])
    return {k: np.concatenate(v) for k, v in outs.items() if v}


class ZooPredictor(Predictor):
    """A zoo network: stage 1 with its options, then (without the direct head) NET's stage 2, tail replay plus
    calibrator on the stage-2 players. With the direct head it trains on every non-validation player, as NETD."""

    def __init__(self, name: str, opts: ZooOpts, cfg: dict | None = None, log=print):
        self.name, self.opts = name, opts
        self.cfg = dict(cfg or N.NET_DEFAULT)
        self.log = log

    def fit(self, w, seed: int) -> "ZooPredictor":
        tr, s2, va = split_idx(w)
        if self.opts.direct:
            self.model, self.norm, self.znorm, self.info = train_stage1(
                w, np.concatenate([tr, s2]), va, self.cfg, seed, self.opts, self.log, tag=self.name)
            return self
        self.model, self.norm, self.znorm, self.info = train_stage1(w, tr, va, self.cfg, seed, self.opts, self.log,
                                                                    tag=self.name)
        self.cal, self.zst, self.info["stage2"] = N.train_stage2(self.model, self.norm, w, s2, va, self.cfg, seed,
                                                                 log=self.log, heads_fn=self.heads)
        return self

    def heads(self, x: Inputs) -> dict:
        return heads(self.model, self.norm, self.znorm, x, self.opts)

    def forecast(self, x: Inputs) -> dict:
        h = self.heads(x)
        if self.opts.direct:
            h["mu"], h["sd"] = h["G_mu"], h["G_sd"]
            return h
        tm, ts = N.replay(x, h)
        with torch.no_grad():
            o = self.cal(torch.from_numpy(N._std(N._cal_features(x, tm, ts), self.zst))).numpy()
        h["tail_mean"], h["tail_sd"] = tm, ts
        h["mu"] = tm + o[:, 0].reshape(tm.shape)
        h["sd"] = np.exp(0.5 * np.clip(o[:, 1], *N.LOGVAR_RANGE)).reshape(tm.shape)
        return h

    def predict(self, x: Inputs):
        h = self.forecast(x)
        return h["mu"], np.maximum(h["sd"], P.SD_FLOOR)

    def to_bytes(self) -> bytes:
        buf = _bytes_io.BytesIO()
        st = {"name": self.name, "opts": asdict(self.opts), "cfg": self.cfg, "model": self.model.state_dict(),
              "norm": self.norm.state(), "znorm": self.znorm.state()}
        if not self.opts.direct:
            st |= {"cal": self.cal.state_dict(), "zst": [self.zst[0].tolist(), self.zst[1].tolist()],
                   "n_cal": int(len(self.zst[0]))}
        torch.save(st, buf)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "ZooPredictor":
        st = torch.load(_bytes_io.BytesIO(data), weights_only=True)
        self = cls(st["name"], ZooOpts(**st["opts"]), st["cfg"])
        c = st["cfg"]
        self.model = ZooNet(c["d"], c["layers"], c["heads"], c["cross"], self.opts)
        self.model.load_state_dict(st["model"])
        self.model.eval()
        self.norm = N.Norm.from_state(st["norm"])
        self.znorm = ZooNorm.from_state(st["znorm"])
        if not self.opts.direct:
            self.cal = N.Calibrator(st["n_cal"], c["cal_hidden"])
            self.cal.load_state_dict(st["cal"])
            self.cal.eval()
            self.zst = (np.array(st["zst"][0]), np.array(st["zst"][1]))
        return self


# ---- Z-XPERT: a shared core with an expert head per sport (a training regime, not a new network) -------------------
XPERT_HEADS = ("launch", "body")


def xpert(base: N.NetPredictor, w, idx_tr: np.ndarray, idx_s2: np.ndarray, idx_va: np.ndarray, mode: str,
          cfg: dict, seed: int, log=print) -> N.NetPredictor:
    """`head`: fine-tune only the output heads (launch, body) of the generalist NET; `full`: every weight; both keep
    the generalist's standardisation, then refit the stage-2 calibrator. `scratch`: NET from scratch on these
    players with a specialist's budget. Early stopping on the sport's validation split."""
    p = N.NetPredictor(cfg, log)
    if mode == "scratch":
        p.model, p.norm, p.info = N.train_stage1(w, idx_tr, idx_va, cfg, seed, direct=False, log=log)
    elif mode in ("head", "full"):
        model, nm, _, p.info = train_stage1(w, idx_tr, idx_va, cfg, seed, ZooOpts(), log, init=base.model,
                                            trainable=XPERT_HEADS if mode == "head" else None, norm=base.norm,
                                            lr=P.ZOO_XPERT_LR[mode], max_epochs=P.ZOO_XPERT_EPOCHS,
                                            patience=P.ZOO_XPERT_PATIENCE, tag=f"XPERT {mode}")
        p.model, p.norm = model, nm
    else:
        raise P.CoachModelError(f"unknown XPERT mode {mode!r}; use head, full or scratch")
    p.cal, p.zst, p.info["stage2"] = N.train_stage2(p.model, p.norm, w, idx_s2, idx_va, cfg, seed, log=log)
    return p


# ---- the `kal` loadings MLP of the exact update (ZOO.md 4.5), trained here, run by update.KalLoadings in numpy -----
def _kal_nll(lo: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Mean over players of the Gaussian NLL of e under Rho = normalise(L L^T + I) (Woodbury, rank 6)."""
    d = 1.0 + (lo * lo).sum(-1)  # (B, C) diagonal of L L^T + I
    u = torch.sqrt(d) * e
    a = torch.eye(lo.shape[-1])[None] + lo.transpose(1, 2) @ lo  # (B, 6, 6)
    lu = (lo.transpose(1, 2) @ u[..., None])  # (B, 6, 1)
    quad = (u * u).sum(-1) - (lu.transpose(1, 2) @ torch.linalg.solve(a, lu))[:, 0, 0]
    logdet = torch.linalg.slogdet(a)[1] - torch.log(d).sum(-1)
    return (0.5 * (logdet + quad)).mean()


def train_kal(rows_tr: np.ndarray, e_tr: np.ndarray, rows_va: np.ndarray, e_va: np.ndarray, seed: int, log=print,
              max_epochs: int = 150, patience: int = 10, batch: int = 64) -> tuple[U.KalLoadings, dict]:
    """rows (n, 64, NT) tabular rows at k = 0, e (n, 64) standardised prior residuals. Adam, early-stopped on the
    validation players' NLL. Returns the loadings MLP as numpy arrays."""
    torch.manual_seed(int(np.random.default_rng([seed, P.PURPOSE["zoo"], 41]).integers(2 ** 31)))
    r = np.random.default_rng([seed, P.PURPOSE["zoo"], 42])
    nt = rows_tr.shape[-1]
    mu = rows_tr.reshape(-1, nt).mean(0)
    sd = N._safe_sd(rows_tr.reshape(-1, nt).std(0))
    st = lambda a: torch.from_numpy(np.clip((a - mu) / sd, -8.0, 8.0).astype(np.float32))  # noqa: E731
    xt, xv = st(rows_tr), st(rows_va)
    et, ev = torch.from_numpy(e_tr.astype(np.float32)), torch.from_numpy(e_va.astype(np.float32))
    h = P.ZOO_KAL_HIDDEN
    mlp = nn.Sequential(nn.Linear(nt, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, P.ZOO_KAL_RANK))
    opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.time()
    with torch.no_grad():
        hist0 = float(_kal_nll(mlp(xv), ev))
    for ep in range(max_epochs):
        mlp.train()
        order = r.permutation(len(xt))
        for s in range(0, len(order), batch):
            sl = torch.from_numpy(order[s:s + batch])
            loss = _kal_nll(mlp(xt[sl]), et[sl])
            opt.zero_grad()
            loss.backward()
            opt.step()
        mlp.eval()
        with torch.no_grad():
            val = float(_kal_nll(mlp(xv), ev))
        hist.append(val)
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in mlp.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    mlp.load_state_dict(best_state)
    lin = [m for m in mlp if isinstance(m, nn.Linear)]
    kal = U.KalLoadings(mu, sd, [(m.weight.detach().numpy().astype(float), m.bias.detach().numpy().astype(float))
                                 for m in lin])
    info = {"epochs": len(hist), "val_nll_start": hist0, "val_nll": best, "seconds": round(time.time() - t0, 1)}
    log(f"    kal loadings: {len(hist)} epochs, validation NLL {hist0:.4f} -> {best:.4f}")
    return kal, info


# ---- known-answer checks that need torch (validate Z6 to Z8, coachmodel/zoo_checks.py) ----------------------------
def check_twin_formula() -> float:
    """validate Z6: twin_compose against the formula, written out with loops, on a hand example."""
    r = np.random.default_rng([P.SEED_DEFAULT, P.PURPOSE["validate"], 36])
    b, q, k = 2, 3, P.K
    jac, curv, cost = r.normal(0, 0.5, (b, k, 6)), r.normal(0, 1, (b, k, 1)), r.normal(0, 1, (b, 2))
    spread, body = r.normal(0, 1, (b, q, 6)), r.normal(0, 0.7, (b, q, 2 * k))
    dose = r.choice(np.array(P.DOSES), (b, q))
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    out = twin_compose({"jac": t(jac), "curv": t(curv), "dose_cost": t(cost), "spread": t(spread)}, t(body),
                       t(dose), (np.zeros(6), np.ones(6)), 1.0).numpy()
    sp = lambda v: math.log1p(math.exp(v))  # noqa: E731
    err = 0.0
    for i in range(b):
        for j in range(q):
            bm, bv = body[i, j, :k], np.exp(body[i, j, k:])
            for kk in range(3):
                jm, vj = jac[i, :, kk], np.exp(jac[i, :, 3 + kk])
                mean = float(np.sum(jm * bm))
                if kk == 0:
                    mean -= 0.5 * sum(sp(curv[i, a, 0]) * (bm[a] ** 2 + bv[a]) for a in range(k)) + sp(
                        cost[i, 0]) * dose[i, j] + sp(cost[i, 1]) * dose[i, j] ** 2
                var = float(np.sum(jm ** 2 * bv + bm ** 2 * vj + vj * bv))
                err = max(err, abs(out[i, j, kk] - mean) / (1 + abs(mean)),
                          abs(out[i, j, 6 + kk] - math.log(var + 1e-6)))
            err = max(err, float(np.abs(out[i, j, 3:6] - spread[i, j, :3]).max()),
                      float(np.abs(out[i, j, 9:] - spread[i, j, 3:]).max()))
    return err


def _fake_batch(r: np.random.Generator, b: int = 3, nq: int = 5):
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    absent = np.zeros((b, 3), bool)
    absent[0] = True
    absent[1, 1:] = True
    return {"player": t(r.normal(0, 1, (b, F.NP_ + F.NS_))), "slots": t(r.normal(0, 1, (b, P.K, F.NSL))),
            "slot_ids": torch.tensor(np.stack([r.permutation(P.K) for _ in range(b)])),
            "blocks": t(r.normal(0, 1, (b, 3, F.NB))), "block_ids": torch.tensor(r.integers(0, P.K, (b, 3))),
            "block_absent": torch.tensor(absent), "query": t(r.normal(0, 1, (b, nq, F.NQ))),
            "query_ids": torch.tensor(r.integers(0, P.K, (b, nq))), "pair": t(r.normal(0, 1, (b, nq, P.K, 2)))}


def check_options_off() -> tuple[bool, float]:
    """validate Z8: ZooNet with every option off against net.CoachNet: same initial weights from the same seed and
    the same outputs."""
    worst, same_init = 0.0, True
    for direct in (False, True):
        torch.manual_seed(5)
        a = N.CoachNet(32, 2, 2, 1, direct)
        torch.manual_seed(5)
        z = ZooNet(32, 2, 2, 1, ZooOpts(direct=direct))
        sa, sz = a.state_dict(), z.state_dict()
        same_init &= list(sa) == list(sz) and all(torch.equal(sa[k], sz[k]) for k in sa)
        a.eval()
        z.eval()
        batch = _fake_batch(np.random.default_rng(3))
        with torch.no_grad():
            oa, oz = a(**batch), z(**batch)
        worst = max([worst] + [float((oa[k] - oz[k]).abs().max()) for k in oa])
    return bool(same_init), worst


def check_pair_bias_zero() -> float:
    """validate Z7: with the bias MLPs' last layers zero, SYN equals the plain encoder path."""
    torch.manual_seed(7)
    z = ZooNet(32, 2, 2, 1, ZooOpts(syn=True))
    with torch.no_grad():
        for m in z.pair_bias:
            m[-1].weight.zero_()
            m[-1].bias.zero_()
    z.eval()
    r = np.random.default_rng(4)
    batch = _fake_batch(r)
    batch["player"] = torch.cat([batch["player"], torch.randn(3, Y.N_PLAYER_EXTRA)], -1)
    batch["slots"] = torch.cat([batch["slots"], torch.randn(3, P.K, Y.N_SLOT_EXTRA)], -1)
    with torch.no_grad():
        with_bias = z(**batch, syn_pair=torch.randn(3, P.K, P.K, Y.N_PAIR))
        z.opts = ZooOpts()  # the same weights through NET's plain encoder (key padding mask only)
        plain = z(**batch)
    return max(float((with_bias[k] - plain[k]).abs().max()) for k in plain)


def set_threads(n: int) -> None:
    torch.set_num_threads(max(1, int(n)))


__all__ = ["RAW_IN", "XPERT_HEADS", "ZooNet", "ZooNorm", "ZooOpts", "ZooPredictor", "check_options_off",
           "check_pair_bias_zero", "check_twin_formula", "extras", "heads", "n_params",
           "raw_inputs", "set_threads", "train_kal", "train_stage1", "twin_compose", "xpert"]
