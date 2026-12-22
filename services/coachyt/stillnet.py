"""The network that answers "does this still show the fault?" and "can this still tell at all?". Owner: aryan.

For each of the four stills it gets the body in numbers, how far each one is from the usual for this stroke; the
question, as two target numbers for each measurement it is about (with the fault, and done right); and, if there are
pictures, what an open picture model sees at each joint (`eyes.py`). It gives two answers per still: a lean, above 0
for the fault, and whether the still can settle the question.

The lean is the answer to the question minus the answer to the same question turned round. So turning the question
round always flips it, and the network cannot lean on "coaches mostly show it right". It starts out as the plain
measurement, "how far towards the fault is the body", and learns only what improves on that.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import nn

FAULT, RIGHT, WEIGHT = 1, 2, 0  # rows of `ask`: how much each measurement counts, and its two target numbers


@dataclasses.dataclass(frozen=True)
class Config:
    width: int = 64
    drop: float = 0.4
    drop_eyes: float = 0.5
    squeeze: int = 32
    lr: float = 1e-3
    decay: float = 0.1
    epochs: int = 8
    batch: int = 256
    least_steps: int = 150
    clear_often: float = 3.0  # questions with an answer are drawn this much more often than the others


class StillNet(nn.Module):
    """body: (n, stills, columns), NaN where not seen. ask: (n, 3, columns). about: (n, k), what else is known about the
    question and the camera. eyes: (n, stills, spots, depth), NaN where there was no still, or None."""

    def __init__(self, cfg: Config, near: np.ndarray, about: int, depth: int = 0, stills: int = 4) -> None:
        super().__init__()
        n, spots, w = near.shape[0], near.shape[1], cfg.width
        self.columns, self.depth, drop = n, depth, cfg.drop
        self.register_buffer("when", torch.eye(stills))
        self.body = nn.Sequential(nn.Linear(2 * n + stills, w), nn.GELU(), nn.Dropout(drop))
        self.ask = nn.Sequential(nn.Linear(3 * n, w), nn.GELU(), nn.Dropout(drop))
        self.about, self.away = nn.Linear(about, w), nn.Linear(2 * n, w, bias=False)
        self.mix = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.GELU(), nn.Dropout(drop), nn.Linear(w, 2))
        self.trust = nn.Parameter(torch.tensor([1.0, 0.3]))  # the plain measurement: from the usual, from halfway
        if depth:
            close = torch.as_tensor(near, dtype=torch.float32)  # (columns, spots): which spots a measurement is about
            self.where, self.where_about = nn.Parameter(2 * close), nn.Linear(about, spots)
            self.eyes = nn.Sequential(nn.Dropout(cfg.drop_eyes), nn.Linear(3 * depth, cfg.squeeze), nn.GELU(),
                                      nn.Dropout(cfg.drop_eyes), nn.Linear(cfg.squeeze, w))
            self.ask_eyes, self.hide = nn.Linear(3 * n, w), nn.Dropout(cfg.drop_eyes)
            self.spot, self.read = nn.Parameter(3 * close), nn.Parameter(torch.zeros(n, depth))
            self.read_any = nn.Parameter(torch.randn(n, depth) * 0.01)

    def _one_way(self, z, ok, ask, about, seen):
        w, fault, right = ask[:, WEIGHT], ask[:, FAULT], ask[:, RIGHT]
        on = w > 0
        q = torch.cat([w, fault * on, right * on], -1)
        away = torch.cat([(z - fault[:, None]) * w[:, None] * ok, (z - right[:, None]) * w[:, None] * ok], -1)
        when = self.when.expand(len(z), -1, -1)
        h = self.body(torch.cat([z, ok, when], -1)) * (1 + self.ask(q))[:, None] + self.away(away)
        h = h + self.about(about)[:, None]
        if seen is not None:
            h = h + self.eyes(seen[0]) * seen[1][..., None] * (1 + self.ask_eyes(q))[:, None]
        return self.mix(h)

    def forward(self, body, ask, about, eyes=None):
        ok = torch.isfinite(body).float()
        z, seen, more = torch.nan_to_num(body), None, 0.0
        w, way = ask[:, WEIGHT], torch.sign(ask[:, FAULT] - ask[:, RIGHT])
        if self.depth:
            have = torch.isfinite(eyes[:, :, 0, 0]).float()
            e = torch.nan_to_num(eyes)
            look = torch.softmax(w @ self.where + self.where_about(about), -1)
            pooled = torch.einsum("bt,bktd->bkd", look, e)
            seen = torch.cat([e[:, :, 0], e[:, :, 1], pooled], -1), have
            # each named measurement, read off the picture at its own joints; then the same at the pooled spot
            each = torch.einsum("bn,nt,nd->btd", way * w, torch.softmax(self.spot, 1), self.read)
            more = (torch.einsum("bktd,btd->bk", self.hide(e), each)
                    + torch.einsum("bkd,bd->bk", self.hide(pooled), (way * w) @ self.read_any)) * have
        a = self._one_way(z, ok, ask, about, seen)
        b = self._one_way(z, ok, ask[:, [WEIGHT, RIGHT, FAULT]], about, seen)
        usual, half = plain(z, ok, ask)
        lean = a[..., 0] - b[..., 0] + self.trust[0] * usual + self.trust[1] * (half - usual) + more
        return lean, (a[..., 1] + b[..., 1]) / 2 - 1.5


def plain(z, ok, ask):
    """(n, stills) twice: how far the body is towards the fault, counted from the usual and from halfway between the
    two target numbers."""
    w, way = ask[:, None, WEIGHT] * ok, torch.sign(ask[:, FAULT] - ask[:, RIGHT])[:, None]
    half = (ask[:, FAULT] + ask[:, RIGHT])[:, None] / 2
    total = w.sum(-1).clamp(min=0.05)
    return (z * way * w).sum(-1) / total, ((z - half) * way * w).sum(-1) / total


def _batch(d: dict[str, torch.Tensor], i: torch.Tensor) -> tuple:
    at = d["clip"][i]
    return d["body"][i], d["ask"][i], d["about"][i], d["eyes"][at] if "eyes" in d else None


def _tensors(d: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(v if v.dtype.kind == "i" else v.astype(np.float32)) for k, v in d.items()}


def fit(data: dict[str, np.ndarray], say: np.ndarray, near: np.ndarray, cfg: Config = Config(), seed: int = 0
        ) -> StillNet:
    """data: body, ask, about, clip and maybe eyes (one line per clip). say: (n, stills) 1 fault, 0 fix, -1 can't
    tell. Faults and fixes weigh the same in total."""
    torch.manual_seed(seed)
    draw = torch.Generator().manual_seed(seed)
    d, y = _tensors(data), torch.as_tensor(say)
    net = StillNet(cfg, near, d["about"].shape[1], d["eyes"].shape[-1] if "eyes" in d else 0, say.shape[1])
    steps = max(cfg.epochs * len(y) // cfg.batch, cfg.least_steps)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.decay)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2 * cfg.lr, total_steps=steps + 1)
    often = torch.where((y >= 0).any(1), cfg.clear_often, 1.0)
    faults, fixes = (y == 1).sum().clamp(min=1), (y == 0).sum().clamp(min=1)
    heavy, light = (0.5 * (faults + fixes) / k for k in (faults, fixes))
    loss = nn.functional.binary_cross_entropy_with_logits
    net.train()
    for _ in range(steps):
        i = torch.multinomial(often, cfg.batch, replacement=True, generator=draw)
        lean, clear = net(*_batch(d, i))
        say_i, known = y[i], y[i] >= 0
        part = loss(clear, known.float())
        if known.any():
            part = part + loss(lean[known], say_i[known].float(), weight=torch.where(say_i[known] == 1, heavy, light))
        opt.zero_grad()
        part.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
    return net.eval()


@torch.no_grad()
def answer(net: StillNet, data: dict[str, np.ndarray], size: int = 2048) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(n, stills) three times: the lean, the chance that the still can tell, and the plain measurement."""
    d, out = _tensors(data), []
    for i in torch.arange(len(d["body"])).split(size):
        b = _batch(d, i)
        lean, clear = net(*b)
        ok = torch.isfinite(b[0]).float()
        out.append((lean, torch.sigmoid(clear), plain(torch.nan_to_num(b[0]), ok, b[1])[0]))
    return tuple(torch.cat(v).numpy() for v in zip(*out))
