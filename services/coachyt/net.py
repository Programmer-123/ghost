"""The network: reads a skeleton as a sequence and answers all the questions at once. Owner: aryan.

One small encoder sees only the movement. Sport, stroke and the named cue join after it, in the answer heads, so the
encoder cannot hide what it learned behind the sport. Before any label is used it practises filling in hidden pieces
of movement on every training-side clip. The body-part and phase heads start from the shares for that sport and
stroke and learn only what the movement changes.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from coachyt.pack import FPS, FRAMES, JOINTS, JUMP_TORSO, MIRROR

TASKS = ("sport", "body", "phase", "fault")


@dataclasses.dataclass(frozen=True)
class Config:
    width: int = 128
    layers: int = 2
    heads: int = 4
    drop: float = 0.3
    epochs: int = 30
    batch: int = 96
    lr: float = 8e-4
    decay: float = 0.05
    practice_epochs: int = 15  # filling in hidden movement, no labels
    copies: int = 3


def velocity(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Same rule as pack.velocity: zero at the start, next to masked frames and where the body jumps."""
    v = torch.zeros_like(x)
    v[:, 1:] = (x[:, 1:] - x[:, :-1]) * FPS
    ok = torch.zeros_like(mask)
    ok[:, 1:] = mask[:, 1:] & mask[:, :-1]
    ok = ok & (v.norm(dim=-1).median(-1).values <= JUMP_TORSO * FPS)
    return v * ok[..., None, None]


def augment(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A different but equally valid view of the same movement: mirrored, turned, faster or slower, cut, jittered."""
    b, t = mask.shape
    dev = x.device
    flip = torch.rand(b, device=dev) < 0.15  # clips arrive with the busier hand on the right; that can be wrong
    m = x[:, :, torch.as_tensor(MIRROR, device=dev)] * torch.tensor([-1.0, 1.0, 1.0], device=dev)
    x = torch.where(flip[:, None, None, None], m, x)
    a = (torch.rand(b, device=dev) - 0.5) * 0.9
    c, s, o = torch.cos(a), torch.sin(a), torch.zeros_like(a)
    rot = torch.stack([c, o, -s, o, o + 1, o, s, o, c], -1).view(b, 1, 3, 3)
    x = (x @ rot) * (0.9 + 0.2 * torch.rand(b, 1, 1, 1, device=dev))
    speed = torch.exp((torch.rand(b, 1, device=dev) - 0.5) * 0.45)
    keep = 0.6 + 0.4 * torch.rand(b, 1, device=dev)
    start = torch.rand(b, 1, device=dev) * (1 - keep) * t
    at = start + torch.arange(t, device=dev)[None] * speed
    ok = at < torch.clamp(start + keep * t, max=t - 1.001)
    lo = at.long().clamp(0, t - 2)
    w = (at - lo).clamp(0, 1)[..., None, None]
    pick = lambda i: torch.gather(x, 1, i[..., None, None].expand(-1, -1, *x.shape[2:]))  # noqa: E731
    out = pick(lo) * (1 - w) + pick(lo + 1) * w
    ok = ok & torch.gather(mask, 1, lo) & torch.gather(mask, 1, lo + 1)
    alive = torch.rand(b, 1, x.shape[2], 1, device=dev) > 0.05
    return (out + 0.02 * torch.randn_like(out)) * alive * ok[..., None, None], ok


class Encoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        w = cfg.width
        self.stem = nn.Sequential(nn.Conv1d(len(JOINTS) * 7 + 1, w, 5, 2, 2), nn.BatchNorm1d(w), nn.GELU(),
                                  nn.Dropout(cfg.drop / 2), nn.Conv1d(w, w, 5, 2, 2), nn.BatchNorm1d(w), nn.GELU())
        self.place = nn.Parameter(torch.randn(1, math.ceil(FRAMES / 4), w) * 0.02)
        layer = nn.TransformerEncoderLayer(w, cfg.heads, 2 * w, cfg.drop, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, cfg.layers, norm=nn.LayerNorm(w), enable_nested_tensor=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v = velocity(x, mask) / 5
        z = torch.cat([x.flatten(2), v.flatten(2), v.norm(dim=-1)], -1) * mask[..., None]
        z = self.stem(torch.cat([z, mask[..., None].to(z)], -1).transpose(1, 2)).transpose(1, 2)
        n = z.shape[1]
        seen = F.max_pool1d(F.pad(mask.float()[:, None], (0, n * 4 - mask.shape[1])), 4)[:, 0] > 0
        seen[:, 0] |= ~seen.any(1)  # a clip with nothing in it still needs one place to look
        return self.body(z + self.place[:, :n], src_key_padding_mask=~seen), seen


class CoachNet(nn.Module):
    def __init__(self, cfg: Config, sizes: dict[str, int], words: int):
        super().__init__()
        w = cfg.width
        self.encoder = Encoder(cfg)
        self.fill = nn.Linear(w, 4 * len(JOINTS) * 3)
        self.ask = nn.Parameter(torch.randn(len(TASKS), w) * 0.02)
        self.join = nn.Linear(2 * w, w)  # where each question looked, and the strongest answer anywhere
        self.sport, self.family = nn.Embedding(sizes["sport"], 16), nn.Embedding(sizes["family"], 16)
        self.about_body, self.about_phase = nn.Embedding(sizes["body"], 16), nn.Embedding(sizes["phase"], 16)
        self.words = nn.Linear(words, 32)

        def head(extra: int, n: int) -> nn.Module:
            return nn.Sequential(nn.LayerNorm(w + extra), nn.Dropout(cfg.drop), nn.Linear(w + extra, 64), nn.GELU(),
                                 nn.Dropout(cfg.drop), nn.Linear(64, n))

        self.heads = nn.ModuleDict({"sport": head(0, sizes["sport"]), "body": head(32, sizes["body"]),
                                    "phase": head(32, sizes["phase"]), "fault": head(32 + 32 + 32, 2)})

    def forward(self, x, mask, ctx: dict) -> dict[str, torch.Tensor]:
        z, seen = self.encoder(x, mask)
        look = torch.einsum("qd,btd->bqt", self.ask, z) / math.sqrt(z.shape[-1])
        look = look.masked_fill(~seen[:, None], -1e4).softmax(-1)
        looked = torch.einsum("bqt,btd->bqd", look, z)
        strongest = z.masked_fill(~seen[..., None], -1e4).amax(1)[:, None].expand_as(looked)
        s, b, p, f = F.gelu(self.join(torch.cat([looked, strongest], -1))).unbind(1)
        place = torch.cat([self.sport(ctx["sport"]), self.family(ctx["family"])], -1)
        about = torch.cat([self.about_body(ctx["body"]), self.about_phase(ctx["phase"]),
                           self.words(ctx["words"])], -1)
        return {"sport": self.heads["sport"](s),
                "body": self.heads["body"](torch.cat([b, place], -1)) + ctx["log_body"],
                "phase": self.heads["phase"](torch.cat([p, place], -1)) + ctx["log_phase"],
                "fault": self.heads["fault"](torch.cat([f, place, about], -1))}


def device_of(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def _schedule(opt, steps: int):
    warm = max(1, steps // 10)
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / warm) * (0.5 + 0.5 * math.cos(math.pi * min(1.0, i / max(1, steps)))))


def practice(x: np.ndarray, mask: np.ndarray, cfg: Config, dev: torch.device, seed: int, log=print) -> dict:
    """Fill in hidden movement. Returns the encoder's weights. Uses no label of any kind."""
    torch.manual_seed(seed)
    net = CoachNet(cfg, {"sport": 1, "family": 1, "body": 1, "phase": 1}, 1).to(dev)
    keep = np.flatnonzero(mask.sum(1) >= 24)
    parts = [*net.encoder.parameters(), *net.fill.parameters()]
    opt = torch.optim.AdamW(parts, cfg.lr, weight_decay=cfg.decay)
    size = cfg.batch * 2
    sched = _schedule(opt, cfg.practice_epochs * max(1, len(keep) // size))
    rng = np.random.default_rng(seed)
    for epoch in range(cfg.practice_epochs):
        net.train()
        order, total, n = rng.permutation(keep), 0.0, 0
        for i in range(0, max(1, len(order) - size + 1), size):
            idx = np.sort(order[i:i + size])
            xb, mb = augment(torch.from_numpy(x[idx].astype(np.float32)).to(dev), torch.from_numpy(mask[idx]).to(dev))
            tokens = math.ceil(FRAMES / 4)
            hide = torch.rand(len(idx), tokens // 2 + 1, device=dev) < 0.45  # hidden in runs of half a second
            hide = hide.repeat_interleave(2, 1)[:, :tokens].repeat_interleave(4, 1)[:, :FRAMES]
            z, _ = net.encoder(xb * ~hide[..., None, None], mb & ~hide)
            guess = net.fill(z).view(len(idx), tokens * 4, len(JOINTS), 3)[:, :FRAMES]
            want = (hide & mb).float()[..., None, None]
            err = F.smooth_l1_loss(guess, xb, reduction="none", beta=0.1)
            loss = (err * want).sum() / (want.sum() * len(JOINTS) * 3).clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(parts, 1.0)
            opt.step()
            sched.step()
            total, n = total + float(loss.detach()), n + 1
        if epoch in (0, cfg.practice_epochs - 1):
            log(f"    practice epoch {epoch + 1}: {total / max(1, n):.4f}")
    return {k: v.detach().cpu().clone() for k, v in net.encoder.state_dict().items()}


def _ctx(d: dict, idx: np.ndarray, dev: torch.device) -> dict:
    out = {k: torch.from_numpy(d[k][idx]).long().to(dev) for k in ("sport", "family", "body", "phase")}
    return out | {k: torch.from_numpy(d[k][idx].astype(np.float32)).to(dev) for k in ("words", "log_body", "log_phase")}


@torch.no_grad()
def _answers(net: CoachNet, d: dict, idx: np.ndarray, dev: torch.device) -> dict[str, np.ndarray]:
    net.eval()
    out: dict[str, list] = {t: [] for t in TASKS}
    for i in range(0, len(idx), 256):
        j = idx[i:i + 256]
        x, m = torch.from_numpy(d["x"][j].astype(np.float32)).to(dev), torch.from_numpy(d["mask"][j]).to(dev)
        a = net(x, m, _ctx(d, j, dev))
        for t in TASKS:
            out[t].append(a[t].softmax(-1).cpu().numpy())
    return {t: np.concatenate(v) for t, v in out.items()}


def train(d: dict, fit: np.ndarray, val: np.ndarray, test: np.ndarray, sizes: dict[str, int], start: dict | None,
          cfg: Config, dev: torch.device, seed: int, log=print) -> tuple[dict, dict, dict]:
    """Train one copy. For each task the epoch with the best held-back loss is kept.

    d holds x, mask, sport, family, body, phase, fault (0 fix, 1 fault, -1 neither), words, log_body, log_phase, w.
    Returns (held-back answers, test answers, best epoch per task).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = CoachNet(cfg, sizes, d["words"].shape[1]).to(dev)
    if start is not None:
        net.encoder.load_state_dict(start)
    slow, quick = list(net.encoder.parameters()), [p for n, p in net.named_parameters() if not n.startswith("encoder")]
    opt = torch.optim.AdamW([{"params": slow, "lr": cfg.lr * (0.4 if start is not None else 1.0)},
                             {"params": quick, "lr": cfg.lr}], weight_decay=cfg.decay)
    sched = _schedule(opt, cfg.epochs * max(1, len(fit) // cfg.batch))
    best = {t: (np.inf, 0, None, None) for t in TASKS}
    share = {"sport": 0.2, "body": 1.0, "phase": 0.5, "fault": 1.5}
    truth = {t: d[t] for t in TASKS}
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        order = rng.permutation(fit)
        for i in range(0, max(1, len(order) - cfg.batch + 1), cfg.batch):
            j = np.sort(order[i:i + cfg.batch])
            x = torch.from_numpy(d["x"][j].astype(np.float32)).to(dev)
            x, m = augment(x, torch.from_numpy(d["mask"][j]).to(dev))
            out = net(x, m, _ctx(d, j, dev))
            w = torch.from_numpy(d["w"][j]).to(dev)
            loss = 0.0
            for t in TASKS:
                y = torch.from_numpy(truth[t][j]).long().to(dev)
                use = w * (y >= 0)
                each = F.cross_entropy(out[t], y.clamp(min=0), reduction="none", label_smoothing=0.05)
                loss = loss + share[t] * (each * use).sum() / use.sum().clamp(min=1e-3)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        pv = _answers(net, d, val, dev)
        losses, pt = {}, None
        for t in TASKS:
            y, ok = truth[t][val], truth[t][val] >= 0
            ll = -np.log(np.clip(pv[t][np.arange(len(val)), np.maximum(y, 0)], 1e-6, 1))
            losses[t] = float(np.average(ll[ok], weights=d["w"][val][ok])) if ok.any() else np.inf
            if losses[t] < best[t][0]:
                pt = pt or _answers(net, d, test, dev)
                best[t] = (losses[t], epoch, pv[t], pt[t])
        if epoch in (1, cfg.epochs) or epoch % 10 == 0:
            log(f"    epoch {epoch}: " + " ".join(f"{t} {v:.3f}" for t, v in losses.items()))
    return {t: b[2] for t, b in best.items()}, {t: b[3] for t, b in best.items()}, {t: b[1] for t, b in best.items()}


def size_of(cfg: Config, sizes: dict[str, int], words: int) -> int:
    return sum(p.numel() for p in CoachNet(cfg, sizes, words).parameters())
