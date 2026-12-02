"""Draw your swing over the pro shape: four phases, from behind and from above.

Orange = you (what you did). Violet dashed = PRO SHAPE (the pro reference).
Cyan stays reserved for Ghost's fix. Both skeletons are in body coordinates
(hip-centred, facing aligned, scaled to torso length), so camera position and
body size drop out. Only derived skeletons are drawn: no pro footage.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from proshape import PHASES  # noqa: E402
from proshape.dense import maybe_densify  # noqa: E402
from proshape.joints import BONES, normalise  # noqa: E402
from proshape.phases import phase_frames  # noqa: E402
from proshape.skeleton import Track  # noqa: E402

YOU = "#FF8A3D"
PRO = "#9C86F2"
INK = "#1d1d1f"
MUTED = "#6e6e73"
TITLES = {"top": "Top of backswing", "forward": "Forward swing starts",
          "contact": "Contact (peak hand speed)", "finish": "Follow-through"}


def _bones(ax, pose, axes, color, dashed=False, width=2.4):
    a, b = axes
    for i, j in BONES:
        p, q = pose[i], pose[j]
        if np.isfinite(p).all() and np.isfinite(q).all():
            ax.plot([p[a], q[a]], [p[b], q[b]], color=color, lw=width,
                    ls=(0, (4, 2.5)) if dashed else "-", solid_capstyle="round")


def draw(track: Track, template: dict, result: dict, path: str) -> None:
    track = maybe_densify(track)   # the same frames compare() marked
    frames = phase_frames(result["marks"])
    fig, axs = plt.subplots(2, 4, figsize=(13, 6.6), dpi=150)
    for k, p in enumerate(PHASES):
        you = normalise(track.world, frames[p])
        pro = np.asarray(template["phases"][p]["pose"], dtype=float)
        for row, (axes, name) in enumerate((((0, 1), "from behind"), ((0, 2), "from above"))):
            ax = axs[row, k]
            _bones(ax, pro, axes, PRO, dashed=True, width=2.0)
            _bones(ax, you, axes, YOU)
            ax.set_aspect("equal")
            ax.set_xlim(-1.6, 1.6)
            ax.set_ylim((-2.6, 1.6) if row == 0 else (-1.6, 1.6))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#d2d2d7")
            if row == 0:
                ax.set_title(TITLES[p], fontsize=10, color=INK)
            if k == 0:
                ax.set_ylabel(name, fontsize=9, color=MUTED)
    t = template
    fig.suptitle("You (orange) over PRO SHAPE (violet, dashed)  ·  SHAPE ONLY", fontsize=12, color=INK, x=0.02,
                 ha="left")
    who = "pro" if t.get("group", "all") == "all" else f"{t['group']}'s pro"
    fig.text(0.02, 0.015,
             f"PRO SHAPE: median of {t['n_swings']} {who} forehand{'s' * (t['n_swings'] != 1)} from "
             f"{t['n_clips']} public clip{'s' * (t['n_clips'] != 1)}, "
             "derived skeletons only, no footage. No speed, timing or ball flight is compared.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
