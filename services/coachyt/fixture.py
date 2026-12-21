"""MOCK dataset with the same files and fields as the real one, so every step can be tested without any real clip.
Owner: aryan.

Movement is made up: a stick figure swings, and the part the made-up coach talks about moves a little more, by
`signal`. With signal 0 the skeletons say nothing about the labels, and an honest test must then find nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPORTS = ("tennis", "golf", "boxing", "cricket", "squash")
PARTS = {"head": "head", "shoulders": "shoulders", "hips": "hips", "arms": "lead elbow", "hands": "wrists",
         "legs": "knees", "feet": "front foot"}
STROKE = {"tennis": ("forehand", "serve"), "golf": ("driver swing", "chip shot"), "boxing": ("jab", "hook"),
          "cricket": ("cover drive", "pull shot"), "squash": ("forehand drive", "boast")}
# metres, centred on the hips, y pointing down, z away from the camera, facing the camera
_BASE = {0: (0, -.62, -.12), 7: (.07, -.63, 0), 8: (-.07, -.63, 0), 11: (.18, -.46, 0), 12: (-.18, -.46, 0),
         13: (.28, -.22, -.05), 14: (-.28, -.22, -.05), 15: (.25, -.05, -.2), 16: (-.25, -.05, -.2), 23: (.1, 0, 0),
         24: (-.1, 0, 0), 25: (.13, .42, -.05), 26: (-.13, .42, -.05), 27: (.14, .82, 0), 28: (-.14, .82, 0),
         29: (.14, .86, .05), 30: (-.14, .86, .05), 31: (.15, .88, -.12), 32: (-.15, .88, -.12)}
_NEAR = {**{i: 0 for i in (1, 2, 3, 4, 5, 6, 9, 10)}, 17: 15, 19: 15, 21: 15, 18: 16, 20: 16, 22: 16}
_MOVES = {"head": (0, 7, 8), "shoulders": (11, 12), "hips": (23, 24), "arms": (13, 14), "hands": (15, 16),
          "legs": (25, 26), "feet": (27, 28, 29, 30, 31, 32)}


def _clip(rng: np.random.Generator, part: str, fault: bool, sport_i: int, signal: float, frames: int) -> np.ndarray:
    base = np.zeros((33, 3))
    for i, p in _BASE.items():
        base[i] = p
    for i, j in _NEAR.items():
        base[i] = base[j] + rng.normal(0, .01, 3)
    t = np.linspace(0, 1, frames)[:, None]
    x = np.repeat(base[None], frames, 0)
    hit = np.exp(-((t - rng.uniform(.3, .7)) / .06) ** 2)
    x[:, (14, 16), :] += (hit * np.array([[.5, -.3, -.3]]) * (1 + .15 * sport_i))[:, None, :]
    x[:, :, 1] += .02 * sport_i * (x[:, :, 1] > .2)  # each sport stands a little differently
    wave = np.sin(2 * np.pi * (3 * t + rng.uniform()))
    for j in _MOVES[part]:
        x[:, j, :] += signal * .12 * wave
    if fault:
        x[:, :23, 0] += signal * .25 * (-x[:, :23, 1])  # the fault: leaning sideways
    a = rng.uniform(-.9, .9)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return (x * rng.uniform(.9, 1.1)) @ rot.T + rng.normal(0, .012, x.shape)


def build(root: Path, channels: int = 40, videos: int = 3, clips: int = 3, signal: float = 1.0, seed: int = 7) -> Path:
    """Write a MOCK youtube_poc folder under `root` and return it."""
    rng = np.random.default_rng(seed)
    (root / "pose").mkdir(parents=True, exist_ok=True)
    labels, judged, cands = [], [], []
    for c in range(channels):
        si = int(rng.integers(len(SPORTS)))
        sport = SPORTS[si]
        for v in range(videos):
            vid = f"mock{c:03d}{v:02d}"
            cands.append({"id": vid, "channel": f"Mock coach {c}", "title": f"made up lesson number {c} {v}",
                          "duration": 100 + c, "sport": sport, "url": "mock://" + vid})
            for j in range(clips):
                part, fault = str(rng.choice(list(PARTS))), bool(rng.integers(2))
                n = int(rng.integers(70, 150))
                world = _clip(rng, part, fault, si, signal, n)
                world[rng.random(n) < .05] = np.nan
                t0 = 10.0 * j
                np.savez_compressed(root / "pose" / f"{vid}_{j}.npz", fps=30.0, t=t0 + np.arange(n) / 15.0,
                                    img=world.astype(np.float32), world=world, vis=np.full((n, 33), .9),
                                    size=np.array([1280, 720]), window=np.array([t0, t0 + n / 15.0]),
                                    moments=np.array([j]))
                lab = {"sport": sport, "video": vid, "channel": f"Mock coach {c}", "title": "made up",
                       "url": "mock://", "skeleton": f"{vid}_{j}.npz", "advice_t": [t0 + 3.0, t0 + 6.0],
                       "advice": "made up sentence",
                       "window_s": [t0, t0 + n / 15.0],
                       "fps": 30.0, "posed_share": .95}
                labels.append(lab)
                judged.append({"key": f"{vid}_{j}.npz#{t0 + 3.0}", "model": "mock", "sport": sport,
                               "stroke": str(rng.choice(STROKE[sport])), "body_part": PARTS[part],
                               "phase": str(rng.choice(["backswing", "contact", "stance"])),
                               "frames_show": "fault" if fault else "fix", "scope": "stroke_general",
                               "on_screen": str(rng.choice(["coach_demo", "student"], p=[.8, .2])),
                               "level_hint": "any", "confidence": str(rng.choice(["high", "medium", "low"])),
                               "caption_matches_frames": "yes", "usable": bool(rng.random() < .9),
                               "cue": "made up cue", "fault": "made up fault"})
    for name, rows in (("labels", labels), ("judged", judged), ("candidates", cands)):
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with (root / "judged.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"key": "half a li')  # a running job is still writing its last line
    return root
