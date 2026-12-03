"""Compare one of your swings with the pro shape template.

    python -m proshape.compare ../data/processed/hit_0012.json
    python -m proshape.compare ../data/processed/hit_0012.json --png out.png --json out.json
    python -m proshape.compare ../data/processed/hit_0012.json --group women

Your swing is marked with the same video-only phase rule as the pros (peak hand
speed for contact, never the sound), put on the same smooth curve when it was
filmed at under 100 frames per second, measured with the same feature code, and
each row says whether you are inside the pros' 10-90% range. Rows that either
side cannot measure at its frame rate say so instead of showing a number.

overlay_mediapipe_axes is the pro pose placed on your hips at each phase mark, in
MediaPipe's world axes, hip-centred. swing_axes says how your swing file was read:
"mediapipe" (y down, so that is the file's own axes) or "y-up" (the Ghost
pipeline's; times proshape.skeleton.Y_UP_FILE gives the file's own axes).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proshape import LABEL, PHASES
from proshape.dense import captured_fps, maybe_densify
from proshape.joints import as_righty, from_gl, place
from proshape.phases import phase_frames, phase_marks
from proshape.shape import FEATURES, load_sensitivity, measure
from proshape.skeleton import Track, load
from proshape.template import status

DEFAULT_TEMPLATE = Path(__file__).resolve().parents[2] / "data" / "processed" / "pro_shape" / "pro_template.json"


def _verdict(you: dict, pro: dict, kind: str) -> tuple[str, float | None]:
    if not pro.get("measurable"):
        return "PROS NOT MEASURED", None
    if not you["safe"] or you["value"] is None:
        return "YOUR CLIP TOO SLOW", None
    v, lo, hi = you["value"], pro["p10"], pro["p90"]
    if lo <= v <= hi:
        return "INSIDE PRO RANGE", 0.0
    gap = v - hi if v > hi else v - lo
    return ("ABOVE PRO RANGE" if gap > 0 else "BELOW PRO RANGE"), float(gap)


def compare(track: Track, template: dict, sens: dict, note: str = "") -> dict:
    track = maybe_densify(track)
    marks = phase_marks(track)
    frames = phase_frames(marks)
    fps_real = captured_fps(track)
    mine = measure(track.world, frames, fps_real, sens)
    rows = []
    for p in PHASES:
        for f, spec in FEATURES.items():
            pro = template["phases"][p]["features"][f]
            verdict, gap = _verdict(mine[p][f], pro, spec["kind"])
            rows.append({
                "phase": p, "feature": f, "label": spec["label"], "unit": "deg" if spec["kind"] == "deg" else "",
                "you": mine[p][f]["value"], "you_band": mine[p][f]["band"],
                "pro_median": pro.get("median"), "pro_p10": pro.get("p10"), "pro_p90": pro.get("p90"),
                "pro_n": pro["n"], "verdict": verdict, "gap": gap,
                "toward_pro": (None if gap is None or not pro.get("measurable") or mine[p][f]["value"] is None
                               else float(pro["median"] - mine[p][f]["value"])),
                "depth_sensitive": spec["depth"],
            })
    overlay = {}
    for p, i in frames.items():
        placed = place(np.asarray(template["phases"][p]["pose"], dtype=float), track.world, i)
        overlay[p] = np.round(from_gl(as_righty(placed[None], track.hand)[0]), 4).tolist()
    return {
        "label": LABEL,
        "note": "Shape only. Pro numbers come from public clips at broadcast or slow-motion frame rates; "
                "no speed, timing or ball flight is compared. The pro template informs the coach and never "
                "picks the fix.",
        "swing": track.id, "hand": track.hand, "fps_real": fps_real, "dense": bool(track.meta.get("dense")),
        "swing_axes": track.meta.get("file_axes"),
        "marks": {k: marks[k] for k in ("top", "forward", "contact", "finish")},
        "marks_t": {k: float(track.t[marks[k]]) for k in ("top", "forward", "contact", "finish")},
        "template": {"group": template.get("group", "all"), "n_swings": template["n_swings"],
                     "n_clips": template["n_clips"], "sources": template["sources"],
                     "what": template.get("what"), "status": status(template)},
        "group_note": note,
        "rows": rows,
        "overlay_mediapipe_axes": overlay,
    }


def table(result: dict) -> str:
    group = result["template"]["group"]
    who = "pro" if group == "all" else f"{group}'s pro"
    lines = [f"{result['label']}  ·  {result['swing']} vs {result['template']['n_swings']} {who} swings "
             f"from {result['template']['n_clips']} clips"]
    if result["template"].get("status"):
        lines.append(f"  {result['template']['status']}")
    if result.get("group_note"):
        lines.append(f"  Note: {result['group_note']}")
    for r in result["rows"]:
        if r["verdict"] in ("PROS NOT MEASURED", "YOUR CLIP TOO SLOW"):
            lines.append(f"  {r['phase']:8s} {r['label']:28s} {r['verdict']}")
            continue
        fmt = "{:.0f}" if r["unit"] == "deg" else "{:.2f}"
        lines.append(f"  {r['phase']:8s} {r['label']:28s} you {fmt.format(r['you'])}  pros "
                     f"{fmt.format(r['pro_p10'])}-{fmt.format(r['pro_p90'])}  {r['verdict']}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("swing", help="your swing: Ghost swing .json or proshape .npz")
    ap.add_argument("--hand", default="auto")
    ap.add_argument("--template", default=str(DEFAULT_TEMPLATE), help="the all-pros template")
    ap.add_argument("--group", default="all", choices=("all", "men", "women"),
                    help="compare with all pros, men's pros or women's pros")
    ap.add_argument("--json", help="write the full result here")
    ap.add_argument("--png", help="draw you over the pro shape here")
    a = ap.parse_args()
    from proshape.template import choose
    template, note = choose(a.template, a.group)
    track = load(a.swing, hand=a.hand)
    result = compare(track, template, load_sensitivity(), note=note)
    print(table(result))
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=1))
    if a.png:
        from proshape.render import draw
        draw(track, template, result, a.png)


if __name__ == "__main__":
    main()
