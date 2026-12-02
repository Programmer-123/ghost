"""How many genuinely different frames a clip has per second.

Broadcast and re-uploaded clips often repeat frames (25 fps shown as 50, or a
30 fps clip padded to 60). Bands must use the real number of distinct frames, so
this counts frames that differ from the one before.

It cannot detect frames invented by slow-motion software (optical-flow
in-betweens). Those look new but carry no new information, so treat any clip
labelled "super slow motion" from a 25-60 fps source with suspicion.
"""

from __future__ import annotations

import cv2
import numpy as np

# A repeat is a frame where almost no pixel changed. Judge by the 99.5th percentile
# of per-pixel change, not the mean: with a fixed camera and a small player, a real
# new frame changes few pixels, so its mean change is tiny but its top pixels are not.
REPEAT_P995 = 4.0      # grey levels (0-255)


def unique_frames(video_path: str, start_s: float = 0.0, end_s: float | None = None,
                  size: tuple[int, int] = (192, 108)) -> dict:
    cap = cv2.VideoCapture(video_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read video: {video_path}")
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
        prev, total, unique = None, 0, 0
        while True:
            if end_s is not None and cap.get(cv2.CAP_PROP_POS_MSEC) >= end_s * 1000:
                break
            ok, frame = cap.read()
            if not ok:
                break
            grey = cv2.cvtColor(cv2.resize(frame, size, interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY).astype(np.float32)
            total += 1
            if prev is None or float(np.percentile(np.abs(grey - prev), 99.5)) >= REPEAT_P995:
                unique += 1
            prev = grey
    finally:
        cap.release()
    frac = unique / total if total else 0.0
    return {"fps_file": float(fps), "frames": total, "unique": unique,
            "unique_fraction": frac, "fps_unique": float(fps) * frac}
