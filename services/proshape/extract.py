"""Clip to raw 3D pose, with the same MediaPipe code the player's swings use.

    python -m proshape.extract                 # every fetched clip that has no pose yet
    python -m proshape.extract --ids farag-1   # just one
    python -m proshape.extract --purge-video   # delete each clip once its pose is saved

Writes data/processed/pro_shape/raw/<id>.npz (git-ignored): per-frame image and
world landmarks, visibility, the file frame rate and the count of distinct frames.

Match play (shots=mixed in clips.json) needs the court corners first
(python -m proshape.court <id>); then both players are posed, main camera only
(pose2.py). Keep the clip until label.py has been run if you want to hand-check
the shot labels: --purge-video deletes it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.pose import DEFAULT_MODEL, extract_raw
from proshape import court as court_mod
from proshape.fetch import CLIP_DIR, REPO, local_file
from proshape.manifest import MANIFEST_PATH, Clip, load
from proshape.skeleton import save_raw
from proshape.video_check import unique_frames

OUT_DIR = REPO / "data" / "processed" / "pro_shape"
RAW_DIR = OUT_DIR / "raw"
MAX_WIDTH = 1280


def raw_path(clip: Clip) -> Path:
    return RAW_DIR / f"{clip.id}.npz"


def court_path(clip_id: str) -> Path:
    return court_mod.court_dir(OUT_DIR) / f"{clip_id}.json"


def extract_clip(clip: Clip, video: Path, model_path: str = DEFAULT_MODEL) -> Path:
    # Sections fetched with --download-sections already start at start_s, so a
    # fetched clip is read from 0. A local `file` row is read at start_s..end_s.
    start, end = (clip.start_s or 0.0, clip.end_s) if clip.file else (0.0, None)
    if clip.shots == "mixed":
        if not court_path(clip.id).exists():
            raise ValueError(f"match play needs the court corners first: python -m proshape.court {clip.id}")
        from proshape.pose2 import extract_two
        raw = extract_two(str(video), court_mod.load(court_path(clip.id)), start_s=start, end_s=end,
                          model_path=model_path, max_width=MAX_WIDTH)
    else:
        raw = extract_raw(str(video), start_s=start, end_s=end, model_path=model_path, max_width=MAX_WIDTH)
    frames = unique_frames(str(video), start, end)
    source = {}
    src_file = video.with_name(f"{clip.id}.source.json")
    if src_file.exists():
        source = json.loads(src_file.read_text())
    out = raw_path(clip)
    save_raw(raw, out, clip=clip.id, url=clip.url, player=clip.player, credit=clip.credit,
             view=clip.view, people=clip.people, group=clip.group, shots=clip.shots, frames=frames,
             source=source)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(MANIFEST_PATH))
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="pose_landmarker_heavy.task path")
    ap.add_argument("--force", action="store_true", help="redo clips that already have pose")
    ap.add_argument("--purge-video", action="store_true", help="delete each clip after its pose is saved")
    a = ap.parse_args()
    for clip in (c for c in load(a.manifest) if not a.ids or c.id in a.ids):
        video = local_file(clip, CLIP_DIR)
        if video is None:
            print(f"{clip.id:28s} no clip on disk (run python -m proshape.fetch)")
            continue
        if raw_path(clip).exists() and not a.force:
            print(f"{clip.id:28s} pose already saved")
            continue
        try:
            out = extract_clip(clip, video, a.model)
        except Exception as exc:  # one bad clip must not stop the batch
            print(f"{clip.id:28s} failed: {exc}")
            continue
        if a.purge_video and not clip.file:
            video.unlink()
        print(f"{clip.id:28s} pose saved to {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
