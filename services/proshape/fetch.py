"""Fetch the clips in clips.json to this computer, for local pose extraction only.

    pip install yt-dlp            # once, on your Mac
    python -m proshape.fetch      # from services/, fetches what is missing

Clips land in data/raw/pro_clips/ (git-ignored). Each gets a small
<id>.source.json with the title, channel, licence and frame rate the site reports,
so credits and the licence check come from the source, not from memory.

Only the clips listed in clips.json are fetched. There is no search and no crawling.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from proshape.manifest import MANIFEST_PATH, Clip, load

REPO = Path(__file__).resolve().parents[2]
CLIP_DIR = REPO / "data" / "raw" / "pro_clips"
MAX_UNTIMED_S = 120   # rows without start/end: fetch only the first two minutes
VIDEO_EXTS = (".mp4", ".webm", ".mkv", ".mov", ".m4v")

RISK = ("Note: downloading from YouTube is against YouTube's terms of service, even though Ghost "
        "keeps only skeletons. You chose to accept that risk. Keep the clips on this computer: "
        "never commit, upload or share them.")

FIELDS = ("title", "uploader", "channel", "channel_url", "upload_date", "license", "fps",
          "width", "height", "duration", "webpage_url")


def ytdlp_cmd(clip: Clip, out_dir: Path) -> list[str]:
    cmd = [sys.executable, "-m", "yt_dlp", "--no-playlist", "--no-progress",
           "-f", "bv*[vcodec^=avc1][height<=1080]/bv*[height<=1080]/b[height<=1080]",
           "-S", "fps",
           "--write-info-json", "--no-write-comments",
           "-o", str(out_dir / f"{clip.id}.%(ext)s")]
    if clip.start_s is not None or clip.end_s is not None:
        start = clip.start_s or 0
        end = "inf" if clip.end_s is None else f"{clip.end_s:g}"
        cmd += ["--download-sections", f"*{start:g}-{end}", "--force-keyframes-at-cuts"]
    else:
        cmd += ["--download-sections", f"*0-{MAX_UNTIMED_S}"]
    cmd.append(clip.url)
    return cmd


def local_file(clip: Clip, clip_dir: Path = CLIP_DIR) -> Path | None:
    if clip.file:
        p = (REPO / clip.file) if not Path(clip.file).is_absolute() else Path(clip.file)
        return p if p.exists() else None
    for ext in VIDEO_EXTS:
        p = clip_dir / f"{clip.id}{ext}"
        if p.exists():
            return p
    return None


def write_source(clip: Clip, clip_dir: Path = CLIP_DIR) -> dict:
    """Keep the useful fields of yt-dlp's info file, then delete the large original."""
    info_path = clip_dir / f"{clip.id}.info.json"
    src = {"id": clip.id, "url": clip.url, "player": clip.player, "credit": clip.credit}
    if info_path.exists():
        info = json.loads(info_path.read_text())
        src.update({k: info.get(k) for k in FIELDS})
        info_path.unlink()
    (clip_dir / f"{clip.id}.source.json").write_text(json.dumps(src, indent=1))
    return src


def fetch(clips: list[Clip], clip_dir: Path = CLIP_DIR, dry_run: bool = False) -> dict[str, str]:
    clip_dir.mkdir(parents=True, exist_ok=True)
    status = {}
    for clip in clips:
        if local_file(clip, clip_dir):
            status[clip.id] = "have"
            continue
        if not clip.url:
            status[clip.id] = "missing local file"
            continue
        cmd = ytdlp_cmd(clip, clip_dir)
        if dry_run:
            print(" ".join(cmd))
            status[clip.id] = "dry run"
            continue
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0 or not local_file(clip, clip_dir):
            tail = (result.stderr or result.stdout).strip().splitlines()[-1:] or ["unknown error"]
            status[clip.id] = f"failed: {tail[0][:160]}"
            continue
        write_source(clip, clip_dir)
        status[clip.id] = "fetched"
    return status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(MANIFEST_PATH))
    ap.add_argument("--ids", nargs="*", help="only these clip ids")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, fetch nothing")
    a = ap.parse_args()
    clips = [c for c in load(a.manifest) if not a.ids or c.id in a.ids]
    print(RISK)
    for cid, s in fetch(clips, dry_run=a.dry_run).items():
        print(f"{cid:28s} {s}")


if __name__ == "__main__":
    main()
