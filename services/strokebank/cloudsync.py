"""Moves the YouTube cue data from aryan's Mac to a cloud machine in small checked parts. YouTube-derived: private
copies for coaching-model use only, never in git and never in the product.

YouTube can only be reached from the Mac, so downloading and pose stay there. Everything Claude does afterwards needs
only the text files and a few small stills per clip, so it can run in the cloud and does not stop when the Mac does.

On the Mac, plain Python 3 is enough (this file needs nothing else from the repo):

    python3 cloudsync.py pack WORK PACKS [--loop SECONDS]
        gzips each text file that changed, tars the captions, and tars the stills Claude still has to look at in parts
        of about 8 MB, the ones needed first at the front. manifest.jsonl lists every part with its sha256. Runs again
        safely.

In the cloud, once the parts have been copied over:

    python -m strokebank.cloudsync unpack PACKS
        checks each part and puts it in the strokebank folder. Answers made here are kept and the Mac's are added.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import random
import tarfile
import time
from pathlib import Path

PART = 8_000_000
SHOWN = ("fault", "fix", "both_side_by_side")
CAPTIONS = 400  # videos in one part
HOLD_S = 2 * 3600  # captions that do not fill a part go once the oldest has waited this long
PRO, PRO_PACK = "pro/labels.jsonl", "text_pro_labels.jsonl.gz"  # which professional played each reference stroke
SPORTS = ("squash", "tennis", "badminton", "golf", "cricket", "boxing", "baseball", "softball", "padel")
# files both machines may add answers to: joined by key, never replaced
JOINED = ("judged_opus.jsonl", "blind_pairs.jsonl", "judged_blind.jsonl", "judged_blind_control.jsonl",
          "cuelibrary_cache.jsonl")


def _rows(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(errors="replace").splitlines() if path.exists() else []:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # a line cut short by a crash
            continue
    return out


def _put(packs: Path, name: str, data: bytes, **more) -> None:
    tmp = packs / f"{name}.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, packs / name)
    with (packs / "manifest.jsonl").open("a") as f:
        f.write(json.dumps({"file": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                            "at": time.strftime("%Y-%m-%d %H:%M:%S"), **more}) + "\n")
    print(f"{name}: {len(data):,} bytes", flush=True)


def pack_text(work: Path, packs: Path) -> None:
    seen = {r["file"]: r.get("src") for r in _rows(packs / "manifest.jsonl")}
    files = [p for p in work.iterdir() if p.is_file() and p.suffix in (".jsonl", ".json", ".md")]
    named = [(f"text_{p.name}.gz", p) for p in sorted(files, key=lambda p: p.stat().st_size)]
    if (work / PRO).exists():
        named.append((PRO_PACK, work / PRO))
    for name, p in named:
        raw = p.read_bytes()
        src = hashlib.sha256(raw).hexdigest()
        if seen.get(name) != src:
            _put(packs, name, gzip.compress(raw, 9, mtime=0), src=src)


def pack_captions(work: Path, packs: Path) -> None:
    packed_file = packs / "packed_captions.txt"
    packed = set(packed_file.read_text().split("\n")) if packed_file.exists() else set()
    todo = [p for p in sorted((work / "subs").glob("*.vtt")) if p.name not in packed]
    for i in range(0, len(todo), CAPTIONS):
        part, buf = todo[i:i + CAPTIONS], io.BytesIO()
        if len(part) < CAPTIONS and time.time() - min(p.stat().st_mtime for p in part) < HOLD_S:
            return
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for p in part:
                tar.add(p, arcname=p.name, recursive=False)
        _put(packs, f"captions_{len(list(packs.glob('captions_*.tar.gz'))):04d}.tar.gz", buf.getvalue(), videos=len(part))
        with packed_file.open("a") as f:
            f.write("\n".join(p.name for p in part) + "\n")


def wanted(work: Path) -> dict[int, list[str]]:
    """Stills by how soon they are needed. 1 the first blind clips, learners and before-and-after pairs; 2 clips from
    the learner search; 3 every other clip labelled fault, fix or both, for the stills checks; 4 clips the first pass kept;
    5 clips nobody judged; 6 clips it dropped; 7 the usable clips Opus has judged already, for manyasks."""
    opus = {r["key"]: r for r in _rows(work / "judged_opus.jsonl")}
    first = {r["key"]: r for r in _rows(work / "judged.jsonl")}
    best = {**first, **opus}
    shown = sorted(k for k, j in best.items() if j.get("usable") and j.get("frames_show") in ("fault", "fix"))
    sides: dict[str, set[str]] = {}
    for k in shown:
        sides.setdefault(_video(k), set()).add(best[k]["frames_show"])
    now = {r["key"] for r in _rows(work / "blind_pairs.jsonl")}
    now |= {k for k in shown if best[k].get("on_screen") == "student" or len(sides[_video(k)]) == 2}
    now |= set(random.Random(7).sample(shown, min(80, len(shown))))  # to top up from
    out: dict[int, list[tuple[int, list[str]]]] = {}
    for r in _rows(work / "labels.jsonl"):
        k = f"{r['skeleton']}#{r['advice_t'][0]}"
        if k in now:
            tier = 1
        elif r.get("lane") == "learner" and k not in opus:
            tier = 2
        elif k in best and best[k].get("usable") and best[k].get("frames_show") in SHOWN:
            tier = 3
        elif k in opus:
            if not opus[k].get("usable"):
                continue
            tier = 7  # manyasks asks every usable clip about other coaches' faults
        else:
            tier = 5 if k not in first else 4 if first[k].get("usable") else 6
        sport = SPORTS.index(r["sport"]) if r["sport"] in SPORTS else len(SPORTS)
        out.setdefault(tier, []).append((sport, r.get("frames", [])))
    return {t: [f for _, fs in sorted(v, key=lambda x: x[0]) for f in fs] for t, v in sorted(out.items())}


def _video(key: str) -> str:
    return key.split(".npz#")[0].rsplit("_", 1)[0]


def pack_stills(work: Path, packs: Path) -> None:
    packed_file = packs / "packed_frames.txt"
    packed = set(packed_file.read_text().split()) if packed_file.exists() else set()
    for tier, frames in wanted(work).items():
        todo = [f for f in dict.fromkeys(frames) if f not in packed and (work / "frames" / f).exists()]
        print(f"tier {tier}: {len(todo)} stills to pack", flush=True)
        while todo:
            buf, names = io.BytesIO(), []
            with tarfile.open(fileobj=buf, mode="w") as tar:
                while todo and buf.tell() < PART:
                    names.append(todo.pop(0))
                    tar.add(work / "frames" / names[-1], arcname=names[-1], recursive=False)
            n = len(list(packs.glob("stills_*.tar")))
            _put(packs, f"stills_{n:04d}_p{tier}.tar", buf.getvalue(), stills=len(names))
            packed.update(names)
            with packed_file.open("a") as f:
                f.write("\n".join(names) + "\n")


def pack(work: Path, packs: Path, loop: int = 0) -> int:
    packs.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            pack_text(work, packs)
            pack_captions(work, packs)
            pack_stills(work, packs)
            print("pass done", time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
        except OSError as exc:  # a full disk or a file being swapped must not end the loop
            print(f"pass failed: {exc}", flush=True)
        if not loop:
            return 0
        time.sleep(loop)


def join(mine: Path, theirs: list[dict]) -> int:
    """Add their rows whose key is not here yet. Returns how many were added."""
    have = {r["key"] for r in _rows(mine)}
    new = [r for r in theirs if r["key"] not in have]
    if new:
        cut = mine.exists() and mine.stat().st_size and not mine.read_bytes().endswith(b"\n")
        with mine.open("a") as f:
            f.write(("\n" if cut else "") + "".join(json.dumps(r) + "\n" for r in new))
    return len(new)


def unpack(packs: Path, work: Path) -> int:
    """Put every checked part that has arrived in place. Exit 1 if a part is broken; missing parts are only counted."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "frames").mkdir(exist_ok=True)
    done_file = work / "unpacked.json"
    done = json.loads(done_file.read_text()) if done_file.exists() else {}
    broken, missing = [], []
    for name, rec in {r["file"]: r for r in _rows(packs / "manifest.jsonl")}.items():
        if done.get(name) == rec["sha256"]:
            continue
        part = packs / name
        if not part.exists():
            missing.append(name)
            continue
        data = part.read_bytes()
        if hashlib.sha256(data).hexdigest() != rec["sha256"]:
            broken.append(name)
            continue
        if name.endswith(".tar") or name.endswith(".tar.gz"):
            folder, ends = ("frames", ".jpg") if name.startswith("stills_") else ("subs", ".vtt")
            (work / folder).mkdir(exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                files = [m for m in tar if m.isfile() and Path(m.name).name == m.name and m.name.endswith(ends)]
                for m in files:
                    (work / folder / m.name).write_bytes(tar.extractfile(m).read())
            print(f"{name}: {len(files)} files")
        else:
            target = work / (PRO if name == PRO_PACK else Path(name.removeprefix("text_").removesuffix(".gz")).name)
            target.parent.mkdir(exist_ok=True)
            raw = gzip.decompress(data)
            if target.name in JOINED:
                theirs = work / f"{target.name}.mac"
                theirs.write_bytes(raw)
                print(f"{target.name}: {join(target, _rows(theirs))} new answers")
                theirs.unlink()
            elif target.name.lower().startswith("cuelibrary") and target.exists():
                print(f"{target.name}: kept the one built here")
            else:
                tmp = target.with_name(target.name + ".tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, target)
                print(f"{target.name}: {len(raw):,} bytes")
        done[name] = rec["sha256"]
        done_file.write_text(json.dumps(done))
    if missing:
        print(f"{len(missing)} parts not here yet, first {missing[0]}")
    if broken:
        print(f"BROKEN, copy again: {', '.join(broken)}")
    return 1 if broken else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.cloudsync")
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("pack")
    p.add_argument("work", type=Path)
    p.add_argument("packs", type=Path)
    p.add_argument("--loop", type=int, default=0)
    u = sub.add_parser("unpack")
    u.add_argument("packs", type=Path)
    args = ap.parse_args(argv)
    if args.step == "pack":
        return pack(args.work.resolve(), args.packs, args.loop)
    from strokebank.youtube import WORK

    return unpack(args.packs, WORK)


if __name__ == "__main__":
    raise SystemExit(main())
