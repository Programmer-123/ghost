"""Moves the YouTube cue data from aryan's Mac to a cloud machine in small checked parts. YouTube-derived: private
copies for coaching-model use only, never in git and never in the product.

YouTube can only be reached from the Mac, so downloading and pose stay there. Everything Claude does afterwards needs
only the text files and a few small stills per clip, so it can run in the cloud and does not stop when the Mac does.

On the Mac, plain Python 3 is enough (this file needs nothing else from the repo):

    python3 cloudsync.py pack WORK PACKS [--loop SECONDS]
        gzips each text file that changed and tars the stills Claude still has to look at in parts of about 8 MB, the
        ones needed first at the front. manifest.jsonl lists every part with its sha256. Runs again safely.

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
SPORTS = ("squash", "tennis", "badminton", "golf", "cricket", "boxing", "baseball", "softball")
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
    for p in sorted(files, key=lambda p: p.stat().st_size):
        raw = p.read_bytes()
        src = hashlib.sha256(raw).hexdigest()
        if seen.get(f"text_{p.name}.gz") != src:
            _put(packs, f"text_{p.name}.gz", gzip.compress(raw, 9, mtime=0), src=src)


def wanted(work: Path) -> dict[int, list[str]]:
    """Stills by how soon they are needed: 1 the blind check and before-and-after pairs, 2 learner clips, 3 clips the
    first pass kept, 4 clips nobody judged, 5 clips it dropped. Other clips Opus has judged are left out."""
    opus = {r["key"]: r for r in _rows(work / "judged_opus.jsonl")}
    first = {r["key"]: r for r in _rows(work / "judged.jsonl")}
    spare = sorted(k for k, j in opus.items() if j.get("usable") and j.get("frames_show") in ("fault", "fix"))
    blind = {r["key"] for r in _rows(work / "blind_pairs.jsonl")}
    blind |= {k for k in spare if opus[k].get("on_screen") == "student"}
    blind |= set(random.Random(7).sample(spare, min(80, len(spare))))  # to top up from
    sides: dict[str, dict[str, set[str]]] = {}  # video -> fault or fix -> its clips: two of them may make a pair
    for k, j in {**first, **opus}.items():
        if j.get("usable") and j.get("frames_show") in ("fault", "fix"):
            sides.setdefault(k.split(".npz#")[0].rsplit("_", 1)[0], {}).setdefault(j["frames_show"], set()).add(k)
    pairs = {k for s in sides.values() if len(s) == 2 for ks in s.values() for k in ks}
    out: dict[int, list[tuple[int, list[str]]]] = {}
    for r in _rows(work / "labels.jsonl"):
        k = f"{r['skeleton']}#{r['advice_t'][0]}"
        if k in blind or k in pairs:
            tier = 1
        elif k in opus:
            continue
        elif r.get("lane") == "learner":
            tier = 2
        else:
            tier = 4 if k not in first else 3 if first[k].get("usable") else 5
        sport = SPORTS.index(r["sport"]) if r["sport"] in SPORTS else len(SPORTS)
        out.setdefault(tier, []).append((sport, r.get("frames", [])))
    return {t: [f for _, fs in sorted(v, key=lambda x: x[0]) for f in fs] for t, v in sorted(out.items())}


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
        if name.startswith("stills_"):
            with tarfile.open(fileobj=io.BytesIO(data)) as tar:
                for m in tar:
                    if m.isfile() and Path(m.name).name == m.name and m.name.endswith(".jpg"):
                        (work / "frames" / m.name).write_bytes(tar.extractfile(m).read())
            print(f"{name}: {rec['stills']} stills")
        else:
            target = work / Path(name.removeprefix("text_").removesuffix(".gz")).name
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
