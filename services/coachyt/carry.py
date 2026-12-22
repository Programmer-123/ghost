"""Carry the training set from the Mac to another machine: small, checked files with every name taken out.
Owner: aryan.

    python -m coachyt.carry out  --data <youtube_poc folder> --work <own folder> --to <new folder> [--before <folder>]
    python -m coachyt.carry look-out  --data <youtube_poc folder> --to <new folder>
    python -m coachyt.carry look-back --parts <that folder> --work <work folder>
    python -m coachyt.carry back --parts <that folder>... --labels <folder with the label files> --data <new dataset
                                 folder> --work <new work folder>

`out` runs on the Mac. It packs 21 joints a frame, turned to face forward, with clip and video names as short codes;
stills, captions and frames stay where they are. The clips that show a fault or a fix come first and the files are
small, so a dropped connection costs little. `back` rebuilds what the other commands read, with the same codes put on
the label files, and refuses a file whose checksum differs from the list.
"""

from __future__ import annotations

import argparse
import bz2
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

from coachyt import files, pack

STEP = 128  # positions are kept to 1/128 of a torso length, about 4 mm: finer than the skeleton itself shakes
ANSWERS = ("sport", "stroke", "body_part", "phase", "frames_show", "on_screen", "scope", "level_hint", "confidence",
           "caption_matches_frames", "usable", "cue", "fault")
LISTS = ("labels", "judged", "judged_opus", "judged_blind", "judged_blind_control")


def code(kind: str, name: str) -> str:
    return hashlib.sha256(f"coachyt {kind} {name}".encode()).hexdigest()[:16]


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def coded(root: Path, before: set[str] | None = None) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """The label files with codes for names, and old key -> new key. Times count from the start of the clip.

    `before` holds the codes of the videos in an older copy of the dataset. `fresh` then marks the rows of channels
    that had no video in it.
    """
    labels = files.read_jsonl(root / "labels.jsonl")
    group = files.channel_groups(labels, [c for f in files.FOUND for c in files.read_jsonl(root / f)])
    known = {g for v, g in group.items() if before and code("video", v) in before}
    lists: dict[str, list[dict]] = {name: [] for name in LISTS}
    new_key = {}
    for lab in labels:
        window, video = [float(t) for t in lab.get("window_s") or (0.0, 0.0)], str(lab["video"])
        row = {"skeleton": code("clip", lab["skeleton"]), "video": code("video", video),
               "channel": code("group", group[video]), "sport": lab.get("sport", ""), "lane": lab.get("lane", ""),
               "advice_t": [round(float(t) - window[0], 2) for t in lab["advice_t"]],
               "window_s": [0.0, round(window[-1] - window[0], 2)]}
        if before is not None:
            row["fresh"] = group[video] not in known
        new_key[files.key_of(lab)] = files.key_of(row)
        lists["labels"].append(row)
    if len(set(new_key.values())) != len(new_key):
        raise ValueError("two label rows would get the same code")
    for name in LISTS[1:]:
        fields = ("answer", "seen", "marked") if "blind" in name else ANSWERS
        lists[name] = [{"key": new_key[r["key"]], **{f: r[f] for f in fields if f in r}}
                       for r in files.read_jsonl(root / f"{name}.jsonl") if r["key"] in new_key]
    return lists, new_key


def squeeze(x: np.ndarray, mask: np.ndarray, step: int = STEP) -> tuple[np.ndarray, np.ndarray]:
    """(packed mask bits, packed positions). Only posed frames, as steps from the frame before; small steps, either
    way, become small numbers, which pack well."""
    q = np.rint(x[mask].astype(np.float32).reshape(-1, x.shape[2] * 3) * step).astype(np.int32)
    d = np.diff(q, axis=0, prepend=np.zeros((1, q.shape[1]), np.int32)).T
    low_high = np.frombuffer(((d << 1) ^ (d >> 31)).astype("<u2").tobytes(), np.uint8).reshape(-1, 2)
    raw = bz2.compress(np.ascontiguousarray(low_high.T).tobytes(), 9)
    return np.packbits(mask, axis=1), np.frombuffer(raw, np.uint8)


def unsqueeze(bits: np.ndarray, raw: np.ndarray, frames: int, joints: int = 21, step: int = STEP
              ) -> tuple[np.ndarray, np.ndarray]:
    mask = np.unpackbits(bits, axis=1)[:, :frames].astype(bool)
    low_high = np.frombuffer(bz2.decompress(raw.tobytes()), np.uint8).reshape(2, -1)
    z = np.frombuffer(np.ascontiguousarray(low_high.T).tobytes(), "<u2").reshape(joints * 3, -1).T.astype(np.int32)
    x = np.zeros((*mask.shape, joints, 3), np.float16)
    x[mask] = (np.cumsum((z >> 1) ^ -(z & 1), axis=0) / step).reshape(-1, joints, 3)
    return x, mask


def _order(names: list[str], lists: dict[str, list[dict]]) -> list[int]:
    """Clips that show a fault or a fix first, then the other usable ones, then the rest."""
    best = {**{r["key"]: r for r in lists["judged"]}, **{r["key"]: r for r in lists["judged_opus"]}}
    rank = {}
    for r in best.values():
        clip = r["key"].split("#")[0]
        this = 2 if not r.get("usable") else 0 if r.get("frames_show") in ("fault", "fix") else 1
        rank[clip] = min(rank.get(clip, 3), this)
    return sorted((i for i, n in enumerate(names) if n in rank), key=lambda i: (rank[names[i]], names[i]))


def out(root: Path, work: Path, to: Path, before: Path | None = None, size: int = 600, log=print) -> dict:
    """Write the files and the list of their checksums."""
    to.mkdir(parents=True, exist_ok=True)
    (lists, new_key), made = coded(root), {}

    def write(name: str, raw: bytes, **about) -> None:
        (to / name).write_bytes(raw)
        made[name] = {"bytes": len(raw), "sha256": _digest(raw), **about}
        (to / "list.json").write_text(json.dumps({**files.PROVENANCE, "files": made}, indent=1), encoding="utf-8")
        log(name, len(raw), made[name]["sha256"], about)

    small = {"measured": [{"key": new_key[r["key"]], "measures": r["measures"]}
                          for r in files.read_jsonl(work / "measured.jsonl") if r["key"] in new_key],
             "videos_before": sorted({code("video", str(r["video"])) for r in files.read_jsonl(before / "labels.jsonl")}
                                     if before else ())}
    write("a-small.json.gz", gzip.compress(json.dumps(small).encode(), 9, mtime=0),
          rows={n: len(r) for n, r in small.items()})
    for what in ("clips", "pro"):
        if not (work / f"{what}.npz").exists():
            continue
        with np.load(work / f"{what}.npz") as z:
            x, mask, names = z["x"], z["mask"], [str(n) for n in z["names" if what == "clips" else "group"]]
        names = [code("clip" if what == "clips" else "group", n) for n in names]
        at = _order(names, lists) if what == "clips" else list(range(len(names)))
        for k in range(0, len(at), size):
            part, held = at[k:k + size], io.BytesIO()
            bits, raw = squeeze(x[part], mask[part])
            np.savez(held, names=np.array([names[i] for i in part]), bits=bits, raw=raw, frames=mask.shape[1])
            write(f"{'b' if what == 'clips' else 'c'}-{what}-{k // size:02d}.npz", held.getvalue(), clips=len(part))
    return {"what": "files to carry, counts only", **files.PROVENANCE, "files": len(made),
            "bytes": sum(f["bytes"] for f in made.values())}


def look_out(root: Path, to: Path, size: int = 600, log=print) -> dict:
    """How the camera saw each clip: which way the player faces, where the joints are in the picture, how well seen.

    Written apart from the skeletons, on the same frames, because it was asked for later.
    """
    to.mkdir(parents=True, exist_ok=True)
    names, made = sorted({r["skeleton"] for r in files.read_jsonl(root / "labels.jsonl")}), {}
    for k in range(0, len(names), size):
        got = []
        for name in names[k:k + size]:
            pose, look = files.load_pose(root / "pose" / name), {}
            if pose is not None:
                _, mask = pack.pack_clip(pose, look)
                if mask.any():
                    got.append((code("clip", name), mask, look))
        if not got:
            continue
        mask = np.stack([m for _, m, _ in got])
        flat = np.stack([v["flat"] for _, _, v in got]).clip(-4, 4)
        bits, raw = squeeze(np.concatenate([flat, np.zeros_like(flat[..., :1])], -1), mask, 1000)
        seen = np.rint(np.stack([v["seen"] for _, _, v in got])[mask].clip(0, 1) * 15).astype(np.uint8)
        held = io.BytesIO()
        np.savez(held, names=np.array([n for n, _, _ in got]), bits=bits, raw=raw, frames=mask.shape[1],
                 seen=np.frombuffer(bz2.compress(seen.T.tobytes(), 9), np.uint8),
                 facing=np.stack([v["facing"] for _, _, v in got]).astype(np.float16))
        n, data = f"d-look-{k // size:02d}.npz", held.getvalue()
        (to / n).write_bytes(data)
        made[n] = {"bytes": len(data), "sha256": _digest(data), "clips": len(got)}
        (to / "list.json").write_text(json.dumps({**files.PROVENANCE, "files": made}, indent=1), encoding="utf-8")
        log(n, len(data), made[n]["sha256"], len(got))
    return {"what": "how the camera saw each clip, counts only", **files.PROVENANCE, "files": len(made),
            "bytes": sum(f["bytes"] for f in made.values()), "clips": sum(f["clips"] for f in made.values())}


def look_back(parts: Path, work: Path) -> dict:
    """Join the files of `look_out` into look.npz, in the order of clips.npz. A clip without one stays unknown."""
    made = json.loads((parts / "list.json").read_text(encoding="utf-8"))["files"]
    with np.load(work / "clips.npz") as z:
        names, mask = {str(n): i for i, n in enumerate(z["names"])}, z["mask"]
    facing, have = np.full(mask.shape, np.nan, np.float16), np.zeros(len(mask), bool)
    flat, seen = np.zeros((*mask.shape, 21, 2), np.float16), np.zeros((*mask.shape, 21), np.uint8)
    other = 0
    for n in sorted(made):
        raw = (parts / n).read_bytes()
        if _digest(raw) != made[n]["sha256"]:
            raise ValueError(f"checksum differs: {n}")
        with np.load(io.BytesIO(raw)) as z:
            x, m = unsqueeze(z["bits"], z["raw"], int(z["frames"]), step=1000)
            s = np.zeros((*m.shape, 21), np.uint8)
            s[m] = np.frombuffer(bz2.decompress(z["seen"].tobytes()), np.uint8).reshape(21, -1).T
            for i, name in enumerate(z["names"]):
                at = names.get(str(name))
                if at is None or not (m[i] == mask[at]).all():
                    other += at is not None
                    continue
                flat[at], seen[at], facing[at], have[at] = x[i, :, :, :2], s[i], z["facing"][i], True
    np.savez(work / "look.npz", flat=flat, seen=seen, facing=facing, have=have)
    return {"what": "camera views carried back, counts only", **files.PROVENANCE, "clips": int(have.sum()),
            "of": len(have), "frames_differ": int(other)}


def back(parts: list[Path], labels: Path, root: Path, work: Path) -> dict:
    """Rebuild labels, answers and arrays from whichever files have arrived. A damaged file is refused.

    parts may name several folders, each written by its own `out`; a clip that came twice is kept once.
    """
    here, missing, measured, before = [], [], {}, set()
    for folder in parts:
        made = json.loads((folder / "list.json").read_text(encoding="utf-8"))["files"]
        for n in sorted(made):
            if not (folder / n).exists():
                missing.append(f"{folder.name}/{n}")
                continue
            raw = (folder / n).read_bytes()
            if _digest(raw) != made[n]["sha256"]:
                raise ValueError(f"checksum differs: {folder.name}/{n}")
            here.append((n, raw))
    for n, raw in here:
        if n == "a-small.json.gz":
            small = json.loads(gzip.decompress(raw))
            measured |= {r["key"]: r for r in small["measured"]}
            before |= set(small["videos_before"])
    root.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    lists, _ = coded(labels, before or None)
    rows = {**lists, "measured": list(measured.values())}
    for name, lines in rows.items():
        (work if name == "measured" else root).joinpath(f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    counts = {}
    for what, label in (("clips", "names"), ("pro", "group")):
        got = []
        for n, raw in here:
            if f"-{what}-" in n:
                with np.load(io.BytesIO(raw)) as z:
                    got.append((*unsqueeze(z["bits"], z["raw"], int(z["frames"])), z["names"]))
        if got:
            x, m, names = (np.concatenate(p) for p in zip(*got))
            keep = np.sort(np.unique(names, return_index=True)[1]) if what == "clips" else np.arange(len(names))
            np.savez(work / f"{what}.npz", x=x[keep], mask=m[keep], **{label: names[keep]})
            counts[what] = len(keep)
    return {"what": "files carried back, counts only", **files.PROVENANCE, **counts, "missing": missing,
            "rows": {n: len(r) for n, r in rows.items()},
            "fresh_rows": sum(bool(r.get("fresh")) for r in lists["labels"])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coachyt.carry")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, wanted in (("out", ("data", "work", "to")), ("back", ("parts", "labels", "data", "work"))):
        q = sub.add_parser(name)
        for w in wanted:
            q.add_argument(f"--{w}", required=True, **({"nargs": "+"} if w == "parts" else {}))
        if name == "out":
            q.add_argument("--before", help="an older copy of the dataset; marks channels that are new since then")
    for name, wanted in (("look-out", ("data", "to")), ("look-back", ("parts", "work"))):
        q = sub.add_parser(name)
        for w in wanted:
            q.add_argument(f"--{w}", required=True)
    a = vars(ap.parse_args(argv))
    if a["cmd"].startswith("look"):
        first, second = (Path(v).expanduser() for k, v in a.items() if k != "cmd")
        say = {"log": lambda *t: print(*t, file=sys.stderr)} if a["cmd"] == "look-out" else {}
        print(files.canonical((look_out if a["cmd"] == "look-out" else look_back)(first, second, **say)))
        return 0
    p = {k: Path(v).expanduser() for k, v in a.items() if k not in ("cmd", "parts") and v}
    if a["cmd"] == "out":
        done = out(p["data"], p["work"], p["to"], p.get("before"), log=lambda *t: print(*t, file=sys.stderr))
    else:
        done = back([Path(f).expanduser() for f in a["parts"]], p["labels"], p["data"], p["work"])
    print(files.canonical(done))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
