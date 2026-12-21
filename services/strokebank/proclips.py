"""Pro footage from YouTube -> skeletons cut into single strokes. YouTube-derived: coaching model use only, no media shown.

The cue clips (strokebank.youtube) say what coaches tell people to change. This stage collects the other end:
how top players actually move, so a "fix" can be checked against real elite strokes and not only a textbook.
Same rules as strokebank.youtube: source youtube_poc, commercial_ok false (licence), coaching-model use only, no media shown, video deleted after pose,
Mac only. Uses public practice / slow-motion footage found by search on the player's name and stroke.

    python -m strokebank.proclips search [--per-query 8]
    python -m strokebank.proclips clips  [--limit N] [--seconds 90]
    python -m strokebank.proclips labels

Strokes are cut by peaks in hand speed (either hand), so a slow-motion clip with eight forehands gives eight rows.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

import numpy as np

from strokebank.youtube import LABEL, PROVENANCE, RAW, SOURCE, WORK, _keyframes, _read_jsonl, _write_jsonl, _ytdlp

PRO_WORK = WORK / "pro"
SCHEMA = "pro-stroke-v1"

PROS = {
    "tennis": (["Carlos Alcaraz", "Jannik Sinner", "Novak Djokovic", "Roger Federer", "Rafael Nadal", "Iga Swiatek",
                "Aryna Sabalenka", "Coco Gauff", "Daniil Medvedev", "Alexander Zverev"],
               ["forehand", "backhand", "serve"]),
    "golf": (["Rory McIlroy", "Scottie Scheffler", "Tiger Woods", "Nelly Korda", "Jon Rahm", "Ludvig Aberg"],
             ["driver swing", "iron swing"]),
    "cricket": (["Virat Kohli", "Joe Root", "Steve Smith", "Babar Azam", "Jasprit Bumrah", "Pat Cummins",
                 "Mitchell Starc", "James Anderson"], ["batting", "bowling action"]),
    "boxing": (["Canelo Alvarez", "Oleksandr Usyk", "Naoya Inoue", "Terence Crawford", "Vasiliy Lomachenko"],
               ["jab", "combinations"]),
    "squash": (["Ali Farag", "Paul Coll", "Mostafa Asal", "Nour El Sherbini", "Diego Elias"],
               ["forehand", "backhand"]),
    "badminton": (["Viktor Axelsen", "Shi Yuqi", "An Se-young", "Kento Momota", "Lee Chong Wei"],
                  ["smash", "clear"]),
}
QUERY = "{p} {s} slow motion"
MIN_GAP_S = 0.6          # strokes closer than this are one stroke (in clip seconds; slow motion makes them longer)
HALF_WINDOW_S = 1.0


def queries() -> list[tuple[str, str, str, str]]:
    return [(sport, p, s, QUERY.format(p=p, s=s)) for sport, (ps, ss) in PROS.items() for p in ps for s in ss]


def search(per_query: int) -> int:
    path = PRO_WORK / "candidates.jsonl"
    seen = {r["id"]: r for r in _read_jsonl(path)}
    for sport, player, stroke, q in queries():
        res = subprocess.run(_ytdlp() + ["--flat-playlist", "--dump-json", f"ytsearch{per_query}:{q}"],
                             capture_output=True, text=True)
        n = 0
        for line in res.stdout.splitlines():
            try:
                info = json.loads(line)
            except json.JSONDecodeError:
                continue
            vid, dur, title = info.get("id"), info.get("duration") or 0, info.get("title", "")
            # the player's surname must be in the title, or it is probably someone else
            if not vid or vid in seen or not (10 <= dur <= 1200) or player.split()[-1].lower() not in title.lower():
                continue
            seen[vid] = {"id": vid, "sport": sport, "player": player, "stroke": stroke, "title": title,
                         "channel": info.get("channel") or info.get("uploader") or "", "duration": dur,
                         "url": f"https://www.youtube.com/watch?v={vid}"}
            n += 1
        print(f"{q}: +{n}", flush=True)
        _write_jsonl(path, list(seen.values()))
    print(f"{len(seen)} pro candidates")
    return 0


def hand_speed(world: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Faster of the two wrists' speeds (body-relative), per posed frame. NaN where not posed."""
    if len(t) < 3:
        return np.full(len(t), np.nan)
    sp = []
    for w in (15, 16):  # MediaPipe wrists
        d = np.linalg.norm(np.gradient(world[:, w, :], t, axis=0), axis=1)
        sp.append(d)
    return np.fmax(sp[0], sp[1])


def stroke_peaks(speed: np.ndarray, t: np.ndarray, min_gap_s: float = MIN_GAP_S) -> list[int]:
    """Indices of hand-speed peaks well above the clip's typical speed, at least min_gap_s apart."""
    ok = np.isfinite(speed)
    if ok.sum() < 5:
        return []
    base, top = np.nanmedian(speed), np.nanpercentile(speed, 98)
    thr = base + 0.5 * (top - base)
    cand = [i for i in range(1, len(speed) - 1) if ok[i] and speed[i] >= thr
            and speed[i] >= np.nanmax(speed[max(0, i - 1):i + 2])]
    peaks: list[int] = []
    for i in sorted(cand, key=lambda i: -speed[i]):
        if all(abs(t[i] - t[j]) >= min_gap_s for j in peaks):
            peaks.append(i)
    return sorted(peaks)


def clips(limit: int | None, seconds: float, model: str | None) -> int:
    from pipeline.pose import extract_raw

    pose_dir = PRO_WORK / "pose"
    pose_dir.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    done = 0
    for c in _read_jsonl(PRO_WORK / "candidates.jsonl")[:limit]:
        vid = c["id"]
        out = pose_dir / f"{vid}.npz"
        if out.exists():
            continue
        stem = RAW / f"pro_{vid}"
        subprocess.run(_ytdlp() + ["-f", "bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]",
                                   "--download-sections", f"*0-{seconds:.0f}", "-o", str(stem) + ".%(ext)s",
                                   c["url"]], capture_output=True, text=True)
        vids = [p for p in RAW.glob(f"pro_{vid}.*") if p.suffix in (".mp4", ".webm", ".mkv")]
        if not vids:
            continue
        try:
            kw = {"model_path": model} if model else {}
            raw = extract_raw(str(vids[0]), max_width=1280, **kw)
            _keyframes(vids[0], PRO_WORK / "frames" / vid)
            np.savez_compressed(out, fps=raw["fps"], t=raw["t"], world=raw["world"], vis=raw["vis"],
                                img=raw["img"], size=np.asarray(raw["size"]))
            done += 1
        except Exception as exc:
            print(f"  {vid}: {exc}", file=sys.stderr)
        finally:
            for p in RAW.glob(f"pro_{vid}.*"):
                p.unlink(missing_ok=True)
        print(f"  {vid} {c['player']} {c['stroke']}", flush=True)
    print(f"{done} new pro clips")
    return 0


def labels() -> int:
    cands = {c["id"]: c for c in _read_jsonl(PRO_WORK / "candidates.jsonl")}
    out = []
    for npz in sorted((PRO_WORK / "pose").glob("*.npz")):
        c = cands.get(npz.stem)
        if not c:
            continue
        with np.load(npz) as z:
            t, world = z["t"], z["world"]
            posed = float(np.isfinite(world[:, 0, 0]).mean()) if len(world) else 0.0
            peaks = stroke_peaks(hand_speed(world, t), t)
            fps = float(z["fps"])
        for k, i in enumerate(peaks):
            out.append({"schema": SCHEMA, "source": SOURCE, "commercial_ok": False, "label": LABEL, **PROVENANCE,
                        "sport": c["sport"], "player": c["player"], "stroke": c["stroke"], "level": "elite",
                        "video": c["id"], "url": c["url"], "title": c["title"], "skeleton": npz.name, "k": k,
                        "peak_t": round(float(t[i]), 3),
                        "window_s": [round(float(t[i]) - HALF_WINDOW_S, 3), round(float(t[i]) + HALF_WINDOW_S, 3)],
                        "fps": fps, "posed_share": round(posed, 3),
                        "note": "stroke cut by hand-speed peak; slow motion not corrected; player from search + title"})
    _write_jsonl(PRO_WORK / "labels.jsonl", out)
    print(f"{len(out)} pro strokes from {len({r['video'] for r in out})} clips")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.proclips")
    ap.add_argument("step", choices=("search", "clips", "labels"))
    ap.add_argument("--per-query", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seconds", type=float, default=90)
    ap.add_argument("--model")
    a = ap.parse_args(argv)
    print(LABEL)
    if a.step == "search":
        return search(a.per_query)
    if a.step == "clips":
        return clips(a.limit, a.seconds, a.model)
    return labels()


if __name__ == "__main__":
    raise SystemExit(main())
