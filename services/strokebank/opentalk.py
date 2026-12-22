"""Coaching talk in open collections of YouTube captions, read in the cloud without asking YouTube for anything.

    python -m strokebank.opentalk scan [--source timed commons pile] [--part 1/3]   # -> open/<file>.jsonl.gz. Resumes.
    python -m strokebank.opentalk gather                                            # -> open_videos.jsonl
    python -m strokebank.opentalk stats

Three collections on Hugging Face, none behind a form:
* timed: mwxely/yttemporal180m, 6 million videos, captions with a time for every word. No licence is stated.
* commons: PleIAs/YouTube-Commons, 3 million CC-BY videos, machine captions, no times.
* pile: common-pile/youtube_filtered, 1 million CC-BY videos, transcribed again with Whisper, no times.

`scan` fetches one file at a time, keeps the videos that talk about a stroke in one of our sports, and deletes the file.
`gather` keeps the ones whose title sounds like teaching, once each, and leaves out videos we have captions for already.
strokebank.drills reads them like any other captions. They fall under the same rule as our own YouTube videos: our own
words only, never a video, a link or a name in the product. `licence` says what the collection says; a CC-BY video is
credited in open_videos.jsonl (title, channel, link), in case its words are ever used more closely.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Iterator

from strokebank.learners import for_adults
from strokebank.wide import NOT_TEACHING, TEACHES
from strokebank.youtube import LABEL, PROVENANCE, WORK, _read_jsonl

OUT = "open_videos.jsonl"
HF = "https://huggingface.co/datasets"
CC = "CC BY 4.0"
FILES = {
    "timed": [f"mwxely/yttemporal180m/resolve/main/yttemporal180m_{i:03d}of100.jsonl.gz" for i in range(100)],
    "commons": [f"PleIAs/YouTube-Commons/resolve/main/cctube_{i}.parquet" for i in range(441)],
    "pile": [f"common-pile/youtube_filtered/resolve/main/youtube-commons-{i:04d}.json.gz" for i in range(9)]}
STAMP_S = 10
# words that place a talk in a sport. A cheap look before anything is parsed: one of them must be there
SPORT_WORDS = {
    "squash": r"squash (?:racket|racquet|courts?|players?|shots?|coach|lessons?|drills?|ball|match|game)|boast|"
              r"side wall|front wall|straight drive",
    "tennis": r"tennis(?! elbow| shoe)|groundstrokes?|topspin|(?:kick|slice|second|first) serve",
    "badminton": r"badminton|shuttlecocks?|shuttle|net shot|jump smash",
    "golf": r"golf(?:er|ers|ing)?|club ?face|down ?swing|back ?swing|fairways?|putters?|putting|wedge shot|bunker|"
            r"chipping|tee shot|driver swing|(?:seven|7) iron",
    "cricket": r"cricket(?:er|ers)?|batsm[ae]n|bowlers?|wickets?|cover drive|leg spin|off spin|yorkers?|seam position|"
               r"run ?up",
    "boxing": r"boxing|boxers?|kickboxing|muay thai|jabs?|uppercuts?|(?:left|right|lead) hook|heavy bag|southpaw",
    "baseball": r"baseball|pitchers?|fastballs?|curve ?ball|bat (?:speed|path)|batting (?:stance|cage)|home plate|"
                r"strike zone|hitters?|infield(?:er)?|ground balls?",
    "softball": r"softball|fast ?pitch|windmill pitch",
    "padel": r"p[aá]del|bandeja|vibora"}
IN = {s: re.compile(rf"\b(?:{x})\b", re.I) for s, x in SPORT_WORDS.items()}
NAMES = {**{s: re.compile(rf"\b{s}\b", re.I) for s in ("squash", "badminton", "baseball", "softball")},
         "tennis": re.compile(r"\btennis\b(?! elbow| shoe)", re.I), "golf": re.compile(r"\bgolf", re.I),
         "cricket": re.compile(r"\bcricket", re.I), "padel": re.compile(r"\bp[aá]del\b", re.I),
         "boxing": re.compile(r"\b(?:boxing|boxers?|muay thai)\b", re.I)}
# words every racket sport uses: they count for the racket sport that is named most, tennis when none is
RACKET, RACKET_SPORTS = re.compile(r"\b(?:racquets?|rackets?|forehands?|backhands?|split step)\b", re.I), (
    "tennis", "squash", "badminton", "padel")
QUICK = ("forehand|backhand|racket|racquet|golf|backswing|downswing|badminton|shuttlecock|cricket|batsm[ae]n|bowler|"
         "boxing|boxer|uppercut|jab|baseball|softball|fastball|tennis|p[aá]del|squash (court|player|ball)")
STROKE = re.compile(r"\b(?:swing(?:s|ing)?|hips?|elbows?|wrists?|shoulders?|knees?|stance|grip|footwork|"
                    r"follow[- ]through|contact point|weight (?:transfer|shift)|(?:front|back) foot|rotat\w+|technique|"
                    r"drills?)\b", re.I)
TITLE = re.compile(r"\b(tennis(?! elbow)|golf\w*|squash|badminton|cricket\w*|box(?:ing|er|ers)|muay thai|kickboxing|"
                   r"baseball|softball|p[aá]del|forehand|backhand|pitching|hitting|batting|bowling|putting|jab|"
                   r"uppercut)\b", re.I)
# games with the same words as ours
OTHER_SPORT = re.compile(r"\b(?:hockey|lacrosse|pickleball|table tennis|ping pong|disc golf|frisbee|soccer|football|"
                         r"basketball|volleyball|bowling (?:ball|alley|pins?)|ten ?pin|polo|hurling|wii|minecraft)\b",
                         re.I)


def sport_of(title: str, text: str) -> str:
    """The sport this talk is about, '' if it is not about playing one of ours."""
    title = title or ""
    if OTHER_SPORT.search(title):
        return ""
    n = Counter({s: len(r.findall(text)) for s, r in IN.items()})
    named = [s for s, r in NAMES.items() if r.search(title)]
    n[max(RACKET_SPORTS, key=lambda s: (s in named, n[s]))] += len(RACKET.findall(text))
    best, most = n.most_common(1)[0]
    body = len(STROKE.findall(text))
    if TITLE.search(title) and most >= 3 and body >= 5 or most >= 8 and body >= 10:
        return named[0] if len(named) == 1 else best
    return ""


def cut(text: str, n: int = 25) -> list[list]:
    """Captions without times -> lines of n words, with a time guessed from the usual 2.5 words a second. The guess only
    tells two cues of one video apart."""
    ws = text.split()
    return [[i * STAMP_S // n, " ".join(ws[i:i + n])] for i in range(0, len(ws), n)]


def in_lines(words: list[dict]) -> list[list]:
    """Words with times -> [[second, words], ...], a new line every STAMP_S seconds."""
    out: list[list] = []
    for w in words:
        if not out or w["time"] - out[-1][0] >= STAMP_S:
            out.append([int(w["time"]), []])
        out[-1][1].append(w["word"])
    return [[t, " ".join(ws)] for t, ws in out]


# ---------------------------------------------------------------- the three collections
def timed(path: Path) -> Iterator[dict]:
    look = subprocess.Popen(f"zcat '{path}' | LC_ALL=C.UTF-8 grep -aiE '{QUICK}'", shell=True, stdout=subprocess.PIPE,
                            bufsize=1 << 20)
    for line in look.stdout:
        text = line[:line.find(b'"info"')].decode("utf8", "ignore")
        if len(STROKE.findall(text)) < 5:
            continue
        r = json.loads(line)
        info, text = r["info"], " ".join(w["word"] for w in r["subtitles"])
        if sport := sport_of(info.get("title") or "", text):
            yield {"id": info["id"], "sport": sport, "title": info.get("title") or "", "duration": info.get("duration"),
                   "channel": info.get("channel") or info.get("uploader") or "",
                   "channel_id": info.get("channel_id") or "", "lines": in_lines(r["subtitles"]),
                   "licence": "not stated"}


def pile(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if sport := sport_of(r["title"] or "", r["text"] or ""):
                yield {"id": r["id"], "sport": sport, "title": r["title"] or "", "duration": r.get("duration"),
                       "channel": "", "channel_id": r["channel_id"], "lines": cut(r["text"]), "licence": CC}


def commons(path: Path) -> Iterator[dict]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    cols = ["video_id", "title", "text", "channel", "channel_id", "transcription_language"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4000, columns=cols):
        t = pa.Table.from_batches([batch])
        t = t.filter(pc.equal(pc.fill_null(t["transcription_language"], ""), "en"))
        t = t.filter(pc.match_substring_regex(pc.fill_null(t["text"], ""), f"(?i){QUICK}"))
        for r in t.to_pylist():
            if sport := sport_of(r["title"] or "", r["text"]):
                yield {"id": r["video_id"], "sport": sport, "title": r["title"] or "", "duration": None,
                       "channel": r["channel"] or "", "channel_id": r["channel_id"], "lines": cut(r["text"]),
                       "licence": CC}


READERS = {"timed": timed, "commons": commons, "pile": pile}


# ---------------------------------------------------------------- steps
def scan(sources: list[str], part: int, of: int) -> int:
    folder, bad = WORK / "open", 0
    folder.mkdir(parents=True, exist_ok=True)
    for source, name in [(s, f) for s in sources for f in FILES[s]][part - 1::of]:
        out = folder / f"{source}_{Path(name).name.split('.')[0]}.jsonl.gz"
        if out.exists():
            continue
        here = folder / f"fetching_{out.stem}"
        try:
            subprocess.run(["curl", "-sfL", "--retry", "5", "-m", "1200", "-o", str(here), f"{HF}/{name}"], check=True)
            n, tmp = 0, out.with_suffix(".tmp")
            with gzip.open(tmp, "wt") as f:
                for r in READERS[source](here):
                    f.write(json.dumps({**r, "from": source}) + "\n")
                    n += 1
            os.replace(tmp, out)
            print(f"{out.name}: {n}", flush=True)
        except (subprocess.CalledProcessError, OSError, ValueError) as exc:
            bad += 1
            print(f"{out.name}: left out for now, {exc}", flush=True)
        finally:
            here.unlink(missing_ok=True)
    return 1 if bad else 0


def letters(name: str) -> str:
    return re.sub(r"[\W_]", "", name.lower())


def gather() -> int:
    """One row per video worth reading: captions with times win over captions without. `pile` has no channel names, and
    a cue counts by its channels, so its videos go in only when another collection knows the channel's name. A channel we
    already have keeps our spelling, so one coach is not counted as two."""
    have, rows, names, unnamed = {p.stem for p in (WORK / "subs").glob("*.vtt")}, {}, {}, 0
    ours = {letters(c.get("channel") or ""): c.get("channel") or ""
            for f in ("learner_candidates.jsonl", "candidates.jsonl") for c in _read_jsonl(WORK / f)}
    for source in FILES:  # timed first, pile last
        for p in sorted((WORK / "open").glob(f"{source}_*.jsonl.gz")):
            with gzip.open(p, "rt") as f:
                for r in map(json.loads, f):
                    r["channel"] = r["channel"] or names.get(r["channel_id"], "")
                    r["channel"] = ours.get(letters(r["channel"])) or r["channel"]
                    r["sport"] = sport_of(r["title"] or "", " ".join(x for _, x in r["lines"]))
                    if r["channel"] and r["channel_id"]:
                        names.setdefault(r["channel_id"], r["channel"])
                    if (not r["sport"] or r["id"] in have or r["id"] in rows or not TEACHES.search(r["title"])
                            or NOT_TEACHING.search(r["title"]) or not for_adults(r["title"])):
                        continue
                    if r["channel"]:
                        rows[r["id"]] = {**r, "url": f"https://www.youtube.com/watch?v={r['id']}", "label": LABEL,
                                         "commercial_ok": False, **PROVENANCE}
                    unnamed += not r["channel"]
    tmp = WORK / f"{OUT}.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
    os.replace(tmp, WORK / OUT)  # a reading run may be looking at it
    print(f"{unnamed} left out because nobody knows their channel's name")
    return stats()


def stats() -> int:
    rows = _read_jsonl(WORK / OUT)
    print(f"{len(rows)} videos to read: {dict(Counter(r['from'] for r in rows))}, "
          f"{dict(Counter(r['sport'] for r in rows))}, {len({r['channel'] for r in rows})} channels")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.opentalk")
    ap.add_argument("step", choices=("scan", "gather", "stats"))
    ap.add_argument("--source", nargs="*", choices=list(FILES), default=list(FILES))
    ap.add_argument("--part", default="1/1", help="which share of the files, e.g. 2/3, to run several at once")
    a = ap.parse_args(argv)
    if a.step == "scan":
        part, of = map(int, a.part.split("/"))
        return scan(a.source, part, of)
    return gather() if a.step == "gather" else stats()


if __name__ == "__main__":
    raise SystemExit(main())
