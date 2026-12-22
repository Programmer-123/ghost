"""Find clips of real learners, not coaches acting out a fault. YouTube-derived: coaching model use only, no media shown.

Why: of the first run's 7,417 usable cues only 169 had a learner on screen, and 75 of those showed a clear fault or
fix. A model taught on the rest learns what a coach acts out, and nothing could test it on real players. This is a
second search aimed at lessons, swing reviews and "send me your swing" videos.

Most minutes of those videos still show the coach, so it looks before it digs: a few moments spread over each video
(the probe), Claude says who is on screen, and only videos where it sees a learner alone are mined deeper, a few
moments at a time, outwards from where the learner was seen.

    python -m strokebank.learners find    [--sports ...] [--per-query 40]   # search only, no video
    python -m strokebank.learners collect [--target 1000] [--probe 3] [--deep 20] [--effort medium]
        captions, clips and judging in rounds until `target` usable learner clips show a fault or a fix. Resumes.
        Exit 0: target reached or nothing left. 3: Claude's plan or login kept refusing for a day. 4: YouTube asked
        this address to slow down and still did after waits of 1, 2, 4 and 8 hours, or no connection for a day.
    python -m strokebank.learners stats

It shares subs/, pose/, frames/ and judged_opus.jsonl with strokebank.youtube, so clips made here turn up in the
same labels.jsonl (with lane = learner) and the same training set. Videos whose titles say they are about children
are left out.

on_screen = student is Claude's reading of four small stills and a title. A person has to check a sample before any
of these clips are called a test on real players.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from itertools import chain, zip_longest

from strokebank import cuejudge, youtube as yt
from strokebank.planclaude import OPUS

CANDS = "learner_candidates.jsonl"
MOMENTS = "learner_moments.jsonl"
FAILED = "learner_failed.jsonl"

PER_STROKE = ["fixing a student's {s}", "{s} lesson with a beginner", "amateur {s} before and after coaching"]
PER_SPORT = ["reacting to your {s} swings", "{s} viewer submission technique analysis",
             "coaching a subscriber {s} technique", "{s} club player lesson", "full {s} lesson with a student",
             "{s} lesson recreational player live coaching", "{s} coach fixes amateur technique",
             "my {s} progress technique before and after lessons"]
EXTRA = {
    "tennis": ["tennis ntrp 3.5 player lesson", "tennis utr adult beginner forehand transformation"],
    "golf": ["golf lesson high handicapper", "fixing a 20 handicap golf swing", "live golf lesson slice fix"],
    "cricket": ["cricket batting video analysis send your video", "club cricketer batting lesson nets",
                "club bowler action correction before after"],
    "boxing": ["beginner first boxing lesson pads coach corrects", "boxing technique review of your videos",
               "correcting beginner boxer mistakes on the bag"],
    "squash": ["squash lesson club player technique", "squash video analysis amateur match technique",
               "squash coaching session improver"],
    "badminton": ["badminton coach corrects amateur smash", "badminton video analysis amateur player technique"],
    "baseball": ["baseball swing analysis amateur hitter lesson", "adult league hitter swing fix",
                 "college pitcher mechanics correction before after"],
}

# Titles that suggest a learner's own swing is shown. "Fix your forehand" is not one: that is a coach demonstrating.
LEARNER_TITLE = re.compile(
    r"\b(students?|pupils?|lesson with|amateurs?|subscribers?|viewers?|followers?|"
    r"your (\w+ )?(swings|videos|clips|submissions)|club (player|golfer|cricketer|bowler)s?|handicap(per)?s?|"
    r"rec(reational)? players?|transformation|before (and|&|/|n) after|fix(ing|ed) (a|my|his|her|their)|"
    r"i (coached|taught|fixed)|(swing|technique|video) (review|critique)|coach(es|ed|ing) (me|a)|my first|"
    r"(live|full) (\w+ )?lesson)\b", re.I)
# Reviews of a sent-in clip come first: the learner fills the frame while the coach talks. In a live lesson the coach
# mostly talks standing beside them (39 of the first 48 clips had several people on screen, 7 a learner alone).
REVIEW_TITLE = re.compile(r"\b(review\w*|critiqu\w*|react\w*|submissions?|viewers?|subscribers?|followers?|sent (in|me)|"
                          r"your (\w+ )?(swings|videos|clips)|analy[sz]\w+)\b", re.I)
# The people in these videos are strangers, so children are left out on purpose.
CHILD_TITLE = re.compile(
    r"\b(kids?|child(ren)?|juniors?|youth|toddlers?|teen(s|agers?)?|school(boy|girl)?s?|little league|"
    r"mini tennis|(red|orange|green) ball|u-?1?\d|under[- ]?1?\d|1?\d[- ]?(years?|yrs?)[- ]?old|1?\d ?(yo|y/o)|"
    r"age[sd]? ?1?\d)\b",
    re.I)


def for_adults(title: str) -> bool:
    return not CHILD_TITLE.search(title)


def queries(sport: str) -> list[str]:
    return ([t.format(s=sport) for t in PER_SPORT] + EXTRA.get(sport, [])
            + [t.format(s=s) for s in yt.STROKES[sport] for t in PER_STROKE])


def find(sports: list[str], per_query: int) -> int:
    seen = {r["id"]: r for r in yt._read_jsonl(yt.WORK / CANDS)}
    for sport in sports:
        for q in queries(sport):
            res = subprocess.run(yt._ytdlp() + ["--flat-playlist", "--dump-json", f"ytsearch{per_query}:{q}"],
                                 capture_output=True, text=True)
            try:
                yt.raise_if_not_the_videos_fault(res.stderr)
            except (yt.Blocked, yt.Offline) as exc:
                print(f"stopping, run find again later: {exc}", flush=True)
                return 4
            n = 0
            for line in res.stdout.splitlines():
                try:
                    info = json.loads(line)
                except json.JSONDecodeError:
                    continue
                vid, dur, title = info.get("id"), info.get("duration") or 0, info.get("title") or ""
                if (not vid or vid in seen or not yt.MIN_DURATION_S <= dur <= yt.MAX_DURATION_S
                        or not for_adults(title)):
                    continue
                seen[vid] = {"id": vid, "sport": sport, "query": q, "title": title, "duration": dur,
                             "channel": info.get("channel") or info.get("uploader") or "",
                             "url": f"https://www.youtube.com/watch?v={vid}"}
                n += 1
            print(f"{sport}: '{q}' +{n}", flush=True)
            yt._write_jsonl(yt.WORK / CANDS, list(seen.values()))
    print(f"{len(seen)} learner candidates")
    return 0


# ---------------------------------------------------------------- deciding what to look at next
def by_video(judged: dict[str, dict]) -> dict[str, list[dict]]:
    """video -> its judgements, each with `window`: which moment of the video it was."""
    out: dict[str, list[dict]] = {}
    for key, j in judged.items():
        vid, w = key.split(".npz#")[0].rsplit("_", 1)
        out.setdefault(vid, []).append({**j, "window": int(w)})
    return out


def has_learner(js: list[dict]) -> bool:
    """Worth mining: Claude saw a learner alone. Two people together do not count: the skeleton could be either."""
    return any(j["on_screen"] == "student" for j in js)


def is_hit(j: dict) -> bool:
    return (j["usable"] and j["on_screen"] == "student"
            and j["frames_show"] in ("fault", "fix", "both_side_by_side"))


def hits(judged: dict[str, dict]) -> int:
    """Learner clips (not sentences) that show a fault or a fix."""
    return len({k.split("#")[0] for k, j in judged.items() if is_hit(j)})


def spread(n: int, k: int) -> list[int]:
    """k of n places, evenly spread, so a probe is not just the introduction."""
    return list(range(n)) if n <= k else sorted({int((i + 0.5) * n / k) for i in range(k)})


def dig(n: int, js: list[dict], deep: int, gone: set[int], step: int = 6) -> list[int]:
    """Where to look next in a video with a learner: the moments nearest to where one was seen, `step` at a time, up
    to `deep` in all, or twice that while at least half of them show the learner. gone: already made, or failed."""
    done = {j["window"] for j in js}
    seen = {j["window"] for j in js if j["on_screen"] == "student"}
    room = (2 * deep if 2 * len(seen) >= len(done) else deep) - len(done)
    near = sorted((w for w in range(n) if w not in done | gone), key=lambda w: (min(abs(w - s) for s in seen), w))
    return near[:max(0, min(step, room))]


def candidates(js: dict[str, list[dict]]) -> list[dict]:
    """The learner search, plus videos the main search already had whose title or judged clips show a learner.
    Known learners first; then one video per sport in turn, so no sport waits for another: reviews of sent-in clips,
    then other likely titles, then the rest."""
    pool = {c["id"]: c for c in yt._read_jsonl(yt.WORK / CANDS)}
    for c in yt._read_jsonl(yt.WORK / "candidates.jsonl"):
        if c["id"] not in pool and (LEARNER_TITLE.search(c["title"]) or has_learner(js.get(c["id"], []))):
            pool[c["id"]] = c
    rows = [c for c in pool.values() if for_adults(c["title"])]
    known = [c for c in rows if has_learner(js.get(c["id"], []))]
    ids = {c["id"] for c in known}
    lanes: dict[str, list[dict]] = {}

    def unlikely(c: dict) -> int:
        likely = bool(LEARNER_TITLE.search(c["title"]))
        return 0 if likely and REVIEW_TITLE.search(c["title"]) else 1 if likely else 2

    for c in sorted((c for c in rows if c["id"] not in ids), key=unlikely):
        lanes.setdefault(c["sport"], []).append(c)
    order = sorted(lanes, key=lambda s: cuejudge.SPORT_ORDER.index(s) if s in cuejudge.SPORT_ORDER else 99)
    return known + [c for c in chain(*zip_longest(*(lanes[s] for s in order))) if c]


def next_jobs(cands: list[dict], js: dict[str, list[dict]], failed: set[str], moments: dict[str, list[dict]],
              chunk: int, probe: int, deep: int) -> list[tuple[str, int, yt.Window]]:
    """The next clips to make. Captions are fetched only when a video's turn comes."""
    jobs: list[tuple[str, int, yt.Window]] = []
    for c in cands:
        if len(jobs) >= chunk:
            break
        vid = c["id"]
        if vid not in moments:
            if not yt.has_captions_answer(vid):
                yt.fetch_captions(c)
            moments[vid] = yt.moments_of(c)
        ws = yt.windows(moments[vid], None)
        found = js.get(vid, [])
        gone = {j for j in range(len(ws)) if f"{vid}_{j}" in failed or (yt.WORK / "pose" / f"{vid}_{j}.npz").exists()}
        look = dig(len(ws), found, deep, gone) if has_learner(found) else spread(len(ws), probe)
        jobs += [(vid, j, ws[j]) for j in look if j not in gone]
    return jobs


# ---------------------------------------------------------------- the rounds
def unjudged(moments: dict[str, list[dict]], judged: dict[str, dict], tries: dict[str, int]) -> list[dict]:
    """Label rows of clips on disk that Claude has not looked at. A row it failed to answer three times is let go."""
    have = {p.name for p in (yt.WORK / "pose").glob("*.npz")}
    out = []
    for vid, rows in moments.items():
        ms = {(vid, m["k"]): m for m in rows}
        for j, w in enumerate(yt.windows(rows, None)):
            name = f"{vid}_{j}.npz"
            keys = {f"{name}#{ms[(vid, k)]['t0']}" for k in w.ks}
            if name in have and not keys <= judged.keys():
                out += [r for r in yt.label_rows(yt.WORK / "pose" / name, ms, "learner")
                        if cuejudge.key_of(r) not in judged and tries.get(cuejudge.key_of(r), 0) < 3]
    return out


def collect(target: int, chunk: int, probe: int, deep: int, model: str, effort: str, workers: int, fps: float,
            pose_model: str | None, wait_s: float = 1800, sleep=time.sleep) -> int:
    failed = {r["clip"] for r in yt._read_jsonl(yt.WORK / FAILED)}
    moments: dict[str, list[dict]] = {}
    tries: dict[str, int] = {}
    blocked = offline = refused = 0  # waits in a row for YouTube, the connection, and Claude
    while True:
        judged = cuejudge.best_judgements()
        js, got = by_video(judged), hits(judged)
        print(f"{time.strftime('%d %b %H:%M')} {got} of {target} learner clips showing a fault or fix", flush=True)
        if got >= target:
            return 0
        jobs, wait = [], 0.0
        try:
            jobs = next_jobs(candidates(js), js, failed, moments, chunk, probe, deep)
            for vid, j, w in jobs:
                if yt.make_clip(vid, j, w, fps, pose_model, raw_dir=yt.RAW / "learners"):
                    offline = blocked = 0
                    continue
                clip = f"{vid}_{j}"
                tries[clip] = tries.get(clip, 0) + 1
                if tries[clip] >= 2:
                    failed.add(clip)
                    cuejudge._append(yt.WORK / FAILED, {"clip": clip})
        except yt.Offline as exc:
            offline += 1
            print(f"no connection ({offline}): {exc}", flush=True)
            if offline > 24 * 3600 / yt.OFFLINE_WAIT_S:
                return 4
            wait = yt.OFFLINE_WAIT_S
        except yt.Blocked as exc:
            blocked += 1
            print(f"YouTube asked us to slow down ({blocked}): {exc}", flush=True)
            if blocked > yt.MAX_BLOCKS:
                return 4
            wait = yt.BLOCK_WAIT_S * 2 ** (blocked - 1)
        yt._write_jsonl(yt.WORK / MOMENTS, [m for ms in moments.values() for m in ms])

        todo = unjudged(moments, judged, tries)
        _, stop = cuejudge.plan_rows(todo, model, effort, workers) if todo else (0, "")
        if stop and not jobs:  # nothing to download meanwhile, so wait for the plan
            refused += 1
            if refused > 48:  # a day of half-hour waits
                return 3
            wait = max(wait, wait_s)
        elif not stop:
            refused = 0
            for r in todo:
                tries[cuejudge.key_of(r)] = tries.get(cuejudge.key_of(r), 0) + 1
        if wait:
            sleep(wait)
        elif not jobs and not todo:
            print("every candidate has been looked at", flush=True)
            return 0


def stats() -> int:
    judged = cuejudge.best_judgements()
    js = by_video(judged)
    cands = {c["id"]: c for c in candidates(js)}
    print(f"{hits(judged)} learner clips showing a fault or fix, from "
          f"{sum(any(is_hit(j) for j in v) for v in js.values())} videos")
    by: dict[str, list[int]] = {}
    for vid, c in cands.items():
        row = by.setdefault(c["sport"], [0] * 5)
        found = js.get(vid, [])
        row[0] += 1
        row[1] += bool(found)
        row[2] += has_learner(found)
        row[3] += sum(j["usable"] and j["on_screen"] == "student" for j in found)
        row[4] += sum(map(is_hit, found))
    print("sport: videos to look at, looked at, with a learner, usable learner cues, showing a fault or fix")
    for sport, row in sorted(by.items()):
        print(f"  {sport}: " + ", ".join(map(str, row)))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.learners")
    ap.add_argument("step", choices=("find", "collect", "stats"))
    ap.add_argument("--sports", nargs="*", default=list(yt.STROKES))
    ap.add_argument("--per-query", type=int, default=40)
    ap.add_argument("--target", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=60, help="clips made per round, before Claude looks at them")
    ap.add_argument("--probe", type=int, default=3)
    ap.add_argument("--deep", type=int, default=20)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--model", help="pose model file, as in strokebank.youtube")
    a = ap.parse_args(argv)
    print(yt.LABEL)
    if a.step == "find":
        return find(a.sports, a.per_query)
    if a.step == "collect":
        return collect(a.target, a.chunk, a.probe, a.deep, OPUS, a.effort, a.workers, a.fps, a.model)
    return stats()


if __name__ == "__main__":
    sys.exit(main())
