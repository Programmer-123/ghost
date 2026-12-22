"""The widest look at YouTube's coaching videos that one Mac can take while keeping to YouTube's limits: captions only.

Runs on aryan's Mac. A video's captions hold on average eight cues or drills and cost a few small requests, a clip costs
a download, so captions come first for every sport and clips are cut later, only where the words are worth it.

    python -m strokebank.wide run [--hours 20] [--every 18]   # one video every 18 s, about 200 an hour. Resumes.
    python -m strokebank.wide status

It works in rounds. In each round every sport gets a few new searches, the upload lists of a few channels whose clips
Claude already found useful, and then the captions of its most promising videos, squash with the largest share. Most
promising: the channel's clips were usable before, the title sounds like teaching, and we do not have much from that
channel yet, because a cue counts by how many separate coaches teach it.

One request at a time and slower than the 300 videos an hour YouTube allows a visitor who is not signed in. When YouTube
says slow down it waits 1, 2, 4 and 8 hours and doubles its pauses, then stops: no cookies, no other address. Exit 0:
time is up or nothing is left. 4: YouTube still said slow down after the last wait.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from typing import Callable

from strokebank import youtube as yt
from strokebank.cuejudge import best_judgements
from strokebank.learners import for_adults

CHANNELS = "channels.jsonl"
# videos in one round, in this order. aryan, 22 Dec: "tennis and golf are much bigger markets by orders of magnitude"
SHARE = {"tennis": 100, "golf": 80, "squash": 40, "badminton": 30, "cricket": 30, "boxing": 30, "baseball": 30,
         "padel": 30}
SEARCHES_A_ROUND, CHANNELS_A_ROUND, NEWEST = 6, 3, 400
EVERY_S, SLOWEST_S = 18.0, 72.0
PER_QUERY = 60

MORE_STROKES = {
    "squash": ["squash length hitting", "squash cross court", "squash swing technique", "squash grip", "squash footwork",
               "squash ghosting", "squash solo practice", "squash backhand volley", "squash back corners",
               "squash return to the T", "squash attacking boast", "squash trickle boast", "squash counter drop",
               "squash racket preparation", "squash forehand volley", "squash hitting tight", "squash straight drop"],
    "tennis": ["tennis topspin forehand", "tennis open stance forehand", "tennis kick serve", "tennis slice serve",
               "tennis serve toss", "tennis overhead smash", "tennis drop shot", "tennis approach shot", "tennis lob",
               "tennis footwork", "tennis split step", "tennis half volley", "tennis backhand volley", "tennis grip",
               "tennis forehand lag", "tennis high backhand", "tennis low ball", "tennis doubles volley"],
    "golf": ["golf putting stroke", "golf grip", "golf posture and setup", "golf slice", "golf hook", "golf takeaway",
             "golf hip rotation", "golf weight shift", "golf transition", "golf early extension", "golf over the top",
             "golf wrist hinge", "golf fairway wood", "golf hybrid shot", "golf ball striking", "golf lag putting",
             "golf shallowing the club", "golf follow through", "golf flop shot", "golf wedge distance control"],
    "badminton": ["badminton jump smash", "badminton serve", "badminton lift", "badminton drive shot", "badminton push shot",
                  "badminton defence", "badminton net kill", "badminton split step", "badminton grip", "badminton slice drop",
                  "badminton backhand clear", "badminton backhand serve", "badminton lunge", "badminton round the head"],
    "cricket": ["cricket cut shot", "cricket hook shot", "cricket on drive", "cricket back foot punch",
                "cricket playing spin", "cricket flick shot", "cricket batting grip", "cricket batting footwork",
                "cricket power hitting", "outswing bowling", "inswing bowling", "yorker bowling", "bouncer bowling",
                "leg spin bowling", "off spin bowling", "googly bowling", "fast bowling run up", "bowling front arm",
                "cricket throwing", "wicket keeping"],
    "boxing": ["boxing body shot", "boxing lead hook", "boxing rear uppercut", "boxing head movement", "boxing pivot",
               "boxing stance", "boxing overhand right", "boxing jab cross", "boxing check hook", "boxing double jab",
               "boxing parry", "boxing shoulder roll", "boxing heavy bag technique", "boxing shadow boxing",
               "boxing punching power", "boxing southpaw", "boxing feint"],
    "baseball": ["baseball hitting mechanics", "baseball bat path", "baseball load and stride", "baseball bat speed",
                 "baseball hip rotation hitting", "baseball tee work", "baseball curveball", "baseball changeup",
                 "baseball throwing mechanics", "baseball ground ball fielding", "baseball pitching velocity",
                 "softball pitching", "softball hitting", "softball windmill pitch", "slow pitch softball swing"],
    "padel": ["padel footwork", "padel backhand volley", "padel chiquita", "padel grip", "padel defence", "padel double glass",
              "padel positioning at the net", "padel slice"]}
# asked before anything else in their sport, and their videos captioned first
FIRST = {
    "tennis": ["tennis serve toss", "tennis serve trophy position", "tennis serve pronation", "tennis serve racket drop",
               "tennis serve leg drive", "tennis serve contact point", "tennis serve rhythm", "tennis serve grip",
               "tennis serve stance", "tennis second serve", "tennis kick serve", "tennis slice serve", "tennis flat serve",
               "tennis serve power", "tennis serve consistency", "tennis serve shoulder tilt", "tennis serve hip rotation",
               "tennis serve follow through", "tennis serve waiter's tray", "tennis serve into the net",
               "tennis serve placement", "tennis serve for beginners"]}
FIRST_TITLE = {"tennis": re.compile(r"\b(serv(e|es|er|ing)|pronat\w*|ball toss|trophy (pose|position))\b", re.I)}
NOT_FIRST = re.compile(r"\breturn(s|ing)?\b", re.I)  # a return of serve is another stroke
# how players get to the ball and back: aryan, 22 Dec, "footwork and efficient movement is a huge part of the game"
MOVING = {
    "squash": ["squash split step", "squash movement patterns", "squash lunge technique",
               "squash moving to the back corners", "squash moving to the front court"],
    "tennis": ["tennis movement patterns", "tennis recovery step", "tennis crossover step", "tennis adjustment steps",
               "tennis return footwork"],
    "golf": ["golf footwork", "golf foot pressure", "golf ground force"],
    "badminton": ["badminton six corner footwork", "badminton chasse step", "badminton scissor kick footwork",
                  "badminton rear court footwork", "badminton front court footwork"],
    "cricket": ["cricket front foot movement", "cricket back foot movement", "cricket trigger movement",
                "cricket running between the wickets"],
    "boxing": ["boxing angles footwork", "boxing step in step out", "boxing ring movement", "boxing lateral movement"],
    "baseball": ["baseball infield footwork", "catcher footwork", "baseball outfield drop step", "baseball first step"],
    "padel": ["padel split step", "padel movement patterns"]}
MORE_WAYS = ["{s} technique", "{s} drills", "{s} masterclass", "improve your {s}", "{s} for intermediate players",
             "{s} in slow motion explained", "{s} coach explains", "stop doing this {s}"]
QUERIES = {sport: [t.format(s=s) for t in yt.TEMPLATES[:1] + MORE_WAYS + yt.TEMPLATES[1:] for s in more]
           + [t.format(s=s) for t in MORE_WAYS for s in yt.STROKES[sport]]
           for sport, more in ((sport, list(dict.fromkeys(FIRST.get(sport, []) + MOVING[sport] + more)))
                               for sport, more in MORE_STROKES.items())}

TEACHES = re.compile(r"\b(how to|tips?|tutorials?|drills?|techniques?|lessons?|learn|fix(es|ing)?|improve|mistakes?|"
                     r"mechanics|basics|fundamentals|secrets?|master(class)?|coach(ing|es)?|practice|exercises?|explained|"
                     r"guide|training|stop|why (you|your)|you(r|'re)|better|perfect|correct|swing|swings|key)\b", re.I)
NOT_TEACHING = re.compile(r"\b(highlights?|vs?\.?|versus|unbox\w*|reviews?|podcasts?|giveaway|vlogs?|news|interviews?|"
                          r"press conference|trailer|promo|semi-?finals?|quarter-?finals?|finals?|round (of )?\d+|"
                          r"full (match|fight|round|game)|live stream|livestream|q ?& ?a|workouts?|stretch\w*|yoga|"
                          r"nutrition|diet|injur\w+|pain|rehab|massage|merch|ranking|top (5|10|20|50|100)|prank\w*|"
                          r"challenge|reacts?|reaction|commentary|draw|prize|season|episode|gameplay|2k\d+|ps[45]|xbox)\b",
                          re.I)
OF_SPORT = {"squash": r"squash", "tennis": r"tennis", "golf": r"golf", "badminton": r"badminton",
            "cricket": r"cricket|bowling|batting|batsman|batter|wicket", "boxing": r"box(ing|er)|jab|hook|uppercut|punch",
            "baseball": r"baseball|softball|pitch(ing|er)|hitting|bat speed", "padel": r"p[aá]del"}

# games with the same words as ours
OTHER_SPORT = re.compile(r"\b(?:hockey|lacrosse|pickleball|table tennis|ping pong|disc golf|frisbee|soccer|football|"
                         r"basketball|volleyball|bowling (?:ball|alley|pins?)|ten ?pin|polo|hurling|wii|minecraft)\b",
                         re.I)


# ---------------------------------------------------------------- what is worth asking for
def of_another_sport(title: str, sport: str) -> bool:
    """The title or channel names another sport and not this one: YouTube answers "tennis serve" with volleyball and padel."""
    return bool(OTHER_SPORT.search(title)) or not re.search(OF_SPORT[sport], title, re.I) and any(
        re.search(rf"\b{s}\b", title, re.I) for s in OF_SPORT if s != sport)


def usefulness() -> dict[tuple[str, str], tuple[int, int]]:
    """(channel, sport) -> its clips Claude called usable, and all it looked at."""
    channel = {f"{r['skeleton']}#{r['advice_t'][0]}": r["channel"] for r in yt._read_jsonl(yt.WORK / "labels.jsonl")}
    good, seen = Counter(), Counter()
    for k, j in best_judgements().items():
        if channel.get(k):
            seen[channel[k], j["sport"]] += 1
            good[channel[k], j["sport"]] += bool(j["usable"])
    return {k: (good[k], n) for k, n in seen.items()}


def worth(c: dict, useful: dict) -> float:
    """How much of a video like this is likely to be coaching: its channel's record, and its title."""
    good, seen = useful.get((c["channel"], c["sport"]), (0, 0))
    title = c.get("title") or ""
    first = FIRST_TITLE.get(c["sport"])
    return (good + 1.5) / (seen + 3) * (1.0 if TEACHES.search(title) else 0.6) * (
        0.2 if NOT_TEACHING.search(title) or of_another_sport(
            f"{title} | {c['channel']}", c["sport"]) else 1.0) * (
        2.0 if first and first.search(title) and not NOT_FIRST.search(title) else 1.0)


def best_first(cands: list[dict], sport: str, useful: dict) -> list[dict]:
    """This sport's videos without captions yet, best first. Every ten we have from a channel halve the next one's
    turn, so the captions spread over many coaches."""
    have: Counter = Counter()
    todo: dict[str, list[dict]] = defaultdict(list)
    for c in cands:
        if c["sport"] != sport or not for_adults(c.get("title") or ""):
            continue
        if yt.has_captions_answer(c["id"]):
            have[c["channel"]] += 1
        else:
            todo[c["channel"]].append(c)
    out = []
    for channel, cs in todo.items():
        ranked = sorted(cs, key=lambda c: (-worth(c, useful), c["id"]))
        out += [(worth(c, useful) * 0.5 ** ((have[channel] + n) / 10), c) for n, c in enumerate(ranked)]
    return [c for _, c in sorted(out, key=lambda x: (-x[0], x[1]["id"]))]


def next_channels(cands: list[dict], sport: str, useful: dict) -> list[dict]:
    """One known video from each channel whose upload list has not been read, the most useful channels first."""
    listed = {(r["channel"], r["sport"]) for r in yt._read_jsonl(yt.WORK / CHANNELS)}
    first = {c["channel"]: c for c in reversed(cands) if c["sport"] == sport and c["channel"]}
    good = {ch: useful.get((ch, sport), (0, 0))[0] for ch in first}
    return [first[ch] for ch in sorted(first, key=lambda ch: (-good[ch], ch)) if good[ch] >= 2 and (ch, sport) not in listed]


# ---------------------------------------------------------------- asking YouTube, slowly
class Pace:
    """At least `every` seconds between the starts of two requests to YouTube."""

    def __init__(self, every: float, sleep: Callable = time.sleep, clock: Callable = time.monotonic) -> None:
        self.every, self.sleep, self.clock, self.last = every, sleep, clock, None

    def wait(self) -> None:
        if self.last is not None:
            self.sleep(max(0.0, self.last + self.every - self.clock()))
        self.last = self.clock()


def _lines(cmd: list[str]) -> list[dict]:
    res = subprocess.run(cmd, capture_output=True, text=True)
    yt.raise_if_not_the_videos_fault(res.stderr)
    out = []
    for line in res.stdout.splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def new_ones(infos: list[dict], seen: set[str], sport: str, query: str, channel: str = "") -> list[dict]:
    out = []
    for i in infos:
        if i.get("id") and i["id"] not in seen and yt.MIN_DURATION_S <= (i.get("duration") or 0) <= yt.MAX_DURATION_S:
            seen.add(i["id"])
            out.append({"id": i["id"], "sport": sport, "query": query, "title": i.get("title") or "",
                        "channel": channel or i.get("channel") or i.get("uploader") or "", "duration": i["duration"],
                        "url": f"https://www.youtube.com/watch?v={i['id']}"})
    return out


def channel_url(video_url: str) -> str:
    """The channel's address, from YouTube's public oEmbed answer about one of its videos; '' if that video is gone."""
    ask = "https://www.youtube.com/oembed?" + urllib.parse.urlencode({"format": "json", "url": video_url})
    try:
        with urllib.request.urlopen(ask, timeout=30) as r:
            return json.load(r).get("author_url") or ""
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            raise yt.Blocked("HTTP Error 429") from exc
        return ""
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise yt.Offline(str(exc)) from exc


def uploads(c: dict, seen: set[str], single: bool) -> list[dict]:
    """The channel's newest videos that could be coaching in this sport. single: the channel teaches only this sport, so
    a title need not name it."""
    url = channel_url(c["url"])
    if not url:
        return []
    infos = _lines(yt._ytdlp() + ["--flat-playlist", "--dump-json", "--playlist-end", str(NEWEST), f"{url}/videos"])
    of_sport = re.compile(OF_SPORT[c["sport"]], re.I)
    fits = [i for i in infos if (t := i.get("title") or "") and for_adults(t) and not NOT_TEACHING.search(t)
            and (single and TEACHES.search(t) or of_sport.search(t))]
    return new_ones(fits, seen, c["sport"], f"channel:{c['channel']}", c["channel"])


def run(hours: float, every: float, sleep: Callable = time.sleep, clock: Callable = time.monotonic,
        sports: list[str] | None = None) -> int:
    end, pace = clock() + hours * 3600, Pace(every, sleep, clock)
    cands_file, blocks = yt.WORK / "candidates.jsonl", 0

    def patiently(ask: Callable):
        """ask(), again after a wait when the line or YouTube is the reason it failed. None: time is up."""
        nonlocal blocks
        while clock() < end:
            pace.wait()
            try:
                got = ask()
            except yt.Offline as exc:
                print(f"  no connection, waiting: {exc}", flush=True)
                sleep(yt.OFFLINE_WAIT_S)
                continue
            except yt.Blocked as exc:
                blocks += 1
                print(f"  YouTube asked us to slow down ({blocks}): {exc}", flush=True)
                if blocks > yt.MAX_BLOCKS:
                    raise
                pace.every = min(SLOWEST_S, pace.every * 2)
                sleep(yt.BLOCK_WAIT_S * 2 ** (blocks - 1))
                continue
            blocks = 0
            return got
        return None

    def add(found: list[dict]) -> None:
        if found:
            with cands_file.open("a", encoding="utf-8") as f:
                f.writelines(json.dumps(c, sort_keys=True) + "\n" for c in found)
            cands.extend(found)

    def note(name: str, row: dict) -> None:
        with (yt.WORK / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    useful = usefulness()
    sports_of: dict[str, set[str]] = defaultdict(set)
    for (ch, sport), (good, _) in useful.items():
        if good >= 2:
            sports_of[ch].add(sport)
    cands = yt._read_jsonl(cands_file)
    seen = {c["id"] for c in cands}
    asked = {c["query"] for c in cands} | {r["query"] for r in yt._read_jsonl(yt.WORK / yt.SEARCHES)}
    try:
        while clock() < end:
            did = 0
            for sport in sports or list(SHARE):
                for q in [q for q in QUERIES[sport] if q not in asked][:SEARCHES_A_ROUND]:
                    infos = patiently(lambda: _lines(yt._ytdlp() + ["--flat-playlist", "--dump-json",
                                                                   f"ytsearch{PER_QUERY}:{q}"]))
                    if infos is None:
                        return 0
                    found = new_ones(infos, seen, sport, q)
                    add(found)
                    note(yt.SEARCHES, {"query": q, "sport": sport, "new": len(found)})
                    asked.add(q)
                    did += 1
                for c in next_channels(cands, sport, useful)[:CHANNELS_A_ROUND]:
                    found = patiently(lambda: uploads(c, seen, sports_of[c["channel"]] == {sport}))
                    if found is None:
                        return 0
                    add(found)
                    note(CHANNELS, {"channel": c["channel"], "sport": sport, "new": len(found)})
                    did += 1
                got = 0
                for c in best_first(cands, sport, useful)[:SHARE[sport]]:
                    ok = patiently(lambda: yt.fetch_captions(c))
                    if ok is None:
                        return 0
                    got, did = got + ok, did + 1
                left = sum(c["sport"] == sport and not yt.has_captions_answer(c["id"]) for c in cands)
                print(f"{time.strftime('%d %b %H:%M')} {sport}: {got} videos with captions this round, {left} waiting, "
                      f"{len(cands):,} known in all, one every {pace.every:.0f} s", flush=True)
            if not did:
                print("nothing left to ask for", flush=True)
                return 0
    except yt.Blocked:
        return 4
    return 0


def status() -> int:
    cands = yt._read_jsonl(yt.WORK / "candidates.jsonl")
    d = yt.WORK / "subs"
    for sport in SHARE:
        mine = [c["id"] for c in cands if c["sport"] == sport]
        print(f"{sport}: {len(mine):,} known, {sum((d / f'{i}.vtt').exists() for i in mine):,} with captions, "
              f"{sum((d / f'{i}.none').exists() for i in mine):,} without")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.wide")
    ap.add_argument("step", choices=("run", "status"))
    ap.add_argument("--hours", type=float, default=20)
    ap.add_argument("--every", type=float, default=EVERY_S, help="seconds between two videos, at least 15")
    ap.add_argument("--sports", nargs="*", choices=list(SHARE))
    a = ap.parse_args(argv)
    print(yt.LABEL)
    return status() if a.step == "status" else run(a.hours, max(15.0, a.every), sports=a.sports)


if __name__ == "__main__":
    raise SystemExit(main())
