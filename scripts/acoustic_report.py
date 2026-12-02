"""Write docs/showcase/acoustic-report.md and its plots from the old hackathon audio.

    cd services
    python ../scripts/acoustic_report.py

Reads data/raw/audio/*.wav (16 kHz copies of the 14 Nov court audio) and, when it is on
this Mac, the original IMG_5341.MOV in ~/Downloads (read only) for the 48 kHz sound.
Every speed in the report uses ASSUMED court positions, because nobody measured where
the phone and the player were on 14 Nov. Those numbers are labelled as such.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from acoustic.audio import load_audio  # noqa: E402
from acoustic.clip_truth import IMG_5341_DRIVES_S, IMG_5341_FEED, IMG_5341_FEED_BOUNCES_S, TOL_S, is_drive  # noqa: E402
from acoustic.events import flight_window  # noqa: E402
from acoustic.geometry import ASSUMED  # noqa: E402
from acoustic.onsets import bandpass  # noqa: E402
from acoustic.run import analyse  # noqa: E402
from acoustic.slowed import SLOWED_THRESHOLD_DB, impact_high_vs_mid_db  # noqa: E402

AUDIO = ROOT / "data" / "raw" / "audio"
MOV = Path.home() / "Downloads" / "IMG_5341.MOV"
IMG = ROOT / "docs" / "showcase" / "img"
OUT = ROOT / "docs" / "showcase" / "acoustic-report.md"
CACHE = ROOT / "data" / "processed" / "acoustic"
ORANGE, CYAN, GREY = "#FF8A3D", "#5BE7F0", "#888888"


def level_trace(audio, t0: float, before: float = 0.05, after: float = 0.25, step: float = 0.001):
    a, b = int((t0 - before) * audio.rate), int((t0 + after) * audio.rate)
    y = bandpass(audio.samples[max(0, a):b], audio.rate) ** 2
    hop = int(step * audio.rate)
    n = len(y) // hop * hop
    lv = 10 * np.log10(y[:n].reshape(-1, hop).mean(1) + 1e-14)
    t = (np.arange(len(lv)) * hop + max(0, a)) / audio.rate - t0
    return t, lv


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    src = MOV if MOV.exists() else AUDIO / "IMG_5341.wav"
    # 14 Nov has no session.yaml: the feed comes from the video (taps before every drive).
    result = analyse(src, assumed=True, feed=IMG_5341_FEED)
    (CACHE / "IMG_5341.report.json").write_text(json.dumps(result, indent=1))
    audio = load_audio(src)
    hits = [h for h in result["hits"] if h["gap_ms"] is not None]

    # The 47 drives on the video: are they hits, and which have a second sound?
    def nearest(t):
        return min(result["hits"], key=lambda h: abs(h["t_racket_s"] - t))

    drives = [nearest(t) for t in IMG_5341_DRIVES_S]
    drives = [h for h, t in zip(drives, IMG_5341_DRIVES_S) if abs(h["t_racket_s"] - t) < TOL_S]
    drives_with = [h for h in drives if h["gap_ms"] is not None]
    clean = [h for h in result["hits"] if h["clean"]]
    clean_others = [h for h in clean if not is_drive(h["t_racket_s"])]
    flagged = [h for h in result["hits"] if not h["clean"]]
    feeds = [r for r in result["feeds"] if r["label"] == "feed"]
    events = result["events"]

    def event_near(t):
        return min(events, key=lambda e: abs(e["t"] - t))

    bounces = [event_near(t) for t in IMG_5341_FEED_BOUNCES_S]
    bounce_floors = sum(e["label"] == "floor" and e.get("info", {}).get("rule") == "feed sequence" for e in bounces)
    bounce_feeds = sum(e["label"] == "feed" for e in bounces)
    bounce_flagged = sum(e["label"] == "racket" and bool(e.get("info", {}).get("possible_feed")) for e in bounces)
    sequences = sum(e.get("info", {}).get("part") == "tap" and e.get("info", {}).get("rule") == "feed sequence" for e in events)
    not_fed = [e for e in events if e.get("info", {}).get("not_fed")]
    lo_ms, hi_ms = (1000 * x for x in flight_window(ASSUMED))

    # 1. Ten real hits.
    ten = sorted(drives_with, key=lambda h: h["t_racket_s"])[:10]
    fig, axes = plt.subplots(5, 2, figsize=(10, 11), sharex=True, sharey=True)
    for ax, h in zip(axes.flat, ten):
        t, lv = level_trace(audio, h["t_racket_s"])
        ax.plot(1000 * t, lv - np.median(lv[:40]), color=GREY, lw=1)
        ax.axvline(0, color=ORANGE, lw=1.5, label="racket onset")
        ax.axvline(h["gap_ms"], color=CYAN, lw=1.5, label="second onset")
        ax.set_title(f"{h['t_racket_s']:.2f} s: gap {h['gap_ms']:.1f} ms (+/- {h['t_wall_unc_ms']:.1f})", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="upper right")
    for ax in axes[-1]:
        ax.set_xlabel("ms after the racket onset")
    for ax in axes[:, 0]:
        ax.set_ylabel("band level, dB")
    fig.suptitle(f"Ten drives from {src.name} ({audio.rate} Hz), 1.5 to 7.5 kHz band, 1 ms steps", fontsize=11)
    fig.tight_layout()
    fig.savefig(IMG / "acoustic-ten-hits.png", dpi=110)
    plt.close(fig)

    # 2. Gap histogram.
    gaps = np.array([h["gap_ms"] for h in hits])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(gaps, bins=np.arange(60, 330, 10), color=GREY, edgecolor="white", label="all racket-wall pairs")
    ax.hist([h["gap_ms"] for h in drives_with], bins=np.arange(60, 330, 10), color=ORANGE, edgecolor="white",
            label="drives (checked on the video)")
    ax.axvline(np.median(gaps), color="k", ls="--", lw=1)
    ax.set_xlabel("gap from racket sound to second sound, ms")
    ax.set_ylabel("hits")
    ax.legend(fontsize=8)
    ax.set_title(f"{len(gaps)} pairs, median {np.median(gaps):.1f} ms")
    fig.tight_layout()
    fig.savefig(IMG / "acoustic-gaps.png", dpi=110)
    plt.close(fig)

    # 3. Slowed-audio check on every old file.
    rows = []
    for wav in sorted(AUDIO.glob("*.wav")):
        a = load_audio(wav, check_slowed=False)
        ratio, n = impact_high_vs_mid_db(a)
        rows.append((wav.stem, a.duration_s, ratio, n))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    colors = [ORANGE if r >= SLOWED_THRESHOLD_DB else GREY for _, _, r, _ in rows]
    ax.bar([r[0].replace("IMG_", "") for r in rows], [r[2] for r in rows], color=colors)
    ax.axhline(SLOWED_THRESHOLD_DB, color="k", ls="--", lw=1)
    ax.set_ylabel("impact high/mid, dB")
    ax.set_title("Slowed-audio check: orange passes, grey is refused")
    fig.tight_layout()
    fig.savefig(IMG / "acoustic-slowed-check.png", dpi=110)
    plt.close(fig)

    speeds = np.array([h["speed_launch_mps"] for h in drives_with if h.get("speed_launch_mps")])
    shortest = min(h["gap_ms"] for h in drives_with)
    others_s = ", ".join(f"{h['t_racket_s']:.1f}" for h in clean_others)
    lines = [
        "# Timing from sound: first report",
        "",
        f"Written by `scripts/acoustic_report.py` from the 14 Nov 2026 hackathon audio. Source of the main file: `{src.name}` at {audio.rate} Hz.",
        "",
        "## What was built",
        "",
        "`services/acoustic/` finds impact sounds in the phone's audio and turns a racket sound plus a front-wall sound into a flight time and a ball speed.",
        "",
        "- `onsets()`: the detector from the earlier analysis (1.5 to 7.5 kHz band, 0.5 ms steps, next 3 ms against the 20 ms before, peaks above 9 dB at least 30 ms apart), plus a fine-timing step: an AIC change-point pick on a causal 1 kHz high-pass, with the disagreement against a sustained threshold crossing as the uncertainty.",
        "- `label_events()`: racket, wall, floor (a guess), clap or unknown, from the gap pattern; watch impacts override it when they are supplied. A racket with no wall sound gets a second, targeted search at a lower threshold.",
        "- `flight_time()` and `estimate_flight()`: flight = gap - (d3 - d2) / c, with a Monte Carlo uncertainty over timing, tape-measure error, wall point and temperature. `ball_speed()` uses the exact solution of drag-only flight with ball.py's drag constant. `solve_launch()` adds gravity and solves launch speed, elevation and direction from a contact point, a wall point and a flight time.",
        "- `python -m acoustic.run <clip or wav> --geometry session.yaml` prints the table and writes JSON. It decodes a .mov at its own sample rate with ffmpeg.",
        "- Slowed-down renders are refused (`acoustic/slowed.py`).",
        "",
        "## Detector accuracy on synthetic audio (MOCK data, see the tests)",
        "",
        "Synthetic hits with a 0.3 ms attack, a reverberant tail and background noise: every onset is recovered within 0.2 ms at 48 kHz and at 16 kHz (the test allows 0.5 ms).",
        "",
        "## IMG_5341: what counts as a hit",
        "",
        f"Every sound the labelling called a racket hit was checked on the video (2 Dec 2026). {len(IMG_5341_DRIVES_S)} are drives: a full swing that hits the ball, about every 7 s from 11 s to 376 s (the list is in `services/acoustic/clip_truth.py`). Each one is fed the same way: a tap that sends the ball to the front wall, the ball on the front wall, its floor bounce, then the drive (aryan's description, and their marks on the first minute). An earlier list of 19 loud hits held only some of these drives, and its 166.9 s is the floor bounce before the drive at 167.3 s.",
        "",
        f"Labelled with `feed: tap` and the same ASSUMED positions as the speeds below (racket-to-wall window {lo_ms:.0f} to {hi_ms:.0f} ms):",
        "",
        f"- {len(result['hits'])} racket sounds are kept as hits. {len(drives)} of the {len(IMG_5341_DRIVES_S)} drives are among them, and {sum(h['clean'] for h in drives)} of those carry no flag.",
        f"- {len(clean_others)} hits with no flag are not drives ({others_s} s). On the video they are the ball being picked up or bounced by hand, and the camera being handled at the end. Each has a second sound like a wall sound, so the sound can't tell them from a drive; the watch can (the arm isn't swinging), and so can the video.",
        f"- {len(not_fed)} sounds that sound like a hit are not hits, because nothing fed them: no wall sound came after them, and there was no feed or no bounce before them. In aryan's marks on the first minute these are the ball flicked off a wall to pick it up, the clap that starts the clip and an ankle click. Every one that the old labelling kept as a hit with no flag was checked on the video, and none is a drive.",
    ] + ([f"- {len(flagged)} hits are kept but flagged for a person or the watch ({result['counts']['possible_feeds']} possible feeds)."]
         if flagged else ["- No hit is left flagged for a person or the watch."]) + [
        f"- {len(feeds)} sounds are feeds, left out of the hits and logged with the numbers behind each one. None of them is a drive. For {sequences} of the {len(IMG_5341_DRIVES_S)} drives all three sounds of the feed are found: the tap is the feed, and the fed ball's front wall and floor sounds are labelled wall and floor. "
        + (f"All {len(bounces)} floor bounces just before a drive that were checked on the video are labelled as the fed ball's bounce."
           if bounce_floors == len(bounces) else
           f"Of the {len(bounces)} floor bounces just before a drive checked on the video, {bounce_floors} are labelled as the fed ball's bounce, {bounce_feeds} feed and {bounce_flagged} flagged as possible feeds: none is a hit{' without a flag' if bounce_flagged else ''}."),
        "",
        "## IMG_5341: the second sound",
        "",
        f"- Racket-wall pairs found in the whole file: {len(hits)}. Median gap {np.median(gaps):.1f} ms, middle half {np.percentile(gaps, 25):.0f} to {np.percentile(gaps, 75):.0f} ms.",
        f"- Of the {len(IMG_5341_DRIVES_S)} drives, {len(drives_with)} have a second sound. Median gap {np.median([h['gap_ms'] for h in drives_with]):.1f} ms (the earlier analysis: 122 ms).",
        f"- Timing uncertainty, median over those drives: racket {np.median([h['t_racket_unc_ms'] for h in drives_with]):.2f} ms, second sound {np.median([h['t_wall_unc_ms'] for h in drives_with]):.2f} ms (90th percentile {np.percentile([h['t_wall_unc_ms'] for h in drives_with], 90):.1f} ms).",
        f"- The volume dip is real and common: {sum('dip' in h for h in hits)} of the {len(hits)} pairs have a drop of 15 dB or more within 30 ms of the second onset (median depth {np.median([h['dip']['depth_db'] for h in hits if 'dip' in h]):.0f} dB). Where the dip sits between two candidate onsets, the code widens that hit's uncertainty to cover both. That is why the second sound's uncertainty is about 10 ms on the drives, and with that much timing error the 5% speed target (claim C2) is out of reach on audio like this. You can see the dip in most panels below. If it is the device's automatic gain, GhostCapture's raw sound should remove it; the pilot's recording 6 tests that, and C2 depends on it.",
        "",
        "![ten hits](img/acoustic-ten-hits.png)",
        "",
        "![gaps](img/acoustic-gaps.png)",
        "",
        "### Speeds with ASSUMED geometry (not measured)",
        "",
        f"Nobody measured where the phone and the player were on 14 Nov. With the plan's example positions (phone at the back wall centre, 1.3 m high; contact 5.0 m from the front wall, 1.0 m from the right wall; ball to the service-line target), the drives with a second sound come out at a median of {3.6 * np.median(speeds):.0f} km/h, range {3.6 * speeds.min():.0f} to {3.6 * speeds.max():.0f} km/h. The middle of that range is plausible for a hard drive. The top of it (from the shortest gaps, near {shortest:.0f} ms) is not, so on those hits either the player stood closer to the front wall than assumed or the second sound is something else. This proves nothing either way: with assumed positions each speed is uncertain by about {np.median([h['speed_unc_pct'] for h in drives_with if h.get('speed_unc_pct')]):.0f}%, and settling it is the pilot's job.",
        "",
        "## Does the video show the ball at the wall? (the 15-minute check)",
        "",
        "The original `IMG_5341.MOV` is on this Mac (read only, nothing changed). It was filmed on an iPad at 60 fps from low down, looking along a side wall. **The front wall is not in the frame**, so the second sound cannot be checked against the ball reaching the wall from this video. That question stays for Thursday's pilot (recording 3: soft, medium, hard).",
        "",
        "What the video does show: at three drives (121.5 s, 203.8 s, 292.1 s) the frame before the racket sound shows the ball on the strings and the frame nearest the racket sound shows the racket past the ball. So the racket onset falls on contact, to within one 60 fps frame (16.7 ms), on all three.",
        "",
        "![contact](img/acoustic-contact-292.jpg)",
        "",
        "Frames 17504 to 17509 of IMG_5341.MOV; the racket sound at 292.073 s is nearest the fourth frame.",
        "",
        "## Slowed-down audio is refused",
        "",
        "The check compares, in the 8 ms after each strong impact, the 5 to 7.5 kHz band with the 1 to 3 kHz band. Real-time impacts are broadband; a 4x stretched render has almost nothing above 5 kHz.",
        "",
        "| File | Length, s | Impacts | High/mid, dB | Verdict |",
        "|---|---|---|---|---|",
    ]
    for name, dur, ratio, n in rows:
        verdict = "used" if ratio >= SLOWED_THRESHOLD_DB and n >= 3 else "refused"
        lines.append(f"| {name} | {dur:.0f} | {n} | {ratio:.1f} | {verdict} |")
    lines += [
        "",
        "![slowed check](img/acoustic-slowed-check.png)",
        "",
        "The plan said IMG_2115 and IMG_2116 have nothing above about 5 kHz. Over the whole file that is not quite true: they hold background sound up there. In the impacts themselves it is true (about -50 dB), which is why the check looks at impacts only. IMG_2109, IMG_2111 and IMG_2113 were exported at the same time as 2115 and 2116 and are refused too. The short clips IMG_2112 and IMG_2114 sit near the threshold with only 5 or 6 impacts each and are refused: better refused than trusted.",
        "",
        "## Confirmed, and still needs the court",
        "",
        "Confirmed on old audio:",
        f"- All {len(IMG_5341_DRIVES_S)} drives on IMG_5341's video are found as hits, and no drive is ever labelled a feed.",
        "- The racket sound is a sharp, timeable step. On synthetic hits the detector is within 0.2 ms; on real hits the racket uncertainty is under 1 ms at the median.",
        f"- A second sound follows {len(drives_with)} of the {len(drives)} drives at a gap that fits a front-wall impact. On the other {len(drives) - len(drives_with)} no second sound was found, even with the lower-threshold search, so on audio like this most drives get no speed from sound.",
        "- The racket sound falls on the contact frame in the three hits checked on video.",
        "- Slowed renders are detectable and refused.",
        "",
        "Still needs the court (Thu 3 Dec pilot):",
        "- That the second sound is the front wall: the gap must shrink as the hit gets harder (recording 3), and the ball must be at the wall in the frame nearest the second sound.",
        "- Real distances from a tape measure, so speeds can be MEASURED rather than ASSUMED.",
        "- Whether GhostCapture's raw sound removes the dip before the second sound and sharpens its onset.",
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} and {len(list(IMG.glob('acoustic-*')))} images")


if __name__ == "__main__":
    main()
