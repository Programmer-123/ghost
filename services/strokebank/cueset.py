"""Join cue clips, Claude's judgements and pro strokes into one training set. YouTube-derived: coaching model use
only, no media shown.

    python -m strokebank.cueset build   -> data/processed/strokebank/youtube_poc/cueset.jsonl + cueset_summary.json

frames_show was judged with the caption in view. body_shows is what to train on: the answer Claude gave from the stills
alone (strokebank.blind) where that was clear, else the label. body_shows_weight says how far to trust a row that rests
on the label: the share of that label that proved right wherever the stills were clear.

Rows keep only clips Claude judged usable. The split is by video (a hash of the video id), so no video's clips are
in both train and test. Every row stays commercial_ok false.
"""

from __future__ import annotations

import argparse
import hashlib
import json

from strokebank.youtube import LABEL, PROVENANCE, WORK, _read_jsonl, _write_jsonl
from strokebank.cuejudge import best_judgements, key_of
from strokebank.proclips import PRO_WORK

SCHEMA = "cueset-v1"


def split_of(video: str, test_share: float = 0.15, val_share: float = 0.10) -> str:
    h = int(hashlib.sha1(video.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_share else "val" if h < test_share + val_share else "train"


def label_trust(judged: dict[str, dict], said: dict[str, str]) -> dict[str, float]:
    """fault and fix -> how often that label matched the stills, over the clips where the stills were clear."""
    out = {}
    for label in ("fault", "fix"):
        clear = [said[k] for k in said if said[k] in ("fault", "fix") and k in judged
                 and judged[k]["frames_show"] == label]
        out[label] = round(sum(a == label for a in clear) / len(clear), 2) if clear else 1.0
    return out


def body_shows(j: dict, said: str, trust: dict[str, float]) -> dict:
    label = j["frames_show"]
    if said in ("fault", "fix"):
        return {"stills_say": said, "body_shows": said, "body_shows_weight": 1.0,
                "body_shows_from": "stills_and_label" if said == label else "stills"}
    weight = 0.0 if said == "neither" else trust.get(label)
    return {"stills_say": said, "body_shows": label, "body_shows_weight": weight, "body_shows_from": "label"}


def build() -> int:
    judged = best_judgements()
    said = {r["key"]: r["answer"] for r in _read_jsonl(WORK / "judged_blind.jsonl")}
    trust = label_trust(judged, said)
    rows = []
    for lab in _read_jsonl(WORK / "labels.jsonl"):
        j = judged.get(key_of(lab))
        if not j or not j["usable"]:
            continue
        rows.append({"schema": SCHEMA, "kind": "cue", "split": split_of(lab["video"]), "commercial_ok": False,
                     "label": LABEL, **PROVENANCE, "sport": j["sport"], "stroke": j["stroke"], "body_part": j["body_part"],
                     "phase": j["phase"], "cue": j["cue"], "scope": j["scope"],
                     "applies_to": j["applies_to"], "conditions": j["conditions"], "fault": j["fault"],
                     "frames_show": j["frames_show"], **body_shows(j, said.get(key_of(lab), ""), trust),
                     "on_screen": j["on_screen"], "level_hint": j["level_hint"], "confidence": j["confidence"],
                     "lane": lab.get("lane", "coach"), "judged_by": j["model"], "both_models_agree": j["agreed"],
                     "raw_caption": lab["advice"], "skeleton": lab["skeleton"], "window_s": lab["window_s"],
                     "video": lab["video"], "url": lab["url"]})
    for p in _read_jsonl(PRO_WORK / "labels.jsonl"):
        rows.append({"schema": SCHEMA, "kind": "pro", "split": split_of(p["video"]), "commercial_ok": False,
                     "label": LABEL, **PROVENANCE, "sport": p["sport"], "stroke": p["stroke"], "player": p["player"],
                     "level": "elite", "skeleton": "pro/" + p["skeleton"], "window_s": p["window_s"],
                     "video": p["video"], "url": p["url"]})
    _write_jsonl(WORK / "cueset.jsonl", rows)
    summary: dict = {"label": LABEL, **PROVENANCE, "rows": len(rows), "by": {}}
    for f in ("kind", "sport", "split", "lane", "on_screen", "frames_show", "body_shows", "body_shows_from", "phase",
              "scope"):
        c: dict[str, int] = {}
        for r in rows:
            c[str(r.get(f, "-"))] = c.get(str(r.get(f, "-")), 0) + 1
        summary["by"][f] = c
    (WORK / "cueset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.cueset")
    ap.add_argument("step", choices=("build",))
    ap.parse_args(argv)
    return build()


if __name__ == "__main__":
    raise SystemExit(main())
