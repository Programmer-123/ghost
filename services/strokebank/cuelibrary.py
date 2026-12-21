"""Cue library: turn thousands of judged YouTube cues into a short set of cards per sport and stroke.

Each card is one fault and its fix as coaches say it, with when it applies (scope, shot, conditions), which
levels it is aimed at, and how many separate coaches (channels) and clips back it. Claude groups and words the
cards from the cue text only (no images, no numbers); the support counts are computed here from the member ids,
never taken from Claude.

The Opus spot check agreed with Sonnet on "usable" only 79% of the time, so a card is a candidate for the
coaching model and for a human coach to read, never a line to quote to a player as fact. Every card carries
PROVENANCE (derived from YouTube; may train the coaching model; no media shown).

    python -m strokebank.cuelibrary build [--backend cli|api] [--model ...] [--min-support 2]
        -> cuelibrary.json + CUELIBRARY.md under data/processed/strokebank/youtube_poc/
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from strokebank.cuejudge import OUT as JUDGED
from strokebank.youtube import LABEL, PROVENANCE, WORK, _read_jsonl

SCHEMA = "cue-card-v1"
CHUNK = 120
CARD_LABEL = "FROM YOUTUBE COACHES, GROUPED BY CLAUDE, NOT CHECKED BY A PERSON: a candidate, not advice to quote"


class Card(BaseModel):
    fault: str = Field(description="The fault, in at most 10 words")
    fix: str = Field(description="One plain imperative cue that most of the members agree on, at most 14 words, no numbers")
    scope: Literal["shot_specific", "stroke_general", "sport_general"]
    applies_to: str = Field(description="The shot or situation it is for; the stroke name if stroke_general")
    conditions: str = Field(description="When it holds, at most 12 words, or ''")
    levels: list[Literal["beginner", "intermediate", "advanced", "any"]]
    phase: str
    body_part: str
    members: list[int] = Field(description="Ids of the cues in this card")
    disagreement: str = Field(description="If some members say the opposite or a different fix, say so in at most 15 "
                                          "words, else ''")


class Cards(BaseModel):
    cards: list[Card]


PROMPT = """You build a coaching cue library from cues said by many YouTube coaches about one sport and stroke.
Group cues that correct the same fault in the same situation into one card. Never merge cues whose scope or
applies_to differ in a way that matters (for example a cue for the cut shot must not become general batting advice).
Keep shot-specific cues shot-specific. Do not add technique nobody said. No numbers. Every cue id must appear in
exactly one card; a cue that fits nowhere gets its own card."""


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower().strip())


def groups(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    g: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        g[(r["sport"], norm(r["stroke"]) or "unknown")].append(r)
    return dict(g)


def _chunk_text(sport: str, stroke: str, rows: list[dict]) -> str:
    lines = [f"Sport: {sport}. Stroke: {stroke}. Cues (id | cue | fault | scope | applies_to | conditions | level | "
             "phase | body part):"]
    for i, r in enumerate(rows):
        lines.append(f"{i} | {r['cue']} | {r['fault']} | {r['scope']} | {r['applies_to']} | {r['conditions']} | "
                     f"{r['level_hint']} | {r['phase']} | {r['body_part']}")
    return "\n".join(lines)


def _ask(text: str, backend: str, model: str) -> Cards:
    if backend == "cli":
        from strokebank.cuejudge import cli_text

        schema = json.dumps(Cards.model_json_schema())
        out = cli_text(PROMPT + "\n\nAnswer with ONLY JSON matching this schema:\n" + schema + "\n\n" + text, model)
        a, b = out.find("{"), out.rfind("}")
        return Cards.model_validate_json(out[a:b + 1])
    from strokebank.cuejudge import _client

    resp = _client().beta.messages.parse(model=model, max_tokens=16000, system=PROMPT,
                                         messages=[{"role": "user", "content": text}], output_format=Cards,
                                         output_config={"effort": "medium"})
    return resp.parsed_output


def support(members: list[dict]) -> dict:
    return {"clips": len(members), "coaches": len({m.get("channel") or m["video"] for m in members}),
            "videos": len({m["video"] for m in members}),
            "shows_fix": sum(m["frames_show"] in ("fix", "both_side_by_side") for m in members)}


def build(backend: str, model: str, min_support: int) -> int:
    labels = {}
    from strokebank.cuejudge import key_of

    for lab in _read_jsonl(WORK / "labels.jsonl"):
        labels[key_of(lab)] = lab
    rows = []
    for j in _read_jsonl(JUDGED):
        lab = labels.get(j["key"])
        if j.get("usable") and "scope" in j and lab:
            rows.append({**j, "video": lab["video"], "channel": lab.get("channel", "")})
    cards = []
    for (sport, stroke), rs in sorted(groups(rows).items(), key=lambda x: -len(x[1])):
        for c0 in range(0, len(rs), CHUNK):
            chunk = rs[c0:c0 + CHUNK]
            try:
                got = _ask(_chunk_text(sport, stroke, chunk), backend, model)
            except Exception as exc:  # one bad group must not stop the build
                print(f"  {sport}/{stroke}: {exc}", file=sys.stderr)
                continue
            for c in got.cards:
                mem = [chunk[i] for i in sorted(set(c.members)) if 0 <= i < len(chunk)]
                if not mem:
                    continue
                sup = support(mem)
                cards.append({"schema": SCHEMA, "label": CARD_LABEL, "data_label": LABEL, **PROVENANCE,
                              "sport": sport, "stroke": stroke, **c.model_dump(exclude={"members"}),
                              "support": sup, "member_keys": [m["key"] for m in mem]})
        print(f"{sport}/{stroke}: {len(rs)} cues -> {sum(1 for c in cards if c['stroke'] == stroke and c['sport'] == sport)} cards",
              flush=True)
    kept = [c for c in cards if c["support"]["coaches"] >= min_support]
    (WORK / "cuelibrary.json").write_text(json.dumps({"label": CARD_LABEL, **PROVENANCE, "cards": kept,
                                                      "dropped_low_support": len(cards) - len(kept)}, indent=1))
    (WORK / "CUELIBRARY.md").write_text(markdown(kept))
    print(f"{len(kept)} cards backed by >= {min_support} coaches ({len(cards) - len(kept)} dropped)")
    return 0


def markdown(cards: list[dict]) -> str:
    out = ["# Ghost cue library (from YouTube coaches)", "", f"> {CARD_LABEL}", ""]
    by: dict[str, list[dict]] = defaultdict(list)
    for c in cards:
        by[c["sport"]].append(c)
    for sport in sorted(by):
        out += [f"## {sport}", ""]
        for c in sorted(by[sport], key=lambda c: (c["stroke"], -c["support"]["coaches"])):
            when = c["applies_to"] + (f"; {c['conditions']}" if c["conditions"] else "")
            out.append(f"- **{c['stroke']}**: {c['fault']} -> *{c['fix']}* ({c['scope'].replace('_', ' ')}: {when}; "
                       f"{c['support']['coaches']} coaches, {c['support']['clips']} clips"
                       + (f"; disagreement: {c['disagreement']}" if c["disagreement"] else "") + ")")
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.cuelibrary")
    ap.add_argument("step", choices=("build",))
    ap.add_argument("--backend", choices=("cli", "api"), default="cli")
    ap.add_argument("--model", help="default: 'opus' (latest Opus on the plan) for cli, claude-opus-5-5 for api")
    ap.add_argument("--min-support", type=int, default=2)
    a = ap.parse_args(argv)
    model = a.model or ("opus" if a.backend == "cli" else "claude-opus-5-5")
    return build(a.backend, model, a.min_support)


if __name__ == "__main__":
    raise SystemExit(main())
