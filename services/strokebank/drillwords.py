"""No text on a drill card may read as if the drill came from a video. The coach page's own checks stop on such words.

Code finds them, Claude says those texts again without them, and code checks the answer. The rule is about the word, not
its meaning: "clip the tee" and "a channel between two cones" are stopped as well, and are easily said another way.
"""

from __future__ import annotations

import re
from typing import Callable

from pydantic import BaseModel, Field

from strokebank import cuelibrary as cl
from strokebank.drillread import EXTRAS, SHORT

SOURCE = re.compile(r"\b(video\w*|clip(s|ped|ping)?|channels?|you ?tube|on[- ]?screen|watch[- ]along|footage|tutorials?"
                    r"|(in|from) (this|the|today's) lesson)\b", re.I)
MUST = ("name", "steps", "short", "safety")  # a card is not whole without these; the other texts can be left out
MAY = ("feel", "equipment", *EXTRAS)
CHUNK = 40

PLAIN_SYSTEM = """Each line is one text from a card that describes a practice drill. It has a word that sounds as if the
drill came from a video: video, clip, channel, YouTube, on screen, footage, watch along, tutorial, in this lesson. Say
the same without any of these words, also where they mean something else: "clip the tee" becomes "brush the tee", "a
channel between two cones" a "lane". A player who looks at their own swing can "film yourself" or "use your phone".
Watching others becomes watching a good player live.
Change nothing else: the same meaning, no new number, not longer than it was. If the drill cannot be done without
recordings of other people, answer with an empty text."""


class Plain(BaseModel):
    item: int
    text: str = Field(description="The same text without the word, or '' if that cannot be done")


class Plains(BaseModel):
    items: list[Plain]


def good(new: str, old: str, field: str) -> bool:
    return bool(new.strip()) and not SOURCE.search(new) and len(new) <= (SHORT if field == "short" else len(old) + 20) \
        and set(re.findall(r"\d+", new)) <= set(re.findall(r"\d+", old))


def plain(cards: list[dict], ask: Callable) -> int:
    """Rewords the cards in place and says how many texts it changed. A text that still has such a word is left out if
    the card can do without it; else the card does not go on the coach page."""
    texts = [(c, k, None, c[k]) for c in cards for k in MUST + MAY if SOURCE.search(c[k])]
    texts += [(c, "fixes", i, x) for c in cards for i, x in enumerate(c["fixes"]) if SOURCE.search(x)]

    def one(part: list[tuple]) -> list[str]:
        lines = "\n".join(f"{i} | {c['sport']} | {k} | {old}" for i, (c, k, _, old) in enumerate(part))
        got = {x.item: x.text.strip() for x in reversed(ask(PLAIN_SYSTEM, lines, Plains).items)}
        return [new if good(new := got.get(i, ""), old, k) else "" for i, (_, k, _, old) in enumerate(part)]

    said = [new for part in cl.together(ask, one, cl.chunks(texts, CHUNK)) for new in part] if texts else []
    for (c, k, i, _), new in zip(texts, said):
        if i is not None:
            c["fixes"] = [*c["fixes"][:i], new, *c["fixes"][i + 1:]]
        elif new or k in MAY:
            c[k] = new
            if not new and k in EXTRAS:
                c[f"{k}_channels"] = 0
        else:
            c["page_ok"] = False
    for c in cards:
        c["fixes"] = [x for x in c["fixes"] if x]
        c["dose_said"] = [d for d in c["dose_said"] if not SOURCE.search(d["dose"])]
    return sum(map(bool, said))
