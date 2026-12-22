"""Turn the checker's free-text body parts and stroke names into a small fixed vocabulary. Owner: aryan."""

from __future__ import annotations

import re

# The group whose word comes first in the text wins ("hips and shoulders" is hips), except that a part of the player
# named anywhere wins over the implement and over words for the whole body ("weight on front foot" is feet).
BODY_WORDS: dict[str, str] = {
    "head": r"heads?|eyes?|gaze|chin|neck|face|vision",
    "shoulders": r"shoulders?|scapulas?|shoulder blades?",
    "trunk": r"torsos?|trunk|chest|core|spine|upper body|ribs?|rib ?cage|abs|abdomen|abdominals|lats?|sternum|"
             r"lower back|upper back|mid back",
    "hips": r"hips?|pelvis|glutes?|waist|buttocks?|bum|butt|backside",
    "arms": r"arms?|elbows?|forearms?|triceps?|biceps?|armpits?|upper arm",
    "hands": r"hands?|wrists?|fingers?|fists?|knuckles?|palms?|thumbs?|grip|gloves?",
    "legs": r"legs?|knees?|thighs?|quads?|calf|calves|hamstrings?|shins?|lower body",
    "feet": r"foot|feet|heels?|toes?|ankles?|stance|footwork|steps?",
    "implement": r"rackets?|racquets?|clubs?|club ?heads?|club ?face|bats?|bat ?face|shaft|blade",
    "whole": r"body|whole body|full body|balance|weight|posture|center of (?:gravity|mass)|bodyweight",
}
BODY_GROUPS = tuple(BODY_WORDS)
# The joints that carry each group in a skeleton. The implement has none, so the hands that hold it stand in.
PART_JOINTS: dict[str, tuple[int, ...]] = {
    "head": (0, 7, 8), "shoulders": (11, 12), "trunk": (11, 12, 23, 24), "hips": (23, 24), "arms": (13, 14),
    "hands": (15, 16, 19, 20), "legs": (25, 26), "feet": (27, 28, 29, 30, 31, 32), "implement": (15, 16, 19, 20),
    "whole": (0, 11, 12, 23, 24, 25, 26, 27, 28),
}
_BODY = {g: re.compile(rf"\b(?:{w})\b") for g, w in BODY_WORDS.items()}
# "racket head" and "club face" are the implement, not the head or face of the player
_IMPLEMENT_END = re.compile(r"\b(?:racket|racquet|club|bat) ?(?:head|face)\b")
_BARE_BACK = re.compile(r"\bback\b")

# First match wins, so the more specific names come first.
STROKES: tuple[tuple[str, str], ...] = (
    ("putt", r"putt"), ("chip_pitch", r"chip|pitch shot|pitching wedge|wedge|bunker|flop|short game"),
    ("bowling", r"bowl|yorker|bouncer|spin|googly|seam"), ("pitching", r"pitch|fastball|curveball|throw"),
    ("serve", r"serv"), ("smash", r"smash|overhead"), ("volley", r"volley"), ("return", r"return"),
    ("drop", r"drop|dink"), ("clear_lob", r"clear|lob"), ("net", r"\bnet\b"), ("boast", r"boast"),
    ("jab", r"\bjab"), ("cross", r"cross|straight (?:right|left|punch)"), ("hook", r"\bhook"),
    ("uppercut", r"uppercut"), ("defence", r"defen[cs]e|guard|slip|block|parry|roll|bob|head movement"),
    ("backhand", r"backhand"), ("forehand", r"forehand"), ("sweep", r"sweep"), ("cut", r"\bcut\b|late cut"),
    ("pull", r"\bpull\b"), ("drive", r"drive\b|driver"), ("iron", r"iron"),
    ("footwork", r"footwork|movement|split step|stance"), ("combination", r"combin|combo"),
    ("swing", r"swing|hitting|batting|\bbat\b|punch"),
)
_STROKES = tuple((name, re.compile(p)) for name, p in STROKES)


def body_group(text: str | None) -> str | None:
    """One of BODY_GROUPS, or None when nothing in the text names a body part."""
    s = re.sub(r"[^a-z ]+", " ", str(text or "").lower())
    s = _IMPLEMENT_END.sub("racket", s)
    found = [(m.start(), g) for g, rx in _BODY.items() if (m := rx.search(s))]
    if found:
        rank = {"implement": 1, "whole": 2}
        return min(found, key=lambda f: (rank.get(f[1], 0), f[0]))[1]
    return "trunk" if _BARE_BACK.search(s) else None


def stroke_family(text: str | None) -> str:
    s = str(text or "").lower()
    return next((name for name, rx in _STROKES if rx.search(s)), "other")


def front_hand(stroke: str | None) -> bool:
    """In boxing: is this punch thrown with the front hand? Jabs are, and hooks unless the text says otherwise."""
    s = str(stroke or "").lower()
    if re.search(r"cross|right|rear|back ?hand|one-two|defen[cs]e|parry|block|combination|slip", s):
        return False
    return bool(re.search(r"jab|lead|left|hook", s))
