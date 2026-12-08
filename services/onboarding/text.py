"""Printed lines at most 120 characters wide, broken at spaces. Owner: aryan."""

from __future__ import annotations

WIDTH = 120


def wrap(text: str, indent: int = 4, width: int = WIDTH) -> list[str]:
    """Break one line into lines of at most `width` characters at spaces; later lines are indented by `indent`
    spaces plus the line's own leading spaces. A single word longer than the width is left whole."""
    lead = len(text) - len(text.lstrip(" "))
    out, line = [], ""
    for word in text.lstrip(" ").split(" "):
        start = " " * lead if not out else " " * (lead + indent)
        candidate = (start + word) if not line else f"{line} {word}"
        if len(candidate) <= width or not line:
            line = candidate
        else:
            out.append(line)
            line = " " * (lead + indent) + word
    out.append(line)
    return out


def fit(lines: list[str], indent: int = 4, width: int = WIDTH) -> list[str]:
    """Every line wrapped to `width`."""
    return [part for ln in lines for part in wrap(ln, indent, width)]


__all__ = ["WIDTH", "fit", "wrap"]
