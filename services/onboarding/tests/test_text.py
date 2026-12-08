"""Printed lines stay within 120 characters and keep every word. Owner: aryan."""

from __future__ import annotations

from onboarding.text import fit, wrap


def test_wrap_keeps_every_word_and_the_width():
    text = "  " + " ".join(f"word{i}" for i in range(80))
    lines = wrap(text, indent=4, width=50)
    assert all(len(ln) <= 50 for ln in lines) and len(lines) > 1
    assert " ".join(" ".join(lines).split()) == " ".join(text.split())
    assert lines[0].startswith("  word0") and lines[1].startswith("      ")


def test_a_short_line_is_left_alone_and_fit_wraps_each_line():
    assert wrap("short line") == ["short line"]
    assert fit(["a " * 100, "b"], width=40)[-1] == "b"
