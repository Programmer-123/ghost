"""The pages: label banner, escaping, the fold, and the guards that refuse a banned word. Owner: aryan."""

from __future__ import annotations

import pytest

from combine import board as bd
from combine import page
from combine.guards import GuardError
from combine.tests.conftest import make_run


def _board(drills, did: str, label: str = "MOCK", players: int = 12):
    d = drills[did]
    runs = [make_run(d, f"P{i:02d}", 1, value=1.0 + 0.1 * i, label=label) for i in range(players)]
    owners = {r["player"] for r in runs}
    return runs, owners, bd.build(runs, drills, {}, owners=owners, drill_ids=[did], allow_untested=True)


def test_mock_pages_say_so_in_large_letters_and_measured_pages_do_not(drills):
    _, _, b = _board(drills, "squash.drive_box")
    text = page.board_html(b, {"squash.drive_box": "Hit drives into the box."})
    assert text.startswith("<!DOCTYPE html>") and "MOCK: every player and number on this page is made up" in text
    assert "<script" not in text and "http" not in text.replace('http-equiv', '')  # no scripts, no network
    _, _, m = _board(drills, "squash.drive_box", label="MEASURED")
    assert "MOCK: every player" not in page.board_html(m, {})


def test_text_is_escaped_and_long_boards_fold(drills):
    _, _, b = _board(drills, "tennis.serve_box", players=14)
    text = page.board_html(b, {"tennis.serve_box": "<b>serve</b> & aim"})
    assert "&lt;b&gt;serve&lt;/b&gt; &amp; aim" in text
    assert "<details><summary>The other 4 players</summary>" in text
    assert page.TOP == 10


def test_a_banned_word_in_a_sport_section_is_refused(drills):
    _, _, b = _board(drills, "cricket.bowling_spell")
    with pytest.raises(GuardError):
        page.board_html(b, {"cricket.bowling_spell": "Ghost checks your action is legal."})
    page.board_html(b, {"cricket.bowling_spell": "Bowl six overs at the stumps."})


def test_the_card_page_shows_the_player_in_orange_and_refuses_a_bad_note(drills):
    runs, owners, b = _board(drills, "squash.drive_box")
    c = bd.card("P03", runs, drills, b, {}, owners)
    text = page.card_html(c)
    assert '<span class="mono you">P03</span>' in text and page.ORANGE in text
    c["drills"][0]["notes"].append("P03 looks a future pro")
    with pytest.raises(GuardError):
        page.card_html(c)
