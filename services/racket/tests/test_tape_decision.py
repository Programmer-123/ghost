"""The Saturday tape decision that racket.observe prints: no tape on counted hits. Owner: aryan."""

from __future__ import annotations

from racket import labelpage, observe
from racket.model import tape_cost

SETS = ("1 back camera", "2 back camera + watch", "4 back + second camera")


def _rows(open_tape: float, open_none: float) -> list[dict]:
    """MOCK Table B rows: the camera + watch face_open sd with and without tape, the rest fixed."""
    rows = []
    for name in SETS:
        for markers, sd_open in (("tape, 1 px", open_tape), ("none, 3 px", open_none)):
            rows.append({"sensors": name, "markers": markers, "sd_face_open_deg": sd_open, "sd_face_side_deg": 1.5,
                         "sd_contact_u_mm": 5.0, "sd_contact_v_mm": 4.0})
    return rows


def test_tape_is_never_advised_on_counted_hits_and_only_as_2cm_squares_on_a_separate_block():
    d = observe.decision(_rows(1.2, 2.0), tape_cost(side_m=observe.SQUARE_M))
    assert d["counted_hits"] == "no tape" and d["advice"] == "tape on a separate non-counted block only"
    text = "\n".join(observe.decision_text(d))
    assert "NO TAPE ON COUNTED HITS" in text and "separate, non-counted block" in text
    assert "three 2 cm squares" in text and "never bands" in text
    assert "only ever checked on footage without tape" in text and "could cause" in text
    assert "look like a second ball" not in text
    for gone in ("PUT TAPE ON", "1 px or better", "1 cm", "Better still", "wrap each piece"):
        assert gone not in text, gone
    assert chr(0x2014) not in text  # no em-dashes


def test_falsifier_and_break_even_are_about_2px():
    d = observe.decision(_rows(1.2, 2.0), tape_cost(side_m=observe.SQUARE_M))
    text = "\n".join(observe.decision_text(d))
    assert d["assumed"]["break_even_bare_px"] == labelpage.BREAK_EVEN_PX == 2.0
    assert "agree to about 2 px or better" in text and "Break-even is about 2 px" in text


def test_the_other_assumptions_are_stated():
    d = observe.decision(_rows(1.2, 2.0), tape_cost(side_m=observe.SQUARE_M))
    text = "\n".join(observe.decision_text(d))
    assert "0.15 of the streak" in text and "0.29 (bare frame)" in text
    assert "fixed 10% chance" in text and "3 tape points against 6 bare-frame points" in text


def test_no_tape_at_all_when_it_does_not_pay():
    d = observe.decision(_rows(1.9, 2.0), tape_cost(side_m=observe.SQUARE_M))
    text = "\n".join(observe.decision_text(d))
    assert d["advice"] == "no tape" and "Not worth it on a separate block either" in text
    assert "Optional" not in text and "NO TAPE ON COUNTED HITS" in text
