"""The pace guide: harder is lower, deeper is higher, and the page's table is the one this code writes. Owner: aryan."""

import json

from targetmode import pace


def test_the_pages_table_is_up_to_date():
    assert json.loads(pace.WEB_TABLE.read_text()) == json.loads(pace.as_json(pace.table()))


def test_harder_is_lower_and_deeper_is_higher():
    heights = json.loads(pace.WEB_TABLE.read_text())["heights_m"]
    for shot, by_pace in heights.items():
        for easy, medium, hard in zip(by_pace["easy"], by_pace["medium"], by_pace["hard"]):
            known = [h for h in (easy, medium, hard) if h is not None]
            assert known == sorted(known, reverse=True), shot
        for row in by_pace.values():
            known = [h for h in row if h is not None]
            assert known == sorted(known), shot
