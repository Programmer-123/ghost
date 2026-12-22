"""Target zones for the serve: the file, the refusals, the words, the check command, and the web page agreeing with
this package. Owner: aryan.

The zones here are made-up settings for the tests, not results."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from serve import court as ct
from serve import labelpage as lp
from serve import targets as tg
from serve.cli import main
from serve.errors import BadInputError

WEB = Path(__file__).resolve().parents[3] / "app" / "ghost" / "target"

# The snippet app/ghost/target/serve-target.test.ts checks serveYaml writes (keep the two copies the same).
SNIPPET = (
    "targets:\n"
    "  wide:\n    side: deuce\n    from_centre_m: 3.60\n    from_net_m: 5.40\n    half_width_m: 0.50\n"
    "    half_depth_m: 0.75\n"
    "  T:\n    side: deuce\n    from_centre_m: 0.50\n    from_net_m: 5.40\n    half_width_m: 0.30\n"
    "    half_depth_m: 0.50\n"
)
# The words serve-target.test.ts checks serveWords says for the same zones.
WIDE_WORDS = ("3.60 m from the centre line, 5.40 m beyond the net (1.00 m short of the service line), deuce box; the "
              "zone reaches 0.50 m either side and 0.75 m nearer the net and deeper (Ghost's standard zone)")
CUT_WORDS = ("0.10 m from the centre line, 6.00 m beyond the net (0.40 m short of the service line), ad box; the zone "
             "reaches 0.30 m either side and 0.50 m nearer the net and deeper, cut off at the centre line and the "
             "service line")


def _raw(text: str) -> object:
    import yaml

    return yaml.safe_load(text)


def test_the_web_snippet_parses_and_reads_the_same_words():
    zones = tg.plan(_raw("session: day1\n" + SNIPPET))
    assert list(zones) == ["wide", "T"]
    w, t = zones["wide"], zones["T"]
    assert (w.side, w.from_centre_m, w.from_net_m, w.half_width_m, w.half_depth_m) == ("deuce", 3.6, 5.4, 0.5, 0.75)
    assert w.standard and not t.standard and (t.half_width_m, t.half_depth_m) == tg.TIGHT_HALF_M
    assert w.words() == WIDE_WORDS
    cut = tg.Zone("T", "ad", 0.1, 6.0, 0.3, 0.5)
    assert cut.words() == CUT_WORDS
    assert cut.depth_hi == ct.SERVICE_FROM_NET_M and cut.side_lo == -ct.CENTRE_LINE_HALF_M
    assert "on the service line" in tg.Zone("wide", "deuce", 3.6, 6.4).place_words()
    # the defaults: a zone with only its middle is Ghost's standard zone
    z = tg.plan({"targets": {"Body": {"side": "Deuce", "from_centre_m": 2, "from_net_m": 5}}})["body"]
    assert z.standard and z.side == "deuce" and z.spot() == (2.0, 5.0)


@pytest.mark.parametrize("targets, says", [
    ({"lob": {"side": "deuce", "from_centre_m": 1, "from_net_m": 5}}, "not a target you call"),
    ({"wide": {"side": "deuce", "from_centre_m": 1}}, "from_net_m is missing"),
    ({"wide": {"side": "middle", "from_centre_m": 1, "from_net_m": 5}}, "side must be deuce or ad"),
    ({"wide": {"side": "deuce", "from_centre_m": 4.2, "from_net_m": 5}}, "outside the box"),
    ({"wide": {"side": "deuce", "from_centre_m": 1, "from_net_m": 6.5}}, "at most 6.4"),
    ({"wide": {"side": "deuce", "from_centre_m": 1, "from_net_m": 0}}, "must be above 0"),
    ({"wide": {"side": "deuce", "from_centre_m": 1, "from_net_m": 5, "half_width_m": 0}}, "half_width_m"),
    ({"wide": {"side": "deuce", "from_centre_m": True, "from_net_m": 5}}, "must be a number"),
    ({"wide": {"side": "deuce", "from_centre_m": 1, "from_net_m": 5, "height_m": 2}}, "unknown key"),
    ({"wide": {"side": "deuce", "from_centre_m": 1, "from_net_m": 5},
      "WIDE": {"side": "deuce", "from_centre_m": 1, "from_net_m": 5}}, "given twice"),
    ({}, "no targets: map"),
])
def test_a_wrong_zone_is_refused_in_plain_words(targets, says):
    with pytest.raises(tg.TargetsError, match=says):
        tg.plan({"targets": targets})
    assert issubclass(tg.TargetsError, BadInputError)


def test_one_side_a_session_and_the_table_round_trip():
    zones = tg.plan(_raw(SNIPPET))
    tg.check_side(zones, "deuce")
    with pytest.raises(tg.TargetsError):
        tg.check_side(zones, "ad")
    table = {"assumed": {"target_zones": tg.to_json(zones)}}
    assert tg.from_table(table) == zones
    assert tg.from_table({"assumed": {}}) == {}


def test_check_lines_say_each_block_and_what_is_missing():
    zones = tg.plan(_raw(SNIPPET))
    lines = tg.check_lines(zones, "ad", {"wide": 12, "T": 0, "body": 5, "": 2})
    assert lines[0] == f"Block wide (12 serves called wide): {WIDE_WORDS}. Not this session's box: it serves from " \
                       "the ad side."
    assert "Block body (5 serves called body): no zone, so serves you call body are not judged" in lines[2]
    assert lines[-1] == "2 serves have no target called: they are not judged."


def test_the_check_command(tmp_path, capsys):
    f = tmp_path / "session.yaml"
    f.write_text("session: day1\n" + SNIPPET, encoding="utf-8")
    assert main(["targets", str(f)]) == 0
    out = capsys.readouterr().out
    assert "(ASSUMED: zones you set, not measured)" in out and f"Block wide: {WIDE_WORDS}." in out
    f.write_text("mock: true\n" + SNIPPET, encoding="utf-8")
    assert main(["targets", str(f)]) == 0
    assert "(ASSUMED (MOCK): made-up zones, not measured)" in capsys.readouterr().out
    bad = tmp_path / "bad.yaml"
    bad.write_text("targets:\n  lob: {side: deuce, from_centre_m: 1, from_net_m: 5}\n", encoding="utf-8")
    assert main(["targets", str(bad)]) == 2
    j = tmp_path / "s.json"
    j.write_text(json.dumps(_raw(SNIPPET)), encoding="utf-8")
    assert main(["targets", str(j)]) == 0
    assert main(["targets", str(tmp_path / "missing.yaml")]) == 2


def test_the_web_page_uses_this_packages_court_and_keys():
    ts = (WEB / "serve-target.ts").read_text(encoding="utf-8")
    box = re.search(r"BOX = \{ width_m: ([\d.]+), service_from_net_m: ([\d.]+), centre_line_half_m: ([\d.]+) \}", ts)
    assert box and tuple(map(float, box.groups())) == (ct.BOX_WIDTH_M, ct.SERVICE_FROM_NET_M, ct.CENTRE_LINE_HALF_M)
    for name, half in (("STANDARD_ZONE", tg.STANDARD_HALF_M), ("TIGHT_ZONE", tg.TIGHT_HALF_M)):
        m = re.search(name + r" = \{ half_width_m: ([\d.]+), half_depth_m: ([\d.]+) \}", ts)
        assert m and tuple(map(float, m.groups())) == half, name
    presets = re.findall(r'\{ id: "(\w+)", title: "\w+", key: "(\w)", from_centre_m: ([\d.]+), from_net_m: ([\d.]+) \}',
                         ts)
    assert sorted(p[0] for p in presets) == sorted(ct.TARGETS)
    for call, key, x, y in presets:
        spot = ct.TARGET_BOX[call]
        assert abs(float(x) - spot[0]) <= 0.02 and abs(float(y) - spot[1]) < 1e-9, call
        # the label page tags a serve with the same key
        assert f"{key}:['target','{call}']" in lp.PAGE, call
