"""The command line's new parts: routing and refusals that need no scoring. Owner: aryan."""

from __future__ import annotations

import pytest

from rallytrack import __main__ as cli


@pytest.mark.parametrize("args", [["validate", "--synthetic", "--phases", "0"],
                                  ["validate", "--synthetic", "--hfov-deg", "70"],
                                  ["validate", "--synthetic", "--surface", "clay"]])
def test_real_only_options_are_refused_with_synthetic(args):
    assert cli.main(args) == 2


def test_real_without_marks_is_still_the_registered_not_run(capsys):
    assert cli.main(["validate", "--real", "--phases", "0,1"]) == 3
    assert "NOT RUN" in capsys.readouterr().out


@pytest.mark.parametrize("cmd", ["click", "marks"])
@pytest.mark.parametrize("by", ["Claude", "auto", "MOCK"])
def test_pages_refuse_a_machine_as_the_clicker(tmp_path, cmd, by):
    clip = tmp_path / "a.mov"
    clip.write_bytes(b"")
    assert cli.main([cmd, str(clip), "--by", by, "--no-open", "--port", "0"]) == 2


def test_pages_need_a_clip(tmp_path):
    assert cli.main(["click", str(tmp_path / "missing.mov"), "--by", "Aryan", "--no-open"]) == 2
    assert cli.main(["marks", str(tmp_path / "notes.txt"), "--by", "Aryan", "--no-open"]) == 2
