"""session.yaml distances become court coordinates."""

from __future__ import annotations

import pytest

from acoustic.geometry import geometry_from_dict, load_geometry, sound_speed

BASE = {
    "phone": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 3.2, "height_m": 1.3},
    "hitting_spot": {"from_front_wall_m": 5.0, "from_forehand_wall_m": 1.0},
}


def test_right_hander_forehand_wall_is_the_right_wall():
    g = geometry_from_dict({"hand": "right", **BASE})
    assert g.contact.tolist() == pytest.approx([5.4, 0.6, 5.0])
    assert g.target.tolist() == pytest.approx([5.6, 1.78, 0.0])
    assert g.forehand_x(5.6) == pytest.approx(0.8)


def test_left_hander_mirrors():
    g = geometry_from_dict({"hand": "left", **BASE})
    assert g.contact[0] == pytest.approx(1.0)
    assert g.target[0] == pytest.approx(0.8)


def test_missing_field_is_named():
    with pytest.raises(ValueError, match="phone.height_m"):
        geometry_from_dict({"phone": {"from_front_wall_m": 9, "from_forehand_wall_m": 3}, "hitting_spot": BASE["hitting_spot"]})


def test_sound_speed():
    assert sound_speed(None) == 343.0
    assert sound_speed(20.0) == pytest.approx(343.2, abs=0.2)
    assert sound_speed(10.0) == pytest.approx(337.3, abs=0.2)


def test_load_yaml(tmp_path):
    p = tmp_path / "session.yaml"
    p.write_text(
        "session: test\nhand: right\ntemperature_c: 12\nphone: {from_front_wall_m: 9.5, from_forehand_wall_m: 3.2, height_m: 1.3}\n"
        "hitting_spot: {from_front_wall_m: 5.0, from_forehand_wall_m: 1.0}\ncross: {from_forehand_wall_m: 1.5, height_m: 1.0}\n"
    )
    g = load_geometry(p)
    assert g.session == "test" and g.temperature_c == 12.0
    assert g.cross.tolist() == pytest.approx([4.9, 1.0, 0.0])
