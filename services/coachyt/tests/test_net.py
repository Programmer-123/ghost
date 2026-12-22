"""The network and the whole test, end to end, on MOCK clips. Skipped where torch is not installed. Owner: aryan."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from coachyt import features, fixture, net, pack, run  # noqa: E402


def test_velocity_is_the_same_in_both_libraries():
    rng = np.random.default_rng(0)
    x, m = pack.pack_clip({"t": np.arange(120) / 15.0, "world": fixture._clip(rng, "legs", True, 0, 1.0, 120)})
    m[50:55] = False
    a = net.velocity(torch.from_numpy(x[None]), torch.from_numpy(m[None]))[0].numpy()
    assert np.allclose(a, pack.velocity(x, m), atol=1e-4)


def test_augmenting_keeps_masked_frames_empty_and_bodies_whole():
    torch.manual_seed(0)
    x = torch.randn(16, pack.FRAMES, len(pack.JOINTS), 3)
    m = torch.ones(16, pack.FRAMES, dtype=torch.bool)
    m[:, 100:] = False
    y, k = net.augment(x * m[..., None, None], m)
    assert y.shape == x.shape and (y[~k] == 0).all() and torch.isfinite(y).all() and k.any(1).all()


def test_an_empty_clip_gives_an_answer_not_a_nan():
    cfg = net.Config(width=16, layers=1, heads=2)
    model = net.CoachNet(cfg, run.SIZES, 4).eval()
    ctx = {k: torch.zeros(2, dtype=torch.long) for k in ("sport", "family", "body", "phase")}
    ctx |= {"words": torch.zeros(2, 4), "log_body": torch.zeros(2, run.SIZES["body"]),
            "log_phase": torch.zeros(2, run.SIZES["phase"])}
    out = model(torch.zeros(2, pack.FRAMES, len(pack.JOINTS), 3), torch.zeros(2, pack.FRAMES, dtype=torch.bool), ctx)
    assert all(torch.isfinite(v).all() for v in out.values())


def test_the_network_learns_a_planted_fault():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 160)
    parts, t = list(fixture.PARTS), np.arange(100) / 15.0
    clips = [pack.pack_clip({"t": t, "world": fixture._clip(rng, parts[i % 7], bool(v), 0, 1.0, 100)})
             for i, v in enumerate(y)]
    x, m = np.stack([c[0] for c in clips]), np.stack([c[1] for c in clips])
    z = np.zeros(160, int)
    d = {"x": features.busy_right(x, m), "mask": m, "sport": z, "family": z, "body": z, "phase": z, "fault": y,
         "words": np.zeros((160, 2), np.float32), "w": np.ones(160, np.float32),
         "log_body": np.zeros((160, run.SIZES["body"])), "log_phase": np.zeros((160, run.SIZES["phase"]))}
    cfg = net.Config(width=32, layers=1, heads=2, epochs=8, batch=16, lr=3e-3, drop=0.1)
    i = np.arange(160)
    _, test, _ = net.train(d, i[:110], i[110:130], i[130:], run.SIZES, None, cfg, torch.device("cpu"), 0, log=str)
    assert (test["fault"].argmax(1) == y[130:]).mean() > 0.85


def test_the_whole_test_runs_and_its_results_name_nobody(mock_root, tmp_path):
    run.pack_all(mock_root, tmp_path, log=str)
    cfg = net.Config(width=16, layers=1, heads=2, epochs=1, practice_epochs=1, copies=1, batch=32)
    out = run.test(mock_root, tmp_path, cfg, "cpu", k=2, rounds=20, times=30, log=str)
    assert out["report_only"] and out["derived_from"] == "youtube_poc" and out["scores"]["fault"]["auc"] > 0.9
    assert out["verdict"]["Y4"] is None
    again = run.rescore(mock_root, tmp_path, times=30)
    assert again["scores"] == json.loads(json.dumps(out["scores"]))
    pairs = out["scores"]["fault_same_video"]
    assert pairs["videos"] >= 20 and pairs["models"]["linear"]["right"] > 0.9 and pairs["pairs"] >= pairs["videos"]
    text = (tmp_path / "results.json").read_text()
    assert json.loads(text)["verdict"] == out["verdict"]
    for secret in ("mock0", "Mock coach", "mock coach", "made up", "mock://", "channel:"):
        assert secret not in text


def test_the_shuffled_control_finds_nothing(mock_root, tmp_path):
    run.pack_all(mock_root, tmp_path, log=str)
    out = run.test(mock_root, tmp_path, None, k=2, rounds=20, shuffle=True, times=30, log=str, use_words=False)
    assert out["shuffled_control"] and 0.3 < out["scores"]["fault"]["auc"] < 0.7
    assert out["scores"]["body"]["gain"] < 0.12 and not out["cue_words_used"]
    assert not (tmp_path / "results.json").exists() and (tmp_path / "shuffled_no_words.json").exists()
