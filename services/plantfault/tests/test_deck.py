"""The deck: deterministic, sealed, and with no truth in what coaches see. Owner: aryan."""

from __future__ import annotations

import copy
import json
from collections import Counter

import pytest

from plantfault import deck, faults
from plantfault import params as P
from plantfault.io import sha256

TRUTH_WORDS = ("primary", "gains", "best_fix", "kind", "severity", "seed")


def test_same_seed_same_deck_and_key(small) -> None:
    again = deck.build(n=60, seed=123)
    assert again.coach == small.coach and again.key == small.key
    assert deck.build(n=60, seed=124).coach["key_sha256"] != small.coach["key_sha256"]


def test_the_key_hash_is_sealed_in_the_deck(small) -> None:
    assert small.coach["key_sha256"] == sha256(small.key)
    deck.check_key(small.coach, small.key)
    bad = copy.deepcopy(small.key)
    bad["trials"][0]["primary"] = "late_hip" if bad["trials"][0]["primary"] != "late_hip" else "low_contact"
    with pytest.raises(P.PlantError, match="sha256"):
        deck.check_key(small.coach, bad)


def test_the_coach_facing_deck_holds_no_truth(small) -> None:
    text = json.dumps(small.coach["trials"])
    for word in TRUTH_WORDS + faults.NAMES + P.FIXES:
        assert word not in text, word
    assert set(small.coach) & {"seed", "trials_truth"} == set()
    assert "seed" not in small.coach
    for t in small.coach["trials"]:
        assert set(t) == {"trial_id", "features"}
    header, rows = deck.coach_csv_rows(small.coach)
    assert header[0] == "trial_id" and len(rows) == 60 and not set(header) & set(TRUTH_WORDS)


def test_the_deck_mix_is_as_documented(full) -> None:
    kinds = Counter(t["kind"] for t in full.key["trials"])
    assert kinds == {"single": 170, "control": 15, "double": 15}
    planted = Counter(t["primary"] for t in full.key["trials"] if t["kind"] == "single")
    assert set(planted) == set(P.FAULTS) and max(planted.values()) - min(planted.values()) <= 1
    for t in full.key["trials"]:
        assert len(t["faults"]) == {"single": 1, "double": 2, "control": 0}[t["kind"]]
        assert t["gains"][P.NO_CHANGE] == 0.0
        assert full.coach["label"] == "MOCK" and full.key["label"] == "MOCK" and full.key["report_only"] is True


def test_a_too_small_deck_is_refused() -> None:
    with pytest.raises(P.PlantError, match="6 to 5000"):
        deck.build(n=3)
