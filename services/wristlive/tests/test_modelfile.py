"""The model file: lossless, versioned, checked by CRC, and bit-identical after a round trip (L5). Owner: aryan."""

from __future__ import annotations

import copy
import json
import struct
import zlib

import numpy as np
import pytest

from wristlive import modelfile, stream
from wristlive.tests.helpers import doc, small_model, held_out_windows


def test_round_trip_gives_bit_identical_float32_predictions():
    model, text = small_model()
    d = json.loads(text)
    direct = modelfile.load(modelfile.export(model, label="MOCK"))
    again = modelfile.load(json.loads(json.dumps(d)))
    X = held_out_windows().astype(np.float32)
    a, b = stream.predict(direct, X), stream.predict(again, X)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))


def test_import_into_wristnet_gives_the_same_float64_predictions():
    model, text = small_model()
    back = modelfile.to_wristnet(json.loads(text))
    X = held_out_windows()
    assert np.array_equal(back.predict(X), model.predict(X))


def test_crc_matches_an_independent_packing_of_the_float32_values():
    d = doc()
    packed = b"".join(struct.pack("<f", v) for v in d["biases"])
    assert d["crc32_float32"]["biases"] == zlib.crc32(packed) & 0xFFFFFFFF


def test_layout_is_wristnets():
    d = doc()
    assert d["format"] == modelfile.FORMAT and d["version"] == modelfile.VERSION and d["report_only"] is True
    assert d["window"]["n_samples"] == 71 and d["window"]["contact_index"] == 50
    assert len(d["pairs"]) == 84 * len(d["dilations"]) and d["predicts"]["label"] == "PREDICTED"
    assert d["n_features"] == len(d["biases"]) == len(d["weights"]) == 84 * sum(d["features_per_dilation"])


@pytest.mark.parametrize("damage, words", [
    (lambda d: d["biases"].__setitem__(3, d["biases"][3] + 1e-3), "CRC-32"),
    (lambda d: d.__setitem__("version", 99), "version"),
    (lambda d: d.pop("mean"), "mean"),
    (lambda d: d.__setitem__("weights", d["weights"][:-1]), "weights"),
    (lambda d: d["pairs"][0].__setitem__("channels", [9]), "channel"),
    (lambda d: d.__setitem__("format", "other"), "not a"),
])
def test_a_damaged_document_is_refused_with_a_reason(damage, words):
    d = copy.deepcopy(doc())
    damage(d)
    with pytest.raises(modelfile.ModelError, match=words):
        modelfile.load(d)
