"""Golden test vectors for a later Swift port: inputs and their exact float32 outputs, written on demand. Owner: aryan.

    python -m wristlive.golden [--out FOLDER] [--vectors 6] [--features 10000]

writes two new files (it never overwrites): model.json (a model fitted on a MOCK stream, with the finder's rule)
and golden.json. golden.json holds, for a MOCK stretch of watch samples:
- the samples themselves, as float32 bit patterns (rotation rate rad/s, user acceleration g);
- every contact the finder decides on them (sample j, shift, contact in ms);
- for the first few contacts: the 72 buffer rows, the fraction, the 71-sample window, the PPV counts and the
  prediction, each float32 as its bit pattern (and the prediction also as a decimal).
Everything is MOCK and seeded, so the same command gives the same bytes. The vectors are never committed: tests
make them each time. plain_predict() is a second, deliberately plain implementation (scalar loops, nothing shared
with stream.py's arrays), against which the vectors are checked.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import numpy as np

from wristlive import finder, modelfile, stream
from wristlive import io as lio
from wristlive import worlds
from wristnet.predictor import WristModel

F32 = np.float32
MODEL_SEED = 7000
STREAM_SEED = 7001
TARGET_SEED = 7002
FORMAT = "ghost-wristlive-golden"
VERSION = 1


def bits(values: np.ndarray) -> list[int]:
    """float32 values as their IEEE 754 bit patterns (unsigned 32-bit integers)."""
    return [int(v) for v in np.asarray(values, dtype=F32).ravel().view(np.uint32)]


def from_bits(values: list[int], shape: tuple[int, ...]) -> np.ndarray:
    return np.asarray(values, dtype=np.uint32).view(F32).reshape(shape)


def fit_model(num_features: int = 10_000, hits_per_block: int = 20) -> tuple[WristModel, dict[str, Any]]:
    """A model fitted on MOCK stream MODEL_SEED's camera-timed windows (planted wall height), and its document."""
    w = worlds.World(hits_per_block=hits_per_block)
    s = worlds.simulate_stream(MODEL_SEED, w)
    X = np.stack([s.window(e, e.t_s).data for e in s.hits])
    y = worlds.planted_wall(s, 0.25, np.random.default_rng(TARGET_SEED))
    model = WristModel.fit(X, y, s.groups, num_features=num_features)
    return model, modelfile.export(model, finder.rule(), label="MOCK")


def make(n_vectors: int = 6, num_features: int = 10_000, hits_per_block: int = 20,
         stretch_s: float = 30.0) -> tuple[dict[str, Any], dict[str, Any]]:
    """(model document, golden document). Deterministic: the same arguments give the same documents."""
    _, doc = fit_model(num_features, hits_per_block)
    doc = json.loads(json.dumps(doc))  # exactly what a port would read from the file
    m32 = modelfile.load(doc)
    s = worlds.simulate_stream(STREAM_SEED, worlds.World(hits_per_block=hits_per_block))
    n = int(stretch_s * worlds.RATE_HZ)
    g32 = s.gyro[:n].astype(F32)
    a32 = s.acc_g[:n].astype(F32)
    fires = finder.find(g32, a32)
    vectors = []
    for f in fires:
        if len(vectors) >= n_vectors:
            break
        first, count = stream.contact_rows(f.index)
        if first < 0 or first + count > n:
            continue
        rows = np.hstack([g32, a32])[first:first + count]
        win = stream.window(rows, f.fraction)
        cnt = stream.counts(m32, win[None])
        pred = stream.predict_from_counts(m32, cnt)
        vectors.append({"fire_j": f.j, "contact_ms": f.contact_ms, "first_sample": first, "rows_bits": bits(rows),
                        "fraction_bits": bits(np.array([f.fraction]))[0], "window_bits": bits(win),
                        "counts": [int(c) for c in cnt[0]], "prediction_bits": bits(pred)[0],
                        "prediction": float(pred[0])})
    golden = {"format": FORMAT, "version": VERSION, "label": "MOCK", "report_only": True,
              "model_format": modelfile.FORMAT, "model_version": modelfile.VERSION,
              "seeds": {"model": MODEL_SEED, "stream": STREAM_SEED, "target": TARGET_SEED},
              "samples": n, "gyro_bits": bits(g32), "acc_bits": bits(a32),
              "fires": [{"j": f.j, "shift_ms": f.shift_ms, "contact_ms": f.contact_ms} for f in fires],
              "vectors": vectors,
              "rules": "float32 only; no fused multiply-add; sums in the order of wristlive/stream.py and finder.py"}
    return doc, golden


def plain_predict(doc: dict[str, Any], window: np.ndarray) -> tuple[list[int], np.float32]:
    """(PPV counts, prediction) for one float32 window (6, 71) by plain scalar loops, read straight from the
    document: a second implementation of stream.py's steps 1 to 5, sharing none of its array code."""
    L = 71
    x = [[F32(v) for v in row] for row in np.asarray(window, dtype=F32)]
    pos = doc["kernels"]["positions_of_2"]
    biases = [F32(v) for v in doc["biases"]]
    mean = [F32(v) for v in doc["mean"]]
    scale = [F32(v) for v in doc["scale"]]
    weights = [F32(v) for v in doc["weights"]]
    counts: list[int] = []
    lens: list[int] = []
    fi = 0
    for di, d in enumerate(doc["dilations"]):
        nf = doc["features_per_dilation"][di]
        for k in range(84):
            pair = doc["pairs"][di * 84 + k]
            w = [F32(2.0) if j in pos[k] else F32(-1.0) for j in range(9)]
            s = []
            for t in range(L):
                acc = F32(0.0)
                for c in pair["channels"]:
                    acc = F32(acc + x[c][t])
                s.append(acc)
            C = []
            for t in range(L):
                total = F32(0.0)
                for j in range(9):
                    u = t + (j - 4) * d
                    term = F32(w[j] * (s[u] if 0 <= u < L else F32(0.0)))
                    total = term if j == 0 else F32(total + term)
                C.append(total)
            ts = range(L) if pair["padded"] else range(4 * d, L - 4 * d)
            for _ in range(nf):
                b = biases[fi]
                counts.append(sum(1 for t in ts if C[t] > b))
                lens.append(len(ts))
                fi += 1
    acc = F32(0.0)
    for i, c in enumerate(counts):
        ppv = F32(F32(c) / F32(lens[i]))
        z = F32(F32(ppv - mean[i]) / scale[i])
        acc = F32(acc + F32(z * weights[i]))
    return counts, F32(F32(doc["intercept"]) + acc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wristlive.golden", description="Write golden vectors (MOCK).")
    ap.add_argument("--out", default=None, help=f"a new folder (default: a new one under {lio.DEFAULT_OUT})")
    ap.add_argument("--vectors", type=int, default=6)
    ap.add_argument("--features", type=int, default=10_000)
    args = ap.parse_args(argv)
    try:
        folder = lio.new_folder(args.out, "golden")
        model_path, golden_path = lio.check_new(folder / "model.json"), lio.check_new(folder / "golden.json")
        doc, golden = make(args.vectors, args.features)
        lio.write_new(model_path, doc)
        lio.write_new(golden_path, golden)
    except lio.WriteError as exc:
        print(f"Can't write the golden vectors: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {model_path} and {golden_path} (MOCK; report only): {len(golden['vectors'])} vectors, "
          f"{len(golden['fires'])} finder contacts on {golden['samples']} samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
