"""The four tools Claude gets in a discovery run. This module has no Anthropic SDK code. Owner: aryan.

    describe_data        the swing, watch and sound layouts, the nine existing features, counts
    try_instrument       runs code and returns ONLY descriptive statistics of its values
    propose_instrument   logs the proposal, runs the gate, returns the verdict
    registry_summary     what has been proposed and what the gate said

No tool output depends on an outcome except the one word of the gate's verdict (screened_in or screened_out).
This class is never given the outcomes: only the Gate holds them. try_instrument cannot leak what it cannot
see, so it is free and unlogged; proposals are limited by the budget and every one is logged.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from discovery import stats
from discovery.day import SOUND_AFTER_S, SOUND_BEFORE_S, WATCH_HALF_WINDOW_S, Day
from discovery.errors import InstrumentRefused, ToolInputError
from discovery.gate import Gate, Runner
from discovery.instrument import check_code, make_instrument
from discovery.registry import Registry
from model.data import OUTCOMES, unit

EXAMPLE = '''import math
import numpy as np


def instrument(swing, watch, sound=None):
    j, c = swing["joints"], swing["contact"]
    forearm, hand = j[c, 16] - j[c, 14], j[c, 20] - j[c, 16]
    cosine = float(np.dot(forearm, hand) / (np.linalg.norm(forearm) * np.linalg.norm(hand)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
'''


def _num(value: float) -> float | None:
    """A number as the tools print it: six significant figures, None when it is not a number."""
    return float(f"{float(value):.6g}") if np.isfinite(value) else None


class DiscoveryTools:
    """The tools of one run on one discovery day. `budget` is how many proposals this run may still log."""

    def __init__(self, day: Day, registry: Registry, gate: Gate, runner: Runner, budget: int,
                 proposer: str = "claude", clock: Callable[[], str] | None = None) -> None:
        self.day = day
        self.registry = registry
        self.gate = gate
        self.runner = runner
        self.budget = int(budget)
        self.used = 0
        self.proposer = proposer
        self.clock = clock
        self.block, self.block_names = stats.block_numbers(day.blocks)

    @property
    def left(self) -> int:
        return max(self.budget - self.used, 0)

    def _stamp(self) -> dict[str, Any]:
        return {"label": self.day.label, "report_only": True}

    def describe_data(self) -> dict[str, Any]:
        """The layouts an instrument reads, the nine existing features and the counts. No outcome values."""
        _, watch, sound = self.day.materialised()
        counts = np.bincount(self.block, minlength=len(self.block_names))
        return {
            "session": self.day.session, "hits": self.day.n,
            "blocks": [{"block": name, "hits": int(k)} for name, k in zip(self.block_names, counts)],
            "hits_with_watch": sum(w is not None for w in watch),
            "hits_with_sound": sum(s is not None for s in sound),
            "signature": "def instrument(swing, watch, sound=None) -> float   (numpy, numpy.fft, numpy.linalg "
                         "and math only; return NaN when an input you need is None)",
            "swing": {
                "times": "(n,) seconds, 0.0 at the moment of contact",
                "joints": "(n, 33, 3) metres, hip-centred, y up, MediaPipe pose order (11/12 shoulders, 13/14 "
                          "elbows, 15/16 wrists, 19/20 index knuckles, 23/24 hips, 27/28 ankles; even = right). "
                          "NaN where the pose is missing",
                "contact": "row number of the moment of contact", "hand": "right or left",
            },
            "watch": {
                "note": "None when the hit has no watch window",
                "t": f"(m,) seconds from contact, about -{WATCH_HALF_WINDOW_S:g} to +{WATCH_HALF_WINDOW_S:g}",
                "gyro": "(m, 3) rad/s, watch axes", "acc": "(m, 3) m/s^2, watch axes",
                "quat": "(m, 4) orientation x, y, z, w, or None",
            },
            "sound": {
                "note": "None when the hit has no sound (the clip is not on this machine)",
                "rate_hz": "samples per second of the clip's sound (48000 for the phone)",
                "samples": f"(k,) mono, from {SOUND_BEFORE_S * 1000:g} ms before the racket hit to "
                           f"{SOUND_AFTER_S * 1000:g} ms after it",
                "hit_index": "the sample at which the racket hit is heard",
            },
            "existing_features": [
                {"feature": name, "unit": unit(name), "mean": _num(np.mean(self.day.features[:, k])),
                 "sd": _num(np.std(self.day.features[:, k]))} for k, name in enumerate(self.day.feature_names)],
            "outcomes_you_may_name": list(OUTCOMES),
            "rules": [
                "A proposal is logged before it is evaluated and can never be withdrawn.",
                "The gate answers screened_in, screened_out, refused_duplicate or failed. It gives no p value.",
                "Refused: the same code as an earlier proposal, or |correlation| above "
                f"{self.gate.params.duplicate_r} with an earlier proposal or with the nine features.",
                "screened_in is a screen, not a discovery: only the confirmation day decides.",
            ],
            "example": EXAMPLE, "proposals_left": self.left, "notes": list(self.day.notes), **self._stamp(),
        }

    def try_instrument(self, code: Any) -> dict[str, Any]:
        """Run the code on the discovery day and describe its values. Nothing here is computed from an outcome."""
        if not isinstance(code, str) or not code.strip():
            raise ToolInputError("code is missing: send the text of `def instrument(swing, watch, sound=None)`")
        try:
            check_code(code)
        except InstrumentRefused as exc:
            return {"ran": False, "reason": f"refused before running: {exc}", **self._stamp()}
        run = self.runner.run(code, self.day)
        if not run.ok:
            return {"ran": False, "reason": run.error, **self._stamp()}
        values = np.asarray(run.values, float)
        good = np.isfinite(values)
        out: dict[str, Any] = {"ran": True, "count": int(len(values)), "missing": int((~good).sum()),
                               "errors": int(run.swing_errors), "first_error": run.first_error,
                               "mean": None, "sd": None, "min": None, "max": None, "correlations": []}
        if good.sum() >= 3:
            v = values[good]
            out.update(mean=_num(v.mean()), sd=_num(v.std()), min=_num(v.min()), max=_num(v.max()))
            out["correlations"] = [
                {"feature": name, "r": float(f"{stats.pearson(v, self.day.features[good, k]):.3f}")}
                for k, name in enumerate(self.day.feature_names)]
        return {**out, **self._stamp()}

    def propose_instrument(self, name: Any, description: Any, hypothesis: Any, outcome: Any,
                           code: Any) -> dict[str, Any]:
        """Log the proposal, then let the gate judge it. Returns the verdict: one word and, if refused, why."""
        if self.left <= 0:
            raise ToolInputError(f"the budget of {self.budget} proposals is used up: no more can be logged in "
                                 "this run")
        instrument = make_instrument(name, description, hypothesis, outcome, code)
        at = self.clock() if self.clock else None
        ticket = self.registry.propose(instrument, self.proposer, at)
        self.used += 1
        verdict = self.gate.evaluate(ticket, at)
        return {**verdict.public(), "name": instrument.name, "proposals_left": self.left, **self._stamp()}

    def registry_summary(self, include_code: bool = False) -> dict[str, Any]:
        """Every proposal so far with the gate's public verdict. No p values: they stay in the registry file."""
        done = self.registry.evaluations()
        rows = []
        counts = {"proposed": 0, "tested": 0, "refused_duplicate": 0, "failed": 0, "not_evaluated": 0}
        for rec in self.registry.proposals():
            ev = done.get(rec["proposal"])
            status = ev["status"] if ev else "not_evaluated"
            counts["proposed"] += 1
            counts["tested" if status in ("screened_in", "screened_out") else status] += 1
            row = {"proposal": rec["proposal"], "name": rec["name"], "outcome": rec["outcome"],
                   "description": rec["description"], "status": status, "reason": ev["reason"] if ev else ""}
            if include_code:
                row["code"] = rec["code"]
            rows.append(row)
        return {"proposals": rows, "counts": counts, "proposals_left": self.left,
                "frozen": self.registry.frozen, **self._stamp()}
