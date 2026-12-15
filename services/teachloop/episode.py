"""The teaching episode record (teach-episode-v1): an attempt, its cue, its sealed forecast, its result. Owner: aryan.

One record fits an athlete's shot and a robot demonstration alike. It is stored as JSON lines, and every episode
is TWO lines, so the forecast is really written down before the attempt:

    seal    written BEFORE the attempt: who (a short id), task, attempt (index), instruction ({"id", "text"} or
            null), forecast ({"value", "unit", "interval": [low, high], "label", "sealed_at"} or null)
    result  written AFTER: episode_id, seal_hash (the hash of its seal line), measured ({"value", "unit",
            "label", "measured_at"}) and links (for example {"demos": "path/to/demos.npz"})

Every line carries schema_version, kind, episode_id, prev_hash (the hash of the line before it, or 64 zeros for
the first) and hash: the SHA-256 of the line's canonical JSON without "hash". This mirrors the idea of
coach/trial_log.py without importing it. Editing, removing or reordering any line breaks the chain.

validate() rejects: a line that is not JSON or misses a field, a broken hash chain, a result with no seal before
it (or a seal_hash that does not match), a forecast sealed at or after its result was measured, a time that is
not ISO 8601 with a time zone, and any number in a dict without a label from LABELS. An attempt index is a count,
not a measurement, and needs no label. Readers should call validate() before trusting a file.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

SCHEMA = "teach-episode-v1"
GENESIS = "0" * 64
LABELS = ("MEASURED", "PREDICTED", "MOCK", "ASSUMED")
KINDS = ("seal", "result")
UNLABELLED_KEYS = ("attempt",)  # counts, not measurements
SEAL_FIELDS = ("who", "task", "attempt", "instruction", "forecast", "sealed_at")
RESULT_FIELDS = ("seal_hash", "measured", "links")


class EpisodeError(ValueError):
    """A teaching-episode line or file breaks the teach-episode-v1 contract."""


@dataclass(frozen=True)
class Forecast:
    value: float
    unit: str
    interval: tuple[float, float]
    label: str
    sealed_at: str

    def as_dict(self) -> dict[str, Any]:
        return {"value": self.value, "unit": self.unit, "interval": list(self.interval), "label": self.label,
                "sealed_at": self.sealed_at}


@dataclass(frozen=True)
class Measured:
    value: float
    unit: str
    label: str
    measured_at: str

    def as_dict(self) -> dict[str, Any]:
        return {"value": self.value, "unit": self.unit, "label": self.label, "measured_at": self.measured_at}


@dataclass(frozen=True)
class Instruction:
    id: str
    text: str

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "text": self.text}


def canonical(entry: dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in entry.items() if k != "hash"}, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def entry_hash(entry: dict[str, Any]) -> str:
    return hashlib.sha256(canonical(entry).encode("utf-8")).hexdigest()


def chain(entry: dict[str, Any], prev_hash: str) -> dict[str, Any]:
    """The entry with prev_hash and its own hash filled in."""
    out = {k: v for k, v in entry.items() if k not in ("hash", "prev_hash")}
    out["prev_hash"] = prev_hash
    out["hash"] = entry_hash(out)
    return out


def seal_entry(episode_id: str, who: str, task: str, attempt: int, sealed_at: str,
               instruction: Instruction | None = None, forecast: Forecast | None = None) -> dict[str, Any]:
    """A seal line (not yet chained): everything known before the attempt."""
    return {"schema_version": SCHEMA, "kind": "seal", "episode_id": episode_id, "who": who, "task": task,
            "attempt": attempt, "instruction": instruction.as_dict() if instruction else None,
            "forecast": forecast.as_dict() if forecast else None, "sealed_at": sealed_at}


def result_entry(episode_id: str, seal_hash: str, measured: Measured,
                 links: dict[str, str] | None = None) -> dict[str, Any]:
    """A result line (not yet chained), pointing at its seal line's hash."""
    return {"schema_version": SCHEMA, "kind": "result", "episode_id": episode_id, "seal_hash": seal_hash,
            "measured": measured.as_dict(), "links": dict(links or {})}


@dataclass
class Log:
    """Episode lines held in memory, chained as they are added (io.py writes and reads them as files)."""

    lines: list[dict[str, Any]] = field(default_factory=list)

    @property
    def last_hash(self) -> str:
        return self.lines[-1]["hash"] if self.lines else GENESIS

    def add(self, entry: dict[str, Any]) -> dict[str, Any]:
        line = chain(entry, self.last_hash)
        problems = validate(self.lines + [line])
        if problems:
            raise EpisodeError("refused to add the line: " + "; ".join(problems))
        self.lines.append(line)
        return line


def unlabelled(obj: Any, path: str = "$") -> list[str]:
    """Paths of numbers that sit in a dict without a valid label (lists inherit their dict's label)."""
    out: list[str] = []
    if isinstance(obj, dict):
        label_ok = obj.get("label") in LABELS
        for k, v in obj.items():
            if k in UNLABELLED_KEYS:
                continue
            if _is_number(v) or (isinstance(v, list) and any(_is_number(x) for x in v)):
                if not label_ok:
                    out.append(f"{path}.{k}")
            if isinstance(v, (dict, list)):
                out.extend(unlabelled(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                out.extend(unlabelled(v, f"{path}[{i}]"))
    return out


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _time(text: Any) -> datetime | None:
    if not isinstance(text, str):
        return None
    try:
        t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo is not None else None


def parse_lines(text: str) -> list[dict[str, Any]]:
    """JSON lines to dicts; raises EpisodeError naming the first line that is not a JSON object."""
    out = []
    for i, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            raise EpisodeError(f"line {i} is not JSON: fix or remove it") from None
        if not isinstance(obj, dict):
            raise EpisodeError(f"line {i} is not a JSON object")
        out.append(obj)
    return out


def validate(lines: list[dict[str, Any]]) -> list[str]:
    """Every problem with these episode lines, in plain words (an empty list means the file is valid)."""
    problems: list[str] = []
    prev = GENESIS
    seals: dict[str, dict[str, Any]] = {}
    results: set[str] = set()
    for i, e in enumerate(lines, start=1):
        where = f"line {i}"
        if e.get("schema_version") != SCHEMA:
            problems.append(f"{where}: schema_version is not {SCHEMA}")
        if e.get("prev_hash") != prev:
            problems.append(f"{where}: does not follow the line before it (broken hash chain)")
        if e.get("hash") != entry_hash(e):
            problems.append(f"{where}: was changed after it was written (hash does not match)")
        prev = e.get("hash", "")
        kind, eid = e.get("kind"), e.get("episode_id")
        if kind not in KINDS or not isinstance(eid, str) or not eid:
            problems.append(f"{where}: kind must be seal or result, with an episode_id")
            continue
        missing = [f for f in (SEAL_FIELDS if kind == "seal" else RESULT_FIELDS) if f not in e]
        if missing:
            problems.append(f"{where}: missing {', '.join(missing)}")
            continue
        for p in unlabelled(e):
            problems.append(f"{where}: the number at {p} has no label ({'/'.join(LABELS)})")
        if kind == "seal":
            if eid in seals:
                problems.append(f"{where}: episode {eid} is sealed twice")
            if _time(e["sealed_at"]) is None:
                problems.append(f"{where}: sealed_at is not an ISO 8601 time with a time zone")
            f = e["forecast"]
            if f is not None:
                fmiss = [k for k in ("value", "unit", "interval", "label", "sealed_at") if k not in f]
                if fmiss:
                    problems.append(f"{where}: forecast misses {', '.join(fmiss)}")
                elif _time(f["sealed_at"]) is None:
                    problems.append(f"{where}: forecast.sealed_at is not an ISO 8601 time with a time zone")
                elif not (isinstance(f["interval"], list) and len(f["interval"]) == 2
                          and f["interval"][0] <= f["interval"][1]):
                    problems.append(f"{where}: forecast.interval must be [low, high]")
            seals[eid] = e
            continue
        if eid in results:
            problems.append(f"{where}: episode {eid} has two results")
        results.add(eid)
        seal = seals.get(eid)
        if seal is None:
            problems.append(f"{where}: result for {eid} has no seal line before it")
            continue
        if e["seal_hash"] != seal.get("hash"):
            problems.append(f"{where}: seal_hash does not match the seal line of {eid}")
        m = e["measured"]
        if not isinstance(m, dict) or any(k not in m for k in ("value", "unit", "label", "measured_at")):
            problems.append(f"{where}: measured needs value, unit, label and measured_at")
            continue
        t_meas = _time(m["measured_at"])
        if t_meas is None:
            problems.append(f"{where}: measured_at is not an ISO 8601 time with a time zone")
            continue
        times = [_time(seal["sealed_at"])]
        if seal["forecast"] is not None:
            times.append(_time(seal["forecast"].get("sealed_at")))
        if any(t is not None and t >= t_meas for t in times):
            problems.append(f"{where}: the forecast for {eid} was sealed at or after its result was measured")
    return problems


def check(lines: list[dict[str, Any]]) -> int:
    """Number of lines, after validate(); raises EpisodeError listing every problem."""
    problems = validate(lines)
    if problems:
        raise EpisodeError("teaching episode log is invalid: " + "; ".join(problems))
    return len(lines)


def episodes(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Seal and result merged into one dict per episode (result fields None while the attempt is pending)."""
    out: dict[str, dict[str, Any]] = {}
    for e in lines:
        eid = e["episode_id"]
        if e["kind"] == "seal":
            out[eid] = {k: e[k] for k in ("episode_id",) + SEAL_FIELDS} | {"measured": None, "links": {}}
        elif eid in out:
            out[eid]["measured"] = e["measured"]
            out[eid]["links"] = e["links"]
    return list(out.values())
