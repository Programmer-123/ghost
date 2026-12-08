"""The registry: an append-only, hash-chained log of every proposal and what the gate said. Owner: aryan.

One JSON record per line. Each record carries its place (seq), the hash of the record before it (prev_hash)
and its own hash (SHA-256 of its canonical JSON without the hash field), as coach/trial_log.py does. The kinds:

    genesis        the gate's settings, fixed before the first proposal
    proposal       one instrument, written BEFORE anything is computed from it
    evaluation     what stage 1 found for that proposal, with the instrument's values
    freeze         no proposal or evaluation may follow; its hash is the one to write down
    confirmation   stage 2's result on the confirmation day; exactly one, the last record

propose() returns a Ticket. The gate's evaluator accepts nothing but a Ticket and checks it against the file,
so "evaluate before logging" cannot be written, not merely should not be.

verify() reads the file again and detects any edit (each line must equal its canonical text and its hash),
any deletion or reordering (seq and prev_hash), and the loss of the last records (the head file next to the
registry holds the count and the last hash; a hash you wrote down yourself can be passed in as well).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from discovery import io as dio
from discovery.errors import DataError, NotLoggedError, RegistryError, TamperError
from discovery.instrument import Instrument

GENESIS = "0" * 64
KINDS = ("genesis", "proposal", "evaluation", "freeze", "confirmation")


@dataclass(frozen=True)
class Ticket:
    """Proof that a proposal is in the registry. Only Registry.propose and Registry.pending make one."""
    proposal: int       # the proposal's number, from 1
    seq: int            # the record's place in the file
    record_hash: str
    code_hash: str


def canonical(record: dict[str, Any]) -> str:
    """One fixed text for one record: sorted keys, no spare spaces, no NaN."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def record_hash(record: dict[str, Any]) -> str:
    body = {k: v for k, v in record.items() if k != "hash"}
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def head_path(path: Path) -> Path:
    return Path(path).with_name(Path(path).name + ".head")


def _check_order(records: list[dict[str, Any]]) -> None:
    """The rules about which record may follow which. Raises TamperError naming the first one broken."""
    proposals: dict[int, int] = {}
    evaluated: set[int] = set()
    frozen = confirmed = False
    for i, rec in enumerate(records):
        kind = rec.get("kind")
        where = f"record {i}"
        if kind not in KINDS:
            raise TamperError(f"{where} has an unknown kind {kind!r}")
        if (kind == "genesis") != (i == 0):
            raise TamperError(f"{where}: the settings record must be the first record and only the first")
        if confirmed:
            raise TamperError(f"{where} comes after the confirmation, which must be the last record")
        if kind == "proposal":
            if frozen:
                raise TamperError(f"{where} is a proposal after the freeze")
            if rec.get("proposal") != len(proposals) + 1:
                raise TamperError(f"{where}: proposals must be numbered 1, 2, 3, ... in order")
            proposals[len(proposals) + 1] = i
        elif kind == "evaluation":
            k = rec.get("proposal")
            if frozen or k not in proposals or k in evaluated:
                raise TamperError(f"{where}: an evaluation must follow its own proposal, once, before the freeze")
            evaluated.add(k)
        elif kind == "freeze":
            if frozen:
                raise TamperError(f"{where} is a second freeze")
            frozen = True
        elif kind == "confirmation":
            if not frozen:
                raise TamperError(f"{where} is a confirmation before the freeze")
            confirmed = True


def verify_file(path: Path, expected_head: str | None = None) -> list[dict[str, Any]]:
    """Read the registry and prove it is the file that was written. Returns its records.

    Raises TamperError on any edit, deletion, reordering or lost tail. expected_head is a last hash recorded
    somewhere else (for example the one printed at the freeze): when given it must match too.
    """
    path = Path(path)
    lines = dio.read_lines(path)
    if not lines or lines[-1] != "":
        raise TamperError(f"{path} does not end with a complete line: the last record is damaged")
    records: list[dict[str, Any]] = []
    prev = GENESIS
    for i, line in enumerate(lines[:-1]):
        try:
            rec = json.loads(line)
        except ValueError:
            raise TamperError(f"{path}: record {i} is not valid JSON, the file was edited or damaged") from None
        if not isinstance(rec, dict) or canonical(rec) != line:
            raise TamperError(f"{path}: record {i} is not in the form it was written in, the file was edited")
        if rec.get("seq") != i:
            raise TamperError(f"{path}: record {i} says it is record {rec.get('seq')}: a record was deleted, "
                              "added or moved")
        if rec.get("prev_hash") != prev:
            raise TamperError(f"{path}: record {i} does not follow the record before it: a record was deleted, "
                              "added, moved or edited")
        if rec.get("hash") != record_hash(rec):
            raise TamperError(f"{path}: record {i} does not match its own hash, it was edited")
        prev = rec["hash"]
        records.append(rec)
    if not records:
        raise TamperError(f"{path} is empty: it has no settings record")
    _check_order(records)
    try:
        head = dio.read_json(head_path(path))
    except DataError:
        head = None
    if head is None and expected_head is None:
        raise TamperError(f"{head_path(path)} is missing or unreadable, so a lost last record could not be "
                          "noticed. Pass the last hash you wrote down to check against it instead")
    if head is not None and (head.get("records") != len(records) or head.get("last_hash") != prev):
        raise TamperError(f"{path} has {len(records)} records ending in {prev[:12]}, but its head file says "
                          f"{head.get('records')} ending in {str(head.get('last_hash'))[:12]}: records were "
                          "removed from or added to the end")
    if expected_head is not None and expected_head != prev:
        raise TamperError(f"{path} ends in {prev[:12]}, not in the hash you gave ({expected_head[:12]})")
    return records


class Registry:
    """The one object that writes the registry file. Use Registry.create or Registry.open."""

    def __init__(self, path: Path, records: list[dict[str, Any]], durable: bool) -> None:
        self.path = Path(path)
        self.records = records
        self.durable = durable
        self._size = dio.file_size(self.path)

    # ---- making and opening ---------------------------------------------------------------------------
    @classmethod
    def create(cls, path: Path, params: dict[str, Any], durable: bool = True, at: str | None = None) -> "Registry":
        """Start a new registry whose first record fixes the gate's settings. Refuses to overwrite a file."""
        path = Path(path)
        if dio.file_size(path) >= 0:
            raise RegistryError(f"{path} already exists: a registry is never overwritten. Open it, or choose "
                                "another --out folder for a new study")
        reg = cls(path, [], durable)
        reg._append("genesis", {"params": dict(params), "report_only": True}, at)
        return reg

    @classmethod
    def open(cls, path: Path, durable: bool = True, expected_head: str | None = None) -> "Registry":
        """Open an existing registry after proving it is intact."""
        return cls(Path(path), verify_file(path, expected_head), durable)

    # ---- reading --------------------------------------------------------------------------------------
    @property
    def params(self) -> dict[str, Any]:
        return self.records[0]["params"]

    @property
    def head(self) -> str:
        return self.records[-1]["hash"]

    @property
    def frozen(self) -> bool:
        return any(r["kind"] == "freeze" for r in self.records)

    @property
    def confirmation(self) -> dict[str, Any] | None:
        return next((r for r in self.records if r["kind"] == "confirmation"), None)

    def proposals(self) -> list[dict[str, Any]]:
        return [r for r in self.records if r["kind"] == "proposal"]

    def evaluations(self) -> dict[int, dict[str, Any]]:
        return {r["proposal"]: r for r in self.records if r["kind"] == "evaluation"}

    def pending(self) -> list[Ticket]:
        """Tickets of proposals that were logged but never evaluated (a run that stopped half way)."""
        done = self.evaluations()
        return [Ticket(r["proposal"], r["seq"], r["hash"], r["code_hash"]) for r in self.proposals()
                if r["proposal"] not in done]

    def survivors(self) -> list[dict[str, Any]]:
        """The proposals stage 1 let through, in order, each with its evaluation under "evaluation"."""
        done = self.evaluations()
        return [{**r, "evaluation": done[r["proposal"]]} for r in self.proposals()
                if done.get(r["proposal"], {}).get("status") == "screened_in"]

    def verify(self, expected_head: str | None = None) -> str:
        """Prove the file on disk is intact and is what this object believes it wrote. Returns the last hash."""
        if not self.durable:
            self.sync()
        on_disk = verify_file(self.path, expected_head)
        if len(on_disk) != len(self.records) or on_disk[-1]["hash"] != self.head:
            raise TamperError(f"{self.path} changed on disk since it was opened")
        return self.head

    # ---- writing --------------------------------------------------------------------------------------
    def _append(self, kind: str, payload: dict[str, Any], at: str | None = None) -> dict[str, Any]:
        if dio.file_size(self.path) != self._size:      # -1 means: no file yet
            raise TamperError(f"{self.path} changed on disk since the last record was written: stop, run "
                              "verify, and do not continue this study on a changed file")
        rec: dict[str, Any] = {"seq": len(self.records), "kind": kind,
                               "prev_hash": self.records[-1]["hash"] if self.records else GENESIS, **payload}
        if at is not None:
            rec["at"] = at
        rec["hash"] = record_hash(rec)
        added = dio.append_line(self.path, canonical(rec), self.durable)
        self._size = max(self._size, 0) + added
        self.records.append(rec)
        if self.durable or kind != "evaluation" and kind != "proposal":
            self.sync()
        return rec

    def sync(self) -> None:
        """Write the head file (record count and last hash). A durable registry does this at every record; a
        simulation's registry (durable=False) at the first record, the freeze, the confirmation and here."""
        dio.write_text(head_path(self.path), json.dumps({"records": len(self.records), "last_hash": self.head})
                       + "\n", self.durable)

    def propose(self, instrument: Instrument, proposer: str = "", at: str | None = None) -> Ticket:
        """Write the proposal to the file and return the ticket the gate needs to evaluate it."""
        if not isinstance(instrument, Instrument):
            raise RegistryError("propose() takes an Instrument (see discovery.instrument.make_instrument)")
        if self.frozen:
            raise RegistryError("the registry is frozen: no proposal can be added after the freeze")
        if self.pending():
            raise RegistryError(f"proposal {self.pending()[0].proposal} was logged but never evaluated: "
                                "evaluate it first, so the gate sees proposals in the order they were made")
        rec = self._append("proposal", {"proposal": len(self.proposals()) + 1, "proposer": str(proposer),
                                        **instrument.as_record()}, at)
        return Ticket(rec["proposal"], rec["seq"], rec["hash"], rec["code_hash"])

    def logged(self, ticket: Any) -> dict[str, Any]:
        """The proposal record a ticket points at. Raises NotLoggedError for anything else."""
        if not isinstance(ticket, Ticket):
            raise NotLoggedError("the gate evaluates tickets, not instruments: call Registry.propose first, so "
                                 "the proposal is in the registry before anything is computed "
                                 f"(got {type(ticket).__name__})")
        rec = self.records[ticket.seq] if 0 <= ticket.seq < len(self.records) else None
        if rec is None or rec["kind"] != "proposal" or rec["hash"] != ticket.record_hash \
                or rec["proposal"] != ticket.proposal or rec["code_hash"] != ticket.code_hash:
            raise NotLoggedError("this ticket does not match any proposal in the registry: call "
                                 "Registry.propose and use the ticket it returns")
        if self.durable:
            self.verify()
        return rec

    def record_evaluation(self, ticket: Ticket, result: dict[str, Any], at: str | None = None) -> dict[str, Any]:
        self.logged(ticket)
        if self.frozen:
            raise RegistryError("the registry is frozen: stage 1 is over")
        if ticket.proposal in self.evaluations():
            raise RegistryError(f"proposal {ticket.proposal} already has its evaluation: each proposal is "
                                "evaluated once")
        return self._append("evaluation", {"proposal": ticket.proposal, **result}, at)

    def freeze(self, at: str | None = None) -> str:
        """End stage 1. Returns the hash to write down before the confirmation day is read."""
        for rec in self.records:
            if rec["kind"] == "freeze":
                return rec["hash"]
        if self.pending():
            raise RegistryError(f"proposal {self.pending()[0].proposal} was logged but never evaluated: "
                                "evaluate it before the freeze (python -m discovery.run does)")
        done = self.evaluations()
        counts: dict[str, int] = {}
        for ev in done.values():
            counts[ev["status"]] = counts.get(ev["status"], 0) + 1
        rec = self._append("freeze", {"proposals": len(self.proposals()), "counts": counts,
                                      "survivors": [s["proposal"] for s in self.survivors()]}, at)
        return rec["hash"]

    def record_confirmation(self, payload: dict[str, Any], at: str | None = None) -> dict[str, Any]:
        if not self.frozen:
            raise RegistryError("freeze the registry and write down its hash before the confirmation day is read")
        if self.confirmation is not None:
            raise RegistryError("this registry already has its confirmation: a study is confirmed once")
        return self._append("confirmation", payload, at)
