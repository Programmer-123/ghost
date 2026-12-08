"""All file reading and writing of the causal package. Owner: aryan.

Reads: a session's hit table, only through coach.hits.load_table (one player's rows, never a reference
player's), turned into core.Hits with model.data.dataset (clean drives with every feature and outcome); the
repo's made-up session (model.synthetic.session, MOCK); an optional plan file. Writes: one JSON report, only to
the path the caller gives.

Never read here: .env files, and anything under data/processed/trials (the blind trials' secret order). A
session whose name has the role "trial", or whose blocks are named T01, T02, ..., is refused: its conditions
are secret, and this report is about the data days' instructed blocks.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import PROCESSED_SESSIONS, REPO_ROOT, HitTable, HitTableError, finite, load_table
from measure.session_name import role_of
from model import synthetic
from model.data import ModelDataError, dataset

from causal.core import REPORT_ONLY, CausalError, Hits
from causal.plan import kind_of

TRIAL_BLOCK = re.compile(r"T\d{2}", re.IGNORECASE)
MIN_HITS = 30
DEFAULT_OUT = REPO_ROOT / "data" / "processed" / "frontier" / "causal"  # git-ignored; the only default place written
NO_SESSION = ("No court session exists yet: there is no hit table of a data session (a folder named "
              "YYYY-MM-DD-data...) in data/processed/sessions, so no check that needs real recordings can run.")


def uncertainty_column(feature: str) -> str:
    """The name a feature's own uncertainty column would have: forearm_roll_deg -> forearm_roll_unc_deg."""
    stem, _, unit = feature.rpartition("_")
    return f"{stem}_unc_{unit}"


def from_table(table: HitTable, plan: dict[str, str] | None = None,
               noise_sd: dict[str, float] | None = None) -> tuple[Hits, list[dict[str, Any]]]:
    """(the session as Hits, its usable rows in the same order). A MOCK table gives MOCK hits."""
    if role_of(table.session) == "trial" or any(TRIAL_BLOCK.fullmatch(str(r.get("block")).strip()) for r in table.rows):
        raise CausalError(f"{table.session} is a blind trial session: its conditions are secret and this report "
                          "never reads them. Run it on the data days' sessions instead")
    try:
        ds = dataset(table, min_rows=MIN_HITS)
    except ModelDataError as exc:
        raise CausalError(f"{table.session} has too few usable drives for this report ({exc}). It needs clean "
                          f"drives with every feature and outcome, at least {MIN_HITS} of them") from exc
    names = tuple(dict.fromkeys(str(r.get("block")) for r in ds.rows))
    index = {b: i for i, b in enumerate(names)}
    block = np.array([index[str(r.get("block"))] for r in ds.rows])
    minutes = np.array([v if (v := finite(r.get("minutes_since_warmup"))) is not None else np.nan for r in ds.rows])
    if np.isfinite(minutes).all():
        times = np.array([minutes[block == b].mean() for b in range(len(names))])
    else:
        times = np.arange(len(names), dtype=float)  # no clock on every hit: the block's place in the session
    known = dict(noise_sd or {})
    for f in ds.features:
        vals = [v for v in (finite(r.get(uncertainty_column(f))) for r in ds.rows) if v is not None]
        if f not in known and len(vals) == len(ds.rows) and vals:
            known[f] = float(np.median(vals))
    bad = [f for f in known if f not in ds.features]
    if bad:
        raise CausalError(f"a noise sd was given for {bad}, which are not model features ({list(ds.features)})")
    hits = Hits(session=table.session, label=ds.label, features=ds.features, outcomes=ds.outcomes, X=ds.X, Y=ds.Y,
                block=block, names=names, kinds=tuple(kind_of(b, plan) for b in names), times=times, noise_sd=known)
    return hits, ds.rows


def load_session(name: str, sessions_dir: Path | None = None) -> HitTable:
    """A real session's hit table by name. It never falls back to another session or to the MOCK table."""
    if not name or not str(name).strip():
        raise CausalError("name the session, for example 2026-12-05-data1")
    if role_of(name) == "trial":
        raise CausalError(f"{name} is a blind trial session: its conditions are secret and this report never reads "
                          "them. Run it on the data days' sessions instead")
    try:
        return load_table(str(name), sessions_dir=sessions_dir)
    except (HitTableError, OSError, ValueError) as exc:  # a damaged parquet file raises pyarrow's ValueError
        raise CausalError(f"can't read session {name}: {exc}. Build its hit table first (python -m measure.build)") \
            from exc


def synthetic_table(seed: int = 0) -> HitTable:
    """The repo's own made-up session (model/synthetic.py). Every number in it is MOCK."""
    return synthetic.session(seed=seed)


def data_sessions(sessions_dir: Path | None = None) -> list[str]:
    """Every data session (role "data" in its name) that has a hit table: names only, nothing is opened. Only
    data/processed/sessions is listed; a trial session's name has the role "trial" and is never listed."""
    root = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if role_of(p.name) == "data" and (p / "hits.parquet").is_file())


def usable_counts(table: HitTable) -> tuple[int, int]:
    """(usable drives, rows in the hit table): usable = clean drives with every feature and outcome, the rows
    model.data.dataset keeps. Never raises: a table with none usable gives (0, rows)."""
    try:
        ds = dataset(table, min_rows=0)
    except ModelDataError:
        return 0, len(table.rows)
    return len(ds.rows), len(table.rows)


def read_plan(path: Path) -> dict[str, str]:
    """A plan file: a JSON object from a block's own name to "normal" or an instruction's name."""
    try:
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CausalError(f"can't read the plan file {path}: {exc}") from exc
    if not isinstance(plan, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in plan.items()):
        raise CausalError(f'{path} must be a JSON object such as {{"B01": "normal", "B02": "slow"}}')
    return plan


def plain(obj: Any) -> Any:
    """The same data with numpy types turned into plain ones, NaN into null, and private "_" keys dropped."""
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return plain(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def _inside(full: Path, folder: Path) -> bool:
    """Is `full` (already resolved) the folder or inside it? The folder is checked both as written and resolved
    (so a symlinked data/raw is caught), and without regard to case (macOS disks ignore it: data/Raw is data/raw)."""
    f = os.path.normcase(str(full)).casefold()
    for d in {folder, folder.resolve()}:
        d_ = os.path.normcase(str(d)).casefold().rstrip(os.sep)
        if f == d_ or f.startswith(d_ + os.sep):
            return True
    return False


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write one report. Refused: the showcase results file, anything under data/raw or data/processed/trials
    (followed through symlinks, any case), and an existing file under data/processed that this package did not
    write."""
    path = Path(path)
    full = path.resolve()
    if not payload.get("report_only") is REPORT_ONLY:
        raise CausalError('every output of this package carries "report_only": true; this one does not')
    data = REPO_ROOT / "data"
    own = data / "processed" / "frontier" / "causal"
    if _inside(full, REPO_ROOT / "docs" / "showcase" / "results.json"):
        raise CausalError("this package never writes docs/showcase/results.json: give another path")
    if _inside(full, data / "raw") or _inside(full, data / "processed" / "trials"):
        raise CausalError(f"{path} is inside data/raw or data/processed/trials, where this package never writes")
    if _inside(full, data / "processed") and full.exists() and not _inside(full, own):
        raise CausalError(f"{path} already exists under data/processed and was not written by this package: "
                          "give another path")
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(json.dumps(plain(payload), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


__all__ = ["DEFAULT_OUT", "MIN_HITS", "NO_SESSION", "data_sessions", "from_table", "load_session", "plain",
           "read_plan", "synthetic_table", "uncertainty_column", "usable_counts", "write_json"]
