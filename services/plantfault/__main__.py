"""The plantfault command line: build a deck, check and score answers, run the scripted coaches and the self-test.
Owner: aryan.

    python -m plantfault deck [--n 200] [--seed S] [--out DIR]      deck.json, deck.csv, sheet.html, key.json
    python -m plantfault check --deck DIR/deck.json --answers a.json
    python -m plantfault score --deck DIR/deck.json --answers a.json b.json ... [--key K] [--json PATH]
    python -m plantfault baseline --deck DIR/deck.json --coach rules --run 1 --out a.json
    python -m plantfault prompt --deck DIR/deck.json --out DIR          AI prompts, one file per batch
    python -m plantfault parse --deck DIR/deck.json --replies r1.txt r2.txt --coach model-x --run 1 --out a.json
    python -m plantfault selftest [--quick] [--json PATH]

Several --deck files may be given to score (a retest on a second deck); each answer file is matched to its deck by
deck_id. Files go only where --out or --json says (deck's default: data/processed/frontier/plantfault/). Every
number is MOCK.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from plantfault import aicoach, answers, baselines, deck, io, power, score
from plantfault import params as P


def _load_deck(path: str, key_path: str | None = None, need_key: bool = True) -> tuple[dict, dict | None]:
    coach = io.read_json(path)
    if not isinstance(coach, dict) or "trials" not in coach or "key_sha256" not in coach:
        raise P.PlantError(f"{path} is not a plantfault deck (no trials or key_sha256); give the deck.json file")
    if not need_key:
        return coach, None
    kp = Path(key_path) if key_path else Path(path).with_name("key.json")
    key = io.read_json(kp)
    deck.check_key(coach, key)
    return coach, key


def _load_answers(path: str) -> dict[str, Any]:
    if path.endswith(".csv"):
        rows = io.from_csv(io.read_text(path))
        if not rows or not {"coach", "run", "deck_id"} <= set(rows[0]):
            raise P.PlantError(f"{path}: a CSV answer file needs columns coach, run, deck_id and "
                               + ", ".join(answers.FIELDS))
        return {"coach": rows[0]["coach"], "run": rows[0]["run"], "deck_id": rows[0]["deck_id"], "answers": rows}
    return io.read_json(path)


def cmd_deck(a: argparse.Namespace) -> int:
    d = deck.build(n=a.n, seed=a.seed)
    out = Path(a.out) if a.out else io.REPORT_DIR / f"deck-{d.coach['deck_id']}"
    io.write_json(out / "deck.json", d.coach)
    header, rows = deck.coach_csv_rows(d.coach)
    io.write_text(out / "deck.csv", io.to_csv(header, rows))
    io.write_text(out / "sheet.html", answers.sheet_html(d.coach))
    io.write_json(out / "key.json", d.key)
    print(f"deck {d.coach['deck_id']}: {a.n} trials (MOCK) in {out}")
    print(f"  give coaches deck.json, deck.csv or sheet.html; keep key.json private (sha256 {d.coach['key_sha256']})")
    return 0


def cmd_check(a: argparse.Namespace) -> int:
    coach, _ = _load_deck(a.deck, need_key=False)
    bad = 0
    for path in a.answers:
        found = answers.problems(_load_answers(path), coach)
        print(f"{path}: " + ("OK" if not found else f"{len(found)} problems\n  " + "\n  ".join(found)))
        bad += bool(found)
    return 1 if bad else 0


def cmd_score(a: argparse.Namespace) -> int:
    keys = a.key or [None] * len(a.deck)
    if len(keys) != len(a.deck):
        raise P.PlantError("give one --key per --deck, or none (then key.json next to each deck is used)")
    decks = {}
    for dp, kp in zip(a.deck, keys):
        coach, key = _load_deck(dp, kp)
        decks[coach["deck_id"]] = coach, key
    runs = []
    for path in a.answers:
        raw = _load_answers(path)
        if raw.get("deck_id") not in decks:
            raise P.PlantError(f"{path} is for deck {raw.get('deck_id')}, which is not among the --deck files")
        coach, key = decks[raw["deck_id"]]
        sheet = answers.parse(raw, coach)
        ids = [t["trial_id"] for t in coach["trials"]]
        primary, gains = deck.key_arrays(key, ids)
        runs.append(score.score_run(sheet, primary, gains, ids))
    v = score.verdict(runs) if len({r.coach for r in runs}) > 1 else None
    print(score.table(runs, v))
    report = {"label": P.MOCK, "report_only": True, "runs": [r.to_json() for r in runs],
              "verdict": v.to_json() if v else None}
    if a.json:
        print(f"report: {io.write_json(a.json, report)}")
    return 0


def cmd_baseline(a: argparse.Namespace) -> int:
    coach, key = _load_deck(a.deck, a.key)
    ids = [t["trial_id"] for t in coach["trials"]]
    primary, gains = deck.key_arrays(key, ids)
    table = baselines.coaches(coach, primary, gains)
    if a.coach.startswith("noisy_") and a.coach not in table:
        k = float(a.coach.removeprefix("noisy_"))
        table[a.coach] = lambda s: baselines.noisy_oracle(primary, gains, k, s)
    if a.coach not in table:
        raise P.PlantError(f"unknown scripted coach {a.coach!r}; choose from {', '.join(table)} or noisy_<skill>")
    seed = int(a.seed) if a.seed is not None else sum(map(ord, a.run))
    sheet = baselines.to_sheet(a.coach, a.run, coach["deck_id"], ids, table[a.coach](seed))
    print(f"wrote {io.write_json(a.out, sheet.to_json())}")
    return 0


def cmd_prompt(a: argparse.Namespace) -> int:
    coach, _ = _load_deck(a.deck, need_key=False)
    for i, text in enumerate(aicoach.batches(coach, a.batch), start=1):
        io.write_text(Path(a.out) / f"prompt-{i:02d}.txt", text)
    print(f"wrote {i} prompts to {a.out}; save each reply as reply-NN.txt and run `python -m plantfault parse`")
    return 0


def cmd_parse(a: argparse.Namespace) -> int:
    coach, _ = _load_deck(a.deck, need_key=False)
    raw = aicoach.answer_file([io.read_text(p) for p in a.replies], a.coach, a.run, coach["deck_id"])
    found = answers.problems(raw, coach)
    io.write_json(a.out, raw)
    print(f"wrote {a.out}: " + ("OK" if not found else f"{len(found)} problems\n  " + "\n  ".join(found)))
    return 1 if found else 0


def cmd_selftest(a: argparse.Namespace) -> int:
    r = power.selftest(quick=a.quick)
    print(r.pop("_table"))
    print()
    print("\n".join(r.pop("_lines")))
    print(f"human time at {P.SECONDS_PER_TRIAL_HUMAN:g} s a trial (ASSUMED): "
          + ", ".join(f"{n} trials {m} min" for n, m in r["human_minutes"].items()))
    if a.json:
        print(f"report: {io.write_json(a.json, r)}")
    return 1 if any(c["status"] == "FAIL" for c in r["checks"]) else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m plantfault", description="The planted-fault test (report only).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("deck")
    s.add_argument("--n", type=int, default=P.DECK_SIZE)
    s.add_argument("--seed", type=int, default=P.DECK_SEED)
    s.add_argument("--out")
    s.set_defaults(func=cmd_deck)
    s = sub.add_parser("check")
    s.add_argument("--deck", required=True)
    s.add_argument("--answers", nargs="+", required=True)
    s.set_defaults(func=cmd_check)
    s = sub.add_parser("score")
    s.add_argument("--deck", nargs="+", required=True)
    s.add_argument("--key", nargs="+")
    s.add_argument("--answers", nargs="+", required=True)
    s.add_argument("--json")
    s.set_defaults(func=cmd_score)
    s = sub.add_parser("baseline")
    s.add_argument("--deck", required=True)
    s.add_argument("--key")
    s.add_argument("--coach", required=True)
    s.add_argument("--run", default="1")
    s.add_argument("--seed")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_baseline)
    s = sub.add_parser("prompt")
    s.add_argument("--deck", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--batch", type=int, default=aicoach.BATCH)
    s.set_defaults(func=cmd_prompt)
    s = sub.add_parser("parse")
    s.add_argument("--deck", required=True)
    s.add_argument("--replies", nargs="+", required=True)
    s.add_argument("--coach", required=True)
    s.add_argument("--run", default="1")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_parse)
    s = sub.add_parser("selftest")
    s.add_argument("--quick", action="store_true")
    s.add_argument("--json")
    s.set_defaults(func=cmd_selftest)
    a = ap.parse_args(argv)
    try:
        return a.func(a)
    except P.PlantError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
