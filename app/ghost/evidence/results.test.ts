// The evidence page's reading of docs/showcase/results.json (results.ts, cards.ts, load.ts). Fixtures in
// tests/fixtures/evidence/: results-not-measured.json is today's real file (nothing scored yet), and
// results-filled.json is MOCK, made by the writers' own functions on made-up trials. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/evidence/results.test.ts

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { CLAIM_CARDS, COVERED, figureText, OTHER_CARDS, plainFigures } from "./cards";
import { loadResults } from "./load";
import {
  at,
  bullet,
  chanceWords,
  dayIn,
  parseC1,
  parseClaimsDoc,
  parseResults,
  percent,
  pWords,
  shown,
  signed,
  statusOf,
  type C1,
  type Entry,
  type JsonObject,
  type Results,
  type Slot,
} from "./results";

const FIXTURES = path.join(process.cwd(), "tests", "fixtures", "evidence");
const read = (name: string) => readFileSync(path.join(FIXTURES, name), "utf8");

function parsed(text: string): Results {
  const out = parseResults(text);
  assert.ok(out.ok, out.ok ? "" : out.reason);
  return out.results;
}

function ok<T>(slot: Slot<T> | undefined): T {
  assert.ok(slot, "slot is there");
  assert.equal(slot.state, "ok", slot.state === "invalid" ? slot.reason : slot.state);
  return (slot as { state: "ok"; value: T }).value;
}

const filledJson = () => JSON.parse(read("results-filled.json")) as JsonObject;

test("before the trials: c1 says not measured yet, with the bars fixed in advance", () => {
  const r = parsed(read("results-not-measured.json"));
  assert.equal(r.mock, false);
  const c1 = ok(r.c1);
  assert.equal(c1.entry.status, "not-measured");
  assert.equal(c1.trials_played, 0);
  assert.equal(c1.trials_planned, 20);
  assert.deepEqual(c1.trials, []);
  assert.match(c1.entry.why ?? "", /order\.json/);
  assert.ok(c1.target);
  assert.deepEqual(c1.target.named_fault, { bar: 8, of: 16, chance: 0.25, p_value_at_bar: 0.0271 });
  assert.deepEqual(c1.target.miss_shrank, { bar: 12, of: 16, chance: 0.5, p_value_at_bar: 0.0384 });
  assert.deepEqual(c1.target.bars_named_fault[0], [1, null]);
  assert.deepEqual(c1.target.bars_named_fault.at(-1), [16, 8]);
  assert.deepEqual(new Map(c1.target.bars_miss_shrank).get(12), 10);
  assert.deepEqual(c1.warnings, []);
  // the other claims: c5 is written and not measured, c2 has no writer yet
  assert.equal(ok(r.entries.get("c5")).status, "not-measured");
  assert.equal(r.entries.get("c2"), undefined);
});

test("the repo's own results.json reads cleanly, so the page never shows its error state for it", () => {
  const r = parsed(readFileSync(path.join(process.cwd(), "docs", "showcase", "results.json"), "utf8"));
  assert.equal(r.mock, false, "the real file is never MOCK");
  assert.notEqual(r.c1.state, "invalid", r.c1.state === "invalid" ? r.c1.reason : "");
  for (const [key, slot] of r.entries) assert.equal(slot.state, "ok", `${key}: ${slot.state === "invalid" ? slot.reason : ""}`);
  if (r.c1.state === "ok") assert.deepEqual(r.c1.value.warnings, []);
});

test("after the trials (MOCK fixture): the count, the interval and every trial come through as written", () => {
  const r = parsed(read("results-filled.json"));
  assert.equal(r.mock, true);
  const c1 = ok(r.c1);
  assert.deepEqual(c1.warnings, []);
  assert.equal(c1.entry.status, "met");
  assert.equal(c1.entry.label, "RULES baseline");
  assert.equal(c1.trials_played, 20);
  assert.equal(c1.trials.length, 20);
  const nf = c1.named_fault;
  assert.ok(nf);
  assert.equal(nf.right, 9);
  assert.equal(nf.of, 16);
  assert.equal(nf.bar, 8);
  assert.deepEqual(nf.wilson_95, [0.332, 0.769]);
  assert.equal(nf.by_condition.length, 4);
  assert.equal(nf.right, c1.trials.filter((t) => t.named_fault === true).length, "the count matches the rows");
  assert.equal(c1.miss_shrank?.met, false);
  assert.equal(c1.direction_key, "predicted_direction");
  assert.ok(c1.predicted_direction?.wilson_95);
  assert.equal(c1.error?.bootstrap_key, "agent_mae_bootstrap_95");
  assert.equal(c1.error?.claimed, true);
  assert.equal(c1.chain?.verified, true);
  assert.equal(c1.play_normally?.of, 4);
  const fixRow = c1.trials.find((t) => t.answer === "fix" && t.measured_gain_cm !== null);
  assert.ok(fixRow);
  assert.equal(typeof fixRow.decision_hash, "string");
  assert.ok(fixRow.retest_gain_low_cm !== null && fixRow.retest_gain_high_cm !== null);
  assert.ok(fixRow.retest_gain_low_cm <= fixRow.retest_gain_high_cm);
  const decline = c1.trials.find((t) => t.answer === "decline");
  assert.ok(decline);
  assert.equal(decline.predicted_gain_cm, null);
});

test("MOCK shows wherever the file says so: the whole file, an entry's label, or a result line", () => {
  const r = parsed(read("results-filled.json"));
  assert.equal(ok(r.entries.get("c3.virtual_watch")).mock, true);
  const ve = ok(r.entries.get("vision_eval"));
  assert.equal(ve.mock, true);
  assert.equal(ve.status, "met", "the MOCK: prefix is set aside, then its own met flag decides");
  assert.equal(parsed('{"label": "MOCK"}').mock, true);
  assert.equal(parsed('{"mock": true}').mock, true);
  assert.equal(parsed("{}").mock, false);
  assert.equal(ok(parsed('{"c2": {"result": "MOCK: met"}}').entries.get("c2")).mock, true);
});

test("nested entries and keys no card knows are kept, so nothing a script writes is hidden", () => {
  const data = filledJson();
  data.c9 = { result: "something new", speed: 3.2, ok: true };
  const r = parsed(JSON.stringify(data));
  for (const key of ["c3", "c3.virtual_watch", "c5", "c5.vision", "c6", "vision_eval", "vision_qa", "reference.speed_split", "c9"]) {
    assert.ok(r.entries.has(key), key);
  }
  assert.equal(COVERED.has("c9"), false);
  const c9 = ok(r.entries.get("c9"));
  assert.equal(c9.status, "result");
  assert.deepEqual(plainFigures(c9).map((f) => f.path), ["speed", "ok"]);
});

test("every figure a card picks out is in the filled fixture, so no path is misspelt", () => {
  const r = parsed(read("results-filled.json"));
  const notWrittenYet = new Set(["c3.with_without_watch_result"]); // Prompt 10's model_report.py writes it
  for (const spec of [...CLAIM_CARDS, ...OTHER_CARDS]) {
    for (const [key, figures] of [[spec.key, spec.figures], ...spec.subs.map((s) => [s.key, s.figures] as const)] as const) {
      const slot = r.entries.get(key);
      if (figures.length === 0) continue;
      const entry = ok(slot) as Entry;
      for (const f of figures) {
        if (notWrittenYet.has(`${key}.${f.path}`)) continue;
        assert.notEqual(figureText(entry.raw, f), null, `${key}.${f.path}`);
      }
    }
  }
});

test("figures read as the file holds them", () => {
  const raw = { a: 0.125, b: [0.332, 0.769], c: 3, d: 4, e: null, f: true, g: [1.5, 2] } as JsonObject;
  assert.equal(figureText(raw, { label: "", path: "a", kind: "percent" }), "13%");
  assert.equal(figureText(raw, { label: "", path: "b", kind: "interval-percent" }), "33% to 77%");
  assert.equal(figureText(raw, { label: "", path: "g", kind: "interval", unit: "cm" }), "1.5 to 2 cm");
  assert.equal(figureText(raw, { label: "", path: "c", of: "d" }), "3 of 4");
  assert.equal(figureText(raw, { label: "", path: "c", unit: "ms" }), "3 ms");
  assert.equal(figureText(raw, { label: "", path: "e" }), "none yet");
  assert.equal(figureText(raw, { label: "", path: "f", kind: "bool" }), "Yes");
  assert.equal(figureText(raw, { label: "", path: "missing" }), null);
  assert.equal(at({ x: { y: 2 } }, "x.y"), 2);
  assert.equal(at({ x: 1 }, "x.y"), undefined);
});

test("a file that isn't JSON, or isn't an object, is refused with the reason", () => {
  const bad = parseResults("{not json");
  assert.equal(bad.ok, false);
  assert.match(bad.ok ? "" : bad.reason, /not valid JSON/);
  const list = parseResults("[1, 2]");
  assert.equal(list.ok, false);
  assert.match(list.ok ? "" : list.reason, /JSON object/);
  const entry = parsed('{"c4": "met"}').entries.get("c4");
  assert.equal(entry?.state, "invalid");
});

function c1With(change: (c1: JsonObject) => void): Slot<C1> {
  const data = filledJson();
  const c1 = structuredClone(data.c1) as JsonObject;
  change(c1);
  return parseC1(c1);
}

test("a c1 that breaks its writer's shape is refused, naming the key", () => {
  const short = c1With((c) => {
    (c.trials as JsonObject[]).pop();
  });
  assert.equal(short.state, "invalid");
  assert.match(short.state === "invalid" ? short.reason : "", /one row per trial played \(20\), not 19/);
  const condition = c1With((c) => {
    (c.trials as JsonObject[])[0].condition = "sideways";
  });
  assert.match(condition.state === "invalid" ? condition.reason : "", /c1\.trials\[0\]\.condition/);
  const twice = c1With((c) => {
    (c.trials as JsonObject[])[1].trial = (c.trials as JsonObject[])[0].trial;
  });
  assert.match(twice.state === "invalid" ? twice.reason : "", /no trial twice/);
  const overCount = c1With((c) => {
    (c.named_fault as JsonObject).right = 17;
  });
  assert.match(overCount.state === "invalid" ? overCount.reason : "", /c1\.named_fault\.right/);
  const wilson = c1With((c) => {
    (c.named_fault as JsonObject).wilson_95 = [0.8, 0.2];
  });
  assert.equal(wilson.state, "invalid");
  const noResult = c1With((c) => {
    delete c.result;
  });
  assert.equal(noResult.state, "invalid");
});

test("an optional Prompt 12 part in the wrong shape is left out with a warning, and the rest still shows", () => {
  const slot = c1With((c) => {
    (c.predicted_direction as JsonObject).right = "eleven";
    (c.trials as JsonObject[])[0].decision_hash = 42;
    (c.error as JsonObject).agent_mae_bootstrap_95 = [3];
  });
  // a bad bootstrap pair breaks the error block, which is optional: dropped with its own warning
  const c1 = ok(slot);
  assert.equal(c1.predicted_direction, null);
  assert.equal(c1.error, null);
  assert.equal(c1.trials[0].decision_hash, null);
  assert.equal(c1.warnings.length, 3);
  assert.ok(c1.warnings.some((w) => w.includes("c1.predicted_direction.right")));
  assert.ok(c1.warnings.some((w) => w.includes("c1.trials[0].decision_hash")));
  assert.equal(c1.named_fault?.right, 9);
});

test("the predicted direction is read under either name", () => {
  const c1 = ok(
    c1With((c) => {
      c.direction_correct = c.predicted_direction;
      delete c.predicted_direction;
    }),
  );
  assert.equal(c1.direction_key, "direction_correct");
  assert.equal(c1.predicted_direction?.right, 11);
});

test("chips are worded from the script's own result line", () => {
  assert.equal(statusOf(null), "not-measured");
  assert.equal(statusOf("not measured yet: 10 of 20 turns, none failed so far"), "not-measured");
  assert.equal(statusOf("met (RULES baseline): named the injected fault in 9 of 16"), "met");
  assert.equal(statusOf("missed: named the injected fault in 5 of 16"), "missed");
  assert.equal(statusOf("MOCK: Claude named the instruction in 13 of 20", true), "met");
  assert.equal(statusOf("bench: rms 1.84 ms; with/without-watch prediction error not measured yet"), "result");
  // no result line: numbers mean a result is in (c3.virtual_watch), none means nothing measured yet
  const r = parsed('{"c3": {"virtual_watch": {"median_correlation": 0.81, "n_hits": 10}}, "c4": {"claim": "C4"}}');
  assert.equal(ok(r.entries.get("c3.virtual_watch")).status, "result");
  assert.equal(ok(r.entries.get("c4")).status, "not-measured");
});

test("wording helpers only format", () => {
  assert.equal(chanceWords(0.25), "1 in 4");
  assert.equal(chanceWords(0.2), "1 in 5");
  assert.equal(chanceWords(0.5), "1 in 2");
  assert.equal(chanceWords(0.3), "30%");
  assert.equal(percent(0.0271), "2.7%");
  assert.equal(percent(0.332), "33%");
  assert.equal(percent(0), "0%");
  assert.equal(signed(14.3), "+14.3");
  assert.equal(signed(-2), "−2");
  assert.equal(signed(0), "0");
  assert.equal(shown(1.84), "1.84");
  assert.equal(shown(0.0271), "0.0271");
  assert.equal(shown(0.14835089764666265), "0.148");
  assert.equal(shown(37), "37");
  assert.equal(pWords(0), "below 0.0001 (written as 0)");
  assert.equal(pWords(0.0075), "0.0075");
});

test("CLAIMS.md gives each claim's title, target and script, and C1's day on court", () => {
  const docs = parseClaimsDoc(readFileSync(path.join(process.cwd(), "docs", "showcase", "CLAIMS.md"), "utf8"));
  assert.deepEqual(docs.map((d) => d.id), ["C1", "C2", "C3", "C4", "C5", "C6"]);
  const c1 = docs[0];
  assert.equal(c1.title, "The ghost was right");
  assert.equal(dayIn(bullet(c1, "The test")?.text), "Wed 9 Dec");
  assert.equal(bullet(c1, "Main result")?.subs.length, 4);
  for (const d of docs.slice(1)) {
    assert.ok(bullet(d, "Target"), `${d.id} has a target`);
    assert.ok(bullet(d, "Script"), `${d.id} has a script`);
  }
  assert.equal(dayIn("no day here"), null);
});

test("the loader reads the file GHOST_RESULTS_FILE names, and says when it is missing", () => {
  const before = process.env.GHOST_RESULTS_FILE;
  try {
    process.env.GHOST_RESULTS_FILE = "tests/fixtures/evidence/results-filled.json";
    const filled = loadResults();
    assert.equal(filled.ok, true);
    assert.equal(filled.override, true);
    assert.equal(filled.file, "tests/fixtures/evidence/results-filled.json");
    process.env.GHOST_RESULTS_FILE = "tests/fixtures/evidence/no-such-file.json";
    const missing = loadResults();
    assert.equal(missing.ok, false);
    assert.equal(missing.ok ? "" : missing.kind, "missing");
    delete process.env.GHOST_RESULTS_FILE;
    const real = loadResults();
    assert.equal(real.override, false);
    assert.equal(real.file, "docs/showcase/results.json");
    assert.equal(real.ok, true);
  } finally {
    if (before === undefined) delete process.env.GHOST_RESULTS_FILE;
    else process.env.GHOST_RESULTS_FILE = before;
  }
});
