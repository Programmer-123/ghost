// The evidence page's reading of `eyes_vs_instruments` (eyes.ts). The fixture
// tests/fixtures/evidence/results-eyes_vs_instruments.json is MOCK: the shared MOCK fixture's c1 and vision_eval,
// with the entry scripts/vision_eval.py's own eyes_vs_instruments() makes from them. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/evidence/eyes.test.ts

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { COVERED } from "./cards";
import { agreesWithC1, EYES_KEY, parseEyes, type Eyes } from "./eyes";
import { bullet, parseClaimsDoc, parseEntry, parseResults, type JsonObject, type Results, type Slot } from "./results";

const FIXTURES = path.join(process.cwd(), "tests", "fixtures", "evidence");
const read = (name: string) => readFileSync(path.join(FIXTURES, name), "utf8");
const FILLED = "results-eyes_vs_instruments.json";

function parsed(text: string): Results {
  const out = parseResults(text);
  assert.ok(out.ok, out.ok ? "" : out.reason);
  return out.results;
}

function ok(slot: Slot<Eyes>): Eyes {
  assert.equal(slot.state, "ok", slot.state === "invalid" ? slot.reason : slot.state);
  return (slot as { state: "ok"; value: Eyes }).value;
}

const filled = () => parseEyes(parsed(read(FILLED)).entries.get(EYES_KEY));

/** The fixture's entry with one change, read the way the page reads it. */
function entryWith(change: (e: JsonObject) => void): Slot<Eyes> {
  const data = JSON.parse(read(FILLED)) as JsonObject;
  const entry = structuredClone(data[EYES_KEY]) as JsonObject;
  change(entry);
  return parseEyes(parseEntry(EYES_KEY, entry));
}

const reason = (slot: Slot<Eyes>) => (slot.state === "invalid" ? slot.reason : "");

test("before the trials there is no entry, and the page says not measured yet instead of failing", () => {
  for (const text of [read("results-not-measured.json"), read("results-filled.json"), readFileSync(path.join(process.cwd(), "docs", "showcase", "results.json"), "utf8")]) {
    assert.deepEqual(parseEyes(parsed(text).entries.get(EYES_KEY)), { state: "missing" });
  }
  assert.deepEqual(parseEyes(undefined), { state: "missing" });
  assert.deepEqual(parseEyes({ state: "missing" }), { state: "missing" });
});

test("after the trials (MOCK fixture): both counts, the bar and the paired table come through as written", () => {
  const r = parsed(read(FILLED));
  assert.equal(r.mock, true);
  const e = ok(parseEyes(r.entries.get(EYES_KEY)));
  assert.deepEqual(e.warnings, []);
  assert.equal(e.entry.mock, true);
  assert.equal(e.entry.status, "result", "it has no bar of its own, so the chip never says met or missed");
  assert.equal(e.fault_trials, 16);
  assert.equal(e.trials_played, 20);
  assert.deepEqual(
    { right: e.instruments.right, of: e.instruments.of, bar: e.instruments.bar, chance: e.instruments.chance, met: e.instruments.met, p: e.instruments.p_value },
    { right: 9, of: 16, bar: 8, chance: 0.25, met: true, p: 0.0075 },
  );
  assert.deepEqual(e.instruments.wilson_95, [0.332, 0.769]);
  assert.equal(e.instruments.label, "RULES baseline");
  assert.deepEqual(
    { right: e.eyes.right, of: e.eyes.of, bar: e.eyes.bar, chance: e.eyes.chance, met: e.eyes.met, p: e.eyes.p_value },
    { right: 11, of: 16, bar: 8, chance: 0.25, met: true, p: 0.0003 },
  );
  assert.deepEqual(e.eyes.even_guess, { chance: 0.2, p_value: 0, bar: 7 });
  assert.equal(e.eyes.said_play_normally, 2);
  assert.equal(e.eyes.no_answer, 1);
  assert.deepEqual(e.paired, { of: 16, both_right: 8, only_instruments_right: 1, only_eyes_right: 3, both_wrong: 4, discordant: 4, mcnemar_p: 0.625, alpha: 0.05, differ: false });
  assert.match(e.reading ?? "", /^Both reached the bar of 8\. The eyes alone named the fault/);
  assert.equal(e.trials.length, 16);
  assert.ok(e.trials.every((t) => t.condition !== "normal"), "play-normally trials are not in it");
  assert.deepEqual(e.by_condition.map(([c]) => c), ["late", "early", "open", "closed"]);
  assert.equal(e.commitment?.status, "verified");
  assert.equal(e.commitment?.verified, true);
  assert.equal(e.session, "2026-12-09-trial");
  assert.ok(e.entry.rule?.includes("never instead of it"));
});

test("the fixture's entry is the one its own c1 and vision_eval give", () => {
  const data = JSON.parse(read(FILLED)) as { c1: { trials: JsonObject[]; named_fault: JsonObject }; vision_eval: { trials: JsonObject[] } };
  const e = ok(filled());
  assert.equal(e.instruments.right, data.c1.named_fault.right);
  assert.equal(e.instruments.of, data.c1.named_fault.of);
  const coach = new Map(data.c1.trials.map((t) => [t.trial as string, t]));
  const vision = new Map(data.vision_eval.trials.map((t) => [t.trial as string, t]));
  for (const t of e.trials) {
    assert.equal(t.instruments_right, coach.get(t.trial)?.named_fault, `${t.trial}: the coach's right or wrong is c1's`);
    assert.equal(t.instruments_fix, coach.get(t.trial)?.fix ?? null);
    assert.equal(t.eyes_said, vision.get(t.trial)?.said ?? null);
    assert.equal(t.eyes_right, vision.get(t.trial)?.right, `${t.trial}: the eyes' right or wrong is vision_eval's`);
    assert.equal(t.condition, vision.get(t.trial)?.given);
  }
  // "play normally" on a fault trial and a refusal are misses
  assert.equal(e.trials.find((t) => t.trial === "T10")?.eyes_said, "normal");
  assert.equal(e.trials.find((t) => t.trial === "T10")?.eyes_right, false);
  assert.equal(e.trials.find((t) => t.trial === "T19")?.eyes_said, null);
  assert.equal(e.trials.find((t) => t.trial === "T19")?.eyes_status, "refused");
});

test("the instruments' count is checked against C1's own in the same file", () => {
  const r = parsed(read(FILLED));
  const e = ok(parseEyes(r.entries.get(EYES_KEY)));
  assert.deepEqual(agreesWithC1(e, r.c1), { agrees: true });
  const data = JSON.parse(read(FILLED)) as { c1: { named_fault: JsonObject } };
  data.c1.named_fault.right = 10;
  const changed = agreesWithC1(e, parsed(JSON.stringify(data)).c1);
  assert.equal(changed.agrees, false);
  assert.match(changed.agrees ? "" : changed.why, /c1\.named_fault now says 10 of 16.*beside 9 of 16/);
  const none = agreesWithC1(e, parsed(read("results-not-measured.json")).c1);
  assert.equal(none.agrees, false);
  assert.match(none.agrees ? "" : none.why, /no scored trials/);
  assert.equal(agreesWithC1(e, { state: "missing" }).agrees, false);
});

test("the key has its own section, so it is not shown again as an Other card", () => {
  assert.equal(COVERED.has(EYES_KEY), true);
  assert.equal(EYES_KEY, "eyes_vs_instruments");
  assert.ok(parsed(read(FILLED)).entries.has(EYES_KEY));
});

test("an entry that breaks its writer's shape is refused, naming the key, and nothing of it is shown", () => {
  assert.equal(parseEyes(parseEntry(EYES_KEY, "met")).state, "invalid");
  assert.equal(parseEyes(parseEntry(EYES_KEY, [1, 2])).state, "invalid");
  assert.match(reason(entryWith((e) => delete e.result)), /eyes_vs_instruments\.result/);
  assert.match(reason(entryWith((e) => delete e.paired)), /eyes_vs_instruments\.paired should be an object/);
  assert.match(reason(entryWith((e) => delete e.eyes)), /eyes_vs_instruments\.eyes should be an object/);
  assert.match(reason(entryWith((e) => ((e.eyes as JsonObject).right = 17))), /eyes_vs_instruments\.eyes\.right/);
  assert.match(reason(entryWith((e) => ((e.instruments as JsonObject).right = "nine"))), /eyes_vs_instruments\.instruments\.right should be a number/);
  assert.match(reason(entryWith((e) => ((e.eyes as JsonObject).wilson_95 = [0.9, 0.1]))), /wilson_95/);
  assert.match(reason(entryWith((e) => ((e.paired as JsonObject).mcnemar_p = 1.5))), /paired\.mcnemar_p should be between 0 and 1/);
  assert.match(reason(entryWith((e) => ((e.eyes as JsonObject).chance = 25))), /eyes\.chance should be between 0 and 1/);
});

test("counts that don't add up are refused: the two sides and the table are about the same trials", () => {
  assert.match(reason(entryWith((e) => ((e.paired as JsonObject).both_wrong = 5))), /four counts that add up to paired\.of/);
  assert.match(reason(entryWith((e) => ((e.eyes as JsonObject).right = 12))), /both_right plus only_eyes_right equal to eyes\.right/);
  assert.match(reason(entryWith((e) => ((e.instruments as JsonObject).right = 8))), /both_right plus only_instruments_right equal to instruments\.right/);
  assert.match(reason(entryWith((e) => ((e.eyes as JsonObject).of = 20))), /the same number of trials/);
  assert.match(reason(entryWith((e) => ((e.paired as JsonObject).discordant = 2))), /paired\.discordant/);
  assert.match(reason(entryWith((e) => (e.fault_trials = 12))), /fault_trials/);
});

test("an optional part in the wrong shape is left out with a warning, and the counts still show", () => {
  const e = ok(
    entryWith((x) => {
      (x.trials as JsonObject[])[0].condition = "normal"; // a play-normally trial has no place in it
      (x.order_commitment as JsonObject).status = 7;
      (x.by_condition as JsonObject).late = "three";
    }),
  );
  assert.deepEqual(e.trials, []);
  assert.deepEqual(e.by_condition, []);
  assert.equal(e.commitment, null);
  assert.equal(e.warnings.length, 3);
  assert.ok(e.warnings.some((w) => w.includes("eyes_vs_instruments.trials[0].condition")));
  assert.ok(e.warnings.some((w) => w.includes("eyes_vs_instruments.order_commitment.status")));
  assert.ok(e.warnings.some((w) => w.includes("eyes_vs_instruments.by_condition.late")));
  assert.equal(e.eyes.right, 11);
  assert.equal(e.paired.mcnemar_p, 0.625);
  // rows that don't add up to the counts, or a trial twice, are left out too
  const short = ok(entryWith((x) => (x.trials as JsonObject[]).pop()));
  assert.deepEqual(short.trials, []);
  assert.match(short.warnings[0], /one row per fault trial \(16\), not 15/);
  const flipped = ok(entryWith((x) => ((x.trials as JsonObject[])[0].eyes_right = false)));
  assert.match(flipped.warnings[0], /rows that add up to the two counts/);
  // without the optional parts the entry still reads
  const bare = ok(
    entryWith((x) => {
      delete x.trials;
      delete x.by_condition;
      delete x.order_commitment;
      delete x.reading;
      delete (x.eyes as JsonObject).even_guess;
    }),
  );
  assert.deepEqual(bare.warnings, []);
  assert.equal(bare.reading, null);
  assert.equal(bare.eyes.even_guess, null);
});

test("a real entry is not MOCK, and a MOCK one says so by its label or its result line", () => {
  const real = ok(
    entryWith((x) => {
      x.label = "MEASURED";
      x.result = String(x.result).replace(/^MOCK: /, "");
    }),
  );
  assert.equal(real.entry.mock, false);
  assert.equal(real.entry.status, "result");
  assert.equal(ok(entryWith((x) => (x.label = "MEASURED"))).entry.mock, true, "the result line still starts MOCK:");
});

test("CLAIMS.md holds the rule the not-measured state quotes", () => {
  const docs = parseClaimsDoc(readFileSync(path.join(process.cwd(), "docs", "showcase", "CLAIMS.md"), "utf8"));
  const rule = bullet(docs.find((d) => d.id === "C1"), "Beside C1");
  assert.ok(rule, "C1 has a 'Beside C1' paragraph");
  assert.match(rule.text, /^eyes against instruments\./);
  assert.match(rule.text, /never instead of it/);
  assert.match(rule.text, /the eyes alone named the fault/);
});
