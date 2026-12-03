// The evidence page's reading of results.json's "model_card" (model-card.ts): Claude's own analysis.
// The fixture, tests/fixtures/evidence/results-model_card.json, is MOCK. It is exactly what
// services/coach/model_card.py writes beside a MOCK card for a fake Claude session (no API, no key):
// services/coach/tests/fake_model_card.py makes it, and test_model_card_results.py fails if it drifts.
// Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/evidence/model-card.test.ts

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { COVERED } from "./cards";
import {
  cardBlocks,
  inlineTokens,
  MODEL_CARD_KEY,
  parseModelCard,
  QUESTION_KEYS,
  shortKey,
  splitRunNumbers,
  tableCells,
  type Block,
  type Inline,
  type ModelCard,
} from "./model-card";
import { parseResults, type Entry, type Json, type JsonObject, type Results, type Slot } from "./results";

const FIXTURES = path.join(process.cwd(), "tests", "fixtures", "evidence");
const read = (name: string) => readFileSync(path.join(FIXTURES, name), "utf8");
const fixture = () => JSON.parse(read("results-model_card.json")) as JsonObject;

function parsed(json: JsonObject): Results {
  const out = parseResults(JSON.stringify(json));
  assert.ok(out.ok, out.ok ? "" : out.reason);
  return out.results;
}

/** The fixture with its model_card changed, read the way the page reads it. */
function slotWith(change: (card: JsonObject) => void): Slot<ModelCard> {
  const json = fixture();
  change(json[MODEL_CARD_KEY] as JsonObject);
  return parseModelCard(parsed(json).entries.get(MODEL_CARD_KEY));
}

function ok<T>(slot: Slot<T>): T {
  assert.equal(slot.state, "ok", slot.state === "invalid" ? slot.reason : slot.state);
  return (slot as { state: "ok"; value: T }).value;
}

function invalid<T>(slot: Slot<T>): string {
  assert.equal(slot.state, "invalid");
  return (slot as { state: "invalid"; reason: string }).reason;
}

const card = () => ok(slotWith(() => {}));

/** Every run-hash token in some blocks, in reading order. */
function runTokens(blocks: Block[]): string[][] {
  const out: string[][] = [];
  const walk = (tokens: Inline[]) => {
    for (const t of tokens) {
      if (t.kind === "runs") out.push(t.hashes);
      else if (t.kind === "strong" || t.kind === "em") walk(t.children);
    }
  };
  for (const b of blocks) {
    if (b.kind === "p" || b.kind === "heading") walk(b.inline);
    else if (b.kind === "list") b.items.forEach((it) => walk(it.inline));
    else if (b.kind === "table") [b.head, ...b.rows].forEach((row) => row.forEach(walk));
    else if (b.kind === "quote") out.push(...runTokens(b.blocks));
  }
  return out;
}

test("nothing written yet: the slot is missing, on today's real file too", () => {
  assert.deepEqual(parseModelCard(undefined), { state: "missing" });
  assert.deepEqual(parseModelCard({ state: "missing" }), { state: "missing" });
  const today = parsed(JSON.parse(read("results-not-measured.json")) as JsonObject);
  assert.deepEqual(parseModelCard(today.entries.get(MODEL_CARD_KEY)), { state: "missing" });
});

test("model_card has its own section, so it is not also an Other card", () => {
  assert.ok(COVERED.has(MODEL_CARD_KEY));
  assert.ok(parsed(fixture()).entries.has(MODEL_CARD_KEY));
});

test("the fixture reads as a MOCK card with its session, model and counts", () => {
  const r = parsed(fixture());
  assert.equal(r.mock, true);
  const c = card();
  assert.equal(c.mock, true);
  assert.equal(c.entry.label, "MOCK");
  assert.equal(c.entry.status, "result");
  assert.match(c.entry.result ?? "", /^MOCK: model card written from 6 runs/);
  assert.equal(c.writtenAt, "2026-12-07T10:42:00+00:00");
  assert.equal(c.player, "player1");
  assert.deepEqual(c.sessions, ["mock-2026-12-05"]);
  assert.deepEqual(c.heldOutSessions, []);
  assert.equal(c.effort, "high");
  assert.equal(c.card, "data/processed/mock/model-card.md");
  assert.equal(c.questionsAsked, 4);
  assert.equal(c.questionsAnswered, 4);
  assert.equal(c.runsMade, 6);
  assert.deepEqual(c.warnings, []);
});

test("a real card's label is kept, and a MOCK entry is flagged by its own label", () => {
  const real = ok(
    slotWith((m) => {
      m.label = "MEASURED";
      m.result = "model card written from 6 runs";
    }),
  );
  assert.equal(real.entry.label, "MEASURED");
  // the file's own "mock": true is the page's to show (results.mock); the entry itself says MEASURED
  assert.equal(real.mock, false);
  const json = fixture();
  delete json.mock;
  const r = parsed(json);
  assert.equal(r.mock, false);
  const lone = ok(parseModelCard(r.entries.get(MODEL_CARD_KEY)));
  assert.equal(lone.mock, true, "the entry's own MOCK label is enough");
});

test("each of the four answers has Claude's words, its numbers and each number's run hashes", () => {
  const c = card();
  assert.deepEqual(c.answers.map((a) => a.question), [...QUESTION_KEYS]);
  const known = new Set(c.runs.map((r) => r.sha12));
  for (const a of c.answers) {
    assert.ok(a.asked.length > 20, `(${a.question}) carries the question as asked`);
    assert.match(a.heading ?? "", new RegExp(`^\\(${a.question}\\)`));
    assert.ok(a.text && a.text.length > 0);
    assert.ok(a.numbers.length > 0);
    for (const n of a.numbers) {
      assert.ok(n.runs.length > 0, `${n.written} in (${a.question}) has a run`);
      for (const h of n.runs) assert.ok(known.has(h), `${h} is one of the entry's runs`);
    }
    // the hashes drawn in the text are the ones the entry lists for that answer, in the same order
    assert.deepEqual(runTokens(cardBlocks(a.text)), a.numbers.map((n) => n.runs));
    assert.ok(a.runs.every((h) => c.runs.find((r) => r.sha12 === h)?.question === a.question));
  }
  const c3 = c.answers[2];
  assert.deepEqual(c3.numbers.map((n) => n.written), ["-0.12", "23", "0.58"]);
  assert.deepEqual(c3.numbers[0].runs, c3.runs);
});

test("what it cannot predict, and the rest of the card, are kept as Claude wrote them", () => {
  const c = card();
  assert.ok(c.cannotPredict);
  assert.equal(c.cannotPredict.heading, "What it cannot predict");
  assert.equal(c.cannotPredict.foundBy, "heading");
  const blocks = cardBlocks(c.cannotPredict.text);
  assert.equal(blocks.length, 1);
  assert.equal(blocks[0].kind, "list");
  assert.equal((blocks[0] as Extract<Block, { kind: "list" }>).items.length, 4);
  assert.deepEqual(c.cannotPredict.numbers.map((n) => n.written), ["0.62", "0.58"]);
  assert.equal(c.otherSections.length, 1);
  assert.match(c.otherSections[0].heading ?? "", /^Model card/);
});

test("every run has its purpose, its saved script, its hash and the numbers it returned", () => {
  const c = card();
  assert.equal(c.runs.length, 6);
  assert.deepEqual(c.runs.map((r) => r.question), [null, "a", "b", "c", "d", "d"]);
  for (const r of c.runs) {
    assert.match(r.sha12, /^[0-9a-f]{12}$/);
    assert.equal(r.sha256?.slice(0, 12), r.sha12);
    assert.ok(r.purpose.length > 0);
    assert.ok(r.script?.endsWith(`-${r.sha12}/code.py`), r.script ?? "no script");
    assert.equal(r.label, "MOCK");
    assert.equal(r.rows, 24);
    assert.equal(r.heldOutIncluded, false);
    assert.equal(r.numbersLeftOut, 0);
    // every number the checker holds from the run is listed (none left out), and the script's own come first apart
    assert.equal(r.numbers.length, r.numbersReturned);
    const { returned, header } = splitRunNumbers(r.numbers);
    assert.equal(returned.length + header.length, r.numbers.length);
    assert.ok(returned.length > 0);
    assert.ok(returned.every((n) => n.key.startsWith("result.")));
    assert.ok(header.some((n) => n.key === "rows"));
  }
  const rollRate = c.runs[3];
  const r = splitRunNumbers(rollRate.numbers).returned.find((n) => n.key === "result.r");
  assert.deepEqual(r, { key: "result.r", value: -0.118, unit: null, quoted: true });
  assert.equal(shortKey("result.r"), "r");
  assert.equal(shortKey("rows"), "rows");
  // a number in the run's own purpose line is not one the script computed
  const range = splitRunNumbers(c.runs[4].numbers);
  assert.deepEqual(range.header.map((n) => n.key), ["purpose", "rows"]);
});

test("the number check's verdict is read as written", () => {
  const check = card().numberCheck;
  assert.ok(check);
  assert.equal(check.verdict, "passed");
  assert.equal(check.numbers, 36);
  assert.equal(check.withRunHash, 36);
  assert.deepEqual(check.withoutRunHash, []);
  assert.equal(check.draftsSentBack, 0);
  assert.equal(check.numbersSentBack, 0);
  assert.equal(check.checker, "services/coach/numbers.py");
  assert.match(check.rule ?? "", /refuses a card/);
});

test("an answer with no section of its own stays in the list, with no words", () => {
  const c = ok(
    slotWith((m) => {
      const b = (m.answers as JsonObject[])[1];
      b.heading = null;
      b.text = null;
      b.numbers = [];
    }),
  );
  assert.equal(c.answers[1].text, null);
  assert.equal(c.answers[1].heading, null);
  assert.equal(c.answers[0].text === null, false);
  assert.equal(ok(slotWith((m) => (m.cannot_predict = null))).cannotPredict, null);
});

test("answers not in the writer's shape: the whole entry can't be read, with the reason", () => {
  const cases: Array<[string, (m: JsonObject) => void, RegExp]> = [
    ["no answers", (m) => delete m.answers, /model_card\.answers should be a list/],
    ["answers is not a list", (m) => (m.answers = "four"), /model_card\.answers should be a list/],
    ["an empty list", (m) => (m.answers = []), /one answer per question/],
    ["a question twice", (m) => ((m.answers as JsonObject[])[1].question = "a"), /no question twice/],
    ["an unknown question", (m) => ((m.answers as JsonObject[])[0].question = "e"), /answers\[0\]\.question should be one of a, b, c, d/],
    ["no question text", (m) => delete (m.answers as JsonObject[])[2].asked, /answers\[2\]\.asked should be text/],
    ["a number with no words", (m) => (((m.answers as JsonObject[])[0].numbers as JsonObject[])[0].written = 1.9), /answers\[0\]\.numbers\[0\]\.written should be text/],
    ["a hash that is not a hash", (m) => (((m.answers as JsonObject[])[0].numbers as JsonObject[])[0].runs = ["latest"]), /run hashes of 12 hex characters/],
    ["text that is a number", (m) => ((m.answers as JsonObject[])[3].text = 4), /answers\[3\]\.text should be text or null/],
  ];
  for (const [name, change, reason] of cases) assert.match(invalid(slotWith(change)), reason, name);
});

test("an entry that is not an object, or has no result line, is invalid and never a crash", () => {
  for (const bad of [null, 3, "written", [1, 2], {}] as Json[]) {
    const json = fixture();
    json[MODEL_CARD_KEY] = bad;
    const slot = parseModelCard(parsed(json).entries.get(MODEL_CARD_KEY));
    assert.equal(slot.state, "invalid", JSON.stringify(bad));
  }
  const passedOn: Slot<Entry> = { state: "invalid", reason: "model_card should be an object", raw: null };
  assert.equal(parseModelCard(passedOn), passedOn);
});

test("a bad optional part is left out with a warning, and the answers still show", () => {
  const cases: Array<[string, (m: JsonObject) => void, RegExp, (c: ModelCard) => void]> = [
    ["runs", (m) => (m.runs = { a: 1 }), /model_card\.runs should be a list, so it is left out/, (c) => assert.deepEqual(c.runs, [])],
    ["one bad run", (m) => ((m.runs as JsonObject[])[2].sha12 = "288f"), /runs\[2\]\.sha12 should be 12 hex characters/, (c) => assert.deepEqual(c.runs, [])],
    ["a run's number", (m) => ((((m.runs as JsonObject[])[0].numbers as JsonObject[])[1].value = "23")), /runs\[0\]\.numbers\[1\]\.value should be a number/, (c) => assert.deepEqual(c.runs, [])],
    ["cannot_predict", (m) => (m.cannot_predict = "wall side"), /model_card\.cannot_predict should be an object/, (c) => assert.equal(c.cannotPredict, null)],
    ["other_sections", (m) => (m.other_sections = [{ heading: 1 }]), /other_sections\[0\]\.heading should be text or null/, (c) => assert.deepEqual(c.otherSections, [])],
    ["number_check", (m) => delete m.number_check, /model_card\.number_check should be an object/, (c) => assert.equal(c.numberCheck, null)],
    ["number_check.numbers", (m) => ((m.number_check as JsonObject).numbers = -1), /number_check\.numbers should be a whole number/, (c) => assert.equal(c.numberCheck, null)],
    ["written_at", (m) => (m.written_at = 20261207), /model_card\.written_at should be text or null/, (c) => assert.equal(c.writtenAt, null)],
    ["sessions", (m) => (m.sessions = "mock"), /model_card\.sessions should be a list of text/, (c) => assert.deepEqual(c.sessions, [])],
    ["runs_made", (m) => (m.runs_made = 6.5), /model_card\.runs_made should be a whole number/, (c) => assert.equal(c.runsMade, null)],
  ];
  for (const [name, change, warning, check] of cases) {
    const c = ok(slotWith(change));
    assert.equal(c.warnings.length, 1, name);
    assert.match(c.warnings[0], warning, name);
    assert.equal(c.answers.length, 4, name);
    check(c);
  }
});

test("inline: the hash span after a number becomes a runs token, and other code stays code", () => {
  assert.deepEqual(inlineTokens("r = -0.12 `[run df722522c239]` over 23 `[run 868b4352bba1, run d30e24e4cb4a]` hits"), [
    { kind: "text", text: "r = -0.12 " },
    { kind: "runs", hashes: ["df722522c239"] },
    { kind: "text", text: " over 23 " },
    { kind: "runs", hashes: ["868b4352bba1", "d30e24e4cb4a"] },
    { kind: "text", text: " hits" },
  ]);
  assert.deepEqual(inlineTokens("`shoulder_turn_deg` and `[run latest]`"), [
    { kind: "code", text: "shoulder_turn_deg" },
    { kind: "text", text: " and " },
    { kind: "code", text: "[run latest]" },
  ]);
});

test("inline: bold, italics, escapes and links, with snake_case left alone", () => {
  assert.deepEqual(inlineTokens("does **not** count"), [
    { kind: "text", text: "does " },
    { kind: "strong", children: [{ kind: "text", text: "not" }] },
    { kind: "text", text: " count" },
  ]);
  assert.deepEqual(inlineTokens("the *late* block and _retest_"), [
    { kind: "text", text: "the " },
    { kind: "em", children: [{ kind: "text", text: "late" }] },
    { kind: "text", text: " block and " },
    { kind: "em", children: [{ kind: "text", text: "retest" }] },
  ]);
  assert.deepEqual(inlineTokens("wall_y_m and speed_launch_mps"), [{ kind: "text", text: "wall_y_m and speed_launch_mps" }]);
  assert.deepEqual(inlineTokens("2 * 3 = 6, a lone * stays"), [{ kind: "text", text: "2 * 3 = 6, a lone * stays" }]);
  assert.deepEqual(inlineTokens("5 \\* 2 and \\_x\\_"), [{ kind: "text", text: "5 * 2 and _x_" }]);
  assert.deepEqual(inlineTokens("see [the card](docs/showcase/model-card.md)."), [
    { kind: "text", text: "see " },
    { kind: "text", text: "the card" },
    { kind: "text", text: "." },
  ]);
  assert.deepEqual(inlineTokens("**Wall side.** p = 0.62 `[run 868b4352bba1]`"), [
    { kind: "strong", children: [{ kind: "text", text: "Wall side." }] },
    { kind: "text", text: " p = 0.62 " },
    { kind: "runs", hashes: ["868b4352bba1"] },
  ]);
  assert.deepEqual(inlineTokens("an unclosed `span and **bold"), [{ kind: "text", text: "an unclosed `span and **bold" }]);
  assert.deepEqual(inlineTokens(""), []);
});

test("table cells split at | outside code spans", () => {
  assert.deepEqual(tableCells("| Ball speed | 1.9 m/s `[run 288f28d9d97d, run 868b4352bba1]` | 0.004 |"), [
    "Ball speed",
    "1.9 m/s `[run 288f28d9d97d, run 868b4352bba1]`",
    "0.004",
  ]);
  assert.deepEqual(tableCells("a | `x | y` | b \\| c"), ["a", "`x | y`", "b | c"]);
  assert.deepEqual(tableCells("| one |  | three |"), ["one", "", "three"]);
});

test("blocks: answer (a) is a paragraph, a table with hashes in its cells, a paragraph and a sub-heading", () => {
  const a = card().answers[0];
  const blocks = cardBlocks(a.text ?? "");
  assert.deepEqual(blocks.map((b) => b.kind), ["p", "table", "p", "heading", "p"]);
  const table = blocks[1] as Extract<Block, { kind: "table" }>;
  assert.equal(table.head.length, 4);
  assert.equal(table.rows.length, 3);
  assert.ok(table.rows.every((row) => row.length === 4));
  assert.deepEqual(table.rows[0][1], [
    { kind: "text", text: "1.9 m/s " },
    { kind: "runs", hashes: ["288f28d9d97d", "868b4352bba1"] },
  ]);
  const sub = blocks[3] as Extract<Block, { kind: "heading" }>;
  assert.equal(sub.level, 3);
  assert.deepEqual(sub.inline, [{ kind: "text", text: "How it was tested" }]);
});

test("blocks: lists, wrapped lines, quotes, code fences and rules", () => {
  const text = [
    "A first line",
    "that wraps.",
    "",
    "- one",
    "  still one",
    "  - nested",
    "",
    "- two",
    "",
    "1. first",
    "2) second",
    "",
    "> a quote",
    "> - with a list",
    "",
    "---",
    "",
    "```python",
    "# not a heading",
    "result = {'r': 1}",
    "```",
    "#### Deep heading ##",
    "| not | a table",
    "last | line",
  ].join("\r\n");
  const blocks = cardBlocks(text);
  assert.deepEqual(blocks.map((b) => b.kind), ["p", "list", "list", "quote", "code", "heading", "p"]);
  assert.deepEqual(blocks[0], { kind: "p", inline: [{ kind: "text", text: "A first line that wraps." }] });
  const bullets = blocks[1] as Extract<Block, { kind: "list" }>;
  assert.equal(bullets.ordered, false);
  assert.deepEqual(bullets.items, [
    { depth: 0, inline: [{ kind: "text", text: "one still one" }] },
    { depth: 1, inline: [{ kind: "text", text: "nested" }] },
    { depth: 0, inline: [{ kind: "text", text: "two" }] },
  ]);
  const numbered = blocks[2] as Extract<Block, { kind: "list" }>;
  assert.equal(numbered.ordered, true);
  assert.equal(numbered.items.length, 2);
  const quote = blocks[3] as Extract<Block, { kind: "quote" }>;
  assert.deepEqual(quote.blocks.map((b) => b.kind), ["p", "list"]);
  assert.deepEqual(blocks[4], { kind: "code", text: "# not a heading\nresult = {'r': 1}" });
  assert.deepEqual(blocks[5], { kind: "heading", level: 4, inline: [{ kind: "text", text: "Deep heading" }] });
  assert.deepEqual(blocks[6], { kind: "p", inline: [{ kind: "text", text: "| not | a table last | line" }] });
  assert.deepEqual(cardBlocks(""), []);
  assert.deepEqual(cardBlocks("\n\n  \n"), []);
});
