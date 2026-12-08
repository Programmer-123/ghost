// "Assumed against measured" on the evidence page: how physics-check.ts reads results.json's physics_check, and
// what physics-check-section.tsx then says. Reported only: the coach keeps the assumed slope, so no entry, old
// or new, makes the page show a lock, a lock command or a switch.
// The fixture tests/fixtures/evidence/results-physics_check.json is MOCK, written by the script itself:
//   cd services && python ../scripts/physics_check.py --mock --results ../tests/fixtures/evidence/results-physics_check.json
// Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/evidence/physics-check.test.ts

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import * as React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { COVERED } from "./cards";
import {
  CASE_WORDS,
  intervalCase,
  intervalSentence,
  OLDER_ENTRY,
  parsePhysicsCheck,
  PHYSICS_CASES,
  PHYSICS_COMMAND,
  PHYSICS_COMMAND_BOTH,
  PHYSICS_FILES,
  PHYSICS_KEY,
  physicsMock,
  plain,
  REPORTED_ONLY,
  span,
  type Interval,
  type PhysicsCase,
  type PhysicsCheck,
} from "./physics-check";
import { parseResults, type Entry, type Json, type JsonObject, type Slot } from "./results";

const FIXTURES = path.join(process.cwd(), "tests", "fixtures", "evidence");
const fixture = () => JSON.parse(readFileSync(path.join(FIXTURES, "results-physics_check.json"), "utf8")) as JsonObject;

/** The page's own route: the whole file through parseResults, then this section's key. */
function slotOf(file: JsonObject): Slot<Entry> | undefined {
  const out = parseResults(JSON.stringify(file));
  assert.ok(out.ok, out.ok ? "" : out.reason);
  return out.results.entries.get(PHYSICS_KEY);
}

function ok(file: JsonObject): PhysicsCheck {
  const parsed = parsePhysicsCheck(slotOf(file));
  assert.equal(parsed.state, "ok", parsed.state === "invalid" ? parsed.reason : parsed.state);
  return (parsed as { state: "ok"; value: PhysicsCheck }).value;
}

/** The fixture with one part of physics_check changed. */
function changed(edit: (entry: JsonObject) => void): JsonObject {
  const file = fixture();
  edit(file[PHYSICS_KEY] as JsonObject);
  return file;
}

const part = (entry: JsonObject, key: string) => entry[key] as JsonObject;

/** The fixture with its slope's interval moved, and the case the script would name for it. */
function withInterval(iv: Interval, named: string, slope = (iv[0] + iv[1]) / 2): JsonObject {
  return changed((e) => {
    Object.assign(part(e, "slope"), { slope, interval80: iv, excludes_assumed: !(iv[0] <= -0.3 && -0.3 <= iv[1]), interval_includes_zero: iv[0] <= 0 && 0 <= iv[1] });
    e.verdict = { switch: false, case: named, words: `reported only: the fitted slope's 80% interval (${iv[0]} to ${iv[1]}) is set beside the ASSUMED -0.3; the coach keeps the ASSUMED -0.3` };
  });
}

/** One interval for each case, the same five as the script's own tests (services/coach/tests/test_physics_check.py). */
const INTERVALS: Array<[PhysicsCase, Interval]> = [
  ["steeper", [-0.525, -0.475]],
  ["includes", [-0.325, -0.275]],
  ["shallower", [-0.175, -0.125]],
  ["reaches_zero", [-0.025, 0.025]],
  ["other_sign", [0.375, 0.425]],
];

// ---- an entry an older run of the script wrote, under the switch rule dropped on 3 Dec 2026 ---------------

const OLD_RULE =
  "docs/showcase/CLAIMS.md (C2), fixed 3 Dec 2026 before any counted data: at Sunday's lock (Sun 6 Dec 2026, 21:30 London time), if the fitted slope's 80% interval excludes the ASSUMED -0.3, the RULES height model uses the fitted slope, with the slope's own interval as its range in place of AIM_K_SPREAD. Otherwise it keeps -0.3. The slope comes from the data days only, never trial data. The launch-angle check is reported only.";
const OLD_VERDICT = {
  switch: true,
  words: "switch to the FITTED slope -0.259: its 80% interval (-0.276 to -0.24) excludes the ASSUMED -0.3",
  applies: "this is the verdict on these rows; it takes effect only when `scripts/physics_check.py --lock` writes it, on Sunday by Sun 6 Dec 2026, 21:30 London time",
};
const LOCKED = { locked: true, locked_at: "2026-12-06T21:10:00+00:00", deadline: "2026-12-06T21:30:00+00:00", sessions: ["2026-12-05-data1", "2026-12-06-data2"], assumed_slope: -0.3, n_hits: 371, n_blocks: 20, file: "data/processed/baselines/player1.height-slope.json" };
/** The lock block in each state the older script wrote, then two it never did. None of them is read. */
const OLD_LOCKS: Array<[string, Json]> = [
  ["no lock written yet", { locked: false, deadline: "2026-12-06T21:30:00+00:00", in_use: "the ASSUMED slope -0.3: no lock has been written" }],
  ["a lock that switched", { ...LOCKED, switched: true, why: "switch to the FITTED slope", slope: -0.21, interval80: [-0.26, -0.17], in_use: "the FITTED slope -0.21, with its 80% interval as the range" }],
  ["a lock that kept -0.3", { ...LOCKED, switched: false, why: "keep the ASSUMED -0.3: no fitted slope to compare", slope: null, interval80: null, in_use: "the ASSUMED slope -0.3" }],
  ["a switched lock with no slope", { locked: true, switched: true, slope: null, interval80: null }],
  ["a lock that is not an object", "soon"],
];

function olderEntry(lock: Json): JsonObject {
  return changed((e) => {
    e.rule = OLD_RULE;
    e.result = String(e.result).replace(/reported only: .*$/, `switch rule: ${OLD_VERDICT.words}`);
    e.verdict = { ...OLD_VERDICT };
    e.lock = lock;
    delete part(e, "slope").reported_only;
  });
}

// ---- reading the entry ---------------------------------------------------------------------------------------

test("the script's own MOCK entry reads through, every number as written", () => {
  const raw = fixture()[PHYSICS_KEY] as JsonObject;
  const check = ok(fixture());
  assert.equal(check.entry.label, "MOCK");
  assert.equal(check.entry.mock, true);
  assert.equal(physicsMock(check, false), true);
  assert.equal(check.entry.status, "result");
  assert.match(check.entry.rule ?? "", /\(C2\): reported only\. The RULES height model keeps the ASSUMED -0\.3/);
  assert.deepEqual(check.sessions, part(raw, "inputs").sessions);
  assert.equal(check.clean_drives, part(raw, "inputs").clean_drives);
  assert.equal(check.draws, 10000);
  assert.equal(check.seed, 20261206);
  assert.match(check.code_sha12 ?? "", /^[0-9a-f]{12}$/);

  const launch = part(raw, "launch");
  assert.equal(check.launch.reported, true);
  assert.equal(check.launch.assumed_deg, 12);
  assert.equal(check.launch.median_deg, launch.median_deg);
  assert.deepEqual(check.launch.median_interval80_deg, launch.median_interval80_deg);
  assert.equal(check.launch.values_deg.length, check.launch.n_hits);
  assert.deepEqual(check.launch.values_deg, launch.values_deg);
  assert.equal(check.launch.normal_blocks?.median_deg, (launch.normal_blocks as JsonObject).median_deg);
  assert.match(check.launch.assumed_used_by ?? "", /showcase coach never uses it/);

  const slope = part(raw, "slope");
  assert.equal(check.slope.reported, true);
  assert.equal(check.slope.assumed, -0.3);
  assert.deepEqual(check.slope.assumed_range, [-0.45, -0.15]);
  assert.equal(check.slope.slope, slope.slope);
  assert.deepEqual(check.slope.interval80, slope.interval80);
  assert.equal(check.slope.points.length, check.slope.n_hits);
  assert.deepEqual(check.slope.points[0], (slope.points as Json[])[0]);

  // Reported only: the verdict names where the interval lies and never says switch, and the entry holds no lock.
  assert.equal(raw.lock, undefined);
  assert.equal(slope.reported_only, true);
  assert.deepEqual(check.verdict, { switch: false, case: "shallower", words: part(raw, "verdict").words });
  assert.match(check.verdict.words, /^reported only: .*; the coach keeps the ASSUMED -0\.3$/);
  assert.equal(check.older, false);
  assert.equal(intervalSentence(check), CASE_WORDS.shallower.interval);
});

test("no physics_check key reads not measured yet, and so does a file with nothing in it", () => {
  assert.deepEqual(parsePhysicsCheck(undefined), { state: "missing" });
  assert.deepEqual(parsePhysicsCheck({ state: "missing" }), { state: "missing" });
  const today = JSON.parse(readFileSync(path.join(FIXTURES, "results-not-measured.json"), "utf8")) as JsonObject;
  assert.deepEqual(parsePhysicsCheck(slotOf(today)), { state: "missing" });
  assert.equal(physicsMock(null, false), false);
  assert.equal(physicsMock(null, true), true);
});

test("an entry in another shape can't be read: it never throws, and it says which field", () => {
  const cases: Array<[string, (e: JsonObject) => void, RegExp]> = [
    ["no slope", (e) => delete e.slope, /physics_check\.slope should be an object/],
    ["a launch that is a list", (e) => (e.launch = [1, 2]), /physics_check\.launch should be an object/],
    ["a median that is text", (e) => (part(e, "launch").median_deg = "9.1"), /launch\.median_deg should be a number/],
    ["an interval the wrong way round", (e) => (part(e, "slope").interval80 = [-0.2, -0.3]), /slope\.interval80 should be \[low, high\]/],
    ["a reported slope with no interval", (e) => (part(e, "slope").interval80 = null), /slope\.interval80 should be \[low, high\], because/],
    ["a point that is not a pair", (e) => (part(e, "slope").points = [[1, 2], [3]]), /slope\.points should be a list of \[roll, launch\] pairs/],
    ["launch angles that are not numbers", (e) => (part(e, "launch").values_deg = [9.1, null]), /launch\.values_deg should be a list of numbers/],
    ["no verdict words", (e) => (part(e, "verdict").words = ""), /verdict\.words/],
    ["a switch that is not yes or no", (e) => (part(e, "verdict").switch = "yes"), /verdict\.switch should be true or false/],
    ["a negative count", (e) => (part(e, "slope").n_hits = -3), /slope\.n_hits should be a whole number/],
    ["a case the entry's own interval contradicts", (e) => (part(e, "verdict").case = "steeper"), /verdict\.case should be "shallower", which is where slope\.interval80 lies/],
    ["no slope named beside a reported slope", (e) => (part(e, "verdict").case = "no_slope"), /verdict\.case should be "shallower"/],
    ["a case named with no slope reported", (e) => Object.assign(part(e, "slope"), { reported: false, why: "too few" }), /verdict\.case should be "no_slope", because no slope is reported/],
  ];
  for (const [name, edit, reason] of cases) {
    const parsed = parsePhysicsCheck(slotOf(changed(edit)));
    assert.equal(parsed.state, "invalid", name);
    assert.match(parsed.state === "invalid" ? parsed.reason : "", reason, name);
  }
  const notAnObject = parsePhysicsCheck(slotOf({ [PHYSICS_KEY]: "soon" }));
  assert.equal(notAnObject.state, "invalid");
  const empty = parsePhysicsCheck(slotOf({ [PHYSICS_KEY]: {} }));
  assert.equal(empty.state, "invalid");
});

/** The fixture as the script writes it with too few drives to report either number. */
function tooFew(): JsonObject {
  return changed((e) => {
    e.result = "not measured yet: 4 clean drives with a launch angle in 1 blocks; it needs 20 in 6 blocks";
    e.label = "MEASURED";
    e.launch = { assumed_deg: 12, label: "MEASURED", n_hits: 4, n_blocks: 1, reported: false, why: "4 clean drives with a launch angle in 1 blocks; it needs 20 in 6 blocks", median_deg: 99 };
    e.slope = { assumed: -0.3, assumed_range: [-0.45, -0.15], label: "MEASURED", n_hits: 0, n_blocks: 0, blocks_left_out: { "2026-12-05-data1/normal": "2 hits with both numbers (a block needs 3)" }, reported: false, reported_only: true, why: "0 clean drives" };
    e.verdict = { switch: false, case: "no_slope", words: "reported only: no fitted slope to set beside the ASSUMED -0.3 (0 clean drives); the coach keeps the ASSUMED -0.3" };
  });
}

test("too few drives: the part says why, and shows no number it does not have", () => {
  const check = ok(tooFew());
  assert.equal(check.entry.status, "not-measured");
  assert.equal(physicsMock(check, false), false);
  assert.equal(check.launch.reported, false);
  assert.equal(check.launch.median_deg, null, "a number beside reported: false is not shown");
  assert.deepEqual(check.launch.values_deg, []);
  assert.match(check.launch.why ?? "", /it needs 20 in 6 blocks/);
  assert.equal(check.slope.slope, null);
  assert.deepEqual(check.slope.points, []);
  assert.deepEqual(check.slope.blocks_left_out, [["2026-12-05-data1/normal", "2 hits with both numbers (a block needs 3)"]]);
  assert.equal(check.verdict.switch, false);
  assert.equal(check.verdict.case, "no_slope");
  assert.equal(check.older, false);
  assert.equal(intervalSentence(check), null);
});

// ---- where the interval lies: the script's case, checked against the entry's own numbers -----------------

test("the case names are the ones the script writes", () => {
  const source = readFileSync(path.join(process.cwd(), "services", "coach", "physics_check.py"), "utf8");
  const names = /^CASES = \(([^)]*)\)$/m.exec(source)?.[1];
  assert.deepEqual(names?.split(",").map((s) => s.trim().replace(/"/g, "")), [...PHYSICS_CASES]);
  assert.deepEqual(Object.keys(CASE_WORDS).sort(), [...PHYSICS_CASES].sort());
});

test("each case reads through when it is where the entry's interval lies, and gets the page's sentence", () => {
  for (const [name, iv] of INTERVALS) {
    assert.equal(intervalCase(iv, -0.3), name, name);
    const check = ok(withInterval(iv, name));
    assert.equal(check.verdict.case, name);
    assert.equal(check.verdict.switch, false);
    assert.equal(check.older, false);
    assert.equal(intervalSentence(check), CASE_WORDS[name].interval, name);
    for (const [other] of INTERVALS) {
      if (other !== name) assert.equal(parsePhysicsCheck(slotOf(withInterval(iv, other))).state, "invalid", `${other} named for a ${name} interval`);
    }
  }
  // The edges, as interval_case() in services/coach/physics_check.py has them.
  assert.equal(intervalCase([-0.4, -0.3], -0.3), "includes", "an end exactly on the assumed slope is inside");
  assert.equal(intervalCase([-0.3, -0.1], -0.3), "includes");
  assert.equal(intervalCase([-0.4, 0.2], -0.3), "includes", "a wide interval that holds zero too still includes it");
  assert.equal(intervalCase([-0.2, 0], -0.3), "reaches_zero", "an end exactly on zero reaches it");
  assert.equal(intervalCase([0, 0.2], -0.3), "reaches_zero");
  assert.equal(intervalCase([0.001, 0.2], -0.3), "other_sign");
  assert.equal(intervalCase([-0.299, -0.001], -0.3), "shallower");
  assert.equal(intervalCase([-0.5, -0.301], -0.3), "steeper");
  assert.equal(intervalCase([-0.5, -0.4], 0.3), null, "the names are for an assumed slope below zero");
});

test("a case this page does not know, or an assumed slope that is not below zero, gets no page words", () => {
  const unknown = ok(changed((e) => (part(e, "verdict").case = "sideways")));
  assert.equal(unknown.verdict.case, null);
  assert.equal(unknown.older, false);
  assert.equal(intervalSentence(unknown), "It excludes the assumed slope.", "then only what the entry's own flag says");
  const above = ok(changed((e) => (part(e, "slope").assumed = 0.3)));
  assert.equal(above.verdict.case, null);
});

test("the page's words for a case hold no number from the data and name no lock or switch", () => {
  for (const name of PHYSICS_CASES) {
    const { headline, means, interval } = CASE_WORDS[name];
    assert.ok(headline.length > 0, name);
    assert.equal(name === "no_slope", means === null && interval === null, name);
    for (const words of [headline, means ?? "", interval ?? ""]) {
      assert.doesNotMatch(words.replace(/80% interval/g, ""), /\d/, `${name}: ${words}`);
      assert.doesNotMatch(words, /lock|switch/i, `${name}: ${words}`);
    }
  }
  assert.equal(REPORTED_ONLY, "Reported only: the coach keeps the assumed slope");
  assert.match(OLDER_ENTRY, /That rule was dropped on 3 Dec 2026, before any counted data\..*are not shown.*Run the script again/);
});

// ---- an older entry ------------------------------------------------------------------------------------------

test("an entry written under the dropped switch rule still reads: its numbers stand, its verdict and lock are left out", () => {
  const now = ok(fixture());
  for (const [name, lock] of OLD_LOCKS) {
    const check = ok(olderEntry(lock));
    assert.equal(check.older, true, name);
    assert.equal(check.verdict.case, null, name);
    assert.equal("lock" in check, false, name);
    assert.deepEqual(check.slope, now.slope, `${name}: the slope's numbers are as written`);
    assert.deepEqual(check.launch, now.launch, name);
    assert.equal(intervalSentence(check), "It excludes the assumed slope.", name);
  }
  // Any one mark of the older shape is enough: a lock block, a verdict that says switch or when it applies, or no case.
  const marks: Array<[string, (e: JsonObject) => void]> = [
    ["a lock block beside today's verdict", (e) => (e.lock = { locked: false })],
    ["a verdict that says switch", (e) => (part(e, "verdict").switch = true)],
    ["a verdict that says when it applies", (e) => (part(e, "verdict").applies = "at Sunday's lock")],
    ["a verdict with no case", (e) => delete part(e, "verdict").case],
  ];
  for (const [name, edit] of marks) assert.equal(ok(changed(edit)).older, true, name);
});

test("a MEASURED entry is not MOCK unless the file says so", () => {
  const measured = ok(
    changed((e) => {
      e.label = "MEASURED";
      e.result = String(e.result).replace(/^MOCK: /, "");
      part(e, "launch").label = "MEASURED";
      part(e, "slope").label = "MEASURED";
    }),
  );
  assert.equal(measured.entry.mock, false);
  assert.equal(physicsMock(measured, false), false);
  assert.equal(physicsMock(measured, true), true);
  assert.equal(measured.entry.status, "result");
});

test("the section's key has no plain card, and its files and commands are the real ones, with no lock", () => {
  assert.equal(COVERED.has(PHYSICS_KEY), true);
  for (const file of PHYSICS_FILES) assert.doesNotThrow(() => readFileSync(path.join(process.cwd(), file)), file);
  const entry = fixture()[PHYSICS_KEY] as JsonObject;
  assert.equal(entry.script, PHYSICS_FILES[0]);
  assert.deepEqual(PHYSICS_FILES, part(entry, "inputs").code, "the files the entry's code_sha12 covers");
  assert.match(PHYSICS_COMMAND, /^python \.\.\/scripts\/physics_check\.py \S+$/);
  assert.match(PHYSICS_COMMAND_BOTH, /^python \.\.\/scripts\/physics_check\.py \S+ \S+$/);
  assert.ok(PHYSICS_COMMAND_BOTH.startsWith(`${PHYSICS_COMMAND} `));
});

test("numbers are worded as written, with a real minus sign", () => {
  assert.equal(plain(-0.259), "−0.259");
  assert.equal(plain(12), "12");
  assert.equal(span([-0.276, -0.24]), "−0.276 to −0.24");
  assert.equal(span([8.57, 9.43]), "8.57 to 9.43");
});

// ---- the section itself, rendered as the page renders it ------------------------------------------------------

/** The words a reader sees for a results file: the section as static HTML, without the raw entry or the charts. */
async function shown(file: JsonObject): Promise<{ words: string; charts: number }> {
  Object.assign(globalThis, { React }); // jiti compiles the section's JSX to React.createElement
  const { PhysicsCheckSection } = await import("./physics-check-section");
  const html = renderToStaticMarkup(React.createElement(PhysicsCheckSection, { slot: slotOf(file), mock: false, linked: () => true }));
  const words = html
    .replace(/<details[\s\S]*?<\/details>/g, " ")
    .replace(/<svg[\s\S]*?<\/svg>/g, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/&#x27;/g, "'")
    .replace(/&quot;/g, '"')
    .replace(/&amp;/g, "&")
    .replace(/\s+/g, " ");
  return { words, charts: (html.match(/<svg[^>]*role="img"/g) ?? []).length };
}

/** What the page said under the dropped rule, and must not say again. */
const GONE = /--lock|No lock has been written|\bLocked\b|The switch rule|The rule says|When the coach stops assuming|Can switch|It is due by/;

test("the section says reported only, keeps its two charts and shows what the coach uses", async () => {
  const { words, charts } = await shown(fixture());
  assert.ok(words.includes(REPORTED_ONLY));
  assert.equal(charts, 2, "the launch dots and the roll scatter");
  assert.match(words, /1 · Reported only .* 2 · Reported only /);
  assert.ok(words.includes(`On these drives ${CASE_WORDS.shallower.headline}`));
  assert.ok(words.includes(CASE_WORDS.shallower.means as string));
  assert.ok(words.includes("reported only: the fitted slope's whole 80% interval (-0.276 to -0.24) is shallower than the ASSUMED -0.3 and below zero; the coach keeps the ASSUMED -0.3."));
  assert.ok(words.includes(`seed 20261206. ${CASE_WORDS.shallower.interval}`));
  assert.match(words, /What the coach uses −0\.3 ASSUMED The RULES height model keeps the assumed slope, with its own range −0\.45 to −0\.15, through the data days and the blind trials, whatever the fit says\./);
  assert.match(words, /\(C2\): reported only\./, "the script's own rule is shown");
  assert.doesNotMatch(words, GONE);
  assert.doesNotMatch(words, /height_lock/);
});

test("an older entry renders without a crash: its numbers, the two charts, and nothing of its rule, verdict or lock", async () => {
  for (const [name, lock] of OLD_LOCKS) {
    const { words, charts } = await shown(olderEntry(lock));
    assert.ok(words.includes(REPORTED_ONLY), name);
    assert.ok(words.includes(`An older entry ${OLDER_ENTRY}`), name);
    assert.equal(charts, 2, name);
    assert.match(words, /Slope within blocks −0\.259 /, name);
    assert.match(words, /What the coach uses −0\.3 ASSUMED /, name);
    assert.doesNotMatch(words, GONE, name);
    assert.doesNotMatch(words, /switch to the FITTED slope|at Sunday's lock|takes effect|the FITTED slope -0\.21|height-slope/, name);
    assert.doesNotMatch(words, /On these drives/, name);
  }
});

test("with no entry, too few drives or an entry it can't read, the section still names no lock", async () => {
  const none = await shown(JSON.parse(readFileSync(path.join(FIXTURES, "results-not-measured.json"), "utf8")) as JsonObject);
  assert.match(none.words, /Not measured yet/);
  assert.ok(none.words.includes(PHYSICS_COMMAND) && none.words.includes(PHYSICS_COMMAND_BOTH));
  assert.match(none.words, /Each run only reports\. The coach keeps the assumed slope whatever the fit says/);
  assert.doesNotMatch(none.words, GONE);
  assert.equal(none.charts, 0);

  const few = await shown(tooFew());
  assert.ok(few.words.includes(REPORTED_ONLY));
  assert.ok(few.words.includes(`On these drives ${CASE_WORDS.no_slope.headline}`));
  assert.match(few.words, /reported only: no fitted slope to set beside the ASSUMED -0\.3 \(0 clean drives\); the coach keeps the ASSUMED -0\.3\./);
  assert.match(few.words, /What the coach uses −0\.3 ASSUMED /);
  assert.equal(few.charts, 0);
  assert.doesNotMatch(few.words, GONE);

  const broken = await shown(changed((e) => (part(e, "verdict").case = "steeper")));
  assert.match(broken.words, /not in the shape scripts\/physics_check\.py writes, so none of it is shown: physics_check\.verdict\.case should be "shallower"/);
  assert.doesNotMatch(broken.words, /Slope within blocks|What the coach uses/);
});
