// "Assumed against measured" on the evidence page: how physics-check.ts reads results.json's physics_check.
// The fixture tests/fixtures/evidence/results-physics_check.json is MOCK, written by the script itself:
//   cd services && python ../scripts/physics_check.py --mock --results ../tests/fixtures/evidence/results-physics_check.json
// Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/evidence/physics-check.test.ts

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { COVERED } from "./cards";
import { intervalAgainstAssumed, parsePhysicsCheck, PHYSICS_COMMAND, PHYSICS_FILES, PHYSICS_KEY, PHYSICS_LOCK_COMMAND, physicsMock, plain, span, type PhysicsCheck } from "./physics-check";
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

test("the script's own MOCK entry reads through, every number as written", () => {
  const raw = fixture()[PHYSICS_KEY] as JsonObject;
  const check = ok(fixture());
  assert.equal(check.entry.label, "MOCK");
  assert.equal(check.entry.mock, true);
  assert.equal(physicsMock(check, false), true);
  assert.equal(check.entry.status, "result");
  assert.match(check.entry.rule ?? "", /Sunday's lock/);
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

  assert.equal(check.verdict.switch, part(raw, "verdict").switch);
  assert.equal(check.verdict.case, part(raw, "verdict").case);
  assert.equal(check.verdict.words, part(raw, "verdict").words);
  assert.equal(check.lock.locked, false);
  assert.equal(check.lock.switched, null);
  assert.match(check.lock.deadline ?? "", /^2026-12-06T21:30/);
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
    ["a switched lock with no slope", (e) => (e.lock = { locked: true, switched: true, slope: null, interval80: null }), /lock\.slope should be the fitted slope/],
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

test("too few drives: the part says why, and shows no number it does not have", () => {
  const check = ok(
    changed((e) => {
      e.result = "not measured yet: 4 clean drives with a launch angle in 1 blocks; it needs 20 in 6 blocks";
      e.label = "MEASURED";
      e.launch = { assumed_deg: 12, label: "MEASURED", n_hits: 4, n_blocks: 1, reported: false, why: "4 clean drives with a launch angle in 1 blocks; it needs 20 in 6 blocks", median_deg: 99 };
      e.slope = { assumed: -0.3, assumed_range: [-0.45, -0.15], label: "MEASURED", n_hits: 0, n_blocks: 0, blocks_left_out: { "2026-12-05-data1/normal": "2 hits with both numbers (a block needs 3)" }, reported: false, why: "0 clean drives" };
      e.verdict = { switch: false, words: "keep the ASSUMED -0.3: no fitted slope to compare (0 clean drives)" };
    }),
  );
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
  assert.equal(check.verdict.case, null, "an entry written before the rule named its case still reads");
  assert.equal(check.lock.locked, false);
});

test("the interval is worded by the case the script named, and only a steeper fit switches", () => {
  // The MOCK session has a slope of -0.25 built in, shallower than the assumed -0.3: the rule keeps -0.3.
  const mock = ok(fixture());
  assert.equal(mock.verdict.switch, false);
  assert.equal(mock.verdict.case, "shallower");
  assert.match(mock.verdict.words, /^keep the ASSUMED -0\.3: .* is shallower than it/);
  assert.equal(intervalAgainstAssumed(mock.verdict.case, mock.slope.excludes_assumed), "The whole interval is shallower than the assumed slope.");

  assert.equal(intervalAgainstAssumed("steeper", true), "The whole interval is steeper than the assumed slope.");
  assert.equal(intervalAgainstAssumed("includes", false), "It includes the assumed slope.");
  // No case, or a case this page does not know: say only what the entry's own yes or no says.
  assert.equal(intervalAgainstAssumed(null, true), "It excludes the assumed slope.");
  assert.equal(intervalAgainstAssumed("something new", false), "It includes the assumed slope.");
  assert.equal(intervalAgainstAssumed("no_slope", null), null);

  const steeper = ok(
    changed((e) => {
      part(e, "slope").slope = -0.52;
      part(e, "slope").interval80 = [-0.6, -0.45];
      e.verdict = { switch: true, case: "steeper", words: "switch to the FITTED slope -0.52: its whole 80% interval (-0.6 to -0.45) is steeper than the ASSUMED -0.3" };
    }),
  );
  assert.equal(steeper.verdict.switch, true);
  assert.equal(steeper.verdict.case, "steeper");
});

test("the lock, both ways, comes through as the script wrote it", () => {
  const base = { locked: true, locked_at: "2026-12-06T21:10:00+00:00", deadline: "2026-12-06T21:30:00+00:00", sessions: ["2026-12-05-data1", "2026-12-06-data2"], assumed_slope: -0.3, n_hits: 371, n_blocks: 20, file: "data/processed/baselines/player1.height-slope.json" };
  const switched = ok(changed((e) => (e.lock = { ...base, switched: true, why: "switch to the FITTED slope -0.52: its whole 80% interval (-0.6 to -0.45) is steeper than the ASSUMED -0.3", slope: -0.52, interval80: [-0.6, -0.45], in_use: "the FITTED slope -0.52, with its 80% interval as the range" })));
  assert.equal(switched.lock.locked, true);
  assert.equal(switched.lock.switched, true);
  assert.equal(switched.lock.slope, -0.52);
  assert.deepEqual(switched.lock.interval80, [-0.6, -0.45]);
  assert.equal(switched.lock.n_hits, 371);
  assert.deepEqual(switched.lock.sessions, base.sessions);
  assert.equal(switched.lock.file, base.file);

  const kept = ok(changed((e) => (e.lock = { ...base, switched: false, why: "keep the ASSUMED -0.3: no fitted slope to compare", slope: null, interval80: null, in_use: "the ASSUMED slope -0.3" })));
  assert.equal(kept.lock.locked, true);
  assert.equal(kept.lock.switched, false);
  assert.equal(kept.lock.slope, null);
  assert.equal(kept.lock.interval80, null);

  // A fit shallower than the assumed slope is locked as kept: the fit stays on record, and the reason with it.
  const why = "keep the ASSUMED -0.3: the fitted slope -0.12 (80% interval -0.18 to -0.06) is shallower than it, and noise in the watch's roll can only pull a fitted slope towards zero, so a shallower fit can't be told apart from that noise";
  const shallower = ok(changed((e) => (e.lock = { ...base, switched: false, why, slope: -0.12, interval80: [-0.18, -0.06], in_use: "the ASSUMED slope -0.3" })));
  assert.equal(shallower.lock.switched, false);
  assert.equal(shallower.lock.slope, -0.12);
  assert.equal(shallower.lock.why, why);
  assert.equal(shallower.lock.in_use, "the ASSUMED slope -0.3");

  const older = ok(changed((e) => delete e.lock));
  assert.equal(older.lock.locked, false);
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

test("the section's key has no plain card, and its files and commands are the real ones", () => {
  assert.equal(COVERED.has(PHYSICS_KEY), true);
  for (const file of PHYSICS_FILES) assert.doesNotThrow(() => readFileSync(path.join(process.cwd(), file)), file);
  assert.equal(fixture()[PHYSICS_KEY] !== undefined, true);
  assert.equal((fixture()[PHYSICS_KEY] as JsonObject).script, PHYSICS_FILES[0]);
  assert.match(PHYSICS_COMMAND, /^python \.\.\/scripts\/physics_check\.py \S+$/);
  assert.match(PHYSICS_LOCK_COMMAND, / --lock$/);
});

test("numbers are worded as written, with a real minus sign", () => {
  assert.equal(plain(-0.259), "−0.259");
  assert.equal(plain(12), "12");
  assert.equal(span([-0.276, -0.24]), "−0.276 to −0.24");
  assert.equal(span([8.57, 9.43]), "8.57 to 9.43");
});
