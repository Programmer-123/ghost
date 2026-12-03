// The "What if" slider's reading of the service's answers and of the coach's transcript. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/what-if.test.ts
// Every number below is a made-up fixture for the parsers (MOCK), not a result.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Item, Transcript } from "./agent-events";
import { formatAmount, latestFixChoice, markOf, parseOptions, parseResult, sharePosition, sizeWords } from "./what-if";

const answer = () => ({
  session: "mock-2026-12-05",
  mock: true,
  label: "PREDICTED",
  data_label: "MOCK",
  basis: "RULES, not learned",
  learned: false,
  block: "retest",
  hit_ids: ["h1", "h2"],
  available: true,
  fix: "turn_shoulders_more",
  model: "ASSUMED: one degree of turn is one degree of aim",
  hits_used: ["h1", "h2"],
  left_out: [],
  change: { column: "shoulder_turn_deg", unit: "deg", sign: 1, size: 2.3, share: 0.5, room: 4.6, now: 21, after: 23.3, own_range: [12.3, 25.6], method: "column shifted directly", also_changes: {} },
  measured: { wall_x_m: 1.48, wall_y_m: 1.62, miss_cm: 71, label: "MOCK", hits: 2 },
  predicted: {
    wall_x_m: 1.28,
    wall_y_m: 1.62,
    miss_cm: 53,
    label: "PREDICTED",
    range: { wall_x_m: { p10: 1.17, p50: 1.28, p90: 1.38 }, wall_y_m: { p10: 1.62, p50: 1.62, p90: 1.63 }, basis: "the 10th, 50th and 90th percentile" },
  },
  gain_cm: { low: 9, middle: 19, high: 30, hits: 2, label: "PREDICTED" },
  retest: { detectable_cm: 29, balls_before: 2, balls_after: 5, beats_noise: false, noise_label: "MOCK" },
});

const tool = (name: string, result: unknown, input: Record<string, unknown> = {}): Item => ({ kind: "tool", id: `${name}-${Math.random()}`, name, status: "done", input, result });
const transcript = (...items: Item[]): Transcript => ({ sessionId: null, session: null, turns: [{ turn: 1, user: "", items, done: null }] });
const deg = (value: number) => ({ value, unit: "deg", label: "PREDICTED" });

test("a whole answer is read, and its marks are the service's numbers", () => {
  const result = parseResult(answer());
  assert.ok(result);
  assert.equal(result.predicted.label, "PREDICTED");
  assert.equal(result.measured.label, "MOCK");
  assert.deepEqual(result.retest, { detectable_cm: 29, balls_before: 2, balls_after: 5, beats_noise: false, noise_label: "MOCK" });
  const mark = markOf(result, false);
  assert.deepEqual(mark.measured, { wall_x_m: 1.48, wall_y_m: 1.62, label: "MOCK", hits: 2 });
  assert.deepEqual(mark.predicted, { wall_x_m: 1.28, wall_y_m: 1.62 });
  assert.deepEqual(mark.range, { x: [1.17, 1.38], y: [1.62, 1.63] });
});

test("an answer that isn't labelled PREDICTED, or is missing a number, is never drawn", () => {
  assert.equal(parseResult({ ...answer(), label: "MEASURED" }), null);
  assert.equal(parseResult({ ...answer(), predicted: { ...answer().predicted, label: "MEASURED" } }), null);
  assert.equal(parseResult({ ...answer(), predicted: { ...answer().predicted, range: { wall_x_m: { p10: 1.17, p50: 1.28 } } } }), null);
  assert.equal(parseResult({ ...answer(), gain_cm: { low: 9, high: 30 } }), null);
  assert.equal(parseResult({ ...answer(), available: false }), null);
  assert.equal(parseResult(null), null);
});

test("the page never makes up a label: a real table's answer must carry the service's own", () => {
  const real = { ...answer(), mock: false, data_label: "MEASURED", measured: { ...answer().measured, label: "MEASURED" } };
  assert.equal(parseResult(real)?.measured.label, "MEASURED");
  assert.equal(parseResult({ ...real, data_label: undefined }), null);
  assert.equal(parseResult({ ...real, measured: { ...real.measured, label: undefined } }), null);
  // A MOCK table's points stay MOCK whatever the answer says.
  assert.equal(parseResult({ ...answer(), measured: { ...answer().measured, label: "MEASURED" } })?.measured.label, "MOCK");
  // The retest sentence needs every number and the noise's label.
  assert.equal(parseResult({ ...answer(), retest: { detectable_cm: 29, balls_before: 2 } })?.retest, null);
});

test("the options keep why a fix can't be explored", () => {
  const options = parseOptions({
    session: "mock-2026-12-05",
    mock: true,
    label: "PREDICTED",
    basis: "RULES, not learned",
    blocks: [{ block: "retest", hits: 8 }],
    hit_ids: ["h1"],
    fixes: [
      { fix: "turn_shoulders_more", column: "shoulder_turn_deg", unit: "deg", sign: 1, available: true, now: 21, own_range: [12.3, 25.6], room: 4.6 },
      { fix: "close_stance", column: null, available: false, why: "no column for it yet" },
      { fix: "open_face", column: "forearm_roll_deg", unit: "deg", sign: -1, available: true, now: 30, own_range: [20, 40], room: 0 },
    ],
  });
  assert.ok(options);
  assert.equal(options.data_label, "MOCK");
  assert.deepEqual(options.fixes.map((f) => f.available), [true, false, false]);
  assert.equal(options.fixes[1].why, "no column for it yet");
  assert.equal(parseOptions({ session: "s", mock: false, label: "PREDICTED", basis: "learned", fixes: [] }), null); // no data label
  assert.equal(parseOptions({ session: "s", mock: true, label: "MEASURED", basis: "learned", fixes: [] }), null);
});

test("the slider starts on the coach's own fix: the finder's recommended one, else its top candidate", () => {
  const finder = tool("find_smallest_fix", {
    hit_ids: ["h1", "h2"],
    recommended: { fix: "turn_shoulders_more", size: deg(2.3) },
    candidates: [{ fix: "close_face", size: deg(4) }],
  });
  assert.deepEqual(latestFixChoice(transcript(finder)), { fix: "turn_shoulders_more", size: 2.3, unit: "deg", hit_ids: ["h1", "h2"], via: "find_smallest_fix" });

  const none = tool("find_smallest_fix", { hit_ids: ["h1"], recommended: null, candidates: [{ fix: "close_face", size: deg(4) }] });
  assert.deepEqual(latestFixChoice(transcript(none)), { fix: "close_face", size: 4, unit: "deg", hit_ids: ["h1"], via: "candidate" });
  assert.equal(latestFixChoice(transcript()), null);
});

test("a later logged prediction wins, and a simulate keeps the finder's hits", () => {
  const finder = tool("find_smallest_fix", { hit_ids: ["h1", "h2"], recommended: { fix: "turn_shoulders_more", size: deg(2.3) }, candidates: [] });
  const logged = tool("log_prediction", { logged: true, fix: "close_face", size: deg(3) }, { hit_ids: ["h3", "h4"] });
  assert.deepEqual(latestFixChoice(transcript(finder, logged)), { fix: "close_face", size: 3, unit: "deg", hit_ids: ["h3", "h4"], via: "log_prediction" });

  const simulated = tool("simulate", { available: true, hit_id: "h2", change: { fix: "open_face", size: deg(1.5) } });
  assert.deepEqual(latestFixChoice(transcript(finder, simulated)), { fix: "open_face", size: 1.5, unit: "deg", hit_ids: ["h1", "h2"], via: "simulate" });
  // A prediction the service refused to log is not the coach's pick.
  const refused = tool("log_prediction", { logged: false, fix: "close_face", size: deg(3) }, { hit_ids: ["h3"] });
  assert.equal(latestFixChoice(transcript(finder, refused))?.fix, "turn_shoulders_more");
});

test("sizes read in words and units, and shares land on the slider's steps", () => {
  assert.equal(formatAmount(0.047, "m"), "4.7 cm");
  assert.equal(formatAmount(2.32, "deg"), "2.3°");
  assert.equal(sizeWords("contact_back", "contact_point_forward_m", -1, 0.047, "m"), "meet the ball 4.7 cm further back");
  assert.equal(sizeWords("new_fix", "elbow_angle_deg", -1, 3, "deg"), "3° less elbow angle");
  assert.equal(sharePosition(0.5), 50);
  assert.equal(sharePosition(0.01), 5);
  assert.equal(sharePosition(1.4), 100);
});
