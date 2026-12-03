// The front-wall and three-clock data checks. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/wall-clocks.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { EMPTY, reduce, type AgentEvent, type ShowDisplay, type Transcript } from "./agent-events";
import { latestPrediction, mockClocks, nearestIndex, parseClocks, parseWall, splitAtGaps } from "./wall-clocks";

const play = (events: AgentEvent[]): Transcript => events.reduce(reduce, EMPTY);

// The shapes below are the coach tools' real output on the MOCK table (services/coach/tools.py).
const simulateResult = {
  available: true,
  label: "PREDICTED",
  hit_id: "mock-2026-12-05-016",
  change: { fix: "turn_shoulders_more", column: "shoulder_turn_deg", size: { value: 10.4, unit: "deg", label: "PREDICTED" } },
  ball_now: { wall_x_m: { value: 1.52, unit: "m", label: "MOCK", unc: 0.05 } },
  ball_after: {
    wall_x_m: { value: 0.66, unit: "m", label: "PREDICTED", range: [1.09, 0.23] },
    wall_y_m: { value: 1.44, unit: "m", label: "PREDICTED" },
  },
};

const showDisplay: ShowDisplay = {
  view: "wall",
  hit_id: "mock-2026-12-05-016",
  caption: "Turn your shoulders a little more",
  hand: "right",
  mock: true,
  fix: { fix: "turn_shoulders_more", column: "shoulder_turn_deg", size: { value: 10.4, unit: "deg", label: "PREDICTED" } },
  wall: {
    width_m: 6.4, tin_m: 0.48, service_line_m: 1.78, out_line_m: 4.57,
    target: { wall_x_m: 0.8, wall_y_m: 1.78, label: "MOCK" },
    this_hit: { wall_x_m: 1.52, wall_y_m: 1.44, label: "MOCK" },
    same_block: [],
    predicted: { wall_x_m: 0.663, wall_y_m: 1.437, range_wall_x_m: [0.226, 1.092], label: "PREDICTED" },
  },
};

test("the latest PREDICTED point comes from simulate or show, whichever came last", () => {
  assert.equal(latestPrediction(EMPTY), null);
  const sim = play([
    { type: "turn", turn: 1, user: "Coach me" },
    { type: "tool_call", id: "a", name: "simulate" },
    { type: "tool_result", id: "a", name: "simulate", input: {}, result: simulateResult },
  ]);
  assert.deepEqual(latestPrediction(sim), {
    hit_id: "mock-2026-12-05-016", wall_x_m: 0.66, wall_y_m: 1.44, range_wall_x_m: [0.23, 1.09],
    fix: "turn_shoulders_more", size: { value: 10.4, unit: "deg", label: "PREDICTED" }, via: "simulate",
  });
  const both = play([
    { type: "turn", turn: 1, user: "Coach me" },
    { type: "tool_result", id: "a", name: "simulate", input: {}, result: simulateResult },
    { type: "show", display: showDisplay },
  ]);
  const p = latestPrediction(both);
  assert.equal(p?.via, "show");
  assert.deepEqual(p?.range_wall_x_m, [0.226, 1.092]);
  assert.equal(p?.wall_x_m, 0.663);
});

test("no prediction from a simulate that had none, a show without a fix, or an unlabelled point", () => {
  const t = play([
    { type: "turn", turn: 1, user: "x" },
    { type: "tool_result", id: "a", name: "simulate", input: {}, result: { available: false, why: "no model" } },
    { type: "show", display: { ...showDisplay, wall: { ...showDisplay.wall!, predicted: null } } },
    {
      type: "tool_result", id: "b", name: "simulate", input: {},
      result: { ...simulateResult, ball_after: { ...simulateResult.ball_after, wall_y_m: { value: 1.4, unit: "m", label: "MOCK" } } },
    },
  ]);
  assert.equal(latestPrediction(t), null);
});

const wallBody = {
  session: "2026-12-03-pilot", mock: false, label: "MEASURED", hand: "right", player: "player1",
  court: { width_m: 6.4, tin_m: 0.48, service_line_m: 1.78, out_line_m: 4.57, x_from: "forehand side wall" },
  target: { wall_x_m: 0.8, wall_y_m: 1.78, label: "MEASURED" },
  hits: [
    { hit_id: "h1", block: "A1", hit_no: 1, clean: false, wall_x_m: null, wall_y_m: null, src_wall_point: "failed", label: null, why_not: "wall point not measured yet" },
    { hit_id: "h2", block: "A1", hit_no: 2, clean: true, wall_x_m: 1.1, wall_y_m: 1.6, wall_unc_m: 0.05, miss_m: 0.35, src_wall_point: "hand", label: "MEASURED", why_not: null },
    { hit_id: "h3", block: "A1", hit_no: 3, clean: false, wall_x_m: 1.0, wall_y_m: null, label: "MEASURED" },
    { block: "A1" },
  ],
  measured: 99, hand_clicked: 99, not_measured: 0,
  why_not: [["wall point not measured yet", 1], ["bad"]],
};

test("the wall answer is checked: half a point is no point, counts come from the hits", () => {
  const w = parseWall(wallBody);
  assert.ok(w);
  assert.deepEqual(w.hits.map((h) => h.hit_id), ["h1", "h2", "h3"]);
  assert.equal(w.measured, 1);
  assert.equal(w.hand_clicked, 1);
  assert.equal(w.not_measured, 2);
  assert.equal(w.hits[2].wall_x_m, null);
  assert.equal(w.hits[2].label, null);
  assert.equal(w.hits[2].why_not, "not measured");
  assert.deepEqual(w.why_not, [["wall point not measured yet", 1]]);
  assert.equal(parseWall({ ...wallBody, court: { ...wallBody.court, tin_m: 3 } }), null);
  assert.equal(parseWall({ ...wallBody, target: null }), null);
  assert.equal(parseWall({ ...wallBody, mock: true })?.label, "MOCK");
});

test("the clocks answer is checked lane by lane, and needs one lane to draw", () => {
  const body = {
    label: "MEASURED", hit_id: "h2", session: "s", clip: "GC_A1.mov", block: "A1", t_contact_s: 1, t_wall_s: 1.13,
    window_s: [-0.3, 0.3],
    sound: { t_s: [0.9, 1.0], level_db: [-60, -5], bin_ms: 0.5, rate_hz: 48000, unit: "dBFS", peak_db: -5, peak_t_s: 1 },
    frames: { t_s: [0.99, 1.0], fps: 240, first_index: 238, source: "sidecar", contact_frame: 239, contact_frame_t_s: 1, gaps_s: [[0.5, 0.6], [1]] },
    watch: { t_s: [0.98, 1.0], rate_dps: [100], rate_hz: 100, gaps_s: [] },
    clock: { offset_unc_ms: 1.2, sound_delay_ms: 14.7 },
    missing: { watch: 12 },
  };
  const c = parseClocks(body);
  assert.ok(c);
  assert.equal(c.sound?.level_db[1], -5);
  assert.deepEqual(c.frames?.gaps_s, [[0.5, 0.6]]);
  assert.equal(c.watch, null); // t_s and rate_dps differ in length
  assert.equal(c.clock?.sound_delay_ms, 14.7);
  assert.equal(c.missing.watch, undefined);
  assert.equal(parseClocks({ ...body, sound: null, frames: null }), null);
  assert.equal(parseClocks({ ...body, window_s: [0.1, 0.3] }), null);
});

test("the MOCK example says MOCK, fits its window, and keeps its watch gap empty", () => {
  const m = mockClocks("h9");
  assert.equal(m.label, "MOCK");
  assert.equal(m.watch?.label, "MOCK");
  assert.equal(m.hit_id, "h9");
  assert.ok(parseClocks(m));
  const [a, b] = m.watch!.gaps_s[0];
  assert.ok(m.watch!.t_s.every((t) => t <= a || t >= b));
  assert.ok(m.frames!.t_s.every((t) => t >= m.t_contact_s - 0.3 && t <= m.t_contact_s + 0.3));
  assert.deepEqual(mockClocks("h9"), m); // the same every time
});

test("lines break at gaps; nearest sample for the readout", () => {
  assert.deepEqual(splitAtGaps([0, 1, 2, 5, 6], [[2, 5]]), [[0, 3], [3, 5]]);
  assert.deepEqual(splitAtGaps([0, 1, 2], []), [[0, 3]]);
  assert.deepEqual(splitAtGaps([], []), []);
  assert.equal(nearestIndex([0, 1, 2, 3], 2.4), 2);
  assert.equal(nearestIndex([0, 1, 2, 3], 9), 3);
  assert.equal(nearestIndex([], 1), -1);
});
