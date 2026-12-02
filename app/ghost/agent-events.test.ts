// The coach agent's event stream turned into a transcript. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/agent-events.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  differencesIn,
  EMPTY,
  formatQuantity,
  latestCue,
  latestSheet,
  latestShow,
  parseSse,
  reduce,
  replaySchedule,
  sheetSrc,
  words,
  type AgentEvent,
  type RecordedRun,
  type ShowDisplay,
  type Transcript,
} from "./agent-events";

const play = (events: AgentEvent[]): Transcript => events.reduce(reduce, EMPTY);

const display: ShowDisplay = {
  view: "wall", hit_id: "h1", caption: "Hold the turn", hand: "right", mock: true, fix: null,
};

test("text pieces of one reply join up, and a new reply starts a new block", () => {
  const t = play([
    { type: "turn", turn: 1, user: "Coach me" },
    { type: "text", text: "First. ", msg: 1 },
    { type: "text", text: "Second.\n", msg: 1 },
    { type: "tool_call", id: "a", name: "get_history" },
    { type: "text", text: "Third.", msg: 2 },
  ]);
  const items = t.turns[0].items;
  assert.deepEqual(items.map((i) => i.kind), ["text", "tool", "text"]);
  assert.equal(items[0].kind === "text" && items[0].text, "First. Second.\n");
});

test("a tool call becomes a card that its result or error completes", () => {
  const t = play([
    { type: "turn", turn: 1, user: "x" },
    { type: "tool_call", id: "a", name: "simulate" },
    { type: "tool_call", id: "b", name: "get_swing" },
    { type: "tool_result", id: "a", name: "simulate", input: { size: 12.5 }, result: { ok: true } },
    { type: "tool_error", id: "b", name: "get_swing", input: { hit_id: "h9" }, error: "no hit 'h9'" },
  ]);
  const [a, b] = t.turns[0].items;
  assert.equal(a.kind === "tool" && a.status, "done");
  assert.equal(b.kind === "tool" && b.status, "error");
  assert.equal(b.kind === "tool" && b.error, "no hit 'h9'");
});

test("a retract takes back the turn's text and says why; a message retract only that reply", () => {
  const events: AgentEvent[] = [
    { type: "turn", turn: 1, user: "x" },
    { type: "text", text: "Kept. ", msg: 1 },
    { type: "tool_call", id: "a", name: "get_history" },
    { type: "text", text: "Broken. ", msg: 2 },
  ];
  const message = play([...events, { type: "retract", scope: "message", msg: 2, reason: "asking again" }]);
  assert.deepEqual(message.turns[0].items.map((i) => i.kind), ["text", "tool", "notice"]);
  const turn = play([...events, { type: "retract", scope: "turn", reason: "rewriting" }]);
  assert.deepEqual(turn.turns[0].items.map((i) => i.kind), ["tool", "notice"]);
});

test("done closes the turn and marks unfinished tool calls", () => {
  const t = play([
    { type: "turn", turn: 1, user: "x" },
    { type: "tool_call", id: "a", name: "simulate" },
    { type: "error", kind: "api", message: "cut off" },
    { type: "done", ok: false, seconds: 3 },
  ]);
  assert.equal(t.turns[0].done?.ok, false);
  const tool = t.turns[0].items[0];
  assert.equal(tool.kind === "tool" && tool.status, "error");
});

test("session id, session info, latest show and cue are kept", () => {
  const t = play([
    { type: "session_id", session_id: "s1" },
    { type: "session", run_id: "r", session: "mock", mock: true, hit_table: "f", player: "player1", model: "m", fix_finder: "RULES, not learned" },
    { type: "turn", turn: 1, user: "x" },
    { type: "show", display },
    { type: "cue", cue: "Hold the turn." },
  ]);
  assert.equal(t.sessionId, "s1");
  assert.equal(t.session?.mock, true);
  assert.equal(latestShow(t)?.caption, "Hold the turn");
  assert.equal(latestCue(t), "Hold the turn.");
});

test("server-sent events are split on blank lines and the unfinished rest is kept", () => {
  const { events, rest } = parseSse('data: {"type":"cue","cue":"a"}\n\ndata: {"type":"te');
  assert.deepEqual(events, [{ type: "cue", cue: "a" }]);
  assert.equal(rest, 'data: {"type":"te');
  const bad = parseSse("data: not json\n\ndata: {\"nope\":1}\n\n");
  assert.deepEqual(bad.events, []);
});

test("quantities read with their units and uncertainty", () => {
  assert.equal(formatQuantity({ value: 42.2, unit: "m/s", label: "MEASURED" }), "42.2 m/s");
  assert.equal(formatQuantity({ value: -13.5, unit: "deg", label: "PREDICTED" }), "-13.5°");
  assert.equal(formatQuantity({ value: 49, unit: "cm", label: "MOCK", unc: 17 }), "49 cm ± 17 cm");
});

test("a replay keeps the recorded order with capped gaps", () => {
  const run: RecordedRun = {
    label: "RECORDED", run_id: "r", recorded_at: "2026-12-05T10:00:00+00:00", session: "s", mock: true,
    turns: [{ turn: 1, user: "x", events: [
      { type: "turn", turn: 1, user: "x", t: 0 },
      { type: "text", text: "a", msg: 1, t: 0.3 },
      { type: "done", ok: true, t: 40 },
    ] }],
  };
  const schedule = replaySchedule(run);
  assert.deepEqual(schedule.map((s) => s.delayMs), [0, 300, 1200]);
  assert.equal(schedule[2].event.type, "done");
});

test("a watch-both look keeps its contact sheet and every difference with its verdict, in order", () => {
  const t = play([
    { type: "turn", turn: 1, user: "Watch both." },
    { type: "sheet", sheet_id: "0123456789abcdef", url: "/agent/reference/sheets/0123456789abcdef", label: "MOCK",
      you: { hit_id: "h12" }, reference: { hit_id: "ref1-0003", player_id: "ref1" }, phases: ["backswing", "top"] },
    { type: "difference", difference: { verdict: "NOT SUPPORTED", feature: "elbow_at_contact_deg", phase: "contact", direction: "more" } },
    { type: "difference", difference: { verdict: "SUPPORTED", feature: "shoulder_turn_top_deg", phase: "top", direction: "less" } },
    { type: "cue", cue: "Turn your shoulders further." },
    { type: "done", ok: true },
  ]);
  assert.deepEqual(t.turns[0].items.map((i) => i.kind), ["sheet", "difference", "difference", "cue"]);
  assert.equal(latestSheet(t)?.reference?.hit_id, "ref1-0003");
  assert.deepEqual(differencesIn(t).map((d) => d.verdict), ["NOT SUPPORTED", "SUPPORTED"]);
  assert.equal(latestSheet(play([])), null);
});

test("a contact sheet's picture only ever comes from the service's own route, by its id", () => {
  assert.equal(sheetSrc({ sheet_id: "0123456789abcdef" }), "/api/agent/reference/sheets/0123456789abcdef");
  assert.equal(sheetSrc({ sheet_id: "../../etc/passwd" }), null);
  assert.equal(sheetSrc({ sheet_id: "https://example.com/x.png", url: "https://example.com/x.png" }), null);
});

test("feature and direction names read as words", () => {
  assert.equal(words("forearm_roll_at_contact_deg"), "forearm roll at contact");
  assert.equal(words("peak_rot_dps"), "peak rot");
  assert.equal(words("hand_vs_front_foot_m"), "hand vs front foot");
  assert.equal(words("more_open"), "more open");
  assert.equal(words(undefined), "");
});
