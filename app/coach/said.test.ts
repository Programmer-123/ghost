// A coach's own cues, offered again. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/said.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Plan } from "./plan";
import { saidBefore } from "./said";
import { samplePlans } from "./sample";

const drive: Plan["aim"] = { on: "court", stroke: "forehand", shot: "straight-drive", size: "standard" };
const words = (shot: string, target = "In"): Plan["aim"] => ({ on: "words", shot, target });
let n = 0;
const plan = (player: string, cue: string, more: Partial<Plan> = {}): Plan => ({ id: `plan${++n}`, made: n, coach: "Sam", player, hand: "right", aim: drive, fix: null, cue, drill: "", gap: 2, other: "", counts: [], ...more });
const cues = (plans: Plan[], now: Plan) => saidBefore(plans, now).map((s) => s.cue);

test("the cue said to most players comes first, then the latest", () => {
  const now = plan("Ana", "");
  const plans = [plan("Maya", "Get low"), plan("Josh", "Racket up early"), plan("Priya", "get low."), plan("Kit", "Step in"), now];
  assert.deepEqual(saidBefore(plans, now).map((s) => [s.cue, s.to]), [["get low.", 2], ["Step in", 1], ["Racket up early", 1]]);
});

test("one player told twice is one player", () => {
  const now = plan("Ana", "");
  assert.equal(saidBefore([plan("Maya", "Get low"), plan(" maya ", "Get low", { ended: true })], now)[0].to, 1);
});

test("a cue comes back with the drill and fix it last went with", () => {
  const now = plan("Ana", "");
  const [s] = saidBefore([plan("Maya", "Get low", { drill: "Ten slow ones" }), plan("Josh", "Get low", { drill: "Feed 20", fix: "firm_wrist" })], now);
  assert.deepEqual(s, { cue: "Get low", drill: "Feed 20", fix: "firm_wrist", to: 2 });
});

test("a cue stays with its shot, whatever the target", () => {
  const now = plan("Ana", "");
  const plans = [plan("A", "Backhand cue", { aim: { ...drive, stroke: "backhand" } }), plan("B", "Drop cue", { aim: { ...drive, shot: "drop" } }), plan("C", "Small box", { aim: { ...drive, size: "small" } }), plan("D", "Serve cue", { aim: words("First serve") })];
  assert.deepEqual(cues(plans, now), ["Small box"]);
  assert.deepEqual(cues(plans, plan("E", "", { aim: words("first-serve ", "Wide") })), ["Serve cue"]);
  assert.deepEqual(cues(plans, plan("F", "", { aim: words("second serve") })), []);
  assert.deepEqual(cues([plan("G", "Odd", { aim: words("?") })], plan("H", "", { aim: words("!") })), [], "two shots with no letters aren't the same shot");
});

test("never this player's plan, an empty cue, or another coach's words", () => {
  const now = plan("Ana", "Mine already");
  assert.deepEqual(cues([now, plan("Maya", " "), plan("Josh", "Not mine", { coach: "Lee" }), plan("Kit", "Mine", { coach: "sam " })], now), ["Mine"]);
});

test("words with a player's name in them stay with that player", () => {
  const now = plan("Ana", "");
  const plans = [plan("ben Smith", "Racket up, Ben!"), plan("Will", "You will feel it"), plan("José", "Get low", { drill: "Do José's drill" }), plan("Jo (left)", "Step in, Jo (left)"), plan("Kit", "Bend your knees")];
  assert.deepEqual(cues(plans, now), ["Bend your knees", "You will feel it"]);
});

test("made-up players' words never reach a real one", () => {
  const made = samplePlans(Date.UTC(2026, 11, 22), "Sam");
  const real = { ...made.find((p) => p.cue)!, id: "real", player: "Ana", sample: undefined };
  assert.deepEqual(saidBefore([...made, real], real), []);
});
