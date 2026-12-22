// A captain's whole list in one link. Every player and count here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import { EMPTY_BOOK, became } from "./book";
import { bringList, decodeList, encodeList, missing, teamRemoved } from "./list-link";
import { DAY_MS, EMPTY_STORE, b64, decode, dropPlan, dropTeam, encode, joined, membersOf, parseRoute, putPlan, putTeam, stateOf, unb64, type Count, type Plan, type Store, type Team } from "./plan";

const T0 = 29_000_000 * 60_000;
const team: Team = { id: "team0001", team: { id: "team0001", name: "Imperial squash" }, made: T0, coach: "Alex", player: "", hand: "right", aim: { on: "court", stroke: "backhand", shot: "straight-drive", size: "standard" }, fix: null, cue: "", drill: "", gap: 2, other: "", counts: [], remote: true, noVideo: true };
const first = (n: number, hit: number): Count => ({ at: T0 + n * 60_000, kind: "first", hit, of: 40 });
const player = (n: number, more: Partial<Plan> = {}): Plan => ({ ...joined(team, `Player ${n}`, n % 5 ? "right" : "left"), id: `play${String(n).padStart(4, "0")}`, made: T0 + n * 60_000, counts: [first(n + 9, n % 41)], ...more });
const from = (...plans: Plan[]): Store => plans.reduce(putPlan, putTeam(EMPTY_STORE, team));

test("a phone that has forgotten everything gets everyone back as they were, due their re-test", () => {
  const own = player(3, { cue: "Only for them.", drill: "Slowly", noVideo: undefined });
  const typed = player(4, { counts: [] });
  const was = from(player(1), player(2), own, typed, player(5));
  const code = encodeList(team, membersOf(was, team.id))!;
  const list = decodeList(code)!;
  assert.deepEqual(list.team, team);
  const now = bringList(EMPTY_STORE, EMPTY_BOOK, list);
  assert.deepEqual(now.plans.map((p) => encode(p)), was.plans.map((p) => encode(p)), "names, hands, words and counts");
  assert.deepEqual(now.teams, [team]);
  assert.equal(stateOf(now.plans[0], T0 + 14 * DAY_MS), "retest");
  assert.deepEqual(missing(now, EMPTY_BOOK, list), []);
});

test("whoever the phone still has is left as they are, and only the others come back", () => {
  const was = from(player(1), player(2), player(3));
  const list = decodeList(encodeList(team, was.plans)!)!;
  const newer: Plan = { ...player(1), counts: [first(10, 1), { at: T0 + 14 * DAY_MS, kind: "retest", hit: 30, of: 40 }] };
  const now = from(newer);
  assert.deepEqual(missing(now, EMPTY_BOOK, list).map((p) => p.player), ["Player 2", "Player 3"]);
  const back = bringList(now, EMPTY_BOOK, list);
  assert.deepEqual(back.plans.map((p) => p.counts.length), [2, 1, 1]);
  // One who has since been joined into another entry isn't missing.
  const twin = became(EMPTY_BOOK, "play0002", "play0009");
  assert.deepEqual(missing(from(newer, player(9)), twin, list).map((p) => p.player), ["Player 3"]);
});

test("one the captain removed stays removed, and a whole team they removed is asked about", () => {
  const was = from(player(1), player(2), player(3));
  const list = decodeList(encodeList(team, was.plans)!)!;
  assert.deepEqual(missing(dropPlan(was, "play0002"), EMPTY_BOOK, list), []);
  const none = dropTeam(was, team.id);
  assert.equal(teamRemoved(none, list), true);
  assert.equal(teamRemoved(EMPTY_STORE, list), false, "a phone that was cleared doesn't say they removed it");
  assert.equal(missing(none, EMPTY_BOOK, list).length, 3);
  const back = bringList(none, EMPTY_BOOK, list);
  assert.deepEqual([back.plans.length, back.teams?.length, teamRemoved(back, list), back.gone], [3, 1, false, undefined]);
});

test("who goes in it: everyone on the team's shot, and nobody's old shot or another team", () => {
  const other = { ...player(7), team: { id: "team0002", name: "Seconds" } };
  const old = player(8, { aim: { on: "court", stroke: "forehand", shot: "drop", size: "standard" } });
  const list = decodeList(encodeList(team, [player(1), other, old, player(9, { ended: true })])!)!;
  assert.deepEqual(list.plans.map((p) => p.id), ["play0001"]);
  assert.equal(encodeList(team, [player(1, { counts: [] })]), null, "with nothing counted there is nothing to keep");
  assert.equal(encodeList(team, []), null);
});

test("how long it gets: a squad fits easily, and one that wouldn't fit isn't made", () => {
  const squad = (n: number) => encodeList(team, Array.from({ length: n }, (_, i) => player(i)));
  assert.ok(squad(20)!.length < 1700, `${squad(20)!.length}`);
  assert.ok(squad(100) !== null);
  assert.equal(squad(199), null);
});

test("a link is checked, whoever made it", () => {
  const code = encodeList(team, [player(1), player(2)])!;
  assert.deepEqual(parseRoute(`#list=${code}`), { to: "list", code });
  assert.equal(decodeList(code.slice(0, 80)), null, "cut short");
  assert.equal(decodeList(encode(player(1))), null, "a player's link isn't a list");
  assert.equal(decode(code), null, "and a list isn't a player's");
  const v = JSON.parse(unb64(code)) as unknown[][];
  const bad = (rows: unknown[]) => decodeList(b64(JSON.stringify([v[0], ...rows])));
  assert.equal(bad([]), null);
  assert.equal(bad([7, null, ["<b>", 1, 2, 3, 4], { a: 1 }]), null);
  assert.deepEqual(bad([v[1], v[1], ["play0005", v[1][1], 24, "x".repeat(500), [[0, "f", 99, 40], [0, "f", 9, 40]]]])!.plans.map((p) => [p.id, p.player.length <= 40, p.counts.length]), [["play0001", true, 1], ["play0005", true, 1]]);
});
