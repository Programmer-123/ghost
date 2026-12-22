// A captain's whole list in one link. Every player and count here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import { EMPTY_BOOK, became, type Book } from "./book";
import { bringList, decodeList, dropReminded, encodeList, offers, parseReminders, putReminded, remindedOf, sinceWords, teamRemoved } from "./list-link";
import { DAY_MS, EMPTY_STORE, b64, decode, dropCount, dropPlan, dropTeam, encode, joined, membersOf, parseRoute, planOf, putBack, putPlan, putTeam, stateOf, unb64, type Count, type Plan, type Store, type Team } from "./plan";
import { joinTwins } from "./twins";

const T0 = 29_000_000 * 60_000;
const team: Team = { id: "team0001", team: { id: "team0001", name: "Imperial squash" }, made: T0, coach: "Alex", player: "", hand: "right", aim: { on: "court", stroke: "backhand", shot: "straight-drive", size: "standard" }, fix: null, cue: "", drill: "", gap: 2, other: "", counts: [], remote: true, noVideo: true };
const first = (n: number, hit: number): Count => ({ at: T0 + n * 60_000, kind: "first", hit, of: 40 });
const practice = (days: number, hit: number): Count => ({ at: T0 + days * DAY_MS, kind: "practice", hit, of: 20 });
const player = (n: number, more: Partial<Plan> = {}): Plan => ({ ...joined(team, `Player ${n}`, n % 5 ? "right" : "left"), id: `play${String(n).padStart(4, "0")}`, made: T0 + n * 60_000, counts: [first(n + 9, n % 41)], ...more });
const from = (...plans: Plan[]): Store => plans.reduce(putPlan, putTeam(EMPTY_STORE, team));
const listOf = (...plans: Plan[]) => decodeList(encodeList(team, plans, T0 + DAY_MS)!)!;
/** What the page offers: whose, how many counts, and whether they start ticked. */
const said = (s: Store, list: ReturnType<typeof listOf>, b = EMPTY_BOOK) => offers(s, b, list).map((o) => [o.plan.player, o.late, o.removed ? "off" : "on"]);
const bringAll = (s: Store, list: ReturnType<typeof listOf>, b: Book = EMPTY_BOOK) => bringList(s, b, list, offers(s, b, list).filter((o) => !o.removed));
const byId = (s: Store) => [...s.plans].sort((x, y) => (x.id < y.id ? -1 : 1)).map((p) => encode(p));

test("a phone that has forgotten everything gets everyone back as they were, due their re-test", () => {
  const own = player(3, { cue: "Only for them.", drill: "Slowly", noVideo: undefined });
  const typed = player(4, { counts: [] });
  const was = from(player(1), player(2), own, typed, player(5));
  const list = listOf(...membersOf(was, team.id));
  assert.deepEqual(list.team, team);
  assert.equal(list.at, T0 + DAY_MS, "and says when it was made");
  const { store: now } = bringAll(EMPTY_STORE, list);
  assert.deepEqual(byId(now), byId(was), "names, hands, words and counts");
  assert.deepEqual(now.teams, [team]);
  assert.equal(stateOf(planOf(now, "play0001")!, T0 + 14 * DAY_MS), "retest");
  assert.deepEqual(offers(now, EMPTY_BOOK, list), []);
});

test("whoever the phone still has keeps what they have, and only the others come back", () => {
  const list = listOf(player(1), player(2), player(3));
  const newer: Plan = { ...player(1), counts: [first(10, 1), { at: T0 + 14 * DAY_MS, kind: "retest", hit: 30, of: 40 }] };
  const now = from(newer);
  assert.deepEqual(said(now, list), [["Player 2", 0, "on"], ["Player 3", 0, "on"]]);
  assert.deepEqual(bringAll(now, list).store.plans.map((p) => p.counts.length), [2, 1, 1]);
  // One who has since been joined into another entry isn't missing.
  const twin = became(EMPTY_BOOK, "play0002", "play0009");
  assert.deepEqual(said(from(newer, player(9, { counts: player(2).counts })), list, twin), [["Player 3", 0, "on"]]);
});

test("somebody who is back on the phone is offered the counts it doesn't have, each once", () => {
  const whole = player(1, { counts: [first(10, 1), practice(3, 8), practice(6, 9)] });
  const list = listOf(whole, player(2));
  // The phone was cleared, then had Player 1 back from an old link.
  const now = from(player(1), player(2));
  assert.deepEqual(said(now, list), [["Player 1", 2, "on"]]);
  const { store } = bringAll(now, list);
  assert.deepEqual(planOf(store, "play0001")!.counts, whole.counts);
  assert.equal(store.plans.length, 2);
  assert.deepEqual(said(store, list), [], "and then there's nothing more to add");
  // A re-test made here since stays, and one the captain took out stays out.
  const retest: Count = { at: T0 + 14 * DAY_MS, kind: "retest", hit: 30, of: 40 };
  const mine = from(dropCount({ ...whole, counts: [first(10, 1), practice(3, 8), retest] }, practice(3, 8)), player(2));
  assert.deepEqual(said(mine, list), [["Player 1", 1, "on"]]);
  assert.deepEqual(planOf(bringAll(mine, list).store, "play0001")!.counts, [first(10, 1), practice(6, 9), retest]);
});

test("counts of two entries that were joined aren't added a second time, or put back once taken out", () => {
  const [typed, phone] = [player(1, { player: "Sam", counts: [first(5, 12)] }), player(2, { player: "Sam", counts: [first(60, 30)] })];
  const list = listOf(typed, phone);
  const one = joinTwins(from(typed, phone), EMPTY_BOOK, [typed.id, phone.id])!;
  assert.deepEqual(one.plan.counts.map((c) => c.kind), ["first", "practice"], "the second first count is another kind now");
  assert.deepEqual(said(one.store, list, one.book), []);
  const less = putPlan(one.store, dropCount(one.plan, one.plan.counts[1]));
  assert.deepEqual(said(less, list, one.book), []);
});

test("one the captain removed starts unticked, and only comes back when they say so", () => {
  const list = listOf(player(1), player(2), player(3));
  const now = dropPlan(from(player(1), player(2), player(3)), "play0002");
  assert.deepEqual(said(now, list), [["Player 2", 0, "off"]]);
  assert.equal(bringAll(now, list).store.plans.length, 2);
  const { store } = bringList(now, EMPTY_BOOK, list, offers(now, EMPTY_BOOK, list));
  assert.deepEqual([store.plans.length, store.gone], [3, undefined]);
});

test("somebody can be left out on a phone that was cleared", () => {
  const list = listOf(player(1), player(2), player(3));
  const { store } = bringList(EMPTY_STORE, EMPTY_BOOK, list, offers(EMPTY_STORE, EMPTY_BOOK, list).filter((o) => o.plan.player !== "Player 2"));
  assert.deepEqual(store.plans.map((p) => p.player), ["Player 1", "Player 3"]);
  assert.deepEqual(said(store, list), [["Player 2", 0, "off"]], "and the next time they aren't ticked");
  assert.equal(teamRemoved(store, list), false);
});

test("a whole team they removed is asked about, and still offered once they set it up again", () => {
  const list = listOf(player(1), player(2), player(3));
  // Player 2 asked to be taken off, and later the whole team went by mistake.
  const none = dropTeam(dropPlan(from(player(1), player(2), player(3)), "play0002"), team.id);
  assert.equal(teamRemoved(none, list), true);
  assert.equal(teamRemoved(EMPTY_STORE, list), false, "a phone that was cleared doesn't say they removed it");
  assert.deepEqual(said(none, list), [["Player 1", 0, "on"], ["Player 2", 0, "off"], ["Player 3", 0, "on"]]);
  const { store: back } = bringAll(none, list);
  assert.deepEqual([back.plans.length, back.teams?.length, teamRemoved(back, list), back.gone], [2, 1, false, ["play0002"]]);
  // They kept its list again from its own link, which is an empty team.
  const again = putTeam(putBack(none, [team.id]), team);
  assert.deepEqual(said(again, list), [["Player 1", 0, "off"], ["Player 2", 0, "off"], ["Player 3", 0, "off"]]);
  assert.equal(bringList(again, EMPTY_BOOK, list, offers(again, EMPTY_BOOK, list)).store.plans.length, 3);
  assert.deepEqual(said(putTeam(none, team), list).length, 3, "also on a phone that did so before this was mended");
});

test("a name typed again since gives up its place, and two of one name in the link both come back", () => {
  const list = listOf(player(1, { player: "Sam" }), player(2, { player: "Sam", counts: [] }));
  assert.equal(bringAll(EMPTY_STORE, list).store.plans.length, 2);
  const got = bringAll(from(player(7, { player: "Ann", counts: [] })), listOf(player(1, { player: "Ann" })));
  assert.deepEqual([got.store.plans.map((p) => p.id), got.joined], [["play0001"], [["play0007", "play0001"]]]);
});

test("who goes in it: everyone on the team's shot, and nobody's old shot or another team", () => {
  const other = { ...player(7), team: { id: "team0002", name: "Seconds" } };
  const old = player(8, { aim: { on: "court", stroke: "forehand", shot: "drop", size: "standard" } });
  assert.deepEqual(listOf(player(1), other, old, player(9, { ended: true })).plans.map((p) => p.id), ["play0001"]);
  assert.equal(encodeList(team, [player(1, { counts: [] })], T0), null, "with nothing counted there is nothing to keep");
  assert.equal(encodeList(team, [], T0), null);
});

test("how long it gets: a squad fits easily, and one that wouldn't fit isn't made", () => {
  const squad = (n: number) => encodeList(team, Array.from({ length: n }, (_, i) => player(i)), T0);
  assert.ok(squad(20)!.length < 1700, `${squad(20)!.length}`);
  assert.ok(squad(100) !== null);
  assert.equal(squad(199), null);
});

test("the captain's own details stay out of it, so everyone on the team's shot is still short", () => {
  const by = { phone: "447700900123", book: "https://example.com/book" };
  const plans = [player(1), player(2)];
  assert.equal(encodeList({ ...team, by }, plans, T0 + DAY_MS), encodeList(team, plans, T0 + DAY_MS));
});

test("a link is checked, whoever made it", () => {
  const code = encodeList(team, [player(1), player(2)], T0)!;
  assert.deepEqual(parseRoute(`#list=${code}`), { to: "list", code });
  assert.equal(decodeList(code.slice(0, 80)), null, "cut short");
  assert.equal(decodeList(encode(player(1))), null, "a player's link isn't a list");
  assert.equal(decode(code), null, "and a list isn't a player's");
  const v = JSON.parse(unb64(code)) as unknown[][];
  const link = (all: unknown[]) => decodeList(b64(JSON.stringify(all)));
  const bad = (rows: unknown[]) => link([v[0], v[1], ...rows]);
  assert.equal(bad([]), null);
  assert.equal(bad([7, null, ["<b>", 1, 2, 3, 4], { a: 1 }]), null);
  assert.deepEqual(bad([v[2], v[2], ["play0005", v[2][1], 24, "x".repeat(500), [[0, "f", 99, 40], [0, "f", 9, 40]]]])!.plans.map((p) => [p.id, p.player.length <= 40, p.counts.length]), [["play0001", true, 1], ["play0005", true, 1]]);
  for (const day of [null, "29000000", -1, 7, 1e300, [], {}]) assert.equal(link([day, ...v.slice(1)]), null, `a list from ${JSON.stringify(day)}`);
});

test("the team's page says what its reminder hasn't got, and nothing when it has it all", () => {
  const was = from(player(1), player(2));
  const made = (s: Store, names = true) => remindedOf(team, membersOf(s, team.id), T0 + DAY_MS, T0 + 14 * DAY_MS, names);
  const r = made(was);
  const says = (s: Store, b = EMPTY_BOOK) => sinceWords(r, s, b, team);
  assert.equal(says(was), "");
  const late = putPlan(was, player(3));
  assert.equal(says(late), "1 count since your reminder.", "even one hit before the reminder was made");
  assert.equal(sinceWords(made(late), late, EMPTY_BOOK, team), "", "until it's made again");
  assert.equal(says(putPlan(late, { ...player(1), counts: [first(10, 1), practice(3, 9)] })), "2 counts since your reminder.");
  assert.equal(says(putPlan(late, player(4, { counts: [] }))), "1 count and 1 new player since your reminder.");
  assert.equal(says(dropPlan(was, "play0002")), "1 player you removed is still in your reminder.");
  assert.equal(says(dropPlan(late, "play0002")), "1 count since your reminder. 1 player you removed is still in your reminder.");
  assert.equal(sinceWords(made(was, false), late, EMPTY_BOOK, team), "", "one without names never had the counts");
  const sams = from(player(1, { player: "Sam" }), player(2, { player: "Sam" }));
  const one = joinTwins(sams, EMPTY_BOOK, ["play0001", "play0002"])!;
  assert.equal(sinceWords(made(sams), one.store, one.book, team), "", "two who turned out to be one are nobody new");
});

test("what is kept about a reminder has no names in it, is checked, and goes with the team", () => {
  const r = remindedOf(team, [player(1), player(2)], T0 + DAY_MS, T0 + 14 * DAY_MS, true);
  const all = putReminded(putReminded([], { ...r, on: T0 + DAY_MS }), r);
  assert.deepEqual(parseReminders(JSON.stringify(all)), [r], "one for each team");
  assert.doesNotMatch(JSON.stringify(all), /Player/);
  assert.deepEqual(dropReminded(all, team.id), []);
  assert.deepEqual(parseReminders(null), []);
  assert.deepEqual(parseReminders("{"), []);
  assert.deepEqual(parseReminders('{"a":1}'), []);
  assert.deepEqual(parseReminders(JSON.stringify([null, 7, { team: 1 }, { ...r, on: "soon" }, { ...r, at: 1e300 }, { ...r, held: [7, [1], ["play0001", "x", T0]] }])), [{ ...r, held: [["play0001", T0]] }]);
});
