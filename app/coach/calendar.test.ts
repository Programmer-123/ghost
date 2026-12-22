// The calendar file's text, held to RFC 5545. Every player and count here is made up for the tests.

import assert from "node:assert/strict";
import { test } from "node:test";
import { calendarText, fold, playerReminder, teamReminder } from "./calendar";
import { screenCode, MOST_SQUARES } from "./screen-code";
import { decodeList, encodeList } from "./list-link";
import { DAY_MS, decode, encode, type Count, type Plan, type Team } from "./plan";

const T0 = new Date(2026, 11, 8, 19, 30).getTime();
const plan = (over: Partial<Plan> = {}): Plan => ({
  id: "abcd1234", made: T0, coach: "Sam", player: "Zoë", hand: "right", aim: { on: "words", shot: "7-iron, high; soft", target: "Within 10 yards" }, fix: null, cue: "Finish tall.", drill: "", gap: 2, other: "",
  counts: [{ at: T0, kind: "first", hit: 14, of: 40 }], remote: true, ...over,
});
const site = "https://getregroove.com/#";
const bytes = (s: string) => new TextEncoder().encode(s).length;
/** What a calendar does to read it: join the folded lines, then undo the escapes. The event's own lines come before its alert's. */
const read = (text: string) => new Map(text.replace(/\r\n[ \t]/g, "").split("\r\n").filter(Boolean).reverse().map((l) => [l.slice(0, l.indexOf(":")), l.slice(l.indexOf(":") + 1)]));
const plain = (v: string) => v.replace(/\\([\\;,nN])/g, (_, c: string) => (c.toLowerCase() === "n" ? "\n" : c));

test("a player's re-test is an all-day event on its day, and its link brings them back with their counts", () => {
  const p = plan();
  const url = `${site}plan=${encode(p)}`;
  const text = calendarText(playerReminder(p, url)!, T0);
  const f = read(text);
  assert.deepEqual([f.get("DTSTART;VALUE=DATE"), f.get("DTEND;VALUE=DATE")], ["20261222", "20261223"]);
  assert.equal(plain(f.get("SUMMARY")!), "Count 40 again: 7-iron, high; soft");
  assert.match(f.get("SUMMARY")!, /7-iron\\, high\\; soft/);
  const link = /https:\/\/\S+$/.exec(plain(f.get("DESCRIPTION")!))![0];
  assert.equal(link, url);
  assert.equal(f.get("URL"), url);
  assert.deepEqual(decode(link.split("=").slice(1).join("="))?.counts, p.counts);
  assert.match(f.get("DTSTAMP")!, /^\d{8}T\d{6}Z$/);
  assert.doesNotMatch(f.get("DESCRIPTION")!, /14/, "a calendar can be shared, so their number is only in the link");
  assert.ok(text.startsWith("BEGIN:VCALENDAR\r\nVERSION:2.0\r\n") && text.endsWith("END:VEVENT\r\nEND:VCALENDAR\r\n"));
  assert.equal(text.replace(/\r\n/g, "").match(/[\r\n]/), null, "every line ends the way the standard says");
});

test("after the re-test it's the second check, and after that there's nothing to remember", () => {
  const again: Count = { at: T0 + 15 * DAY_MS, kind: "retest", hit: 20, of: 40 };
  const p = plan({ counts: [...plan().counts, again] });
  const [one, two] = [playerReminder(plan(), site)!, playerReminder(p, site)!];
  assert.notEqual(one.uid, two.uid);
  assert.equal(two.on, T0 + 28 * DAY_MS);
  assert.equal(playerReminder(plan({ counts: [...p.counts, { ...again, at: T0 + 28 * DAY_MS }] }), site), null);
  assert.equal(playerReminder(plan({ counts: [] }), site), null);
  assert.equal(playerReminder(plan({ ended: true }), site), null);
});

test("an event that crosses the end of a month or a year stops on the right day", () => {
  const on = (y: number, m: number, d: number) => read(calendarText({ uid: "x", on: new Date(y, m, d, 23, 59).getTime(), title: "t", notes: [], url: "" }, T0));
  assert.equal(on(2026, 11, 31).get("DTEND;VALUE=DATE"), "20270101");
  assert.equal(on(2028, 1, 28).get("DTEND;VALUE=DATE"), "20280229");
  assert.equal(on(2027, 2, 28).get("DTSTART;VALUE=DATE"), "20270328", "the day the clocks change");
});

test("long lines are folded at 75 bytes, and never through a letter", () => {
  for (const line of ["short", "x".repeat(75), "x".repeat(76), "x".repeat(400), "é".repeat(200), "🎾".repeat(100), `a${"🎾".repeat(60)}`, "Zoë, ".repeat(50)]) {
    const parts = fold(line).split("\r\n");
    assert.ok(parts.every((p) => bytes(p) <= 75), line.slice(0, 12));
    assert.ok(parts.slice(1).every((p) => p.startsWith(" ")));
    assert.equal(parts.map((p, i) => (i ? p.slice(1) : p)).join(""), line);
    assert.ok(parts.every((p) => p.isWellFormed()));
  }
  assert.equal(fold("x".repeat(75)), "x".repeat(75));
});

test("a team's name can't break the file or add to it", () => {
  const nasty = "A\\B; C,\r\nEND:VEVENT\nBEGIN:VEVENT\u0000 🎾";
  const team = { ...plan(), id: "team0001", player: "", counts: [], team: { id: "team0001", name: nasty } } as Team;
  const text = calendarText(teamReminder(team, T0 + 14 * DAY_MS, `${site}team=abc`, null), T0);
  const lines = text.replace(/\r\n[ \t]/g, "").split("\r\n");
  assert.equal(lines.filter((l) => l === "END:VEVENT").length, 1);
  assert.equal(plain(read(text).get("SUMMARY")!), "A\\B; C,\nEND:VEVENT\nBEGIN:VEVENT  🎾: count 40 again");
  assert.ok(lines.every((l) => /^[A-Z][A-Z-]*[;:]/.test(l) || l === ""));
  assert.match(plain(read(text).get("DESCRIPTION")!), /#team=abc$/);
  const bad = calendarText({ uid: "x", on: T0, title: "t", notes: ["n"], url: "javascript:alert(1)" }, T0);
  assert.doesNotMatch(bad, /javascript|URL:/);
});

const squad = { ...plan(), id: "team0001", player: "", counts: [], team: { id: "team0001", name: "Imperial juniors" } } as Team;
const kids = ["Zoë", "Tom", "Priya"].map((player, i) => plan({ id: `play000${i}`, player, team: squad.team }));

test("a team's reminder made again is the same event, newer, whatever day it's for now", () => {
  const made = (now: number, on: number, listed: number | null) => read(calendarText(teamReminder(squad, on, `${site}team=abc`, listed), now));
  const [one, two, plainer] = [made(T0, T0 + 14 * DAY_MS, T0), made(T0 + 2 * DAY_MS, T0 + 16 * DAY_MS, T0 + 2 * DAY_MS), made(T0 + 2 * DAY_MS + 1000, T0 + 16 * DAY_MS, null)];
  assert.equal(one.get("UID"), two.get("UID"));
  assert.equal(two.get("UID"), plainer.get("UID"), "without the names is the same event too, so they go where a calendar updates");
  const order = [one, two, plainer].map((f) => Number(f.get("SEQUENCE")));
  assert.ok(order.every(Number.isInteger) && order[0] < order[1] && order[1] < order[2], `${order}`);
  assert.ok(order[2] < 2 ** 31);
  assert.notEqual(one.get("UID"), read(calendarText(teamReminder({ ...squad, id: "team0002" }, T0, site, T0), T0)).get("UID"));
});

test("no player's name is in what a calendar shows, and the one without names has none in its link either", () => {
  const names = calendarText(teamReminder(squad, T0 + 14 * DAY_MS, `${site}list=${encodeList(squad, kids, T0)}`, T0), T0);
  const none = calendarText(teamReminder(squad, T0 + 14 * DAY_MS, `${site}team=${encode(squad)}`, null), T0);
  for (const text of [names, none]) {
    const f = read(text);
    assert.equal(f.get("SUMMARY"), "Imperial juniors: count 40 again");
    for (const { player } of kids) assert.doesNotMatch([...f.values()].map(plain).join("\n"), new RegExp(`\\b${player}\\b`));
  }
  const code = (text: string) => /#(?:list|team)=([\w-]+)$/.exec(plain(read(text).get("DESCRIPTION")!))![1];
  assert.deepEqual(decodeList(code(names))?.plans.map((p) => p.player), ["Zoë", "Tom", "Priya"]);
  assert.match(plain(read(names).get("DESCRIPTION")!), /names and counts from 8 Dec in it.* keep it to yourself/);
  assert.equal(decodeList(code(none)), null);
  assert.deepEqual([decode(code(none))?.player, decode(code(none))?.counts], ["", []]);
  assert.match(plain(read(none).get("DESCRIPTION")!), /bring back the copy you kept/);
});

test("a player's count goes in a code a phone can read off a screen, until its link is too long", () => {
  const of = (n: number, over: Partial<Plan> = {}) => {
    const counts = Array.from({ length: n }, (_, i): Count => ({ at: T0 + 3 * i * DAY_MS, kind: i ? "practice" : "first", hit: 12, of: 20 }));
    return screenCode(`${site}counts=${encode(plan({ counts, team: { id: "team0001", name: "Imperial golf society" }, ...over }))}`);
  };
  for (const n of [1, 5, 12]) assert.ok(of(n)!.length <= MOST_SQUARES, `${n} counts`);
  assert.equal(of(80), null);
  assert.equal(of(1, { cue: "x".repeat(120), drill: "y".repeat(220) }) === null, false, "one count with long words from the coach still fits");
});
