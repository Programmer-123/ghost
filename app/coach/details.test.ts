// What a coach says about themselves: read as it is typed, sent in a link, kept, and changed. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/details.test.ts
// Every name, number and address here is made up. The numbers are from the ranges kept for that.

import assert from "node:assert/strict";
import { test } from "node:test";
import { chatUrl, otherWays, packed, shownBook, shownPhone, typedBook, typedPhone, unpacked } from "./details";
import { EMPTY_STORE, LIMITS, decode, encode, inOtherNames, isYours, keepsFor, nameFrom, nameless, parseRoute, parseStore, planOf, putDetails, putPlan, putTeam, readPlan, refresh, signed, takeIn, teamFrom, theirs, unsigned, yourName, type Plan, type Store } from "./plan";
import { EASY, easiest, qrOf } from "./qr";

const T0 = 29_000_000 * 60_000;
const plan = (over: Partial<Plan> = {}): Plan => ({
  id: "abcd1234", made: T0, coach: "Sam", player: "Zoë", hand: "right", aim: { on: "words", shot: "7-iron", target: "On the green" },
  fix: null, cue: "Finish tall.", drill: "", gap: 2, other: "", counts: [{ at: T0, kind: "first", hit: 14, of: 40 }], ...over,
});
const by = { line: "Head coach, your club", phone: "447700900123", book: "https://yourclub.co.uk/lessons" };
const store = (over: Partial<Store> = {}): Store => ({ ...EMPTY_STORE, coach: "Sam", plans: [plan()], ...over });
/** What of it a link carries. */
const ways = { phone: by.phone, book: by.book };
/** As it comes back from the browser. */
const kept = (s: Store) => parseStore(JSON.stringify(unsigned(s)));

// ---- as it is typed -----------------------------------------------------------------------------------------------

test("a number is read however it is written, once it has its country code", () => {
  for (const said of ["+447700900123", "+44 7700 900123", "0044 7700 900 123", "+44 (0)7700 900123", "+44 07700-900123", " \u202a+44\u00a07700\u00a0900123\u202c ", "＋44 7700 900123"]) assert.deepEqual(typedPhone(said), { value: "447700900123", trouble: "" }, said);
  assert.equal(typedPhone("+1 (202) 555-0143").value, "12025550143");
  assert.equal(typedPhone("+353 20 910 1234").value, "353209101234");
  assert.deepEqual(typedPhone("  "), { value: "", trouble: "" });
});

test("a number that could be anybody's is not guessed at", () => {
  for (const said of ["07700 900123", "7700 900123", "447700900123"]) assert.match(typedPhone(said).trouble, /\+44/, said);
  for (const said of ["+44 7700 90012", "+44 7700 9001234", "+0 7700 900123", "+12345", "+1234567890123456", "+44 7700 90012x", "+", "+44 7700 900123 ext 2"]) {
    const t = typedPhone(said);
    assert.equal(t.value, "", said);
    assert.match(t.trouble, /whole number/, said);
  }
});

test("a booking page is a web page, and a safe one", () => {
  assert.equal(typedBook("yourclub.co.uk/lessons").value, "https://yourclub.co.uk/lessons");
  assert.equal(typedBook(" https://yourclub.co.uk/ ").value, "https://yourclub.co.uk");
  assert.equal(typedBook("https://book.example.com/sam?with=sam&at=1#top").value, "https://book.example.com/sam?with=sam&at=1#top");
  assert.match(typedBook("http://yourclub.co.uk").trouble, /https/);
  for (const bad of ["javascript:alert(1)", "JavaScript:alert(1)", "data:text/html,hi", "mailto:sam@example.com", "tel:+447700900123", "file:///etc/passwd", "https://", "https://localhost/x", "https://127.0.0.1/x", "https://real-bank.com@evil.example.com", "call me", "sam", "java\nscript:alert(1)"]) {
    const t = typedBook(bad);
    assert.equal(t.value, "", bad);
    assert.ok(t.trouble, bad);
  }
  assert.match(typedBook(`https://example.com/${"a".repeat(300)}`).trouble, /too long/);
});

test("a button says where it goes, and a long address can't hide whose it is", () => {
  for (const spaced of ["+44 7700 900123", "+44 20 7946 0958", "+44 161 496 0000", "+44 1632 960001", "+1 212 555 0123", "+353 851 234 567", "+34 612 345 678", "+61 412 345 678", "+65 812 345 67"]) assert.equal(shownPhone(typedPhone(spaced).value), spaced);
  assert.equal(shownBook("https://www.yourclub.co.uk/lessons"), "www.yourclub.co.uk/lessons");
  assert.equal(shownBook("https://yourclub.co.uk"), "yourclub.co.uk");
  assert.equal(shownBook(`https://evil.example.com/${"a".repeat(50)}?yourclub.co.uk`), "evil.example.com/\u2026");
  const long = shownBook(`https://yourclub.co.uk.${"a".repeat(50)}.evil.example.com/`);
  assert.ok(long.startsWith("\u2026") && long.endsWith(".evil.example.com/\u2026") && long.length <= 40);
  // Letters that only look like the club's are shown as what they are.
  assert.equal(shownBook(typedBook("https://y\u043eurclub.co.uk").value).slice(0, 4), "xn--");
});

test("a message opens the coach's own chat with every letter in it", () => {
  assert.equal(chatUrl("447700900123"), "https://wa.me/447700900123");
  const text = "14/40 & 50%? Here: https://example.com/#counts=a-b_c";
  assert.equal(new URL(chatUrl("447700900123", text)).searchParams.get("text"), text);
});

// ---- in a link ----------------------------------------------------------------------------------------------------

/** Links made before a coach could say anything but their name: a plan, one from a team, one with a count taken out, and one with a step set. */
const OLD = {
  bare: "WzEsImFiY2QxMjM0IiwyOTAwMDAwMCwwLCJTYW0iLCJab8OrIixbIjctaXJvbiIsIk9uIHRoZSBncmVlbiJdLCIiLCJGaW5pc2ggdGFsbC4iLCIiLDIsIiIsW1swLCJmIiwxNCw0MF1dXQ",
  team: "WzEsImFiY2QxMjM0IiwyOTAwMDAwMCwwLCJTYW0iLCJab8OrIixbIjctaXJvbiIsIk9uIHRoZSBncmVlbiJdLCIiLCJGaW5pc2ggdGFsbC4iLCIiLDIsIiIsW1swLCJmIiwxNCw0MF1dLFsidGVhbTAwMDEiLCJGaXJzdHMiXV0",
  out: "WzEsImFiY2QxMjM0IiwyOTAwMDAwMCwwLCJTYW0iLCJab8OrIixbIjctaXJvbiIsIk9uIHRoZSBncmVlbiJdLCIiLCJGaW5pc2ggdGFsbC4iLCIiLDIsIiIsW1swLCJmIiwxNCw0MF1dLDAsW1sxLCJwIl1dXQ",
  how: "WzEsImFiY2QxMjM0IiwyOTAwMDAwMCwwLCJTYW0iLCJab8OrIixbIjctaXJvbiIsIk9uIHRoZSBncmVlbiJdLCIiLCJGaW5pc2ggdGFsbC4iLCIiLDIsIiIsW1swLCJmIiwxNCw0MF1dLDAsW10sWzAsMiwxLCIiXV0",
};
const more: Record<keyof typeof OLD, Partial<Plan>> = {
  bare: {}, team: { team: { id: "team0001", name: "Firsts" } }, out: { out: [{ at: T0 + 60_000, kind: "practice" }] }, how: { practice: { at: T0, step: 2, hold: true } },
};

test("a coach with no details sends the links they always did, letter for letter", () => {
  for (const k of Object.keys(OLD) as (keyof typeof OLD)[]) {
    assert.equal(encode(plan(more[k])), OLD[k], k);
    assert.equal(encode(signed(store(), plan(more[k]))), OLD[k], k);
    assert.deepEqual(decode(OLD[k]), plan(more[k]), k);
  }
});

test("the number and the booking page are the last thing in a link, and only as much as there is", () => {
  const parts = (p: Plan) => JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(encode(p).replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0)))) as unknown[];
  for (const k of Object.keys(OLD) as (keyof typeof OLD)[]) {
    const [without, withThem] = [parts(plan(more[k])), parts(plan({ ...more[k], by }))];
    assert.deepEqual(withThem.slice(0, without.length), without, k);
    assert.equal(withThem.length, 17, k);
    assert.deepEqual(withThem[16], [447700900123, "yourclub.co.uk/lessons"]);
    assert.deepEqual(decode(encode(plan({ ...more[k], by }))), plan({ ...more[k], by: ways }), k);
  }
  assert.deepEqual([packed(undefined), packed({}), packed({ phone: by.phone }), packed({ book: by.book })], [null, null, [447700900123], [0, "yourclub.co.uk/lessons"]]);
  for (const some of [{ phone: by.phone }, { book: by.book }]) assert.deepEqual(decode(encode(plan({ by: some })))?.by, some);
});

test("a club never goes in a link, and one put there by hand is not read", () => {
  assert.equal(packed({ line: by.line }), null);
  assert.equal(encode(plan({ by: { line: by.line } })), OLD.bare, "nor does anything else change");
  assert.equal(encode(plan({ by })), encode(plan({ by: ways })));
  assert.deepEqual(unpacked([447700900123, "yourclub.co.uk", "Head coach, Another Club"]), { phone: "447700900123", book: "https://yourclub.co.uk" });
});

test("nothing in a link is taken at its word", () => {
  const read = (d: unknown) => readPlan({ ...plan(), by: unpacked(d) })?.by;
  for (const bad of [undefined, null, 0, "x", {}, [], [0], [null, null, null], [{}, {}], [1.5], [-447700900123], [1e30], ["447700900123"], [0, "evil"], [0, "a@evil.example.com"], [0, 7]]) assert.equal(read(bad), undefined, JSON.stringify(bad));
  assert.equal(parseStore(JSON.stringify({ coach: "Sam", plans: [], by: { line: `  A\u0000 \u202eb${"c".repeat(200)}` } })).by?.line?.length, LIMITS.line, "nor in what was kept");
  for (const book of ["javascript:alert(1)", "data:text/html,x", "http://yourclub.co.uk", " https://yourclub.co.uk@evil.example.com"]) assert.equal(readPlan({ ...plan(), by: { book } })?.by, undefined, book);
  assert.equal(readPlan({ ...plan(), by: { phone: "+447700900123" } })?.by, undefined);
});

test("a result keeps the coach on it when the player's name comes off", () => {
  assert.deepEqual([nameless(plan({ by })).coach, nameless(plan({ by })).player, nameless(plan({ by })).by], ["Sam", "", by]);
});

test("a player who goes back to an old link keeps the coach's number and new name", () => {
  const mine = plan({ coach: "Sam Carter", by });
  assert.deepEqual([refresh(mine, plan()).coach, refresh(mine, plan()).by], ["Sam Carter", by]);
  assert.equal(refresh(plan(), plan({ coach: "Sam C" })).coach, "Sam C");
});

test("a link with somebody else's number on it doesn't take the coach's place", () => {
  const mine = plan({ coach: "Sam", by: { phone: "447700900123", book: "https://yourclub.co.uk/lessons" } });
  const stranger = plan({ coach: "Sam", cue: "Turn first.", by: { phone: "447700900999" } });
  const next = refresh(mine, stranger);
  assert.deepEqual([next.by, next.cue], [mine.by, "Turn first."], "the coach's words come through, and the number they had stays");
  assert.deepEqual(otherWays(mine.by, stranger.by), { phone: "447700900999" });
  // Once the player has said it's right, the same link has nothing more to ask.
  const taken = { ...next, by: stranger.by };
  assert.deepEqual([otherWays(taken.by, stranger.by), refresh(taken, stranger).by], [null, stranger.by]);
  // Every way of slipping one in.
  const { phone, book } = mine.by!;
  assert.deepEqual(otherWays({ phone, book }, { phone, book: "https://evil.example.com" }), { book: "https://evil.example.com" });
  assert.deepEqual(otherWays({ phone }, { book: "https://evil.example.com" }), { book: "https://evil.example.com" });
  assert.deepEqual(otherWays({ phone, book }, { phone: "447700900999", book: "https://evil.example.com" }), { phone: "447700900999", book: "https://evil.example.com" });
  // What a coach does with their own: the first one, one more, one less, none.
  for (const [had, now] of [[undefined, { phone }], [{ phone }, { phone, book }], [{ phone, book }, { phone }], [{ phone }, undefined], [{ phone }, { phone }]]) assert.equal(otherWays(had, now), null);
});

test("a team's code stays easy to scan with the longest details", () => {
  const team = teamFrom({ ...plan(), team: { id: "team0001", name: "Wimbledon first team" } });
  const asked = { ...team, cue: "Finish tall, with your belt to the target.", drill: "Hit ten slow ones first, then ten at full speed. Hold the finish each time, and count to two before you look up." };
  const long = { phone: "447700900123", book: `https://yourclub.co.uk/${"a".repeat(170)}` };
  const link = (d: Plan["by"]) => `https://example.com/coach/#team=${encode({ ...asked, by: d })}`;
  assert.ok(qrOf(link(long))!.length > EASY, "or there is nothing to leave out");
  const all = [long, { phone: long.phone }, undefined].map(link);
  assert.deepEqual(easiest(all), qrOf(all[1]));
  assert.ok(easiest(all)!.length <= EASY);
  assert.deepEqual(easiest([link(by), link(undefined)]), qrOf(link(by)), "short ones go in");
  const huge = "x".repeat(2000);
  assert.deepEqual(easiest([`${huge}xx`, huge]), qrOf(huge), "the last one, when none is easy");
  assert.equal(easiest(["x".repeat(3000)]), null);
});

// ---- kept, and changed --------------------------------------------------------------------------------------------

test("details are kept once, beside the players and never on one", () => {
  const s = kept(putDetails(store(), "Sam", by));
  assert.deepEqual(s.by, by);
  const again = kept(putPlan(s, signed(s, planOf(s, "abcd1234")!)));
  assert.equal(again.plans[0].by, undefined);
  assert.deepEqual(signed(again, again.plans[0]).by, by);
});

test("what was kept before there were details, or is spoilt, still opens", () => {
  const old = parseStore(JSON.stringify({ coach: "Sam", plans: [plan()], open: null }));
  assert.deepEqual([old.by, old.was, old.plans.length], [undefined, undefined, 1]);
  for (const odd of [{ by: "x", was: "x" }, { by: { line: 7, phone: 447700900123, book: "ftp://a.com" }, was: [7, null, " "] }, { by: [], was: {} }]) {
    const s = parseStore(JSON.stringify({ coach: "Sam", plans: [plan()], ...odd }));
    assert.deepEqual([s.by, s.was, s.plans.length], [undefined, undefined, 1]);
  }
  assert.equal(parseStore(JSON.stringify({ coach: "Sam", plans: [], was: Array.from({ length: 50 }, (_, i) => `Name ${i}`) })).was?.length, LIMITS.was);
});

test("a new name reaches every player, and the links they have still count as the coach's", () => {
  const team = teamFrom({ ...plan({ id: "team0001" }), team: { id: "team0001", name: "Firsts" } });
  const s = kept(putDetails(putTeam(store({ plans: [plan(), plan({ id: "zzzz0002", coach: "" }), plan({ id: "zzzz0003", coach: "sam " })] }), team), "Sam Carter", by));
  assert.deepEqual(s.plans.map((p) => p.coach), ["Sam Carter", "Sam Carter", "Sam Carter"]);
  assert.equal(s.teams![0].coach, "Sam Carter");
  assert.deepEqual([s.coach, s.was], ["Sam Carter", ["Sam"]]);
  // A count from a player whose link has the old name, on a phone that has lost them.
  const cleared = { ...s, plans: [], teams: undefined };
  const old = decode(encode(plan({ id: "zzzz0004" })))!;
  assert.ok(keepsFor(cleared, old));
  assert.equal(takeIn(cleared, old).plans[0].coach, "Sam Carter");
  assert.ok(!keepsFor(cleared, plan({ id: "zzzz0005", coach: "Priya" })));
});

test("names add up over several changes, and going back to one is no trouble", () => {
  const s = ["Sam C", "Coach Sam", "Sam"].reduce((x, n) => kept(putDetails(x, n, {})), store());
  assert.deepEqual([s.coach, s.was, s.plans[0].coach], ["Sam", ["Sam C", "Coach Sam"], "Sam"]);
  const many = Array.from({ length: 20 }, (_, i) => `Sam ${i}`).reduce((x, n) => kept(putDetails(x, n, {})), store());
  assert.equal(many.was?.length, LIMITS.was);
  assert.equal(many.plans[0].coach, "Sam 19", "nobody is left behind in a name that has been forgotten");
});

test("another coach's players on the same phone keep their name, and never get this coach's number", () => {
  const theirsToo = plan({ id: "zzzz0002", coach: "Priya", player: "Ben" });
  const s = kept(putDetails(store({ plans: [plan(), theirsToo] }), "Sam Carter", by));
  assert.equal(planOf(s, "zzzz0002")!.coach, "Priya");
  assert.ok(!isYours(s, planOf(s, "zzzz0002")!));
  assert.equal(signed(s, planOf(s, "zzzz0002")!).by, undefined);
  assert.deepEqual(inOtherNames(s), { players: 1, names: ["Priya"] });
  // Until the coach says that was them too.
  const all = kept(putDetails(s, "Sam Carter", by, true));
  assert.deepEqual([planOf(all, "zzzz0002")!.coach, all.was, inOtherNames(all).players], ["Sam Carter", ["Sam", "Priya"], 0]);
});

test("a name typed on a player's form is the coach's from then on, and one left alone changes nothing", () => {
  assert.equal(nameFrom(EMPTY_STORE, "Sam", "").coach, "Sam");
  const s = nameFrom(store(), "Sam Carter", "Sam");
  assert.deepEqual([s.coach, s.was], ["Sam Carter", ["Sam"]]);
  assert.ok(isYours(s, plan()), "the others still say Sam");
  assert.equal(nameFrom(store(), "Priya", "Priya").coach, "Sam", "somebody else's player, saved again");
  assert.equal(nameFrom(store(), "", "Sam").coach, "Sam");
});

test("a phone that only has players from their links knows its coach by them", () => {
  const s = store({ coach: "", plans: [plan({ id: "zzzz0001", coach: "Mock", sample: true }), plan(), plan({ id: "zzzz0002", coach: "Priya" })] });
  assert.deepEqual([yourName(s), yourName(EMPTY_STORE), yourName(store())], ["Sam", "", "Sam"]);
  const next = kept(putDetails({ ...s, coach: yourName(s) }, "Sam Carter", by));
  assert.deepEqual([planOf(next, "abcd1234")!.coach, planOf(next, "zzzz0002")!.coach], ["Sam Carter", "Priya"]);
});

test("taking details off takes all of them off", () => {
  const s = kept({ ...putDetails(putDetails(store(), "Sam", by), "", {}), was: undefined });
  assert.deepEqual([s.coach, s.by, s.was, s.plans[0].coach], ["", undefined, undefined, ""]);
  assert.ok(!JSON.stringify(s).includes("Sam") && !JSON.stringify(s).includes("7700"));
});

test("a player with plans from before and after a new name is still one person to take off", () => {
  const mine = store({ coach: "", plans: [plan({ by }), plan({ id: "zzzz0002", coach: "Sam Carter", by }), plan({ id: "zzzz0003", coach: "Priya" })] });
  assert.deepEqual(theirs(mine, mine.plans[0]).map((p) => p.id), ["abcd1234", "zzzz0002"]);
});

test("the details screen goes back to where it was opened from, and nowhere else", () => {
  assert.deepEqual(parseRoute("#/details"), { to: "details" });
  assert.deepEqual(parseRoute("#/details/abcd1234/report"), { to: "details", back: "/p/abcd1234/report" });
  assert.deepEqual(parseRoute("#/details/abcd1234/result"), { to: "details", back: "/p/abcd1234/result" });
  assert.deepEqual(parseRoute("#/details/abcd1234/else"), { to: "details" });
});
