import assert from "node:assert/strict";
import { test } from "node:test";
import { dropCount, parseStore, readPlan, stamp, type Plan } from "../coach/plan";
import { samplePlans } from "../coach/sample";
import { EMPTY_BOOK, broughtBack, readBoxed, readLocal, sameBook, stable, together, writeLocal, type Book, type Raw } from "./book";
import { FIELDS } from "./fields";

const NOW = stamp(1_797_000_000_000);
const [maya, theo, priya] = samplePlans(NOW, "Sam").map((p, i) => ({ ...p, sample: undefined, player: ["Maya", "Theo", "Priya"][i] ?? p.player })) as Plan[];
const raw = (v: unknown): Raw => JSON.parse(JSON.stringify(v));
const book = (plans: unknown[], more: Partial<Book> = {}): Book => ({ ...EMPTY_BOOK, coach: "Sam", plans: plans.map(raw), ...more });
const count = (min: number, hit = 9) => ({ at: NOW + min * 60_000, kind: "practice", hit, of: 20 });
const plus = (p: Plan, ...counts: unknown[]) => ({ ...p, counts: [...p.counts, ...counts] });
const names = (b: Book) => b.plans.map((p) => p.player);
const base = book([maya, theo]);

test("a count here and new words there: both stay", () => {
  const got = together(base, book([plus(maya, count(1)), theo]), book([{ ...maya, cue: "Wrist firm" }, theo]));
  assert.equal(got.plans[0].cue, "Wrist firm");
  assert.equal((got.plans[0].counts as unknown[]).length, maya.counts.length + 1);
});

test("a count on each device: both stay, and the same one isn't doubled", () => {
  const got = together(base, book([plus(maya, count(1), count(3)), theo]), book([plus(maya, count(2), count(3)), theo]));
  assert.deepEqual((got.plans[0].counts as { at: number }[]).slice(maya.counts.length).map((c) => (c.at - NOW) / 60_000).sort(), [1, 2, 3]);
});

test("a count taken out on one device goes, even when the other added one", () => {
  const less = { ...maya, counts: maya.counts.slice(1) };
  const got = together(base, book([less, theo]), book([plus(maya, count(2)), theo]));
  assert.equal((got.plans[0].counts as unknown[]).length, maya.counts.length);
  assert.ok(!stable(got.plans[0].counts).includes(stable(maya.counts[0])));
});

test("a count the coach took off stays off, whatever another device or an earlier day still has", () => {
  const wrong = maya.counts[0];
  const less = dropCount(maya, wrong);
  const has = (b: Pick<Book, "plans">) => stable(b.plans[0].counts).includes(stable(wrong));
  assert.ok(has(base));
  assert.ok(!has(together(null, book([maya]), book([less]))) && !has(together(null, book([less]), book([maya])))); // two that never met
  assert.ok(!has(together(base, book([less, theo]), book([plus(maya, count(2)), theo]))));
  assert.ok(!has(broughtBack(book([less]), base)));
});

test("a player removed on one device goes from both, whatever the other did", () => {
  const less = book([theo], { gone: [maya.id] });
  assert.deepEqual(names(together(base, less, book([plus(maya, count(1)), theo]))), ["Theo"]);
  assert.deepEqual(names(together(base, book([plus(maya, count(1)), theo]), less)), ["Theo"]);
  assert.deepEqual(names(together(null, book([maya, priya]), less)).sort(), ["Priya", "Theo"]); // a phone signing in
});

test("a player who is only missing, with nothing to say they were removed, comes back", () => {
  assert.deepEqual(names(together(base, book([]), base)), ["Maya", "Theo"]);
  assert.deepEqual(names(together(base, base, book([theo]))), ["Theo", "Maya"]);
});

test("a removed player who is added back stays", () => {
  const was = book([theo], { gone: [maya.id] });
  const back = readLocal(JSON.stringify({ coach: "Sam", plans: [theo, maya], gone: [maya.id] }))!;
  assert.deepEqual(back.gone, []);
  const got = together(was, { ...back, pics: {} }, was);
  assert.deepEqual([names(got), got.gone], [["Theo", "Maya"], []]);
});

test("an earlier day adds what has gone since, and changes nothing that is here", () => {
  const now = { ...EMPTY_BOOK, coach: "Sam", plans: [raw({ ...theo, cue: "Now" })], teams: [], gone: [maya.id] };
  const got = broughtBack(now, book([maya, plus({ ...theo, cue: "Then" }, count(1))]));
  assert.deepEqual([got.plans.map((p) => [p.player, p.cue]), got.gone], [[["Theo", "Now"], ["Maya", maya.cue]], []]);
  assert.equal((got.plans[0].counts as unknown[]).length, theo.counts.length + 1);
});

test("the coach's own details: what each device changed stays, and what one took off is off both", () => {
  const was = book([maya], { by: { line: "Coach", phone: "447700900123", book: "https://a.example/x" } });
  const got = together(was, book([maya], { by: { line: "Head coach", phone: "447700900123", book: "https://a.example/x" } }), book([maya], { by: { line: "Coach", phone: "447700900456" } }));
  assert.deepEqual(got.by, { line: "Head coach", phone: "447700900456" });
  const joined = together(null, book([], { coach: "", by: { line: "Mine", phone: "447700900123" } }), book([maya], { by: { line: "Saved" } }), { joining: true });
  assert.deepEqual([joined.coach, joined.by], ["Sam", { line: "Saved", phone: "447700900123" }]);
  const gone = together(was, book([maya], { coach: "" }), was);
  assert.deepEqual([gone.coach, gone.by, gone.was], ["", {}, []]);
});

test("a name the coach went by is remembered, so their players' links still come to them", () => {
  const sam = book([maya]);
  const named = (coach: string, was: string[]) => book([maya], { coach, was });
  assert.deepEqual(together(sam, sam, named("Coach Sam", ["Sam"])).was, ["Sam"]);
  // Another name on each at once: this device's stands, and the other's is still theirs.
  const got = together(sam, named("Samuel", ["Sam"]), named("Coach Sam", ["Sam"]));
  assert.deepEqual([got.coach, got.was], ["Samuel", ["Sam", "Coach Sam"]]);
  // A phone that had players under another name signs in.
  const met = together(null, named("S. Lee", []), sam, { joining: true });
  assert.deepEqual([met.coach, met.was], ["Sam", ["S. Lee"]]);
  assert.deepEqual(together(null, named("sam", []), sam, { joining: true }).was, []);
});

test("an earlier day brings back players, and not a number the coach has taken off", () => {
  const got = broughtBack(book([theo], { coach: "" }), book([maya], { by: { phone: "447700900123" }, was: ["Sammy"] }));
  assert.deepEqual([got.coach, got.by, got.was, got.plans.length], ["", {}, [], 2]);
});

test("the coach's own photo needs no player, and a picture of somebody who isn't there goes", () => {
  const pics = { "m:me:photo": "a".repeat(22), [`s:${maya.id}:before`]: "b".repeat(22), "s:nobody1:before": "c".repeat(22) };
  assert.deepEqual(Object.keys(together(null, book([maya], { pics }), EMPTY_BOOK).pics), ["m:me:photo", `s:${maya.id}:before`]);
});

test("a player added on each device: both there", () => {
  const got = together(base, book([maya, theo, priya]), book([maya, theo, { ...priya, id: "another1", player: "Ali" }]));
  assert.deepEqual(names(got).sort(), ["Ali", "Maya", "Priya", "Theo"]);
});

test("both changed the same words: this device's, and a cue never ends up with another fix's drill", () => {
  const got = together(base, book([{ ...maya, cue: "Mine" }, theo]), book([{ ...maya, fix: null, cue: "Theirs", drill: "Their drill" }, theo]));
  assert.deepEqual([got.plans[0].fix, got.plans[0].cue, got.plans[0].drill], [maya.fix, "Mine", maya.drill]);
});

test("both put a player on a practice step: the later one, on whichever device it was", () => {
  const on = (at: number, step: number) => book([{ ...maya, practice: { at: NOW + at, step } }, theo]);
  const step = (b: Book) => (b.plans[0].practice as { step: number }).step;
  assert.deepEqual([step(together(on(0, 1), on(1, 2), on(2, 3))), step(together(on(0, 1), on(2, 3), on(1, 2)))], [3, 3]);
  assert.deepEqual([step(together(null, on(1, 2), on(2, 3))), step(together(null, on(2, 3), on(1, 2)))], [3, 3]);
  assert.equal(step(together(on(0, 1), on(0, 1), on(1, 2))), 2);
});

test("ending a plan, and taking that back, both carry", () => {
  const ended = book([{ ...maya, ended: true }, theo]);
  assert.equal(together(base, ended, base).plans[0].ended, true);
  assert.equal(together(ended, book([maya, theo]), ended).plans[0].ended, undefined);
});

test("lesson reports written on two devices are both kept, and a day has one, as this device has it", () => {
  const report = (min: number, note: string) => ({ at: NOW + min * 60_000, note, next: "", when: "" });
  const on = (...lessons: ReturnType<typeof report>[]) => book([{ ...maya, lessons }, theo]);
  const read = (b: Book) => (readPlan(b.plans[0])?.lessons ?? []).map((l) => l.note);
  const DAYS = 3 * 24 * 60;
  assert.deepEqual(read(together(on(report(0, "First")), on(report(0, "First"), report(DAYS, "Here")), on(report(0, "First"), report(2 * DAYS, "There")))), ["First", "Here", "There"]);
  assert.deepEqual(read(together(on(report(0, "First")), on(report(0, "Mine")), on(report(0, "Theirs")))), ["Mine"]);
  assert.deepEqual(read(together(on(report(0, "First")), book([maya, theo]), on(report(0, "First")))), []); // emptied here
  const back = broughtBack(on(report(0, "Now")), on(report(0, "Then"), report(DAYS, "Gone since")));
  assert.deepEqual(read({ ...back, pics: {} }), ["Now", "Gone since"]);
});

test("a tab from before a new kind of field existed doesn't lose it", () => {
  const later = [{ at: NOW, note: "Good session" }];
  const rich = book([{ ...maya, later }, theo]);
  // As the old tab stores it: read by a page that drops what it doesn't know, with a count added.
  const old = book([plus(maya, count(1)), theo]);
  const got = together(rich, old, rich, { wrote: FIELDS });
  assert.deepEqual(got.plans[0].later, later);
  assert.equal((got.plans[0].counts as unknown[]).length, maya.counts.length + 1);
  // The same once that tab has gone and a page that knows the field finds what it left, here with one Plan has.
  const alone = book([{ ...maya, ended: true }, theo]);
  assert.equal(together(alone, old, alone, { wrote: FIELDS.filter((f) => f !== "ended") }).plans[0].ended, true);
  assert.equal(together(alone, old, alone, { wrote: FIELDS }).plans[0].ended, undefined); // it knew, so it was taken out
  // Lists it doesn't know still add up.
  const more = together(rich, book([{ ...maya, later: [...later, { at: NOW + 1, note: "Here" }] }, theo]), book([{ ...maya, later: [...later, { at: NOW + 2, note: "There" }] }, theo]));
  assert.deepEqual((more.plans[0].later as { note: string }[]).map((l) => l.note), ["Good session", "There", "Here"]);
});

test("signing in on a phone that already has players: nobody is lost, and the newest words win", () => {
  const phone = book([plus({ ...maya, cue: "Newer" }, count(5)), priya]);
  const saved = book([plus({ ...maya, cue: "Older" }, count(2)), theo], { coach: "Coach Sam" });
  const got = together(null, phone, saved);
  assert.deepEqual(names(got).sort(), ["Maya", "Priya", "Theo"]);
  const m = got.plans.find((p) => p.player === "Maya")!;
  assert.equal(m.cue, "Newer");
  assert.equal((m.counts as unknown[]).length, maya.counts.length + 2);
  assert.equal(got.coach, "Coach Sam");
  assert.equal(together(null, book([]), saved).plans.length, 2);
});

test("teams are put together the same way", () => {
  const team = { ...maya, id: "team0001", player: "", counts: [], team: { id: "team0001", name: "Firsts" } };
  const was = book([], { teams: [raw(team)] });
  const got = together(was, book([], { teams: [raw({ ...team, team: { id: "team0001", name: "Seconds" } })] }), book([], { teams: [raw({ ...team, cue: "New cue" })] }));
  assert.deepEqual([(got.teams[0].team as Raw).name, got.teams[0].cue], ["Seconds", "New cue"]);
  assert.deepEqual(together(was, book([], { gone: ["team0001"] }), was).teams, []);
});

test("pictures: changed here wins, dropped here goes, new there comes, and a removed player's go with them", () => {
  const p = (c: string) => c.repeat(22);
  const key = (who: Plan, slot: string) => `s:${who.id}:${slot}`;
  const was = book([maya, theo], { pics: { [key(maya, "before")]: p("a"), [key(maya, "after")]: p("b"), [key(theo, "before")]: p("c") } });
  const theirs = book([maya, theo], { pics: { [key(maya, "before")]: p("x"), [key(maya, "after")]: p("b"), [key(theo, "before")]: p("c"), [key(theo, "after")]: p("d") } });
  // This device changed Maya's before and dropped her after. It hasn't fetched Theo's yet, which isn't dropping it.
  const mine = book([maya, theo], { pics: { [key(maya, "before")]: p("m") } });
  assert.deepEqual(together(was, mine, theirs, { touched: [key(maya, "before"), key(maya, "after")] }).pics, { [key(maya, "before")]: p("m"), [key(theo, "after")]: p("d"), [key(theo, "before")]: p("c") });
  assert.deepEqual(Object.keys(together(was, book([theo], { gone: [maya.id] }), theirs).pics), [key(theo, "after"), key(theo, "before")]);
});

test("putting together again changes nothing", () => {
  const mine = book([plus(maya, count(1)), theo, priya]);
  const theirs = book([plus({ ...maya, cue: "New" }, count(2))]);
  const once = together(base, mine, theirs);
  assert.ok(sameBook(together(theirs, once, theirs), once)); // the push failed, and it is tried again
  assert.ok(sameBook(together(base, once, theirs), once)); // the page closed before it wrote down that it had read theirs
  assert.ok(sameBook(together(once, once, once), once));
});

test("the browser's own store: made-up players never leave it, and the set being tapped stays on this phone", () => {
  const samples = samplePlans(NOW, "");
  const open = { id: maya.id, kind: "practice", marks: "ioi" };
  const had = JSON.stringify({ coach: "Sam", plans: samples, open: null, copied: NOW });
  assert.deepEqual(readLocal(had)!.plans, []);
  assert.equal(parseStore(writeLocal(had, EMPTY_BOOK)).plans.length, samples.length); // still looking round
  const next = parseStore(writeLocal(had, book([maya])));
  assert.deepEqual([next.plans.map((p) => p.player), next.copied, next.teams], [["Maya"], NOW, undefined]);
  const tapping = JSON.stringify({ coach: "Sam", plans: [maya, theo], open, held: [open] });
  assert.deepEqual(JSON.parse(writeLocal(tapping, book([maya]))).open, open);
  assert.deepEqual(JSON.parse(writeLocal(tapping, book([maya]))).held, [open]);
  const left = JSON.parse(writeLocal(tapping, book([theo])));
  assert.deepEqual([left.open, left.held], [null, undefined]);
  assert.equal(readLocal(null), null);
  assert.equal(readLocal("not json"), null);
  assert.deepEqual(readLocal('{"coach":"","plans":[],"open":null}'), { coach: "", by: {}, was: [], plans: [], teams: [], gone: [] });
});

test("a book is checked as it comes out of its lock", () => {
  assert.equal(readBoxed(null), null);
  assert.equal(readBoxed({ plans: [] }), null);
  assert.deepEqual(readBoxed({ v: 1, n: 3, coach: 5, plans: [{ id: "a" }, { id: "a" }, 7, null], pics: { x: "no", y: "p".repeat(22) } }), { v: 1, n: 3, coach: "", by: {}, was: [], plans: [{ id: "a" }], teams: [], gone: [], pics: { y: "p".repeat(22) } });
});

test("a thousand devices' worth of random changes: every device ends up the same", () => {
  let seed = 7;
  const r = (n: number) => (seed = (seed * 1103515245 + 12345) % 2147483648) % n;
  for (let round = 0; round < 300; round += 1) {
    let server = book([maya, theo]);
    const devices = [0, 1, 2].map(() => ({ base: server, mine: server }));
    for (let step = 0; step < 12; step += 1) {
      const d = devices[r(3)];
      const plans = d.mine.plans.map((p) => ({ ...p }));
      const gone = [...d.mine.gone];
      const p = plans[r(Math.max(1, plans.length))];
      const what = r(6);
      if (what === 0) plans.push(raw({ ...priya, id: `new${round}x${step}`, player: `P${step}` }));
      else if (what === 1 && p) gone.push(plans.splice(plans.indexOf(p), 1)[0].id as string);
      else if (what === 2 && p) p.counts = [...(p.counts as unknown[]), count(step)];
      else if (what === 3 && p) p.cue = `cue ${step}`;
      d.mine = { ...d.mine, plans, gone };
      if (r(2)) {
        server = d.mine = together(d.base, d.mine, server);
        d.base = server;
      }
    }
    for (const d of [...devices, ...devices]) server = d.base = d.mine = together(d.base, d.mine, server);
    for (const d of devices) assert.ok(sameBook(d.mine, server), `round ${round}`);
  }
});
