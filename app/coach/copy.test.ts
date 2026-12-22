import assert from "node:assert/strict";
import { test } from "node:test";
import { addPoint, newMatch, parseMatches, putMatch } from "../game/match";
import { sampleMatches } from "../game/sample";
import { asksWay, bodyOf, withWay } from "../swing/body";
import { LM, METRICS, type Pose, type Spot3 } from "../swing/measure";
import { bring, copyDue, readCopy, sameOwner, writeCopy, type Owned, type OwnedBody } from "./copy";
import { DAY_MS, EMPTY_STORE, planOf, type Store } from "./plan";
import { samplePlans } from "./sample";

const NOW = 1_800_000_000_000;
const real = samplePlans(NOW, "Coach Sam").map((p) => ({ ...p, sample: undefined }));
const store: Store = { ...EMPTY_STORE, coach: "Coach Sam", plans: real };
const JPEG = new Uint8Array(70_000).fill(7);
JPEG.set([0xff, 0xd8, 0xff]);
const picture: Owned = { id: "sample05", slot: "before", still: { image: new Blob([JPEG], { type: "image/jpeg" }), w: 1600, h: 900, view: { zoom: 2, x: 0.5, y: 0.5 }, marks: [{ ink: "do", tool: "arrow", at: [[0.1, 0.2], [0.3, 0.4]] }] } };

test("a copy brings every player and picture back to an empty browser", async () => {
  const back = await readCopy(new Blob([await writeCopy(store, [picture])]));
  assert.ok(back);
  const next = bring(EMPTY_STORE, back.store);
  assert.equal(next.coach, "Coach Sam");
  assert.deepEqual(next.plans.map((p) => [p.id, p.cue, p.counts, p.remote]), real.map((p) => [p.id, p.cue, p.counts, p.remote]));
  assert.equal(back.stills.length, 1);
  const { still } = back.stills[0];
  assert.deepEqual(new Uint8Array(await still.image.arrayBuffer()), JPEG);
  assert.deepEqual([still.w, still.h, still.view, still.marks], [1600, 900, picture.still.view, picture.still.marks]);
});

test("a copy brings every match back with its points, and never a made-up one", async () => {
  const m = addPoint(newMatch({ player: "Maya", against: "Jo", first: "us", format: { games: 6 } }, NOW), { won: false, end: "miss", stroke: "backhand", where: "long" });
  const made = sampleMatches(NOW);
  const back = await readCopy(new Blob([await writeCopy(EMPTY_STORE, [], [], null, [m, ...made])]));
  assert.deepEqual(back?.matches, [m]);
  assert.deepEqual((await readCopy(new Blob([await writeCopy(store, [])])))?.matches, [], "one saved before there were any still opens");
  assert.deepEqual(putMatch({ list: made }, m).list, [m], "and the first real one clears the made-up ones away");
  assert.equal(putMatch({ list: made }, { ...made[0], done: undefined }).list.length, made.length);
  assert.deepEqual(parseMatches(JSON.stringify({ list: [m] })).list, [m]);
  const late = NOW + 7 * DAY_MS;
  assert.deepEqual([copyDue(EMPTY_STORE, late, [m]), copyDue(EMPTY_STORE, NOW, [m]), copyDue({ ...EMPTY_STORE, copied: NOW + 1 }, late, [m]), copyDue(EMPTY_STORE, late, made)], [{ since: 0, matches: 1 }, null, null, null]);
});

test("made-up players stay out of a copy", async () => {
  const back = await readCopy(new Blob([await writeCopy({ ...store, plans: samplePlans(NOW) }, [])]));
  assert.equal(back?.store.plans.length, 0);
});

test("a copy adds to what is already here and takes nothing away", () => {
  const alex = planOf(store, "sample05")!;
  const maya = planOf(store, "sample03")!;
  const here: Store = { ...EMPTY_STORE, coach: "Me", plans: [{ ...alex, cue: "" }, { ...maya, cue: "Mine", counts: maya.counts.slice(2) }] };
  const there: Store = { ...EMPTY_STORE, coach: "Them", plans: [{ ...alex, cue: "Theirs", ended: true }, { ...maya, cue: "Theirs", counts: maya.counts.slice(0, 3) }, planOf(store, "sample01")!] };
  const next = bring(here, there);
  assert.equal(next.coach, "Me");
  assert.deepEqual(next.plans.map((p) => p.id), ["sample05", "sample03", "sample01"]);
  assert.deepEqual([next.plans[0].cue, next.plans[0].ended], ["Theirs", true]);
  assert.equal(next.plans[1].cue, "Mine");
  assert.deepEqual(next.plans[1].counts, maya.counts);
});

test("a file that isn't a copy, or has been changed, brings back nothing it shouldn't", async () => {
  const read = (v: unknown) => readCopy(new Blob([typeof v === "string" ? v : JSON.stringify(v)]));
  for (const bad of ["", "hello", "null", "[]", "7", { plans: real }]) assert.equal(await read(bad), null);
  const ok = JSON.parse(await writeCopy(store, [picture]));
  const [p] = ok.pictures;
  const odd = [{ ...p, image: "not base64!" }, { ...p, image: btoa("<svg onload=x>") }, { ...p, slot: "else" }, { ...p, w: 1e9 }, { ...p, view: { zoom: "2" } }, { ...p, id: "nobody1" }, null];
  assert.equal((await read({ ...ok, pictures: odd }))?.stills.length, 0);
  const marks = (await read({ ...ok, pictures: [{ ...p, marks: [{ ink: "do", tool: "arrow", at: [[0, 0]] }, { ink: "red", tool: "pen", at: [[0, 0], [1, 1]] }, { ink: "do", tool: "pen", at: [[0, 0], [1, "x"]] }] }] }))?.stills[0].still.marks;
  assert.deepEqual(marks, []);
});

test("a captain's teams are in the copy, and one already here is left as it is", async () => {
  const team = (id: string, name: string) => ({ ...real[0], id, player: "", counts: [], team: { id, name } });
  const back = await readCopy(new Blob([await writeCopy({ ...store, teams: [team("team0001", "Firsts"), team("team0002", "Seconds")] }, [])]));
  assert.deepEqual(back?.store.teams?.map((t) => t.team.name), ["Firsts", "Seconds"]);
  const next = bring({ ...EMPTY_STORE, teams: [team("team0002", "Mine")] }, back!.store);
  assert.deepEqual(next.teams?.map((t) => t.team.name), ["Mine", "Firsts"]);
  assert.equal(bring(EMPTY_STORE, store).teams, undefined);
});

// ---- body checks ----------------------------------------------------------------------------------------------------

/** Three made-up swings, 2 s apart, standing side on. The hand crosses the picture from right to left as it hits, or stays
 *  where it is across it, and then the page can't tell which way they were hitting. */
const swings = (across: number): Pose[] => Array.from({ length: 180 }, (_, i) => ({
  t: i * 33,
  p: Array.from({ length: 33 }, (_, k) => ({ x: k === LM.rWrist ? 0.9 - (i % 60) * across : 0.5 + (k % 2) * 0.02, y: 0.1 + k * 0.025, v: 0.9 })),
  w: Array.from({ length: 33 }, (_, k): Spot3 => [(k % 2) * 0.1, k * 0.05, 0]),
}));
const bodyFrom = (across: number) => bodyOf(swings(across), [990, 2970, 4950], "right", 16 / 9, 30, false, NOW);
const body = bodyFrom(0.01);
const check: OwnedBody = { id: "sample05", side: "after", kept: { body, frame: new Blob([JPEG], { type: "image/jpeg" }) } };
const plain = (v: unknown) => JSON.parse(JSON.stringify(v));

/** The body without the numbers the page is holding back, which a copy leaves out. */
const shownOnly = (b: typeof body) => {
  const keep = (o: object) => Object.fromEntries(Object.entries(o).filter(([id]) => METRICS.some((m) => m.id === id)));
  return { ...b, swings: b.swings.map((s) => ({ ...s, values: keep(s.values), why: keep(s.why) })) };
};

test("a body check comes back exactly as it was kept, less the numbers the page holds back", async () => {
  assert.ok(body.swings.length && body.shown, "the made-up swing is read, so there is something to lose");
  const back = await readCopy(new Blob([await writeCopy(store, [], [check])]));
  assert.equal(back?.bodies.length, 1);
  const [{ id, side, kept }] = back!.bodies;
  assert.deepEqual([id, side], ["sample05", "after"]);
  // A new field in Body has to be read in app/swing/read-kept.ts too, or a copy would lose it: this is where that shows.
  assert.deepEqual(plain(kept.body), plain(shownOnly(body)));
  assert.deepEqual(new Uint8Array(await kept.frame.arrayBuffer()), JPEG);
  assert.ok(kept.body.view && kept.body.shown?.motion && kept.body.swings[0].turn !== undefined);
});

test("the coach's answer to which way they were hitting comes back, and can still be changed", async () => {
  const asked = bodyFrom(0), told = withWay(asked, "left");
  assert.ok(asksWay(asked) && !asksWay(body));
  const back = await readCopy(new Blob([await writeCopy(store, [], [{ ...check, kept: { ...check.kept, body: told } }])]));
  const kept = back!.bodies[0].kept.body;
  assert.deepEqual(plain(kept), plain(told));
  assert.deepEqual(plain(withWay(kept, "neither")), plain(withWay(asked, "neither")));
});

test("a body check that has been changed can't break the page or put anything but numbers on it", async () => {
  const file = JSON.parse(await writeCopy(store, [], [check]));
  const [good] = file.bodies;
  const read = async (b: unknown) => (await readCopy(new Blob([JSON.stringify({ ...file, bodies: [b] })])))!.bodies;
  for (const bad of [null, 7, { ...good, id: "nobody1" }, { ...good, side: "reply" }, { ...good, frame: btoa("<svg onload=x>") }, { ...good, body: null }, { ...good, body: { ...good.body, aspect: 0 } }, { ...good, body: { ...good.body, summary: "x" } }]) {
    assert.deepEqual(await read(bad), []);
  }
  const [odd] = await read({ ...good, body: { ...good.body, swings: [{ t: "now" }, null], summary: [{ id: "bodyLean", middle: "<b>", values: [1, "2", null], why: "constructor" }, { id: "speed", middle: 90 }], shown: { t: 1, points: [{ x: 0, y: 0, v: 1 }] }, view: { turn: "<b>", arm: "near" }, told: "up" } });
  assert.deepEqual(odd.kept.body.swings, []);
  assert.equal(odd.kept.body.shown, null);
  assert.ok(!("view" in odd.kept.body) && !("told" in odd.kept.body));
  // A picture with one of its points spoilt is left out whole, so no point is taken for its neighbour.
  const shown = good.body.shown, spoilt = shown.motion.map((m: { points: object[] }, i: number) => (i ? m : { ...m, points: [{ x: "0", y: 0, v: 1 }, ...m.points.slice(1)] }));
  const [less] = await read({ ...good, body: { ...good.body, shown: { ...shown, motion: spoilt } } });
  assert.equal(less.kept.body.shown!.motion!.length, shown.motion.length - 1);
  assert.deepEqual(odd.kept.body.summary.map((s) => s.id), METRICS.map((m) => m.id));
  assert.deepEqual(odd.kept.body.summary.find((s) => s.id === "bodyLean"), { id: "bodyLean", read: 0, of: 0, middle: null, spread: null, why: null, values: [1] });
});

test("a copy saved before body checks existed still opens", async () => {
  const { bodies, ...old } = JSON.parse(await writeCopy(store, [picture], [check]));
  assert.equal(bodies.length, 1);
  const back = await readCopy(new Blob([JSON.stringify(old)]));
  assert.deepEqual([back?.stills.length, back?.bodies], [1, []]);
});

test("the page asks for a copy once a week's work is in this browser alone, and not before", () => {
  const [p] = real;
  const count = (days: number) => ({ at: NOW - days * DAY_MS, kind: "practice" as const, hit: 9, of: 20 });
  const at = (made: number, counts: number[], copied?: number): Store => ({ ...EMPTY_STORE, plans: [{ ...p, made: NOW - made * DAY_MS, counts: counts.map(count) }], ...(copied === undefined ? {} : { copied: NOW - copied * DAY_MS }) });
  assert.equal(copyDue(EMPTY_STORE, NOW), null);
  assert.equal(copyDue({ ...EMPTY_STORE, plans: samplePlans(NOW) }, NOW), null, "made-up players are nothing to lose");
  assert.equal(copyDue(at(2, [1]), NOW), null, "two days in");
  assert.deepEqual(copyDue(at(8, []), NOW), { since: 0 }, "a player set up last week");
  assert.deepEqual(copyDue(at(20, [9, 3]), NOW), { since: 2 }, "never copied");
  assert.equal(copyDue(at(20, [9, 3], 2), NOW), null, "copied two days ago");
  assert.equal(copyDue(at(20, [19], 10), NOW), null, "an old copy with nothing new since");
  assert.equal(copyDue(at(20, [19, 1], 10), NOW), null, "one count yesterday can wait");
  assert.deepEqual(copyDue(at(20, [19, 7, 1], 10), NOW), { since: 2 });
});

// ---- the coach's own details --------------------------------------------------------------------------------------

const by = { line: "Head coach, your club", phone: "447700900123", book: "https://yourclub.co.uk/lessons" };
const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 1, 2, 3]);

test("the coach's details and photo come back with their players", async () => {
  const badge = new Blob([PNG], { type: "image/png" });
  const back = await readCopy(new Blob([await writeCopy({ ...store, by, was: ["Sam"] }, [], [], badge)]));
  assert.ok(back?.photo);
  assert.deepEqual([back.photo.type, new Uint8Array(await back.photo.arrayBuffer())], ["image/png", PNG]);
  const next = bring(EMPTY_STORE, back.store);
  assert.deepEqual([next.coach, next.by, next.was], ["Coach Sam", by, ["Sam"]]);
});

test("a copy from before there were details opens as it did", async () => {
  const old = JSON.stringify({ ghost: "players", coach: "Coach Sam", plans: real, pictures: [] });
  const back = await readCopy(new Blob([old]));
  assert.deepEqual([back?.store.plans.length, back?.store.by, back?.photo], [real.length, undefined, null]);
  assert.deepEqual(bring({ ...EMPTY_STORE, coach: "Coach Sam", by }, back!.store).by, by, "and takes nothing away");
});

test("details here stay, and a copy only fills in what is missing", () => {
  const there: Store = { ...store, by };
  assert.deepEqual(bring({ ...store, plans: [], by: { phone: "447700900456" } }, there).by, { ...by, phone: "447700900456" });
});

test("another coach's copy brings their players, and not their number or photo", () => {
  const here: Store = { ...EMPTY_STORE, coach: "Priya", plans: [] };
  const there: Store = { ...store, by, was: ["Sam"] };
  const next = bring(here, there);
  assert.deepEqual([next.coach, next.by, next.was, next.plans.length, next.plans[0].coach], ["Priya", undefined, undefined, real.length, "Coach Sam"]);
  assert.equal(sameOwner(here, there), false);
});

test("a copy in the coach's old name is still theirs", () => {
  const now: Store = { ...EMPTY_STORE, coach: "Sam Carter", was: ["coach sam"] };
  const next = bring(now, { ...store, by });
  assert.deepEqual([next.coach, next.by, next.was, next.plans[0].coach], ["Sam Carter", by, ["coach sam"], "Sam Carter"]);
});

test("a photo that isn't one, or is far too big, is left out", async () => {
  const read = (photo: unknown) => readCopy(new Blob([JSON.stringify({ ghost: "players", coach: "Sam", plans: real, pictures: [], photo })]));
  for (const bad of [7, {}, "not base64!", btoa("<svg onload=x>"), btoa("GIF89a"), btoa(`\xff\xd8${"x".repeat(2_000_000)}`)]) assert.equal((await read(bad))?.photo, null);
  assert.equal((await read(btoa("\xff\xd8\xff")))?.photo?.type, "image/jpeg");
});
