import assert from "node:assert/strict";
import { test } from "node:test";
import { bring, readCopy, writeCopy, type Owned } from "./copy";
import { EMPTY_STORE, planOf, type Store } from "./plan";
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
