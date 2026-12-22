// Run from the repo root: JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/install/*.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { EMPTY_STORE, addCount, dropCount, dropPlayer, encode, parseRoute, planOf, putPlan, type Count, type Plan, type Store } from "../coach/plan";
import { setStep } from "../coach/practice";
import { samplePlans } from "../coach/sample";
import { fromIcon, iconCode, keepPasted, liveOf, pasted, readIcon } from "./carry";

const NOW = 1_800_000_000_000, DAY = 86_400_000;
const made = samplePlans(NOW);
const plan = (i: number, id: string, more: Partial<Plan> = {}): Plan => ({ ...made[i], id, counts: [], ended: undefined, sample: undefined, ...more });
const count = (at: number, hit = 20): Count => ({ at, kind: "practice", hit, of: 25 }) as Count;
const store = (...plans: Plan[]): Store => plans.reduce(putPlan, EMPTY_STORE);

test("an icon brings the plan they're on first, then the others, with every count on this phone", () => {
  const a = plan(0, "aaaa1111", { counts: [count(NOW)] }), b = plan(1, "bbbb2222"), c = plan(2, "cccc3333", { ended: true });
  const route = parseRoute(`#icon=${iconCode(store(a, b, c), a)}`);
  assert.equal(route.to, "app");
  const back = readIcon((route as { icon: string }).icon);
  assert.deepEqual(back.map((p) => p.id), ["aaaa1111", "bbbb2222"]);
  assert.deepEqual(back[0].counts.map((k) => k.hit), [20]);
  assert.deepEqual(parseRoute("#/app"), { to: "app" });
  assert.equal(iconCode(EMPTY_STORE), "");
});

test("a plan opened from a link and not counted yet goes too", () => {
  const a = plan(0, "aaaa1111");
  assert.deepEqual(readIcon(iconCode(EMPTY_STORE, a)).map((p) => p.id), ["aaaa1111"]);
});

test("the icon opens the same address every day, and nothing is lost or added twice", () => {
  const a = plan(0, "aaaa1111", { counts: [count(NOW)] });
  const brought = readIcon(iconCode(store(a)));
  const first = fromIcon(EMPTY_STORE, brought);
  assert.equal(planOf(first, a.id)?.counts.length, 1);
  assert.equal(fromIcon(first, brought), first); // nothing new, so nothing is written
  const later = putPlan(first, addCount(planOf(first, a.id)!, count(NOW + DAY, 22)));
  assert.equal(fromIcon(later, brought), later);
  // The coach has changed the words since, and the icon still holds the old ones.
  const reworded = putPlan(later, { ...planOf(later, a.id)!, cue: "Elbow high" });
  assert.equal(planOf(fromIcon(reworded, brought), a.id)?.cue, "Elbow high");
  // The same for a practice step the coach has set since.
  const stepped = putPlan(later, setStep(planOf(later, a.id)!, NOW + DAY, 3));
  assert.equal(planOf(fromIcon(stepped, brought), a.id)?.practice?.step, 3);
  // Added again from Safari after another count there: that one comes in beside the two.
  const again = fromIcon(later, readIcon(iconCode(store(addCount(a, count(NOW + 2 * DAY, 23))))));
  assert.deepEqual(planOf(again, a.id)?.counts.map((c) => c.hit), [20, 22, 23]);
});

test("somebody who took themselves off, or a count that was taken out, stays out", () => {
  const a = plan(0, "aaaa1111", { counts: [count(NOW)] });
  const brought = readIcon(iconCode(store(a)));
  const gone = dropPlayer(fromIcon(EMPTY_STORE, brought), planOf(fromIcon(EMPTY_STORE, brought), a.id)!);
  assert.equal(fromIcon(gone, brought), gone);
  assert.deepEqual(liveOf(gone), []);
  const kept = fromIcon(EMPTY_STORE, brought);
  const without = putPlan(kept, dropCount(planOf(kept, a.id)!, planOf(kept, a.id)!.counts[0]));
  assert.equal(planOf(fromIcon(without, brought), a.id)?.counts.length, 0);
});

test("an address that was cut short brings what can be read", () => {
  const code = iconCode(store(plan(0, "aaaa1111"), plan(1, "bbbb2222")));
  assert.deepEqual(readIcon(code.slice(0, -9)).map((p) => p.id), ["bbbb2222"]);
  assert.deepEqual(readIcon(""), []);
  assert.deepEqual(readIcon("nonsense"), []);
});

test("a pasted message opens the link in it", () => {
  const code = encode(plan(0, "aaaa1111"));
  assert.equal(pasted(`Sam: 21 of 25 in. Tap to add it: https://getregroove.com/count/#counts=${code}`), `counts=${code}`);
  assert.equal(pasted(`[22/12/2026, 19:04] Coach: Here it is https://getregroove.com/#plan=${code}\n`), `plan=${code}`);
  assert.equal(pasted(`https://getregroove.com/#plan=old1 and now https://getregroove.com/#plan=${code}.`), `plan=${code}`); // the newest
  assert.equal(pasted(`#team%3D${code}`), `team%3D${code}`);
  for (const no of ["", "hello", "https://getregroove.com/", "https://example.com/#top", "https://getregroove.com/#/players"]) assert.equal(pasted(no), null, no);
});

test("a pasted plan is kept before a ball is counted, and changes nothing else", () => {
  const a = plan(0, "aaaa1111", { counts: [count(NOW)] }), b = plan(1, "bbbb2222");
  const link = (p: Plan) => pasted(`Here it is: https://getregroove.com/plan/#plan=${encode(p)}`)!;
  const both = keepPasted(store(a), link(b));
  assert.deepEqual(liveOf(both).map((p) => p.id), ["bbbb2222", "aaaa1111"]);
  // Pasted again with the coach's new words: those come in, and this phone's counts stay.
  const newer = planOf(keepPasted(both, link({ ...a, counts: [], cue: "Elbow high" })), a.id)!;
  assert.equal(newer.cue, "Elbow high");
  assert.equal(newer.counts.length, 1);
  // Somebody who took themselves off, and has pasted their link since, wants to be back.
  const gone = dropPlayer(both, planOf(both, b.id)!);
  assert.equal(liveOf(keepPasted(gone, link(b))).length, 2);
  for (const other of [`counts=${encode(b)}`, `result=${encode(b)}`, `team=${encode(b)}`, "plan=nonsense"]) assert.equal(keepPasted(both, other), both, other);
});
