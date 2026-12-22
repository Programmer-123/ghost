import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { EMPTY_STORE, PLANS_KEY, addCount, planOf, type Plan, type Store } from "@/app/coach/plan";
import { samplePlans } from "@/app/coach/sample";
import { MINE_KEY, addMine, addPlayers, allHere, anySaved, ownHash, readSaved } from "./saved";

const NOW = 1_800_000_000_000;
const real: Plan[] = samplePlans(NOW, "Coach Sam").map((p) => ({ ...p, sample: undefined }));
const of = (plans: Plan[]): Store => ({ ...EMPTY_STORE, coach: "Coach Sam", plans });
const DAY = 86_400_000;

test("the player's own plans are looked for where the coach page saves them", async () => {
  const page = await readFile("app/coach/use-page.ts", "utf8");
  assert.ok(page.includes(`storedHook("${MINE_KEY}"`));
});

test("made-up players alone are nothing to bring", () => {
  const saved = readSaved((k) => (k === PLANS_KEY ? JSON.stringify(of(samplePlans(NOW))) : null));
  assert.equal(anySaved(saved), false);
  assert.equal(anySaved(readSaved(() => "not JSON")), false);
  assert.equal(anySaved(readSaved((k) => (k === MINE_KEY ? JSON.stringify(of([real[0]])) : null))), true);
});

test("a player's counts from both addresses are kept", () => {
  const [p] = real;
  const here = addCount(p, { at: NOW + DAY, kind: "practice", hit: 9, of: 20 });
  const came = addCount(p, { at: NOW + 2 * DAY, kind: "practice", hit: 12, of: 20 });
  const both = addMine(of([here]), of([came]));
  assert.equal(both.plans.length, 1);
  assert.equal(planOf(both, p.id)!.counts.length, p.counts.length + 2);
  assert.ok(allHere(both, of([came])) && allHere(both, of([here])));
  assert.equal(allHere(of([here]), of([came])), false);
  assert.equal(allHere(EMPTY_STORE, of([came])), false);
});

test("a coach's players join the ones already at the new address", () => {
  const next = addPlayers({ ...of([real[0]]), coach: "Sam" }, of(real));
  assert.equal(next.coach, "Sam");
  assert.deepEqual(next.plans.map((p) => p.id).sort(), real.map((p) => p.id).sort());
  const untouched = of([real[0]]);
  assert.equal(addPlayers(untouched, EMPTY_STORE), untouched);
});

test("only a part of our own page is followed", () => {
  assert.equal(ownHash("#plan=abc"), "#plan=abc");
  for (const v of ["https://elsewhere.example", "/../x", "javascript:alert(1)", 7, null, undefined]) assert.equal(ownHash(v), "");
});

test("a captain's team comes along, even before anyone has joined it", () => {
  const team = { ...real[0], id: "team0001", player: "", counts: [], team: { id: "team0001", name: "Firsts" } };
  const came: Store = { ...EMPTY_STORE, teams: [team] };
  const saved = readSaved((k) => (k === PLANS_KEY ? JSON.stringify(came) : null));
  assert.equal(anySaved(saved), true);
  assert.equal(allHere(EMPTY_STORE, saved.store), false);
  assert.ok(allHere(addPlayers(of(real), saved.store), saved.store));
});
