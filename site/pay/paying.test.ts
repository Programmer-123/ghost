// Who is asked to pay, and who never is. Run with the site/move tests (site/README.md).

import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import { saveKeys, type Order } from "./orders";
import { askingFrom, isPaying, notNow, shouldAsk } from "./paying";

const DAY = 86_400_000;
const key = `cs_live_${"a".repeat(20)}`;
const ASKING = askingFrom('{"free":3,"prices":["£15 a month","£150 a year"]}');
const order = (o: Partial<Order>, every: "month" | null = "month") => ({ ok: true, state: "active", until: Date.now() + 20 * DAY, offer: { every }, ...o });
let answer: object | null = null;
let asked = 0;

beforeEach(() => {
  const kept = new Map<string, string>();
  const localStorage = { getItem: (k: string) => kept.get(k) ?? null, setItem: (k: string, v: string) => kept.set(k, v), removeItem: (k: string) => kept.delete(k) };
  Object.assign(globalThis, { window: { localStorage, setTimeout, clearTimeout } });
  asked = 0;
  globalThis.fetch = (async () => {
    asked += 1;
    if (!answer) throw new TypeError("no signal");
    return new Response(JSON.stringify(answer));
  }) as typeof fetch;
});

test("nobody is asked while nothing is for sale, or with only the free players", async () => {
  assert.equal(askingFrom(""), null);
  assert.equal(askingFrom(undefined), null);
  assert.deepEqual([await shouldAsk(null, 40), await shouldAsk(ASKING, 0), await shouldAsk(ASKING, 3)], [false, false, false]);
  assert.equal(await shouldAsk(ASKING, 4), true);
  assert.equal(asked, 0); // with no order here there is nothing to look up
});

test("somebody who pays isn't asked, and Stripe hears about it once", async () => {
  saveKeys([key]);
  for (const state of ["active", "ending"] as const) {
    answer = order({ state });
    assert.equal(await shouldAsk(ASKING, 9), false);
  }
  assert.equal(asked, 1);
  answer = order({ state: "ended" });
  assert.equal(await isPaying(Date.now() + 22 * DAY), true); // the next payment can take a day or two
  assert.equal(await isPaying(Date.now() + 24 * DAY), false);
});

test("a failed card isn't nagged here: their order says what to do", async () => {
  saveKeys([key]);
  answer = order({ state: "unpaid" });
  assert.equal(await shouldAsk(ASKING, 9), false);
  answer = order({ state: "ended" }); // and it isn't remembered as paid
  assert.equal(await shouldAsk(ASKING, 9), true);
});

test("no signal, or no answer: say nothing rather than ask somebody who has paid", async () => {
  saveKeys([key]);
  answer = null;
  assert.deepEqual([await isPaying(), await shouldAsk(ASKING, 9)], [null, false]);
  answer = { ok: false, why: "none" }; // an order that isn't there any more
  assert.equal(await shouldAsk(ASKING, 9), true);
});

test("a two-week fix they once bought isn't the coach page", async () => {
  saveKeys([key]);
  answer = order({ state: "paid" }, null);
  assert.equal(await shouldAsk(ASKING, 4), true);
});

test("Not now is kept until there is one more player", async () => {
  notNow(4);
  assert.deepEqual([await shouldAsk(ASKING, 4), await shouldAsk(ASKING, 5)], [false, true]);
});
