import assert from "node:assert/strict";
import { test } from "node:test";
// Run with: node --import jiti/register --test app/coach/touched.test.ts

process.env.COACH_KEEP = "on";

test("a browser that won't store the list still knows what was changed, for as long as the page is open", async () => {
  const kept = new Map<string, string>();
  let full = false;
  let told = 0;
  Object.assign(globalThis, {
    window: { dispatchEvent: () => (told += 1) },
    localStorage: {
      getItem: (k: string) => kept.get(k) ?? null,
      setItem(k: string, v: string) {
        if (full) throw new Error("QuotaExceededError");
        kept.set(k, v);
      },
      removeItem: (k: string) => void kept.delete(k),
    },
  });
  const { readTouched, sign, touched, untouch, wrote, wroteHere } = await import("./touched");
  touched("a:before");
  assert.deepEqual([readTouched(), told, wrote()], [{}, 0, null]); // not signed in, so nothing is listed

  sign(true);
  assert.ok(wrote()?.includes("counts"));
  touched("a:before");
  full = true;
  touched("b:after");
  wroteHere();
  const list = readTouched();
  assert.deepEqual([Object.keys(list), told], [["a:before", "b:after"], 2]);
  assert.ok(wrote()?.includes("counts"));

  touched("b:after"); // again, while the first change is on its way
  untouch(list);
  assert.deepEqual(Object.keys(readTouched()), ["b:after"]);
  full = false;
  touched("c:after");
  assert.deepEqual(Object.keys(readTouched()), ["b:after", "c:after"]);
  assert.equal(Object.keys(JSON.parse(kept.get("ghost.coach.keep.touched.v1")!)).length, 2); // and it is stored again

  sign(false);
  assert.equal(wrote(), null);
});
