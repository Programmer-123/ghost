// A coach on an iPhone's Home Screen signs in by pasting, because a link in a chat opens in Safari.
import assert from "node:assert/strict";
import { test } from "node:test";

process.env.COACH_KEEP = "on";

test("A spare key or a link from their other phone opens when it's pasted", async () => {
  const { pasted } = await import("../install/carry");
  const { parseRoute } = await import("../coach/plan");
  const secret = "aB3_-".repeat(9);
  for (const way of ["key", "add"] as const) {
    const to = pasted(`My Regroove key, keep it safe:\nhttps://getregroove.com/#${way}=${secret}\nSent from my phone`);
    assert.equal(to, `${way}=${secret}`);
    assert.deepEqual(parseRoute(`#${to}`), { to: way, secret });
  }
  assert.equal(pasted("https://getregroove.com/#plan=abc and https://getregroove.com/#team=def"), "team=def");
  assert.equal(pasted("a monkey=business and #monkey=x"), null);
});
