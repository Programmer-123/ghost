// What a browser remembers about orders. Run with the site/move tests (site/README.md).

import assert from "node:assert/strict";
import { test } from "node:test";
import { isKey, savedKeys, withKey } from "./orders";

const a = `cs_live_${"a".repeat(20)}`;
const b = `cs_test_${"b".repeat(20)}`;

test("only something that looks like an order's key is ever kept or asked about", () => {
  assert.ok(isKey(a) && isKey(b));
  for (const bad of [null, 5, "", "cs_live_", `${a}/refund`, "cs_live_<script>alert(1)</script>"]) assert.equal(isKey(bad), false);
  assert.deepEqual(savedKeys(JSON.stringify([a, 5, "x", b, a])), [a, b]);
  for (const bad of [null, "", "{", "7", '{"a":1}']) assert.deepEqual(savedKeys(bad), []);
});

test("the newest order comes first, once", () => {
  assert.deepEqual(withKey([a, b], b), [b, a]);
  assert.deepEqual(withKey([], a), [a]);
});
