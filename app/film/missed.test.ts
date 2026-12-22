// What the page says it heard. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/film/*.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { foundWords } from "./missed";
import type { Shot } from "./session";

const shot = (p: Partial<Shot> = {}): Shot => ({ take: 0, t: 1, mark: null, byHand: false, turn: null, pull: null, ...p });

test("it says hits were heard or felt, never that balls were found", () => {
  assert.equal(foundWords([], false), "No hits heard");
  assert.equal(foundWords([shot()], false), "1 hit heard");
  assert.equal(foundWords([shot(), shot({ t: 3 })], true), "2 hits felt");
  assert.equal(foundWords([shot(), shot({ t: 3 }), shot({ t: 5, byHand: true })], false), "2 hits heard, 1 added");
});
