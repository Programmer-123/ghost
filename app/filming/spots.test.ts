// node --import jiti/register --test app/filming/*.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { REACHES, aboutOf, filmingPath, phoneSide, readAbout, type About } from "./spots";

test("the phone goes by the other side wall in squash, and in front of the chest in golf and for a serve", () => {
  const side = (a: Partial<About>) => phoneSide({ sport: "squash", hand: "right", stroke: "forehand", reach: "usual", ...a });
  assert.equal(side({}), "left");
  assert.equal(side({ stroke: "backhand" }), "right");
  assert.equal(side({ hand: "left" }), "right");
  assert.equal(side({ sport: "tennis" }), "right");
  assert.equal(side({ sport: "tennis", stroke: "backhand" }), "left");
  assert.equal(side({ sport: "tennis", hand: "left", reach: "high" }), "left");
  assert.equal(side({ sport: "golf" }), "right");
  assert.equal(side({ sport: "golf", hand: "left" }), "left");
});

test("a plan's shot picks its spot, and a spot's address comes back as itself", () => {
  const court = (shot: "drop" | "cross-court-drive" | "boast" | "lob") => aboutOf({ hand: "left", aim: { on: "court", stroke: "backhand", shot, size: "standard" } }).reach;
  assert.deepEqual([court("drop"), court("cross-court-drive"), court("boast"), court("lob")], ["front", "across", "usual", "usual"]);
  const words = (shot: string) => aboutOf({ hand: "right", aim: { on: "words", shot, target: "" } });
  assert.deepEqual(words("Second serve"), { sport: "tennis", hand: "right", stroke: "forehand", reach: "high" });
  assert.equal(words("Backhand down the line").stroke, "backhand");
  assert.equal(words("7 iron").sport, "golf");
  for (const reach of REACHES) {
    const a: About = { sport: "tennis", hand: "left", stroke: "backhand", reach };
    assert.deepEqual(readAbout(filmingPath(a)), a);
  }
  assert.deepEqual(readAbout("nonsense/<b>"), { sport: "squash", hand: "right", stroke: "forehand", reach: "usual" });
});
