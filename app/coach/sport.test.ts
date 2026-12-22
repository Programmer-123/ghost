// What each sport calls things. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/sport.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Plan } from "./plan";
import { alone, mannerOf, placeWords, sportOf, takesWord, type WordSport } from "./sport";
import { SPOTS } from "./spots";

const words = (shot: string, sport?: WordSport): Pick<Plan, "aim"> => ({ aim: { on: "words", shot, target: "In", ...(sport ? { sport } : {}) } });
const ready = (id: string) => { const s = SPOTS.find((x) => x.id === id)!; return words(s.shot, s.sport); };
const squash = { aim: { on: "court", stroke: "forehand", shot: "drop", size: "big" } } as const;

test("the sport a coach picked wins, and a plan from before it was kept is told by its words", () => {
  assert.equal(sportOf(words("bump and run", "golf")), "golf");
  assert.equal(sportOf(words("smash", "other")), "other");
  assert.deepEqual([sportOf(words("6-foot putt")), sportOf(words("kick serve")), sportOf(words("squash serve")), sportOf(words("")), sportOf(squash)], ["golf", "tennis", "other", "other", "squash"]);
});

test("nobody is told to feed a serve or a putt", () => {
  assert.deepEqual(["go-putt-short", "go-chip", "go-7-iron", "te-serve-1-t-ad", "te-serve-2-body-deuce", "te-return", "te-volley"].map((id) => mannerOf(ready(id))), ["putt", "golf", "golf", "serve", "serve", "rally", "rally"]);
  assert.deepEqual([alone(ready("go-putt-long")), alone(ready("te-serve-1-wide-ad")), alone(ready("te-forehand-cross")), alone(squash)], [true, true, false, false]);
  assert.deepEqual(["go-putt-long", "te-serve-1-wide-ad", "te-return", "go-driver"].map((id) => takesWord(ready(id))), ["putts", "serves", "swings", "swings"]);
});

test("a golfer is never on court", () => {
  assert.deepEqual(["te-volley", "go-putt-long", "go-chip", "go-pitch-40", "go-driver"].map((id) => placeWords(ready(id))), ["on court", "on the green", "by the green", "by the green", "at the range"]);
  assert.deepEqual([placeWords(squash), placeWords(words("juggling")), placeWords(words("bunker shot"))], ["on court", "at practice", "by the green"]);
});
