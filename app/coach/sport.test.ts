// What each sport calls things. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/sport.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Plan } from "./plan";
import { SPORTS, alone, ballWord, mannerOf, placeWords, sportOf, takesWord } from "./sport";
import { SPOTS } from "./spots";

const words = (shot: string, sport?: (typeof SPOTS)[number]["sport"]): Pick<Plan, "aim"> => ({ aim: { on: "words", shot, target: "In", ...(sport ? { sport } : {}) } });

test("a plan from before the sport was kept is told by its words", () => {
  for (const [shot, sport] of [["first serve", "tennis"], ["7-iron", "golf"], ["6-foot putt", "golf"], ["badminton low serve", "badminton"], ["padel lob", "padel"], ["bandeja", "padel"], ["cover drive", "cricket"], ["fast bowling", "cricket"], ["third-shot drop", "pickleball"], ["table tennis serve", "table tennis"], ["squash serve", "other"], ["free throw", "other"], ["", "other"]] as const) assert.equal(sportOf(words(shot)), sport, shot);
  assert.equal(sportOf(words("serve", "padel")), "padel", "and what the coach picked always wins");
  assert.equal(sportOf(words("smash", "other")), "other");
  assert.equal(sportOf({ aim: { on: "court", stroke: "forehand", shot: "drop", size: "big" } }), "squash");
});

test("nobody is told to feed a putt, or to hit a ball in badminton", () => {
  assert.deepEqual([ballWord(words("smash", "badminton")), ballWord(words("smash", "badminton"), 1), ballWord(words("smash", "padel"))], ["shuttles", "shuttle", "balls"]);
  const manner = (id: string) => { const s = SPOTS.find((x) => x.id === id)!; return mannerOf(words(s.shot, s.sport)); };
  assert.deepEqual(["go-putt-short", "go-chip", "go-7-iron", "cr-seam", "cr-spin", "cr-cover-drive", "te-serve-2-t-ad", "te-return", "ba-low-serve", "ba-drop", "pb-serve"].map(manner), ["putt", "golf", "golf", "bowl", "bowl", "rally", "serve", "rally", "serve", "rally", "serve"]);
  assert.deepEqual([alone(words("long putt", "golf")), alone(words("return of serve", "tennis")), alone(words("volley", "padel"))], [true, false, false]);
  assert.deepEqual([takesWord(words("long putt", "golf")), takesWord(words("first serve", "tennis")), takesWord(words("spin bowling", "cricket")), takesWord(words("smash", "badminton")), takesWord(words("7-iron", "golf"))], ["putts", "serves", "balls", "shots", "swings"]);
});

test("each shot is played where that sport plays it", () => {
  const at = (id: string) => { const s = SPOTS.find((x) => x.id === id)!; return placeWords(words(s.shot, s.sport)); };
  assert.deepEqual(["te-volley", "go-putt-long", "go-chip", "go-pitch-40", "go-driver", "pa-lob", "ba-clear", "cr-seam", "cr-pull", "tt-long-serve", "pb-dink"].map(at), ["on court", "on the green", "by the green", "by the green", "at the range", "on court", "on court", "in the nets", "at practice", "at the table", "on court"]);
  for (const s of SPORTS) if (s !== "squash") assert.match(placeWords(words("shot", s)), /^(on|at|by|in) /);
});
