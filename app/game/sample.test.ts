import assert from "node:assert/strict";
import { test } from "node:test";
import { cardsOf, libraryOf, pick } from "../coach/cues";
import { LIMITS, readPlan } from "../coach/plan";
import { lostWords, mostWords, sureWords } from "./cost-words";
import { PARTS, gameOf, lately, lead, namesIn, partFor, since, spend } from "./costs";
import { readMatch, scoreOf, setsLine } from "./match";
import { SAMPLE_NAME, sampleMatches, samplePlan } from "./sample";
import { startFor } from "./start";

const NOW = Date.UTC(2026, 11, 22, 21);
const [matches, plan] = [sampleMatches(NOW), samplePlan(NOW)];

test("the made-up matches are whole ones, say they're made up, and are the same every time", () => {
  assert.deepEqual(matches, sampleMatches(NOW));
  for (const m of matches) {
    assert.equal(m.sample, true);
    assert.ok(scoreOf(m).over);
    assert.deepEqual(readMatch(JSON.parse(JSON.stringify(m))), m);
  }
  assert.deepEqual(matches.map(setsLine), ["6-3 6-3", "6-3 6-2", "6-2 6-4", "6-4 6-3", "4-6 2-6"]);
  assert.deepEqual(readPlan(JSON.parse(JSON.stringify(plan))), plan);
  assert.deepEqual(namesIn(matches), [SAMPLE_NAME]);
});

test("they show the whole path: the backhand cost the most, the fix moved it, and now it's the return", () => {
  const g = gameOf(SAMPLE_NAME, matches, { plans: [plan] });
  const before = spend(g.matches.filter((m) => m.at < plan.made));
  assert.deepEqual([lead(before)?.top.part, lead(before)?.is], ["backhand", "clear"]);
  assert.equal(since(g.matches, "backhand", plan.made).is, "less");
  const now = lately(g);
  assert.equal(now.after?.id, plan.id);
  const s = spend(now.matches), l = lead(s);
  assert.deepEqual([l?.top.part, l?.is], ["return", "clear"]);
  console.log([before, s].map((x) => [lostWords(x.parts[0], x, SAMPLE_NAME), mostWords(x.parts[0]), sureWords(lead(x)!, 99)].join(" ")).join("\n"));
});

test("what a part starts a coach on is that part again when it's read back, fits the form and has cues to pick from", async () => {
  for (const part of PARTS) {
    for (const about of ["", "forehand", "backhand", "long"]) {
      const s = startFor(part, about);
      assert.ok(s && s.shot.length <= LIMITS.shot && s.target.length <= LIMITS.aim);
      const aim = { on: "words", shot: s.shot, target: s.target } as const;
      assert.equal(partFor({ aim }), part, `${part} ${about}`);
      const library = libraryOf(aim);
      assert.equal(library, "tennis", s.shot);
      const cards = pick(await cardsOf("tennis"), aim);
      assert.ok(cards.length >= 2, `${s.shot}: ${cards.length}`);
    }
  }
  assert.equal(startFor("lob"), null);
});
