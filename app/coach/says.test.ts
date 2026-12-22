// The coach's own wording: whatever they type has to go out as a message that reads. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/says.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { SAY_IDS } from "./plan";
import { BLANKS, SAYS, fill, joinUp, strangers } from "./says";

const all = { name: "Zoë", shot: "backhand drop", "first count": "14 of 40", "last count": "9 of 20", "what went well": "your count is in, 12 of 20 on your backhand drop" };

test("the name and numbers drop into the wording", () => {
  assert.equal(fill("Hi [name], how's the [shot] going? Last time you got [last count].", all), "Hi Zoë, how's the backhand drop going? Last time you got 9 of 20.");
  assert.equal(fill("[ Name ] [SHOT] [First  Count]", all), "Zoë backhand drop 14 of 40", "spaces and capitals don't matter");
  assert.equal(fill("Hi [name] 👋 [what went well]!", all), "Hi Zoë 👋 your count is in, 12 of 20 on your backhand drop!");
});

test("a player with no name is left out of it", () => {
  const nobody = { ...all, name: "" };
  assert.equal(fill("Hi [name], how's the [shot] going?", nobody), "Hi, how's the backhand drop going?");
  assert.equal(fill("[name], time to count again.", nobody), "Time to count again.");
  assert.equal(fill("Nice one, [name]. Keep going.", nobody), "Nice one. Keep going.");
  assert.equal(fill("Nice one [name]!\nKeep going.", nobody), "Nice one!\nKeep going.");
  assert.equal(fill("Great work [name] on the [shot].", nobody), "Great work on the backhand drop.");
  assert.equal(fill("[name]", nobody), "", "nothing left, so ours stands in");
});

test("a sentence that needs a number they haven't got goes, and the rest stays", () => {
  assert.equal(fill("Hi [name], how's it going? Your last count was [last count]. Speak soon.", { name: "Maya", shot: "serve" }), "Hi Maya, how's it going? Speak soon.");
  assert.equal(fill("Your last count was [last count]", { name: "Maya" }), "");
});

test("a wording with nothing to fill in is sent as it is, and so is a bracket that isn't one of ours", () => {
  assert.equal(fill("How's it going? :) See you at 7.30", all), "How's it going? :) See you at 7.30");
  assert.equal(fill("Hi [Name], see you at [the club] [", all), "Hi Zoë, see you at [the club] [");
  assert.deepEqual(strangers("Hi [Name], [frist count] at [the club]"), ["[frist count]", "[the club]"]);
  assert.deepEqual(strangers("Hi there"), []);
  assert.equal(fill("", all), "");
});

test("a value is never read as wording, whatever is in it", () => {
  assert.equal(fill("Hi [name], [shot]?", { name: "[last count] $& $1", shot: "drop" }), "Hi [last count] $& $1, drop?");
  assert.equal(fill("مرحبا [name]، كيف [shot]؟", { name: "ليلى", shot: "drop" }), "مرحبا ليلى، كيف drop؟");
  assert.equal(fill("こんにちは、[name]さん。", { name: "さくら" }), "こんにちは、さくらさん。");
});

test("our own wording works for everybody, and only uses the blanks its buttons offer", () => {
  for (const id of SAY_IDS) {
    const { ours, blanks } = SAYS[id];
    assert.deepEqual(strangers(ours), []);
    for (const b of BLANKS) if (ours.includes(`[${b}]`)) assert.ok(blanks.includes(b), `${id} offers ${b}`);
    for (const name of ["Zoë", ""]) assert.doesNotMatch(fill(ours, { ...all, name }), /[[\]]|\s{2}|^,|\s[,.?]/);
  }
});

test("two parts of a message join with one stop", () => {
  assert.equal(joinUp("How's it going", "Count 20."), "How's it going. Count 20.");
  assert.equal(joinUp("How's it going?", "Count 20."), "How's it going? Count 20.");
  assert.equal(joinUp("Keep at it 💪", "Count 20."), "Keep at it 💪 Count 20.");
  assert.equal(joinUp("元気ですか", "Count 20."), "元気ですか. Count 20.");
  assert.equal(joinUp("", "Count 20."), "Count 20.");
  assert.equal(joinUp("Hello", ""), "Hello");
});
