// JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/front/*.test.ts

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { test } from "node:test";
import { coached, decode, encode, filmsToo, justCounts, nextRetest, parseRoute, readPlan, stateOf, theirNext, DAY_MS, type Plan } from "../coach/plan";
import { askMessage, ownMessage } from "../coach/words";
import { LINKS, LINK_IDS, PAGES, PAGE_IDS, linkUrl, pageHref, pageUrl } from "./pages";
import { BALLS, PICKS, PICTURE, SO_FAR, endOf, isIn } from "./try";

const SITE = "https://getregroove.com/";
const cards = [...PAGE_IDS.map((id) => PAGES[id]), ...LINK_IDS.map((id) => LINKS[id])];

test("each address is its own folder, with a title and a line short enough to be shown whole", () => {
  assert.equal(new Set(cards.map((c) => c.path)).size, cards.length);
  assert.equal(new Set(cards.map((c) => c.picture)).size, cards.length);
  for (const c of cards) {
    assert.match(c.path, /^([a-z]+\/)?$/);
    assert.ok(c.title.length <= 60, c.title);
    assert.ok(c.about.length <= 160, `${c.about.length}: ${c.about}`);
    assert.ok(existsSync(new URL(`../../public/coach/${c.picture}`, import.meta.url)), c.picture);
  }
  // Taken by the site's other pages (site/build.mjs).
  for (const taken of ["move/", "terms/", "coach-terms/", "privacy/", "fonts/", "tracker/"]) assert.ok(!cards.some((c) => c.path === taken), taken);
});

test("a page's address opens that page, in the app too, where there are no folders", () => {
  for (const id of PAGE_IDS) assert.deepEqual(parseRoute(pageHref(id)), { to: "page", page: id });
  assert.equal(pageUrl("front", `${SITE}#/film`), SITE);
  assert.equal(pageUrl("coach", "http://localhost:3000/coach#/film"), "http://localhost:3000/coach#/coach");
});

test("a link keeps its code whole, and opens the same screen", () => {
  const screens = { plan: "plan", counts: "counts", result: "result", team: "join", drill: "ghosting", match: "match-link" };
  for (const what of LINK_IDS) {
    const url = new URL(linkUrl(what, "ab-_9", `${SITE}#/p/abcd1234`));
    assert.equal(url.hash, `#${what}=ab-_9`);
    assert.deepEqual(parseRoute(url.hash), { to: screens[what], code: "ab-_9" });
  }
});

test("the example's balls: two in and three out, whichever way each is called", () => {
  assert.deepEqual(BALLS.map(isIn), [false, true, false, true, false]);
  assert.equal(SO_FAR.length + BALLS.length, 40);
  assert.match(SO_FAR, /^[io]+$/);
  for (const p of PICKS) {
    for (const [x, y] of [...p.did, ...p.go]) {
      const { view } = PICTURE;
      assert.ok(x > view.x && x < view.x + view.w && y > view.y && y < view.y + view.h, `${p.id} ${x},${y}`);
    }
  }
});

test("what the example says at the end comes from the test every real result gets", () => {
  const right = endOf("oioio");
  assert.deepEqual([right.before.hit, right.before.of, right.after.hit, right.after.of], [14, 40, 25, 40]);
  assert.equal(right.means, "up");
  assert.equal(endOf("ooooo").before.hit, 12);
  assert.equal(endOf("iiiii").before.hit, 17);
  assert.equal(endOf("iiiii").means, "level"); // called generously enough, the same second count proves nothing
});

const T0 = 29_000_000 * 60_000;
const alone: Plan = {
  id: "solo0001", made: T0, coach: "", player: "", hand: "right", aim: { on: "words", shot: "7-iron", target: "Within 10 yards of the flag" },
  fix: null, cue: "", drill: "", gap: 2, other: "", counts: [], remote: true, noVideo: true, solo: true,
};
const counted: Plan = { ...alone, counts: [{ at: T0, kind: "first", hit: 14, of: 40 }] };

test("a player on their own counts now, whenever they like, and again when it's due, with nobody waiting", () => {
  assert.deepEqual(parseRoute("#/my-shot"), { to: "my-shot" });
  assert.equal(theirNext(alone, T0), "first");
  assert.equal(theirNext(counted, T0 + 3 * DAY_MS), "practice");
  assert.equal(nextRetest(counted), T0 + 14 * DAY_MS);
  assert.equal(theirNext(counted, T0 + 14 * DAY_MS), "retest");
  assert.ok(!filmsToo(alone) && justCounts(alone));
});

test("the mark that it's their own is kept in the link, and means nothing on a coach's plan", () => {
  assert.deepEqual(decode(encode(counted)), counted);
  assert.equal(readPlan({ ...counted, noVideo: undefined })?.solo, undefined);
});

test("sent to a coach, it's a player who needs their one fix", () => {
  const theirs = coached({ ...counted, player: "Maya" }, "Sam");
  assert.deepEqual([theirs.solo, theirs.coach, theirs.player, theirs.counts.length], [undefined, "Sam", "Maya", 1]);
  assert.equal(stateOf(theirs, T0 + DAY_MS), "fix");
  const plan = { ...counted, solo: undefined };
  assert.equal(coached(plan, "Sam"), plan);
});

test("what they send says the count, and to themselves when to count again", () => {
  assert.equal(ownMessage(counted, "https://x.test/#plan=a"), `My 7-iron: 14 of 40 in. Count 40 again around ${new Date(T0 + 14 * DAY_MS).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}. https://x.test/#plan=a`);
  assert.equal(askMessage({ ...counted, player: "Maya" }, counted.counts[0], "https://x.test/"), "Maya here. I got 14 of 40 in, 7-iron. Could you give me one thing to work on? This opens my count: https://x.test/");
});
