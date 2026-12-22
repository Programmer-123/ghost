// JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/front/*.test.ts

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { test } from "node:test";
import { parseRoute } from "../coach/plan";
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
  const screens = { plan: "plan", counts: "counts", result: "result", team: "join", drill: "ghosting" };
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
