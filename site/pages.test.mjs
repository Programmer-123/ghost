// The pages beside the coach page, with and without a seller:
//   node --test site/pages.test.mjs

import assert from "node:assert/strict";
import { test } from "node:test";
import { footer, legalPages } from "./pages.mjs";

const words = new URL("./legal/", import.meta.url);

test("with no seller there are no terms, and what happens to names and videos is still one tap away", async () => {
  const pages = await legalPages(words, null, "site.css");
  assert.deepEqual(pages.map((p) => p.at), ["privacy"]);
  assert.match(pages[0].page, /<h1>What stays on your phone<\/h1>/);
  assert.doesNotMatch(pages[0].page.split("<main")[1], /[{}]|\*\*|\]\(|undefined/);
  assert.equal(footer(null), '<footer class="foot"><a href="privacy/">What stays on your phone</a></footer>');
});

test("with a seller the full privacy notice takes its place", async () => {
  const seller = { name: "Test <Seller>", address: "1 Example Street", email: "hello@example.com", ico: "" };
  const pages = await legalPages(words, seller, "site.css");
  assert.deepEqual(pages.map((p) => p.at), ["terms", "coach-terms", "privacy"]);
  assert.match(pages[2].page, /<h1>Privacy notice<\/h1>/);
  assert.match(footer(seller), /Test &lt;Seller&gt;.*href="privacy\/"/);
});
