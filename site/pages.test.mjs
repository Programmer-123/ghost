// The pages beside the coach page, with and without a seller:
//   node --test site/pages.test.mjs

import assert from "node:assert/strict";
import { test } from "node:test";
import { contactFrom, footer, legalPages, sellerFrom } from "./pages.mjs";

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

test("an email can come first, then a name, and the terms wait for the address", async () => {
  const email = { SELLER_EMAIL: " hello@example.com " };
  const named = { ...email, SELLER_NAME: "Test  Seller" };
  assert.deepEqual([sellerFrom({}), sellerFrom(email), sellerFrom(named)], [null, null, null]);
  assert.equal(sellerFrom({ ...named, SELLER_ADDRESS: "1 Example Street" }).name, "Test Seller");
  assert.throws(() => sellerFrom({ SELLER_EMAIL: "hello" }), /doesn't look like/);
  for (const half of [{ SELLER_NAME: "A" }, { SELLER_ADDRESS: "A" }, { ...email, SELLER_ADDRESS: "A" }]) assert.throws(() => sellerFrom(half), /SELLER_EMAIL first/);
  const page = async (env) => (await legalPages(words, null, "site.css", { contact: contactFrom(env) }))[0].page;
  assert.match(await page(email), /<h2>Questions<\/h2>\n<p>Write to <a href="mailto:hello@example\.com">/);
  assert.match(await page(named), /<h2>Questions<\/h2>\n<p>Test Seller runs Regroove[^<]*<\/p>\n<p>Write to <a/);
  const [without] = await legalPages(words, null, "site.css");
  assert.equal(await page({}), without.page);
  assert.doesNotMatch(without.page, /Questions|\[\w+\]/);
});

test("the privacy page says what is stored when coaches can save their players, and nothing about it when they can't", async () => {
  const seller = { name: "Test Seller", address: "1 Example Street, London", email: "hello@example.com", ico: "" };
  const contact = { name: "Test Seller", email: "hello@example.com" };
  for (const who of [null, seller]) {
    const [on, off] = await Promise.all([true, false].map((keep) => legalPages(words, who, "site.css", { contact, keep })));
    const privacy = (pages) => pages.find((p) => p.at === "privacy").page;
    assert.match(privacy(on), /<h2>If a coach saves their players<\/h2>[^]*in the European Union[^]*<h2>What we promise a coach/);
    assert.doesNotMatch(privacy(on), /no accounts|There is no account|nowhere else|never sent to us|What stays on your phone</);
    for (const { page } of off) assert.doesNotMatch(page, /saves their players|save them with us|European Union/);
    for (const { page } of [...on, ...off]) assert.doesNotMatch(page, /\[(no )?\w+\] |\[saved\]|\{\w+\}/);
  }
  assert.match(footer(null, true), />Privacy</);
});

test("and says how a player's count gets to their coach, only where it goes by itself", async () => {
  const seller = { name: "Test Seller", address: "1 Example Street, London", email: "hello@example.com", ico: "" };
  const [on, off] = await Promise.all([true, false].map((post) => legalPages(words, seller, "site.css", { contact: seller, keep: true, post })));
  const page = (pages, at) => pages.find((p) => p.at === at).page;
  assert.match(page(on, "privacy"), /<h2>When a player of theirs finishes a count<\/h2>[^]*or 90 days if it never does[^]*<h2>What we promise a coach/);
  assert.match(page(on, "privacy"), /<strong>If your coach saves their players with us, the counts you finish go to them through us\./);
  for (const { page } of off) assert.doesNotMatch(page, /through us|90 days/);
  for (const { page } of [...on, ...off]) assert.doesNotMatch(page, /\[(no )?\w+\] |\[saved\]|\{\w+\}/);
});
