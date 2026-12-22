// The pages beside the coach page, with and without a seller:
//   node --test site/pages.test.mjs

import assert from "node:assert/strict";
import { test } from "node:test";
import { emailFrom, footer, legalPages, only, sellerFrom } from "./pages.mjs";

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

test("an address to write to can come before the rest of the seller", async () => {
  assert.equal(sellerFrom({ SELLER_EMAIL: " hello@example.com " }), null);
  assert.equal(emailFrom({ SELLER_EMAIL: " hello@example.com " }), "hello@example.com");
  assert.throws(() => sellerFrom({ SELLER_EMAIL: "hello" }), /doesn't look like/);
  assert.throws(() => sellerFrom({ SELLER_NAME: "A", SELLER_EMAIL: "hello@example.com" }), /set all of/);
  assert.throws(() => sellerFrom({ SELLER_NAME: "A" }), /set all of/);
  const [with_] = await legalPages(words, null, "site.css", { email: "hello@example.com" });
  assert.match(with_.page, /<h2>Questions<\/h2>\n<p>Write to <a href="mailto:hello@example\.com">/);
  const [without] = await legalPages(words, null, "site.css");
  assert.doesNotMatch(without.page, /Questions|\[email\]/);
});

test("the terms say how to cancel here only once there is somewhere here to cancel", async () => {
  const seller = { name: "Test Seller", address: "1 Example Street", email: "hello@example.com", ico: "" };
  const all = async (pay) => (await legalPages(words, seller, "site.css", { pay })).map((p) => p.page).join("\n");
  const [on, off] = [await all(true), await all(false)];
  assert.match(on, /href="\.\.\/order\/"/);
  assert.match(on, /If you pay on this site/);
  assert.doesNotMatch(off, /\.\.\/order\/|\.\.\/pay\/|If you pay on this site/);
  for (const text of [on, off]) assert.doesNotMatch(text, /\[(no )?(pay|email)\]|[{}]/);
  assert.equal(only("[pay] a\n[no pay] b\n[other] c\nd", { pay: true }), "a\n[other] c\nd");
});
