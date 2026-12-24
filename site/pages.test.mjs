// The pages beside the coach page, with and without a seller:
//   node --test site/pages.test.mjs

import assert from "node:assert/strict";
import { test } from "node:test";
import { contactFrom, footer, legalPages, only, sellerFrom } from "./pages.mjs";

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

test("the terms say how to cancel here only once there is somewhere here to cancel", async () => {
  const seller = { name: "Test Seller", address: "1 Example Street", email: "hello@example.com", ico: "" };
  const all = async (pay) => (await legalPages(words, seller, "site.css", { pay })).map((p) => p.page).join("\n");
  const [on, off] = [await all(true), await all(false)];
  assert.match(on, /href="\.\.\/order\/"/);
  assert.match(on, /If you pay on this site/);
  const coach = async (more) => (await legalPages(words, seller, "site.css", { pay: true, ...more })).find((p) => p.at === "coach-terms").page;
  assert.match(await coach({ free: "three", back: 30 }), /Your first three players are free.*stop within 30 days of paying, you get all of that payment back/s);
  assert.doesNotMatch(await coach({ free: "", back: 0 }), /for free|get all of that payment back/);
  assert.doesNotMatch(off, /\.\.\/order\/|\.\.\/pay\/|If you pay on this site/);
  for (const text of [on, off]) assert.doesNotMatch(text, /\[(no )?(pay|email)\]|[{}]/);
  assert.equal(only("[pay] [free] a\n[pay] [no free] b\n[no pay] c", { pay: true, free: "" }), "b");
  assert.equal(only("[pay] a\n[no pay] b\n[other] c\nd", { pay: true }), "a\n[other] c\nd");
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
  assert.match(footer(null, { keep: true }), />Privacy</);
});
