// node --test site/front-door.test.mjs

import assert from "node:assert/strict";
import { test } from "node:test";
import door from "./front-door.mjs";

const env = { ASSETS: { fetch: async () => new Response("the page", { status: 200, headers: { "content-type": "text/html", "cache-control": "public, max-age=0, must-revalidate", etag: '"1"' } }) } };
const open = (url) => door.fetch(new Request(url), env);

test("http and www go to the one address, with the path and question kept", async () => {
  for (const [from, to] of [
    ["http://getregroove.com/", "https://getregroove.com/"],
    ["https://www.getregroove.com/", "https://getregroove.com/"],
    ["http://www.getregroove.com/move/?a=1", "https://getregroove.com/move/?a=1"],
    ["https://www.getregroove.com//evil.example/", "https://getregroove.com//evil.example/"],
  ]) {
    const got = await open(from);
    assert.equal(got.status, 301, from);
    assert.equal(got.headers.get("location"), to);
  }
});

test("the page itself comes back whole, and tells Cloudflare to add nothing", async () => {
  const got = await open("https://getregroove.com/");
  assert.equal(got.status, 200);
  assert.equal(await got.text(), "the page");
  assert.match(got.headers.get("cache-control"), /no-transform/);
  assert.equal(got.headers.get("etag"), '"1"');
});

test("nothing under /api/keep/ is a page, and without storage it says it is off", async () => {
  const got = await open("https://getregroove.com/api/keep/book");
  assert.equal(got.status, 404);
  assert.deepEqual(await got.json(), { error: "off" });
  assert.equal(await (await open("https://getregroove.com/api/keep")).text(), "the page");
});
