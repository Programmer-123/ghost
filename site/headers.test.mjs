// node --test site/headers.test.mjs

import assert from "node:assert/strict";
import { test } from "node:test";
import { headersFor, policyOf } from "./headers.mjs";
import { shell } from "./pages.mjs";

const page = (policy) => `<meta http-equiv="Content-Security-Policy" content="${policy}">`;
const ours = { at: "/move/", page: shell({ title: "x", up: "../", css: "site.css", body: "" }) };

test("a page that could talk to anyone else stops the build", () => {
  assert.match(policyOf(ours), /^default-src 'none'/);
  assert.throws(() => policyOf({ at: "/", page: "<html>" }), /no security policy/);
  for (const bad of ["default-src 'none'; connect-src 'self' https://odml.pa.googleapis.com", "default-src 'none'; script-src *", "default-src 'none'; script-src 'unsafe-inline'", "default-src 'self'"]) assert.throws(() => policyOf({ at: "/", page: page(bad) }), /elsewhere/, bad);
});

test("only files whose names change with their contents are kept for a year, each by its full name", () => {
  const files = ["index.html", "coach-abc123.js", "coach-abc123.css", "part-UZDJZZTN.js", "site-0c0fab8f.css", "favicon.ico", "preview.png", "coach/reply-example.jpg", "sw.js", "release.json", "tracker/pose-heavy-64437af8.0.bin", "tracker/vision_wasm_internal.js", "move/receive-12ab34cd.js", "pay/pay-12ab34cd.css", "pay/buy-12ab34cd.js", "order/order-12ab34cd.js", "order/index.html", "fonts/sora-latin.woff2"];
  const rules = headersFor([ours], files);
  const year = [...rules.matchAll(/^(\/.*)\n {2}Cache-Control: public, max-age=31536000, immutable$/gm)].map((m) => m[1]);
  assert.deepEqual(year, ["/coach-abc123.css", "/coach-abc123.js", "/move/receive-12ab34cd.js", "/order/order-12ab34cd.js", "/part-UZDJZZTN.js", "/pay/buy-12ab34cd.js", "/pay/pay-12ab34cd.css", "/site-0c0fab8f.css", "/tracker/pose-heavy-64437af8.0.bin"]);
  assert.match(rules, /^\/sw\.js\n {2}Cache-Control: no-cache\n {2}Content-Security-Policy: default-src 'none'; connect-src 'self'$/m);
  assert.match(rules, /^\/move\/\n {2}Content-Security-Policy: default-src 'none'/m);
  assert.ok(rules.split("\n").every((l) => l.length < 2000)); // Cloudflare's own limits: 2,000 characters a line, 100 rules
});
