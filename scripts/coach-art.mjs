// Makes the coach page's own pictures: the one a link shows in a chat, and the icon on a tab and a Home Screen.
//
//   node scripts/coach-art.mjs                            # needs a Playwright browser
//   CHROMIUM=/path/to/chromium node scripts/coach-art.mjs # or any Chromium
//
// Run it again after changing the name in app/coach/brand.ts, and commit what it writes to public/coach/. The icon has
// no letter in it, so a new name leaves it alone: it is a player's line from their first count up to their re-test, as
// the results picture draws it.

import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const OUT = path.join(ROOT, "public/coach");
const BRAND = /BRAND = "([^"]+)"/.exec(await readFile(path.join(ROOT, "app/coach/brand.ts"), "utf8"))[1]; // read, not imported: older Node 22s can't import a .ts file
const sora = (await readFile(path.join(ROOT, "public/ghost/fonts/sora-latin.woff2"))).toString("base64");

const corner = (at, width) => `<i class="c" style="${at};border-width:${width}"></i>`;
const PREVIEW = `<!DOCTYPE html><meta charset="utf-8"><style>
@font-face{font-family:s;src:url(data:font/woff2;base64,${sora});font-weight:100 800}
body{margin:0;width:1200px;height:630px;background:#000;color:#edeff5;font-family:s;position:relative;overflow:hidden}
.g{position:absolute;left:84px;top:76px;font-weight:300;font-size:26px;letter-spacing:.62em;text-transform:uppercase}
h1{position:absolute;left:78px;bottom:70px;margin:0;font-weight:200;font-size:112px;line-height:1.02;letter-spacing:-.04em}
em{font-style:normal;color:#ff8a3d} b{font-weight:200;color:#8a92a3}
.c{position:absolute;width:26px;height:26px;border:0 solid #edeff5;opacity:.55}</style>
<div class="g">${BRAND}</div><h1>One fix,<br>counted <b>before</b><br>and <em>after.</em></h1>
${corner("left:36px;top:36px", "1.5px 0 0 1.5px")}${corner("right:36px;top:36px", "1.5px 1.5px 0 0")}${corner("left:36px;bottom:36px", "0 0 1.5px 1.5px")}${corner("right:36px;bottom:36px", "0 1.5px 1.5px 0")}`;
const icon = (size) => `<!DOCTYPE html><style>body{margin:0;background:#000}svg{display:block}</style><svg width="${size}" height="${size}" viewBox="0 0 32 32"><rect width="32" height="32" fill="#000"/><g fill="#ff8a3d" stroke="#ff8a3d"><path d="M7.5 22.5 24.5 9.5" stroke-width="3" fill="none"/><circle cx="7.5" cy="22.5" r="3" stroke="none"/><circle cx="24.5" cy="9.5" r="4.6" stroke="none"/></g></svg>`;

const browser = await chromium.launch(process.env.CHROMIUM ? { executablePath: process.env.CHROMIUM } : {});
async function shot(html, width, height) {
  const page = await browser.newPage({ viewport: { width, height } });
  await page.setContent(html);
  await page.evaluate(() => document.fonts.ready);
  const png = await page.screenshot();
  await page.close();
  return png;
}
/** Several PNGs in one .ico: a header, 16 bytes about each, then the pictures as they are. */
function ico(pictures) {
  const head = Buffer.alloc(6 + 16 * pictures.length);
  head.writeUInt16LE(1, 2);
  head.writeUInt16LE(pictures.length, 4);
  let at = head.length;
  pictures.forEach(({ size, png }, i) => {
    const o = 6 + 16 * i;
    head.writeUInt8(size, o);
    head.writeUInt8(size, o + 1);
    head.writeUInt16LE(1, o + 4);
    head.writeUInt16LE(32, o + 6);
    head.writeUInt32LE(png.length, o + 8);
    head.writeUInt32LE(at, o + 12);
    at += png.length;
  });
  return Buffer.concat([head, ...pictures.map((p) => p.png)]);
}
await writeFile(path.join(OUT, "preview.png"), await shot(PREVIEW, 1200, 630));
await writeFile(path.join(OUT, "touch-icon.png"), await shot(icon(180), 180, 180));
const small = [];
for (const size of [16, 32, 48]) small.push({ size, png: await shot(icon(size), size, size) });
await writeFile(path.join(OUT, "favicon.ico"), ico(small));
await browser.close();
console.log(`wrote preview.png, touch-icon.png and favicon.ico in public/coach/, for ${BRAND}`);
