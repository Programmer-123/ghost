// Makes the site's own pictures: the one each page and each kind of link shows in a chat (their words are in
// app/front/pages.ts), and the icon on a tab and a Home Screen.
//
//   node scripts/coach-art.mjs                            # needs a Playwright browser
//   CHROMIUM=/path/to/chromium node scripts/coach-art.mjs # or any Chromium
//   node scripts/coach-art.mjs --icons                    # the icons alone
//
// Run it again after changing those words or the name in app/coach/brand.ts, and commit what it writes to public/coach/. The icon has
// no letter in it, so a new name leaves it alone: it is a player's line from their first count up to their re-test, as
// the results picture draws it.

import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";
import { chromium } from "playwright";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const OUT = path.join(ROOT, "public/coach");
const BRAND = /BRAND = "([^"]+)"/.exec(await readFile(path.join(ROOT, "app/coach/brand.ts"), "utf8"))[1]; // read, not imported: older Node 22s can't import a .ts file
const sora = (await readFile(path.join(ROOT, "public/ghost/fonts/sora-latin.woff2"))).toString("base64");

const made = await build({ entryPoints: [path.join(ROOT, "app/front/pages.ts")], bundle: true, write: false, format: "esm", define: { "process.env.SITE_FOLDERS": '"1"' } });
const { PAGES, LINKS } = await import(`data:text/javascript;base64,${Buffer.from(made.outputFiles[0].text).toString("base64")}`);

// Big enough to read as a thumbnail, with the icon's rising line faint behind the words.
const words = (art) => art.replace(/\*(.+?)\*/g, "<em>$1</em>").replace(/_(.+?)_/g, "<b>$1</b>").replaceAll("|", "<br>");
const preview = (art) => `<!DOCTYPE html><meta charset="utf-8"><style>
@font-face{font-family:s;src:url(data:font/woff2;base64,${sora});font-weight:100 800}
body{margin:0;width:1200px;height:630px;background:#000;color:#edeff5;font-family:s;position:relative;overflow:hidden}
.g{position:absolute;left:72px;top:60px;font-weight:300;font-size:30px;letter-spacing:.62em;text-transform:uppercase}
h1{position:absolute;left:64px;bottom:52px;margin:0;font-weight:200;font-size:128px;line-height:1;letter-spacing:-.045em;white-space:nowrap}
em{font-style:normal;color:#ff8a3d} b{font-weight:200;color:#8a92a3} svg{position:absolute;inset:0}</style>
<svg width="1200" height="630" fill="none" stroke="#ff8a3d" stroke-width="2.5"><path d="M860 500 1108 142"/><circle cx="860" cy="500" r="11" fill="#000"/><circle cx="1108" cy="142" r="17" fill="#ff8a3d"/></svg>
<div class="g">${BRAND}</div><h1>${words(art)}</h1>`;
/** `round` = drawn smaller, because Android may cut the picture to a circle of four fifths its width. */
const icon = (size, round = false) => `<!DOCTYPE html><style>body{margin:0;background:#000}svg{display:block}</style><svg width="${size}" height="${size}" viewBox="0 0 32 32"><rect width="32" height="32" fill="#000"/><g fill="#ff8a3d" stroke="#ff8a3d"${round ? ' transform="translate(16 16) scale(.78) translate(-16 -16)"' : ""}><path d="M7.5 22.5 24.5 9.5" stroke-width="3" fill="none"/><circle cx="7.5" cy="22.5" r="3" stroke="none"/><circle cx="24.5" cy="9.5" r="4.6" stroke="none"/></g></svg>`;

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
const cards = process.argv.includes("--icons") ? [] : [...Object.values(PAGES), ...Object.values(LINKS)];
for (const { picture, art } of cards) await writeFile(path.join(OUT, picture), await shot(preview(art), 1200, 630));
await writeFile(path.join(OUT, "touch-icon.png"), await shot(icon(180), 180, 180));
for (const size of [192, 512]) await writeFile(path.join(OUT, `icon-${size}.png`), await shot(icon(size), size, size));
await writeFile(path.join(OUT, "icon-round.png"), await shot(icon(512, true), 512, 512));
const small = [];
for (const size of [16, 32, 48]) small.push({ size, png: await shot(icon(size), size, size) });
await writeFile(path.join(OUT, "favicon.ico"), ico(small));
await browser.close();
console.log(`wrote ${[...cards.map((c) => c.picture), "icon-192.png", "icon-512.png", "icon-round.png", "touch-icon.png"].join(", ")} and favicon.ico in public/coach/, for ${BRAND}`);
