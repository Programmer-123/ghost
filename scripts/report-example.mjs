// Makes the lesson report shown on the coach page: the made-up player's, exactly as the page itself writes it, marked
// MOCK on every page. Writes public/coach/example-report.pdf and its first two pages as pictures.
//
//   npm run build:coach && node scripts/report-example.mjs
//   CHROMIUM=/path/to/chromium node scripts/report-example.mjs    # with any other Chromium
//
// Run it again after changing how a report looks or what it says, and commit what it writes.

import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SITE = path.join(ROOT, "out/coach");
const OUT = path.join(ROOT, "public/coach");
const HOME = "https://getregroove.com/"; // nothing is fetched from it: the button in the PDF has to point there
const TYPES = { html: "text/html", js: "text/javascript", css: "text/css", woff2: "font/woff2", jpg: "image/jpeg", png: "image/png" };
const WIDE = 900;

const browser = await chromium.launch(process.env.CHROMIUM ? { executablePath: process.env.CHROMIUM } : {});
try {
  const page = await (await browser.newContext({ viewport: { width: 1280, height: 900 }, acceptDownloads: true, locale: "en-GB", timezoneId: "Europe/London" })).newPage();
  await page.route("**/*", async (route) => {
    const at = new URL(route.request().url());
    if (at.origin + "/" !== HOME) return route.abort();
    const file = path.join(SITE, decodeURIComponent(at.pathname), at.pathname.endsWith("/") ? "index.html" : "");
    const body = await readFile(file).catch(() => null);
    return body ? route.fulfill({ body, contentType: TYPES[path.extname(file).slice(1)] ?? "application/octet-stream" }) : route.fulfill({ status: 404 });
  });
  await page.goto(`${HOME}coach/`);
  await page.getByRole("link", { name: "Look round first" }).click();
  await page.getByRole("link", { name: /Maya/ }).click();
  await page.getByRole("link", { name: "Write the lesson report" }).click();
  const pages = page.locator("section[aria-label='The report'] img");
  await pages.first().waitFor();
  await page.evaluate(() => document.fonts.ready);
  const save = page.getByRole("button", { name: "Save the report" });
  const [saved] = await Promise.all([page.waitForEvent("download"), save.click()]);
  await saved.saveAs(path.join(OUT, "example-report.pdf"));
  for (const n of [1, 2]) {
    const jpeg = await pages.nth(n - 1).evaluate(async (img, wide) => {
      await img.decode();
      const c = document.createElement("canvas");
      c.width = wide;
      c.height = Math.round((img.naturalHeight / img.naturalWidth) * wide);
      const g = c.getContext("2d");
      g.imageSmoothingQuality = "high";
      g.drawImage(img, 0, 0, c.width, c.height);
      return [c.toDataURL("image/jpeg", 0.82).split(",")[1], c.height];
    }, WIDE);
    await writeFile(path.join(OUT, `example-report-${n}.jpg`), Buffer.from(jpeg[0], "base64"));
    console.log(`public/coach/example-report-${n}.jpg ${WIDE} x ${jpeg[1]}`);
  }
} finally {
  await browser.close();
}
