// One person's phone: a browser of its own that remembers nothing, a camera roll, a share sheet that writes down what
// was sent, and a list of everything that went wrong on it.

import assert from "node:assert/strict";
import { devices } from "playwright";

export const DAY = 86_400_000;

// A phone people hold, in each browser. Everything here works at 320 points wide too, the narrowest phone in use.
const HOLD = { webkit: devices["iPhone 15"], chromium: devices["Pixel 7"] };
export const SMALL = { width: 320, height: 568 };

// Said by the browser or by the test itself, not by the page: the tracker's maker asks for a report on its use, which
// the page refuses to send, Safari's engine turns away the style Playwright adds to take a picture, and it reports the
// worker's file as turned away when a page is left while that is still on its way. site/offline/check.mjs tests the worker.
const EXPECTED = [/odml\.pa\.googleapis\.com/, /Refused to apply a stylesheet because its hash/, /\/sw\.js due to access control checks/];

const WAIT = 15_000;

export async function phone(browser, engine, base, { who, small = false, saved = {}, at }) {
  const context = await browser.newContext({ ...HOLD[engine], ...(small ? { viewport: SMALL } : {}), deviceScaleFactor: 1, reducedMotion: "reduce", acceptDownloads: true });
  context.setDefaultTimeout(WAIT);
  const problems = [];
  const home = new URL(base).origin;
  // Nothing leaves the phone. A page that asks another site for anything is a fault, whatever it asks for.
  await context.route((u) => /^https?:$/.test(u.protocol) && u.origin !== home, (route) => {
    const to = route.request().url();
    if (!EXPECTED.some((e) => e.test(to))) problems.push(`asked another site: ${to.slice(0, 120)}`);
    return route.abort();
  });
  await context.addInitScript((saved) => {
    window.__sent = [];
    const share = async (d) => void window.__sent.push({ text: d.text ?? "", files: (d.files ?? []).map((f) => ({ name: f.name, type: f.type, size: f.size })) });
    Object.defineProperties(navigator, { share: { value: share, configurable: true }, canShare: { value: () => true, configurable: true } });
    try {
      if (!localStorage.length) for (const [k, v] of Object.entries(saved)) localStorage.setItem(k, typeof v === "string" ? v : JSON.stringify(v));
    } catch {
      // The browser's own blank page keeps nothing.
    }
  }, saved);
  const page = await context.newPage();
  page.on("pageerror", (e) => !EXPECTED.some((x) => x.test(e.message)) && problems.push(`error: ${e.message}`));
  page.on("console", (m) => m.type() === "error" && !EXPECTED.some((e) => e.test(m.text())) && problems.push(`console: ${m.text().slice(0, 300)}`));
  let now = at;
  if (now) await context.clock.setFixedTime(now);

  const me = {
    who,
    page,
    context,
    problems,
    btn: (name) => page.getByRole("button", { name }).first(),
    link: (name) => page.getByRole("link", { name }).first(),
    says: (words) => page.getByText(words).first().waitFor(),
    heading: (name) => page.getByRole("heading", { name }).first().waitFor(),
    fill: (label, words) => page.getByLabel(label, { exact: typeof label === "string" }).first().fill(words),
    text: async () => (await page.locator("body").innerText()).replace(/\s+/g, " "),

    /** Opens a link the way a tap in a chat does: a fresh load, wherever this phone was before. */
    async open(link) {
      const to = link.startsWith("http") ? link : new URL(link, base).href;
      await page.goto("about:blank");
      await page.goto(to);
      await me.look();
    },

    /** The screen as it stands: it has a heading, nothing sticks out sideways, no words are cut off in a button, no
     *  number came out as nonsense, and there is a way out of it without the browser's own back button. */
    async look() {
      // A link to a screen of its own hides the page drawn at build until the script has drawn that screen.
      await page.waitForFunction(() => !document.querySelector(".wait [data-drawn]"));
      await page.locator("h1, h2").first().waitFor({ state: "attached" });
      const seen = await page.evaluate(() => ({
        wide: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        cut: [...document.querySelectorAll("button, a")].filter((b) => b.checkVisibility() && getComputedStyle(b).overflow !== "visible" && b.scrollWidth > b.clientWidth + 1).map((b) => b.innerText.slice(0, 40)).filter(Boolean),
        words: document.body.innerText,
        out: (() => {
          const there = (el) => {
            const at = el?.getBoundingClientRect();
            return Boolean(at?.width && at.top >= 0 && at.bottom <= innerHeight && at.left >= 0 && at.right <= innerWidth);
          };
          const over = document.querySelector("[role=dialog], dialog[open]");
          if (over) return [...over.querySelectorAll("button")].some((b) => /^Close/.test(b.getAttribute("aria-label") ?? "") || (b.textContent === "Stop" && b.getBoundingClientRect().bottom <= innerHeight)); // a drill that's running is left by its Stop
          const page = document.querySelector("a.mark"); // the terms and the rest, which are plain pages
          return page ? there(page) : there(document.querySelector("header .site-brand")) && there(document.querySelector("header button[aria-label=Menu]"));
        })(),
        at: location.href.slice(0, 90),
      }));
      assert.ok(seen.wide <= 1, `${who}: the page is ${seen.wide} points wider than the phone at ${seen.at}`);
      assert.deepEqual(seen.cut, [], `${who}: words cut off in a button at ${seen.at}`);
      assert.ok(seen.out, `${who}: no way back to the front page and the menu at ${seen.at}`);
      const odd = /\b(undefined|NaN|null|Infinity)\b|\[object/.exec(seen.words);
      assert.ok(!odd, `${who}: the page says "${odd?.[0]}" at ${seen.at}`);
    },

    /** Presses the button that opens the share sheet, and gives back what was sent. */
    async send(name) {
      const before = await page.evaluate(() => window.__sent.length);
      await me.btn(name).click();
      await page.waitForFunction((n) => window.__sent.length > n, before);
      return page.evaluate(() => window.__sent.at(-1));
    },

    /** The link in a message that was sent. */
    async sendLink(name) {
      const { text } = await me.send(name);
      const link = /https?:\/\/\S+$/.exec(text)?.[0];
      assert.ok(link, `${who}: no link at the end of "${text}"`);
      return link;
    },

    /** Taps `hit` balls in and the rest out, in the count that's open. */
    async tap(of, hit) {
      const [inn, out] = [me.btn(/^In/), me.btn(/^Out/)];
      for (let i = 0; i < of; i += 1) await (i < hit ? inn : out).click();
    },

    /** What this phone has kept. */
    kept: (key) => page.evaluate((k) => JSON.parse(localStorage.getItem(k) ?? "null"), key),

    async later(days) {
      now += days * DAY;
      await context.clock.setFixedTime(now);
    },
  };
  return me;
}
