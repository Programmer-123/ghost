// Plays buying, cancelling and finding an order in a real browser at phone size, against a pretend Stripe. No money, no
// network. The prices in here are made up.
//
//   node site/pay/check.mjs                              # needs a Playwright browser
//   CHROMIUM=/path/to/chromium node site/pay/check.mjs   # or any Chromium
//   WEBKIT=/path/to/pw_run.sh node site/pay/check.mjs    # in Safari's engine (../../tests/journeys/README.md)
//   SHOTS=/some/folder node site/pay/check.mjs           # and keep a picture of each screen
//
// It builds the site into out/coach/ with payments on, and builds it again as it should be when it has finished.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium, webkit } from "playwright";
import { fakeStore } from "../keep/fake.mjs";
import { keep, storeOf, who } from "../keep/keep.mjs";
import { FakeStripe } from "./fake-stripe.mjs";
import { follow, leave, pay } from "./pay.mjs";
import { settingsFrom } from "./rules.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const SITE = "https://getregroove.com";
const raw = JSON.parse(await readFile(path.join(ROOT, "site/pay/offers.json"), "utf8"));
const PENCE = { fix: 6000, coach: 1900, "coach-year": 19000 };
const priced = (mode, year = {}) => ({ ...raw, mode, offers: raw.offers.map((o) => ({ ...o, pence: PENCE[o.id], ...(o.every === "year" ? year : {}) })) });
const scratch = await mkdtemp(path.join(tmpdir(), "pay-"));

function build(env) {
  assert.equal(spawnSync(process.execPath, [path.join(ROOT, "site/build.mjs")], { env: { ...process.env, ...env }, stdio: ["ignore", "ignore", "inherit"] }).status, 0);
}
async function buildWith(settings, more = {}) {
  const file = path.join(scratch, "offers.json");
  await writeFile(file, JSON.stringify(settings));
  build({ OFFERS: file, SELLER_NAME: "Test Seller", SELLER_ADDRESS: "1 Example Street, London", SELLER_EMAIL: "hello@example.com", ...more });
}

const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2", ".ico": "image/x-icon", ".png": "image/png" };
const { CHROMIUM, WEBKIT } = process.env;
const browser = await (WEBKIT ? webkit : chromium).launch({ executablePath: WEBKIT || CHROMIUM || undefined });
const shots = process.env.SHOTS;
// An answer that is meant to be "no", or none at all, which Safari's engine has its own words for. There, taking a picture
// also tries to add a style, which the page refuses.
const expected = new RegExp(["status of [45]\\d\\d", "ERR_FAILED", ...(WEBKIT ? ["/api/pay/\\w+ due to access control checks"] : []), ...(shots && WEBKIT ? ["Refused to apply a stylesheet because its hash"] : [])].join("|"));
if (shots) await mkdir(shots, { recursive: true });

/** A pretend Stripe, and any number of phones that can only reach it and the site. */
function world(mode = "live", year = {}) {
  const key = mode === "live" ? "rk_live_pretend" : "rk_test_pretend";
  const fake = new FakeStripe({ key });
  const settings = settingsFrom(priced(mode, year));
  const shop = { fake, buyer: { email: "maya@example.com" }, key, offline: false };
  // The store coaches save their players in, under the names Cloudflare gives it (../keep/keep.mjs).
  const { store } = fakeStore();
  const kind = (get) => ({ idFromName: (name) => name, get });
  const env = () => ({ STRIPE_KEY: shop.key, KEEP_ANYWHERE: "1", KEEP_BOOKS: kind(store.book), KEEP_DOORS: kind(store.door), KEEP_GATE: kind(store.gate) });
  const answer = async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.host === "checkout.stripe.com") {
      const id = url.pathname.split("/").at(-1);
      const { custom_text, cancel_url, mode: what } = fake.sessions.get(id).asked;
      return route.fulfill({ contentType: "text/html; charset=utf-8", body: `<!DOCTYPE html><title>Pretend Stripe</title><link rel="icon" href="data:,"><h1>Pretend Stripe</h1><p>${(custom_text.terms_of_service_acceptance ?? custom_text.submit).message}</p><a id="pay" href="/pretend-pay/${id}">${what === "setup" ? "Save card" : "Pay"}</a> <a id="back" href="${cancel_url}">Back</a>` }).catch(() => {});
    }
    if (url.host === "invoice.stripe.com") {
      if (url.search) fake.payBill(url.pathname);
      return route.fulfill({ contentType: "text/html; charset=utf-8", body: `<!DOCTYPE html><title>Pretend invoice</title><link rel="icon" href="data:,"><h1>${url.search ? "Invoice paid" : "Pretend invoice"}</h1><a id="pay" href="?paid">Pay</a>` });
    }
    assert.equal(url.origin, SITE, `the page asked for something from ${url.origin}`);
    if (/^\/api\/(pay|keep)\//.test(url.pathname)) {
      if (shop.offline) return route.abort();
      const sent = new Request(url, { method: request.method(), headers: request.headers(), body: request.postData() ?? undefined });
      const options = { settings, fetch: fake.fetch, wait: 0, now: () => fake.clock, who };
      // As in ../front-door.mjs.
      const got = url.pathname.startsWith("/api/keep/") ? await keep(sent, () => storeOf(env()), { leaving: (id) => leave(env(), id, options), moving: (from, to) => follow(env(), from, to, options) }) : await pay(sent, env(), options);
      return route.fulfill({ status: got.status, headers: Object.fromEntries(got.headers), body: Buffer.from(await got.arrayBuffer()) });
    }
    const file = path.join(ROOT, "out/coach", url.pathname.replace(/\/$/, "/index.html"));
    const body = await readFile(file).catch(() => null);
    return route.fulfill({ status: body ? 200 : 404, contentType: TYPES[path.extname(file)] ?? "text/plain", body: body ?? "not found" });
  };
  shop.phone = async (size = { width: 390, height: 844 }) => {
    const context = await browser.newContext({ viewport: size, deviceScaleFactor: 2, reducedMotion: "reduce", serviceWorkers: "block" }); // the worker leaves all of this alone (../offline)
    const problems = [];
    await context.route("**/*", answer);
    await context.route("https://checkout.stripe.com/pretend-pay/**", (route) => route.fulfill({ contentType: "text/html", body: `<!DOCTYPE html><title>Paid</title><script>location.replace(${JSON.stringify(fake.payFor(new URL(route.request().url()).pathname.split("/").at(-1), shop.buyer))})</script>` }));
    context.on("page", (p) => {
      p.on("pageerror", (e) => !expected.test(String(e)) && problems.push(String(e))); // Safari's engine tells of a lost request here
      p.on("console", (m) => m.type() === "error" && !expected.test(m.text()) && problems.push(m.text()));
    });
    const page = await context.newPage();
    page.setDefaultTimeout(8000);
    return { page, context, problems };
  };
  return shop;
}

let passed = 0;
async function check(what, run, mode, year) {
  const shop = world(mode, year);
  const p = await shop.phone();
  await run({ ...p, shop });
  assert.deepEqual(p.problems, [], what);
  await p.context.close();
  passed += 1;
  console.log(`ok   ${what}`);
}
const heading = (page, name) => page.getByRole("heading", { name, exact: true }).waitFor();
const press = (page, name) => page.getByRole("button", { name, exact: true }).click();
/** Nothing sideways, nothing too small to tap, and a picture. */
async function look(page, name) {
  const { wide, small } = await page.evaluate(() => ({
    wide: document.documentElement.scrollWidth - document.documentElement.clientWidth,
    small: [...document.querySelectorAll("button:not(.word), a.button, input, summary")].filter((e) => e.offsetParent && e.getBoundingClientRect().height < 44).map((e) => e.outerHTML),
  }));
  assert.equal(wide, 0, `${name} scrolls sideways`);
  assert.deepEqual(small, [], `${name} has something too small to tap`);
  if (shots) await page.screenshot({ path: path.join(shots, `${name}.png`), fullPage: true });
}
const buy = async (page, words) => {
  await page.goto(`${SITE}/pay/${words === "Pay £60" ? "#fix" : ""}`);
  await press(page, words);
  await page.locator("#pay").click();
  await heading(page, "Paid. Thank you.");
};

await buildWith(priced("live"));

await check("a player pays, sees their order, and cancels it for all their money", async ({ page, shop }) => {
  await page.goto(SITE);
  await page.getByRole("link", { name: "Prices" }).click();
  await heading(page, "Prices");
  assert.deepEqual(await page.locator("section.offer:visible h2").allInnerTexts(), ["Regroove for coaches", "Regroove for coaches, a year"]);
  await page.getByText("12 months for the price of 10.").waitFor();
  await look(page, "1-prices");
  await page.evaluate(() => (location.hash = "fix")); // a tap on the link from this same page
  await page.locator("section.offer:visible h2").getByText("Regroove two-week fix").waitFor();
  assert.equal(await page.locator("section.offer").count(), 1);
  await look(page, "1b-link");
  await press(page, "Pay £60");
  await page.locator("#pay").waitFor();
  assert.match(await page.locator("p").innerText(), /I'm 18 or over.*https:\/\/getregroove\.com\/terms\//);
  await page.locator("#pay").click();
  await heading(page, "Paid. Thank you.");
  assert.equal(page.url(), `${SITE}/order/`); // the order's key isn't left in the address
  await look(page, "2-paid");
  await press(page, "Cancel and get a refund");
  await page.getByText("Cancel this order and get £60 back?").waitFor();
  await look(page, "3-sure");
  await press(page, "Keep my order");
  assert.equal(shop.fake.asked.includes("POST refunds"), false);
  await press(page, "Cancel and get a refund");
  await press(page, "Yes, cancel it");
  await heading(page, "Cancelled");
  await look(page, "4-cancelled");
  assert.equal([...shop.fake.intents.values()][0].latest_charge.refunds.data[0].amount, 6000);
  await page.reload();
  await heading(page, "Refunded");
});

await check("after 14 days there is no cancel button, and the money-back promise is still there", async ({ page, shop }) => {
  await buy(page, "Pay £60");
  shop.fake.later(15);
  await page.reload();
  await heading(page, "Your order");
  assert.equal(await page.getByRole("button", { name: "Cancel and get a refund" }).count(), 0);
  assert.match(await page.getByRole("link", { name: "Email us" }).getAttribute("href"), /^mailto:hello@example\.com\?subject=Order%20RG-/);
  assert.equal(await page.getByRole("link", { name: "terms", exact: true }).getAttribute("href"), "../terms/");
  assert.equal(await page.getByText("We'll email you within a day").count(), 0);
  await look(page, "5-after-14-days");
});

await check("a page left open past the last day is told it's too late, and nothing changes", async ({ page, shop }) => {
  await buy(page, "Pay £60");
  shop.fake.later(15);
  await press(page, "Cancel and get a refund");
  await press(page, "Yes, cancel it");
  await page.getByText("It's too late to do that here.").waitFor();
  assert.equal(shop.fake.asked.includes("POST refunds"), false);
});

await check("a coach pays monthly, stops, changes their mind, and stops again", async ({ page, shop }) => {
  await buy(page, "Pay £19 a month");
  await look(page, "6-coach-paid");
  await press(page, "Stop paying");
  await look(page, "7-coach-sure");
  await press(page, "Yes, stop");
  await heading(page, "Stopped");
  await look(page, "8-coach-stopped");
  await press(page, "Keep paying after all");
  await heading(page, "You're all set");
  await press(page, "Stop paying");
  await press(page, "Yes, stop");
  await heading(page, "Stopped");
  shop.fake.later(31);
  await page.reload();
  await heading(page, "This has ended");
});

await check("a payment that fails says so, and a new card pays it", async ({ page, shop }) => {
  await buy(page, "Pay £19 a month");
  shop.fake.cardFails();
  await page.reload();
  await heading(page, "Your last payment didn't go through");
  assert.equal(await page.getByRole("link", { name: "Receipt" }).count(), 0);
  await look(page, "9-card-failed");
  shop.fake.refuses = true;
  await press(page, "Pay with a new card");
  await page.locator("#pay").waitFor();
  assert.match(await page.locator("p").innerText(), /we charge it £19/);
  await page.locator("#pay").click();
  await page.getByText("The card was turned down").waitFor();
  assert.equal(page.url(), `${SITE}/order/`);
  await look(page, "9b-card-refused");
  shop.fake.refuses = false;
  await press(page, "Pay with a new card");
  await page.locator("#pay").click();
  await page.getByText("We'll use your new card from now on.").waitFor();
  await look(page, "9c-new-card");
  await page.reload();
  await heading(page, "You're all set");
});

await check("a coach moves from monthly to yearly, and sees what it costs first", async ({ page, shop }) => {
  await buy(page, "Pay £19 a month");
  shop.fake.later(15);
  await page.reload();
  await press(page, "Pay yearly instead");
  await page.getByText("Pay £180.50 today? That's £190 for a year, less £9.50 for what's left of the month you've paid for.").waitFor();
  await look(page, "21-yearly-sure");
  await press(page, "Keep paying monthly");
  assert.equal(shop.fake.bills.size, 1);
  await press(page, "Pay yearly instead");
  await press(page, "Pay £180.50");
  await heading(page, "You pay yearly now");
  await look(page, "22-yearly");
  assert.equal(shop.fake.bills.size, 2);
  await page.reload();
  await heading(page, "You're all set");
  assert.equal(await page.getByRole("button", { name: "Pay yearly instead" }).count(), 0);
  await page.goto(`${SITE}/pay/`);
  await press(page, "Pay £19 a month");
  await page.getByText("You already pay for this.").waitFor();
});

await check("a bank that wants to check: they finish on Stripe's page, or stay monthly", async ({ page, context, shop }) => {
  await buy(page, "Pay £19 a month");
  shop.fake.checks = true;
  await press(page, "Pay yearly instead");
  await press(page, "Pay £171");
  await heading(page, "One more step");
  await look(page, "23-one-more-step");
  await press(page, "Stay monthly");
  await heading(page, "You're all set");
  await press(page, "Pay yearly instead");
  await press(page, "Pay £171");
  await heading(page, "One more step");
  const [invoice] = await Promise.all([context.waitForEvent("page"), page.getByRole("link", { name: "Pay £171" }).click()]);
  await invoice.locator("#pay").click();
  await heading(invoice, "Invoice paid");
  await invoice.close();
  await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange"))); // coming back to this tab
  await heading(page, "You pay yearly now");
});

await check("a year paid at once, with its money back inside 30 days", async ({ page, shop }) => {
  await buy(page, "Pay £190 a year");
  await look(page, "24-year-paid");
  await press(page, "Stop and get a refund");
  await page.getByText("Stop now and get £190 back?").waitFor();
  await press(page, "Yes, stop and refund me");
  await heading(page, "Cancelled");
  await page.getByText("Your players stay where they are.").waitFor();
  await look(page, "25-year-refunded");
  assert.equal([...shop.fake.subs.values()][0].status, "canceled");
  await page.reload();
  await heading(page, "Refunded");
}, "live", { refundDays: 30 });

await check("a coach who already pays on this phone can't pay a second time, by the month or by the year", async ({ page, shop }) => {
  await buy(page, "Pay £19 a month");
  await page.goto(`${SITE}/pay/`);
  await press(page, "Pay £190 a year");
  await page.getByText("You already pay for this.").waitFor();
  await look(page, "18-already");
  assert.equal(shop.fake.sessions.size, 1);
  await page.getByRole("link", { name: "See your order" }).click();
  await heading(page, "You're all set");
});

await check("a coach is told the price at the fourth player, not before, and not once they pay", async ({ page, shop }) => {
  const [like] = JSON.parse(JSON.parse(await readFile(path.join(ROOT, "tests/journeys/old-links.json"), "utf8")).saved["ghost.coach.plans.v1"]).plans;
  const one = (player, more = {}) => ({ ...like, id: `check${player.toLowerCase()}`, player, team: undefined, sample: undefined, ...more });
  const list = [one("Ana"), one("Ben"), one("Cat"), one("Dev", { team: { id: "checkteam1", name: "Firsts" } }), one("Eve", { sample: true })];
  const see = async (plans) => {
    await page.goto(SITE);
    await page.evaluate((plans) => localStorage.setItem("ghost.coach.plans.v1", JSON.stringify({ coach: "Sam", plans, open: null })), plans);
    await page.goto(`${SITE}/coach/#/players`);
    await page.getByText("Ana", { exact: true }).waitFor();
    await page.waitForTimeout(300);
  };
  const note = page.getByText("it's £19 a month or £190 a year");
  await see(list);
  assert.equal(await note.count(), 0); // a team's players and the made-up one don't count
  await see([...list, one("Fay")]);
  await page.getByText("You have 4 players outside your teams. The first 3 are free. For as many as you like, it's £19 a month or £190 a year.").waitFor();
  await look(page, "26-fourth-player");
  await press(page, "Not now");
  await see([...list, one("Fay")]);
  assert.equal(await note.count(), 0);
  await see([...list, one("Fay"), one("Gus")]);
  await note.waitFor();
  assert.equal(await page.getByText("Fay", { exact: true }).count(), 1); // nothing is hidden
  await page.getByRole("link", { name: "See the prices" }).click();
  await heading(page, "Prices");
  await press(page, "Pay £19 a month");
  await page.locator("#pay").click();
  await heading(page, "Paid. Thank you.");
  await see([...list, one("Fay"), one("Gus")]);
  assert.equal(await note.count(), 0);
  assert.ok(await page.evaluate(() => Number(localStorage.getItem("regroove.paid.v1")) > Date.now())); // Stripe was asked, and said yes
  shop.offline = true; // and with no signal, nobody who has paid is asked
  await page.evaluate(() => localStorage.removeItem("regroove.paid.v1"));
  await see([...list, one("Fay"), one("Gus")]);
  assert.equal(await note.count(), 0);
});

await check("a refund that never arrived says so, and how to put it right", async ({ page, shop }) => {
  await buy(page, "Pay £60");
  await press(page, "Cancel and get a refund");
  await press(page, "Yes, cancel it");
  await heading(page, "Cancelled");
  [...shop.fake.intents.values()][0].latest_charge.refunds.data[0].status = "failed";
  await page.reload();
  await heading(page, "Your refund didn't arrive");
  await look(page, "19-refund-stuck");
});

await check("the order number and email open it on another phone, and a wrong email doesn't", async ({ page, shop }) => {
  await buy(page, "Pay £60");
  const number = await page.locator("dd").first().innerText();
  const other = await shop.phone();
  await other.page.goto(`${SITE}/order/`);
  await heading(other.page, "Find your order");
  await look(other.page, "10-find");
  await other.page.getByLabel("Order number").fill(number.toLowerCase().replaceAll("-", " "));
  await other.page.getByLabel("The email you paid with").fill("someone@example.com");
  await press(other.page, "Find it");
  await other.page.getByText("We couldn't find an order").waitFor();
  await look(other.page, "11-not-found");
  await other.page.getByLabel("The email you paid with").fill("Maya@example.com");
  await press(other.page, "Find it");
  await heading(other.page, "Your order");
  await press(other.page, "Forget it on this phone");
  await heading(other.page, "Find your order");
  await other.page.reload();
  await heading(other.page, "Find your order");
  assert.deepEqual(other.problems, []);
});

await check("two orders on one phone, and one left half way isn't an order", async ({ page }) => {
  await buy(page, "Pay £60");
  await buy(page, "Pay £19 a month");
  await heading(page, "Your order");
  assert.equal(await page.locator("section.one").count(), 2);
  await look(page, "12-two-orders");
  await page.goto(`${SITE}/pay/#fix`);
  await press(page, "Pay £60");
  await page.locator("#back").click();
  await heading(page, "Prices");
  assert.equal(await page.getByRole("button", { name: "Pay £60" }).isEnabled(), true);
});

await check("Stripe not answering is said plainly, and the order comes back when it does", async ({ page, shop }) => {
  await buy(page, "Pay £60");
  shop.offline = true;
  await press(page, "Cancel and get a refund");
  await press(page, "Yes, cancel it");
  await page.getByText("We couldn't check whether that went through.").waitFor();
  assert.match(await page.locator(".said a").getAttribute("href"), /^mailto:hello@example\.com/);
  await look(page, "20-lost");
  assert.equal(await page.locator("button:disabled").count(), 0);
  await page.reload();
  await heading(page, "We can't look that up right now");
  await look(page, "13-down");
  await page.goto(`${SITE}/pay/#fix`);
  await press(page, "Pay £60");
  await page.getByText("We couldn't reach Stripe. Nothing has been charged.").waitFor();
  shop.offline = false;
  await page.goto(`${SITE}/order/`);
  await heading(page, "Your order");
});

await check("an old price isn't charged, and a page with no Stripe key sells nothing", async ({ page, shop }) => {
  await page.goto(`${SITE}/pay/#fix`);
  await page.locator("[data-offer=fix]").evaluate((b) => (b.dataset.pence = "4000"));
  await press(page, "Pay £60");
  await page.getByText("The price has changed").waitFor();
  shop.key = "";
  await page.goto(SITE);
  await page.goto(`${SITE}/pay/`);
  await press(page, "Pay £19 a month");
  await page.getByText("This isn't on sale at the moment.").waitFor();
  assert.equal(shop.fake.sessions.size, 0);
});

await check("the terms and the privacy notice say how to cancel here", async ({ page }) => {
  for (const [at, words] of [["terms", "Cancel and get a refund"], ["coach-terms", "Stopping never locks or deletes your players"], ["privacy", "If you pay on this site"]]) {
    await page.goto(`${SITE}/${at}/`);
    await page.getByText(words).first().waitFor();
    assert.doesNotMatch(await page.locator("main").innerText(), /\[(no )?\w+\]|[{}]/);
  }
});

{
  const shop = world();
  const wide = await shop.phone({ width: 1280, height: 900 });
  await wide.page.goto(`${SITE}/pay/`);
  await look(wide.page, "14-prices-wide");
  await wide.page.goto(SITE);
  await wide.page.goto(`${SITE}/pay/#fix`);
  await look(wide.page, "14b-link-wide");
  const small = await shop.phone({ width: 320, height: 640 });
  await small.page.goto(`${SITE}/pay/`);
  await look(small.page, "15-prices-small");
  await buy(small.page, "Pay £19 a month");
  await look(small.page, "16-paid-small");
}

// Signing in needs a passkey, and only Chromium can be given a pretend one.
if (!process.env.WEBKIT) await buildWith(priced("live"), { SAVING: "on" });
const signedIn = process.env.WEBKIT ? async () => {} : check;

/** A coach with a player, who saves them with us. Gives back their spare key, a link. */
async function saves(page) {
  await page.goto(SITE);
  await page.evaluate(() => localStorage.setItem("ghost.coach.plans.v1", JSON.stringify({ coach: "Sam", open: null, plans: [{ id: "player01", made: Date.now(), coach: "Sam", player: "Theo", hand: "right", aim: { on: "words", shot: "Serve", target: "In the back third" }, fix: null, cue: "Reach up", drill: "", gap: 2, other: "", counts: [] }] })));
  const holder = await page.context().newCDPSession(page);
  await holder.send("WebAuthn.enable");
  await holder.send("WebAuthn.addVirtualAuthenticator", { options: { protocol: "ctap2", ctap2Version: "ctap2_1", transport: "internal", hasResidentKey: true, hasUserVerification: true, isUserVerified: true, hasPrf: true, automaticPresenceSimulation: true } });
  await page.goto(`${SITE}/#/account`);
  await page.reload();
  await press(page, "Save my players");
  await press(page, "Make a spare key");
  const spare = (await page.locator("main p", { hasText: "#key=" }).last().textContent()).trim();
  await press(page, "Copy");
  await press(page, "I've kept it");
  await page.getByText("All saved.").first().waitFor();
  return spare;
}
const accountOf = (shop) => [...shop.fake.subs.values()].map((s) => s.metadata.account);

await signedIn("a signed-in coach's payment is on every phone they sign in on, and can't be made twice", async ({ page, context, shop }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  const spare = await saves(page);
  await buy(page, "Pay £19 a month");
  assert.match(accountOf(shop).join(), /^[0-9a-f]{32}$/);
  await page.getByText("This is on your account").waitFor();
  await look(page, "21-on-the-account");
  const other = await shop.phone();
  await other.page.goto(`${SITE}/order/`);
  await heading(other.page, "Find your order");
  await other.page.goto(spare);
  await other.page.getByRole("button", { name: /open|sign in/i }).first().click();
  await other.page.getByText("Theo").first().waitFor();
  await other.page.goto(`${SITE}/order/`);
  await heading(other.page, "You're all set");
  assert.equal(await other.page.getByRole("button", { name: "Forget it on this phone" }).count(), 0);
  assert.equal(await other.page.evaluate(() => localStorage.getItem("regroove.orders.v1")), null);
  await look(other.page, "22-other-phone");
  await other.page.goto(`${SITE}/pay/`);
  await press(other.page, "Pay £19 a month");
  await other.page.getByText("You already pay for this.").waitFor();
  assert.equal(shop.fake.sessions.size, 1);
  assert.deepEqual(other.problems, []);
});

await signedIn("a coach who paid first, and signed in later, puts the payment on their account", async ({ page, context, shop }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await buy(page, "Pay £19 a month");
  assert.equal(await page.getByRole("button", { name: "Add it to my account" }).count(), 0);
  await saves(page);
  await page.goto(`${SITE}/order/`);
  await look(page, "23-not-on-the-account");
  await press(page, "Add it to my account");
  await page.getByText("This is on your account").waitFor();
  assert.match(accountOf(shop).join(), /^[0-9a-f]{32}$/);
  await page.reload();
  await page.getByText("This is on your account").waitFor();
  assert.equal(await page.getByRole("button", { name: "Add it to my account" }).count(), 0);
});

await signedIn("a coach who pays and shuts a lost phone out still pays, and only their own phone knows it", async ({ page, context, shop }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  const spare = await saves(page);
  const lost = await shop.phone();
  await lost.page.goto(spare);
  await lost.page.getByRole("button", { name: /open|sign in/i }).first().click();
  await lost.page.getByText("Theo").first().waitFor();
  await buy(page, "Pay £19 a month");
  const [before] = accountOf(shop);
  shop.fake.down = 4; // Stripe doesn't answer at first, so nobody is shut out yet, and it carries on by itself
  await page.goto(`${SITE}/#/account`);
  await page.reload();
  await page.getByText("Lost a phone, or a link got out?").click();
  await press(page, "Shut out all the others");
  await press(page, "Tap again to shut them out");
  await page.getByText("Your other devices are being shut out.").waitFor();
  assert.deepEqual(accountOf(shop), [before]);
  shop.fake.down = 0;
  await page.reload();
  await page.getByText("All saved.").first().waitFor();
  await page.getByText("being shut out").waitFor({ state: "detached" });
  const [after] = accountOf(shop);
  assert.match(after, /^[0-9a-f]{32}$/);
  assert.notEqual(after, before);
  await page.evaluate(() => localStorage.removeItem("regroove.orders.v1")); // so only the account can know
  await page.goto(`${SITE}/order/`);
  await page.getByText("This is on your account").waitFor();
  await lost.page.goto(`${SITE}/order/`);
  await heading(lost.page, "Find your order");
  assert.deepEqual(lost.problems, []);
});

await signedIn("a coach who pays isn't asked for money on another phone they sign in on", async ({ page, context, shop }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  const spare = await saves(page);
  const five = async (on) => {
    await on.evaluate(() => {
      const all = JSON.parse(localStorage.getItem("ghost.coach.plans.v1"));
      const [one] = all.plans;
      localStorage.setItem("ghost.coach.plans.v1", JSON.stringify({ ...all, plans: [one, ...["Ana", "Ben", "Cat", "Dev"].map((player, i) => ({ ...one, id: `another${i}`, player }))] }));
    });
    await on.goto(`${SITE}/#/players`);
    await on.reload();
    await on.getByText("Dev", { exact: true }).waitFor();
  };
  await five(page);
  await page.getByRole("link", { name: "See the prices" }).waitFor();
  await buy(page, "Pay £19 a month");
  const other = await shop.phone();
  await other.page.goto(spare);
  await other.page.getByRole("button", { name: /open|sign in/i }).first().click();
  await other.page.getByText("Theo").first().waitFor();
  await five(other.page);
  assert.equal(await other.page.evaluate(() => localStorage.getItem("regroove.orders.v1")), null); // only the account can know
  await other.page.waitForFunction(() => localStorage.getItem("regroove.paid.v1"));
  assert.equal(await other.page.getByRole("link", { name: "See the prices" }).count(), 0);
  assert.deepEqual(other.problems, []);
});

await signedIn("deleting everything saved stops the payment first, and deletes nothing if Stripe doesn't answer", async ({ page, context, shop }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await saves(page);
  await buy(page, "Pay £19 a month");
  const [sub] = shop.fake.subs.values();
  const deleteAll = async (down = 0) => {
    await page.goto(`${SITE}/#/account`);
    await page.reload();
    await page.locator("summary").last().click();
    await page.getByText("Your payment stops too").waitFor();
    shop.fake.down = down;
    await press(page, "Delete everything saved");
    await press(page, "Tap again to delete it all");
  };
  await deleteAll(4);
  await page.locator("[role=alert]").first().waitFor();
  assert.equal(sub.cancel_at_period_end, false);
  await page.goto(`${SITE}/order/`);
  await page.getByText("This is on your account").waitFor(); // still signed in, and still paying
  await deleteAll();
  await page.getByText("On every phone you use.").waitFor();
  assert.equal(sub.cancel_at_period_end, true);
  await page.goto(`${SITE}/order/`);
  await heading(page, "Stopped");
  assert.equal(await page.getByText("on your account").count(), 0);
});

await buildWith(priced("test"));
await check("in test mode there is a yellow band, a list of what is missing, and no link to it", async ({ page, shop }) => {
  await page.goto(SITE);
  await page.locator(".foot").waitFor();
  assert.equal(await page.getByRole("link", { name: "Prices" }).count(), 0);
  shop.fake.termsSet = false;
  await page.goto(`${SITE}/pay/`);
  await page.getByText("Still to do: it can't start a payment").waitFor();
  assert.equal(await page.locator('meta[name="robots"]').getAttribute("content"), "noindex");
  await look(page, "17-test-band");
  shop.fake.termsSet = true;
  await page.reload();
  await page.getByText("Stripe is set up. Try a payment.").waitFor();
  await buy(page, "Pay £60");
  await page.getByText("No money moves here.").waitFor();
}, "test");

await check("while testing, no coach is asked for money", async ({ page }) => {
  const saved = JSON.parse(await readFile(path.join(ROOT, "tests/journeys/old-links.json"), "utf8")).saved["ghost.coach.plans.v1"];
  await page.goto(SITE);
  await page.evaluate((saved) => {
    const all = JSON.parse(saved);
    localStorage.setItem("ghost.coach.plans.v1", JSON.stringify({ ...all, plans: ["Ana", "Ben", "Cat", "Dev", "Eve"].map((player) => ({ ...all.plans[0], id: `check${player.toLowerCase()}`, player })) }));
  }, saved);
  await page.goto(`${SITE}/coach/#/players`);
  await page.getByText("Eve", { exact: true }).waitFor();
  await page.waitForTimeout(300);
  assert.equal(await page.getByRole("link", { name: "See the prices" }).count(), 0);
}, "test");

await browser.close();
await rm(scratch, { recursive: true });
build({});
console.log(`${passed} checks passed`);
