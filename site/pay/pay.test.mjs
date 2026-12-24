// Payments against a pretend Stripe (fake-stripe.mjs). No money, no network:
//
//   node --test site/pay/pay.test.mjs
//
// With STRIPE_MOCK set, every call is also shown to Stripe's own test server, which checks its names and types.

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { FakeStripe } from "./fake-stripe.mjs";
import { follow, leave, pay } from "./pay.mjs";
import { lastMoment, onSale, orderNumber, pounds, readOrder, saving, settingsFrom } from "./rules.mjs";

const raw = JSON.parse(await readFile(new URL("./offers.json", import.meta.url), "utf8"));
const PENCE = { fix: 4000, coach: 1900, "coach-year": 19000 }; // made-up prices, for the test
const priced = (mode = "test", change = {}) => settingsFrom({ ...raw, mode, offers: raw.offers.map((o) => ({ ...o, pence: PENCE[o.id], ...change[o.id] })) });
const NOW = Date.UTC(2027, 0, 11, 15, 0);

/** A site with a pretend Stripe behind it, and one buyer's browser in front. */
function shop({ mode = "test", key = "rk_test_pretend", me = null, settings = priced(mode) } = {}) {
  const fake = new FakeStripe({ key, at: NOW });
  const at = { me };
  const options = { settings, fetch: fake.fetch, wait: 0, now: () => fake.clock, who: async () => at.me };
  const env = { STRIPE_KEY: key };
  const send = async (request) => {
    const got = await pay(request, env, options);
    return got && { status: got.status, headers: got.headers, ...(await got.json()) };
  };
  const post = (what, body, headers = {}) => send(new Request(`https://getregroove.com/api/pay/${what}`, { method: "POST", headers: { "content-type": "application/json", "sec-fetch-site": "same-origin", ...headers }, body: typeof body === "string" ? body : JSON.stringify(body) }));
  const get = (what) => send(new Request(`https://getregroove.com/api/pay/${what}`));
  /** Buys it all the way through, and answers the key the browser is left with. */
  const buy = async (offer, buyer) => {
    const { url, ok, why } = await post("start", { offer, pence: settings.offers.find((o) => o.id === offer).pence });
    assert.ok(ok, why);
    const back = new URL(fake.payFor(url.split("/").at(-1), buyer));
    assert.equal(back.origin + back.pathname, "https://getregroove.com/order/");
    return back.searchParams.get("paid");
  };
  return { fake, post, get, buy, env, options, at };
}

test("switched off, as it is in the repository, it answers nothing at all", async () => {
  assert.equal(raw.mode, "off");
  assert.deepEqual(onSale(settingsFrom(raw)), []);
  for (const what of ["start", "look", "ready", "plan"]) assert.equal(await pay(new Request(`https://getregroove.com/api/pay/${what}`, { method: "POST", body: "{}" }), { STRIPE_KEY: "rk_live_x" }), null);
});

test("a mistake in the settings stops the build", () => {
  const change = (o) => ({ mode: "test", offers: [{ ...raw.offers.find((x) => x.id === "fix"), ...o }] });
  for (const [bad, why] of [[{ pence: 40 }, /£40 is 4000/], [{ pence: 39.5 }, /whole pence/], [{ every: "month" }, /a player pays once/], [{ refundDays: 7 }, /at least 14 days/], [{ terms: "none" }, /terms/], [{ includes: "x" }, /list/], [{ id: "A B" }, /short id/], [{ link: "yes" }, /pay\/#fix/]]) assert.throws(() => settingsFrom(change(bad)), why);
  assert.throws(() => settingsFrom({ mode: "on", offers: [] }), /"off", "test" or "live"/);
  assert.throws(() => settingsFrom({ ...raw, freePlayers: "3" }), /freePlayers/);
  assert.equal(onSale(priced()).length, 3);
  assert.deepEqual([4000, 1950, 200000].map(pounds), ["£40", "£19.50", "£2,000"]);
});

test("what a year saves is worked out from the two prices, and never claimed when it isn't true", () => {
  const says = (month, year) => saving({ for: "coach", every: "year", pence: year }, [{ for: "coach", every: "month", pence: month }]);
  assert.equal(says(1500, 15000), "12 months for the price of 10");
  assert.equal(says(1500, 14900), "£31 less than 12 months paid one by one");
  assert.deepEqual([says(1500, 18000), says(1500, 20000), says(null, 15000)], ["", "", ""]);
  assert.equal(saving({ for: "coach", every: "month", pence: 1500 }, []), "");
});

test("an order number survives being read out and typed", () => {
  for (let i = 0; i < 200; i += 1) {
    const number = orderNumber();
    assert.equal(readOrder(` ${number.toLowerCase().replaceAll("-", " ")} `), number);
  }
  assert.equal(readOrder(" rg-o1l2-abcd "), "RG-0112-ABCD");
  for (const bad of ["", "RG-123", "RG-1234-567U", 'RG-1234"OR"', null]) assert.equal(readOrder(bad), null);
  assert.equal(new Set(Array.from({ length: 5000 }, () => orderNumber())).size, 5000);
});

test("the 14 days end at midnight in London, in winter and in summer", () => {
  const ends = (paid) => new Date(lastMoment(Date.parse(paid), 14) + 1).toISOString();
  assert.equal(ends("2027-01-11T15:00:00Z"), "2027-01-26T00:00:00.000Z");
  assert.equal(ends("2027-01-11T23:59:00Z"), "2027-01-26T00:00:00.000Z");
  assert.equal(ends("2027-07-01T22:30:00Z"), "2027-07-15T23:00:00.000Z"); // 23:30 on the 1st in London
  assert.equal(ends("2027-07-01T23:30:00Z"), "2027-07-16T23:00:00.000Z"); // 00:30 on the 2nd
  assert.equal(ends("2027-03-13T12:00:00Z"), "2027-03-28T00:00:00.000Z"); // the clocks go forward an hour after this midnight
  assert.equal(ends("2027-03-14T12:00:00Z"), "2027-03-28T23:00:00.000Z");
  assert.equal(ends("2027-10-16T12:00:00Z"), "2027-10-30T23:00:00.000Z"); // the clocks go back two hours after this one
});

test("a player buys a fix, sees the order, cancels it and gets everything back", async () => {
  const { fake, post, buy } = shop();
  const key = await buy("fix");
  const order = await post("look", { key });
  assert.equal(order.state, "paid");
  assert.equal(order.pence, 4000);
  assert.equal(order.test, true);
  assert.equal(order.open, true);
  assert.equal(new Date(order.until + 1).toISOString(), "2027-01-26T00:00:00.000Z");
  assert.match(order.number, /^RG-/);
  const asked = [...fake.sessions.values()][0].asked;
  assert.equal(asked.line_items[0].price_data.unit_amount, "4000");
  assert.equal(asked.consent_collection.terms_of_service, "required");
  assert.match(asked.custom_text.terms_of_service_acceptance.message, /18 or over.*https:\/\/getregroove\.com\/terms\//);
  assert.match(asked.payment_intent_data.description, new RegExp(`${order.number}.*getregroove\\.com/order`));
  fake.later(14);
  const after = await post("cancel", { key });
  assert.equal(after.state, "refunded");
  assert.deepEqual([after.back, after.backAt], [4000, fake.clock]);
  assert.equal((await post("cancel", { key })).state, "refunded"); // pressing it twice changes nothing
  assert.equal(fake.asked.filter((a) => a === "POST refunds").length, 1);
});

test("after 14 days the button is gone, and the server says no by itself", async () => {
  const { fake, post, buy } = shop();
  const key = await buy("fix");
  assert.match((await post("look", { key })).offer.next, /email you within a day/);
  fake.later(15);
  const late = await post("look", { key });
  assert.deepEqual([late.open, late.offer.next], [false, ""]);
  assert.deepEqual([(await post("cancel", { key })).why, fake.asked.includes("POST refunds")], ["late", false]);
});

test("two presses at once refund once, and a payment Stripe won't refund says why", async () => {
  const one = shop();
  const key = await one.buy("fix");
  assert.deepEqual((await Promise.all([one.post("cancel", { key }), one.post("cancel", { key })])).map((a) => a.state), ["refunded", "refunded"]);
  for (const [code, why] of [["charge_disputed", "bank"], ["refund_disputed_payment", "bank"], ["charge_not_refundable", "byhand"]]) {
    const two = shop();
    const other = await two.buy("fix");
    [...two.fake.intents.values()][0].latest_charge.refused = code;
    assert.equal((await two.post("cancel", { key: other })).why, why);
    assert.equal((await two.post("look", { key: other })).state, "paid");
  }
});

test("a refund the bank turns down days later isn't called a refund", async () => {
  const { fake, post, buy } = shop();
  const key = await buy("fix");
  await post("cancel", { key });
  const { refunds } = [...fake.intents.values()][0].latest_charge;
  refunds.data[0].status = "pending";
  assert.equal((await post("look", { key })).state, "refunded");
  refunds.data[0].status = "failed";
  const got = await post("look", { key });
  assert.deepEqual([got.state, got.back, got.open], ["stuck", 0, false]);
  assert.equal((await post("cancel", { key })).state, "stuck"); // sending it to the same closed card again wouldn't help
  assert.equal(fake.asked.filter((a) => a === "POST refunds").length, 1);
  refunds.data.push({ status: "succeeded", amount: 4000, created: fake.seconds() }); // put right by hand in Stripe
  assert.equal((await post("look", { key })).state, "refunded");
  refunds.data = [{ status: "succeeded", amount: 1000, created: fake.seconds() }]; // part of it sent back by hand
  assert.deepEqual([(await post("look", { key })).state, (await post("look", { key })).back], ["paid", 1000]);
});

test("a coach pays monthly, stops, keeps the month, and can change their mind until it ends", async () => {
  const { fake, post, buy } = shop();
  const key = await buy("coach");
  const first = await post("look", { key });
  assert.deepEqual([first.state, first.pence, first.offer.every], ["active", 1900, "month"]);
  fake.later(31);
  assert.ok((await post("look", { key })).until > first.until);
  const stopped = await post("cancel", { key });
  assert.equal(stopped.state, "ending");
  assert.equal((await post("resume", { key })).state, "active");
  assert.equal((await post("resume", { key })).why, "late");
  await post("cancel", { key });
  fake.later(31);
  assert.equal((await post("look", { key })).state, "ended");
  assert.equal((await post("cancel", { key })).state, "ended");
  assert.equal(fake.asked.includes("POST refunds"), false);
});

test("a coach pays for a year, and stopping keeps the year", async () => {
  const { fake, post, buy } = shop();
  const key = await buy("coach-year");
  const first = await post("look", { key });
  assert.deepEqual([first.state, first.pence, first.offer.every, first.offer.name, first.yearly, first.allBack], ["active", 19000, "year", "Regroove for coaches, a year", undefined, undefined]);
  assert.equal(first.until, NOW + 365 * 86_400_000);
  assert.equal((await post("year", { key })).why, "none");
  assert.equal((await post("back", { key })).why, "late"); // nothing is promised back unless the offer says so
  fake.later(40);
  assert.deepEqual([(await post("cancel", { key })).state, (await post("look", { key })).until], ["ending", first.until]);
  fake.later(330);
  assert.equal((await post("look", { key })).state, "ended");
  assert.equal(fake.asked.includes("POST refunds"), false);
});

test("monthly to yearly: they see the amount first, pay that and no more, and it's one payment, not two", async () => {
  const { fake, post, buy } = shop();
  const key = await buy("coach");
  fake.later(15); // half the month is left
  assert.equal((await post("look", { key })).yearly, 19000);
  const { at, price, pence } = await post("year", { key });
  assert.deepEqual([price, pence], [19000, 18050]);
  assert.equal(fake.subs.values().next().value.items.data[0].price.recurring.interval, "month"); // looking changes nothing
  assert.equal((await post("change", { key, at, pence: 100 })).why, "changed");
  assert.equal((await post("change", { key, at: at - 86_400, pence })).why, "changed"); // an old page, or somebody reaching for a bigger credit
  assert.equal((await post("change", { key, pence })).why, "changed");
  fake.later(0.005); // seven minutes reading it: still the amount they saw
  const now = await post("change", { key, at, pence });
  assert.deepEqual([now.state, now.pence, now.offer.every, now.offer.id, now.waiting, now.yearly], ["active", 19000, "year", "coach-year", undefined, undefined]);
  assert.equal(now.until, fake.seconds() * 1000 + 365 * 86_400_000);
  assert.equal(now.number, (await post("look", { key })).number);
  const bills = [...fake.bills.values()];
  assert.deepEqual([bills.map((b) => b.amount_paid), bills[1].custom_fields[0].value], [[1900, 18050], now.number]);
  assert.equal((await post("change", { key, at, pence })).state, "active"); // pressed twice: once
  assert.deepEqual([fake.bills.size, fake.subs.size, fake.prices.size], [2, 1, 1]);
});

test("the yearly price is made once at Stripe, and again only if it changes", async () => {
  const { fake, post, buy, options } = shop();
  const [a, b] = [await buy("coach"), await buy("coach")];
  for (const key of [a, b, a]) await post("year", { key });
  assert.deepEqual([...fake.prices.values()].map((p) => [p.unit_amount, p.lookup_key]), [[19000, "regroove-coach-year-19000"]]);
  options.settings = priced("test", { "coach-year": { pence: 20000 } });
  assert.equal((await post("year", { key: a })).price, 20000);
  assert.equal(fake.prices.size, 2);
});

test("a bank that wants to check, or says no: still monthly, with a page to finish on, and a way back", async () => {
  const { fake, post, buy } = shop();
  const key = await buy("coach");
  const move = async () => {
    const { at, pence } = await post("year", { key });
    return post("change", { key, at, pence });
  };
  fake.checks = true;
  const waits = await move();
  assert.deepEqual([waits.state, waits.offer.every, waits.pence, waits.waiting.pence, waits.receipt, waits.yearly], ["active", "month", 1900, 17100, null, undefined]);
  assert.match(waits.waiting.url, /^https:\/\/invoice\.stripe\.com\//);
  assert.deepEqual([(await post("stay", { key })).waiting, (await post("look", { key })).yearly], [undefined, 19000]);
  assert.deepEqual([...fake.bills.values()].map((b) => b.status), ["paid", "void"]);
  const again = await move();
  fake.payBill(again.waiting.url);
  const done = await post("look", { key });
  assert.deepEqual([done.state, done.offer.every, done.waiting], ["active", "year", undefined]);
  assert.equal((await post("stay", { key })).offer.every, "year"); // too late to call it off, and nothing is torn up
});

test("stopping, or closing the account, while the year isn't paid tears that bill up first", async () => {
  const { fake, post, buy, env, options, at: here } = shop();
  fake.checks = true;
  for (const how of ["cancel", "leave"]) {
    here.me = { id: `coach-${how}-0001` };
    const key = await buy("coach");
    const { at, pence } = await post("year", { key });
    assert.ok((await post("change", { key, at, pence })).waiting);
    if (how === "cancel") await post("cancel", { key });
    else assert.deepEqual(await leave(env, here.me.id, options), { ok: true });
    const now = await post("look", { key });
    assert.deepEqual([now.state, now.waiting, [...fake.bills.values()].at(-1).status], ["ending", undefined, "void"]);
  }
});

test("an amount that can't be right is never shown or charged", async () => {
  const { fake, post, buy } = shop();
  const key = await buy("coach");
  for (const wrong of [38000, 100]) {
    fake.owed = () => wrong;
    assert.equal((await post("year", { key })).why, "down");
  }
  assert.equal(fake.bills.size, 1);
});

test("no yearly price, a failed card or a payment that is stopping: nothing to move to", async () => {
  const none = shop({ settings: priced("test", { "coach-year": { pence: null } }) });
  const one = await none.buy("coach");
  assert.deepEqual([(await none.post("look", { key: one })).yearly, (await none.post("year", { key: one })).why], [undefined, "none"]);
  const { fake, post, buy } = shop();
  const key = await buy("coach");
  await post("cancel", { key });
  assert.equal((await post("year", { key })).why, "none");
  await post("resume", { key });
  fake.cardFails();
  assert.equal((await post("year", { key })).why, "none");
  assert.equal((await post("year", { key: await buy("fix") })).why, "none");
});

test("a year with money back: all of it, inside its days, whether they bought it or moved to it", async () => {
  const settings = priced("test", { "coach-year": { refundDays: 30 } });
  const { fake, post, buy } = shop({ settings });
  const key = await buy("coach-year");
  const paid = await post("look", { key });
  assert.deepEqual([paid.allBack.pence, new Date(paid.allBack.until + 1).toISOString()], [19000, "2027-02-11T00:00:00.000Z"]);
  await post("cancel", { key }); // stopping first doesn't lose it
  const after = await post("back", { key });
  assert.deepEqual([after.state, after.back, after.backAt, after.allBack], ["refunded", 19000, fake.clock, undefined]);
  assert.equal((await post("back", { key })).why, "late");
  assert.equal((await post("look", { key })).state, "refunded");
  const refund = [...fake.intents.values()][0].latest_charge.refunds.data;
  assert.equal(refund.length, 1);
  refund[0].status = "failed"; // the bank turns it down later
  assert.equal((await post("look", { key })).state, "stuck");

  const moved = await buy("coach");
  assert.equal((await post("look", { key: moved })).allBack, undefined); // a month has none
  fake.later(15);
  const { at, pence } = await post("year", { key: moved });
  assert.equal((await post("change", { key: moved, at, pence })).allBack.pence, 18050);
  assert.equal((await post("back", { key: moved })).back, 18050);

  const late = await buy("coach-year");
  fake.later(31);
  assert.deepEqual([(await post("look", { key: late })).allBack, (await post("back", { key: late })).why], [undefined, "late"]);
});

test("money back when Stripe drops the line half way: pressing again finishes it, and it goes back once", async () => {
  const { fake, post, buy } = shop({ settings: priced("test", { "coach-year": { refundDays: 30 } }) });
  const key = await buy("coach-year");
  fake.denied.add("write subscriptions");
  assert.equal((await post("back", { key })).why, "down");
  fake.denied.clear();
  assert.deepEqual([(await post("back", { key })).state, [...fake.intents.values()][0].latest_charge.refunds.data.length], ["refunded", 1]);
});

test("an end set in Stripe's own pages shows too, and can be undone", async () => {
  const { fake, post, buy } = shop();
  const key = await buy("coach");
  const sub = [...fake.subs.values()][0];
  sub.cancel_at = sub.items.data[0].current_period_end; // set without cancel_at_period_end, as the newer pages do
  assert.equal((await post("look", { key })).state, "ending");
  assert.equal((await post("resume", { key })).state, "active");
  sub.cancel_at = sub.items.data[0].current_period_end + 86_400; // a month from now there is still a payment to come
  assert.equal((await post("look", { key })).state, "active");
  sub.cancel_at = fake.seconds() + 86_400;
  assert.deepEqual([(await post("look", { key })).state, (await post("look", { key })).until], ["ending", fake.clock + 86_400_000]);
});

test("a coach's bills carry the order number", async () => {
  const { fake, post, buy } = shop();
  const { number } = await post("look", { key: await buy("coach") });
  assert.deepEqual([...fake.bills.values()][0].custom_fields, [{ name: "Order", value: number }]);
});

test("stopping while a payment has failed ends it at once, and there is no bill left to pay", async () => {
  const { fake, post, buy } = shop();
  const key = await buy("coach");
  assert.match((await post("look", { key })).receipt, /^https:\/\/invoice\.stripe\.com\//);
  fake.cardFails();
  const late = await post("look", { key });
  assert.deepEqual([late.state, late.receipt], ["unpaid", null]); // an unpaid bill isn't a receipt
  const over = await post("cancel", { key });
  assert.deepEqual([over.state, over.receipt], ["ended", null]);
  assert.deepEqual([...fake.bills.values()].map((b) => b.status), ["paid", "void"]);
});

test("a new card pays the month that failed and every month after, and one that is turned down changes nothing", async () => {
  const { fake, post, buy } = shop();
  const key = await buy("coach");
  assert.equal((await post("card", { key })).why, "none"); // nothing is owed, so there is nothing to open
  fake.cardFails();
  const sub = [...fake.subs.values()][0];
  const old = sub.default_payment_method;
  /** Goes to Stripe's page, saves a card, and comes back with what the address holds. */
  const save = async () => {
    const { url } = await post("card", { key });
    const id = url.split("/").at(-1);
    assert.match(fake.sessions.get(id).asked.custom_text.submit.message, /we charge it £19 .* £19 every month/);
    const back = new URL(fake.payFor(id)).searchParams;
    assert.equal(back.get("order"), key);
    return back.get("card");
  };
  fake.refuses = true;
  assert.equal((await post("charge", { key, card: await save() })).why, "declined");
  assert.equal((await post("look", { key })).state, "unpaid");
  fake.refuses = false;
  const card = await save();
  assert.equal((await post("charge", { key, card })).state, "active");
  assert.notEqual(sub.default_payment_method, old);
  assert.equal((await post("charge", { key, card })).state, "active");
  assert.deepEqual([...fake.bills.values()].map((b) => b.status), ["paid", "paid"]); // once
  // A card page isn't an order, an unfinished one pays nothing, and neither does somebody else's.
  assert.equal((await post("look", { key: card })).why, "none");
  assert.equal((await post("charge", { key, card: key })).why, "none");
  fake.cardFails();
  const open = (await post("card", { key })).url.split("/").at(-1);
  assert.equal((await post("charge", { key, card: open })).why, "none");
  const other = await buy("coach");
  fake.cardFails([...fake.subs.values()][1]);
  assert.equal((await post("charge", { key: other, card })).why, "none");
});

test("a payment page left open can't be paid later on", async () => {
  const { fake, post } = shop();
  const { url } = await post("start", { offer: "fix", pence: 4000 });
  fake.clock += 32 * 60_000;
  assert.throws(() => fake.payFor(url.split("/").at(-1)), /expired/);
});

test("the order number and email find an order on another phone, and anything else finds nothing", async () => {
  const { post, buy } = shop();
  for (const offer of ["fix", "coach"]) {
    const key = await buy(offer, { email: "Maya@Example.com" });
    const { number } = await post("look", { key });
    const found = await post("find", { number: number.toLowerCase().replaceAll("-", " "), email: " maya@example.COM " });
    assert.deepEqual([found.key, found.state], [key, offer === "fix" ? "paid" : "active"]);
    for (const wrong of [{ number, email: "someone@example.com" }, { number, email: "" }, { number: "RG-0000-0000", email: "maya@example.com" }, { number: 'RG" OR status:"active', email: "maya@example.com" }, {}]) {
      const got = await post("find", wrong);
      assert.deepEqual([got.status, got.why, got.key], [404, "none", undefined]);
    }
  }
});

test("no answer holds the buyer's name, email or card", async () => {
  const { post, buy } = shop();
  for (const offer of ["fix", "coach"]) assert.doesNotMatch(JSON.stringify(await post("look", { key: await buy(offer) })), /@|Pretend Buyer|cus_|sub_|pi_|ch_/);
});

test("a page left open with an old price can't sell at it, and an offer with no price can't be bought", async () => {
  const { post } = shop();
  assert.equal((await post("start", { offer: "fix", pence: 3000 })).why, "changed");
  assert.equal((await post("start", { offer: "fix" })).why, "changed");
  assert.equal((await post("start", { offer: "nothing", pence: 1 })).why, "closed");
  const unpriced = shop({ settings: settingsFrom({ ...raw, mode: "test" }) });
  assert.equal((await unpriced.post("start", { offer: "fix", pence: null })).why, "closed");
});

test("somebody who bought before a price was taken away can still cancel", async () => {
  const { fake, buy, env, options } = shop();
  const key = await buy("fix");
  const closed = { ...options, settings: settingsFrom({ ...raw, mode: "test" }) };
  const got = await pay(new Request("https://getregroove.com/api/pay/cancel", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ key }) }), env, closed);
  assert.equal((await got.json()).state, "refunded");
  assert.equal(fake.sessions.size, 1);
});

test("the key has to match the mode: no test key on a live page, no live key in a test, and never one that can do everything", async () => {
  for (const [mode, key, works] of [["live", "rk_live_pretend", true], ["live", "sk_live_pretend", false], ["live", "rk_test_pretend", false], ["test", "rk_live_pretend", false], ["test", "sk_test_pretend", true], ["test", "", false], ["live", undefined, false]]) {
    const { post, fake } = shop({ mode, key: key || "rk_test_pretend" });
    const got = key ? await post("start", { offer: "fix", pence: 4000 }) : { ok: false };
    assert.equal(got.ok, works, `${mode} ${key}`);
    if (!works) assert.equal(fake.asked.length, 0);
  }
  const { env, options } = shop();
  const got = await pay(new Request("https://getregroove.com/api/pay/start", { method: "POST", headers: { "content-type": "application/json" }, body: '{"offer":"fix","pence":4000}' }), { ...env, STRIPE_KEY: undefined }, options);
  assert.deepEqual([got.status, (await got.json()).why], [503, "closed"]);
});

test("an order from the other mode, or paid to the same Stripe account for something else, isn't shown", async () => {
  const { fake, post, buy } = shop();
  const key = await buy("fix");
  assert.equal((await post("look", { key: key.replace("cs_test_", "cs_live_") })).why, "none");
  for (const odd of [undefined, 7, "../refunds", `${key}/line_items`, "cs_test_short"]) assert.equal((await post("look", { key: odd })).why, "none");
  fake.sessions.get(key).metadata = {};
  assert.equal((await post("cancel", { key })).why, "none");
});

test("another website can't press the buttons", async () => {
  const { post, buy, get } = shop();
  const key = await buy("fix");
  assert.equal((await post("cancel", { key }, { "content-type": "text/plain" })).why, "elsewhere");
  assert.equal((await post("cancel", { key }, { "sec-fetch-site": "cross-site" })).why, "elsewhere");
  assert.equal((await get("cancel")).status, 405);
  assert.equal((await post("look", { key })).state, "paid");
  for (const odd of ["", "null", "[]", "{", `{"key":"${"x".repeat(3000)}"}`]) assert.equal((await post("look", odd)).why, "none", odd.slice(0, 9));
  assert.equal((await post("constructor", {})).why, "none");
});

test("a script guessing order numbers is stopped, and nobody else is", async () => {
  const { fake, post } = shop();
  const from = (ip) => ({ "cf-connecting-ip": ip });
  const guess = (ip) => post("find", { number: orderNumber(), email: "maya@example.com" }, from(ip));
  for (let i = 0; i < 40; i += 1) assert.equal((await guess("192.0.2.1")).why, "none");
  const asked = fake.asked.length;
  assert.deepEqual([(await guess("192.0.2.1")).status, fake.asked.length], [429, asked]);
  assert.equal((await guess("192.0.2.2")).why, "none");
  fake.clock += 60_000;
  assert.equal((await guess("192.0.2.1")).why, "none");
});

test("if Stripe's answer is lost it is asked again, and nothing happens twice", async () => {
  const { fake, post, buy } = shop();
  fake.down = 1;
  const key = await buy("fix");
  assert.equal(fake.sessions.size, 1);
  fake.down = 2;
  const got = await post("cancel", { key });
  assert.deepEqual([got.status, got.why], [502, "down"]);
  assert.equal((await post("cancel", { key })).state, "refunded");
  // An answer lost after Stripe has done the thing: the second time of asking gets the first answer back.
  const two = shop();
  let lost = false;
  two.options.fetch = async (...ask) => {
    const answer = await two.fake.fetch(...ask);
    if (ask[1].method === "POST" && !lost) {
      lost = true;
      throw new TypeError("lost on the way back");
    }
    return answer;
  };
  await two.buy("fix");
  assert.deepEqual([lost, two.fake.sessions.size], [true, 1]);
});

test("a payment and a sign-in: paid while signed in, added later, and stopped when the account goes", async () => {
  const me = { id: "abcdefghijklmnopqrstuvwxyz012345" };
  const a = shop({ me });
  assert.equal((await a.get("plan")).state, "none");
  const key = await a.buy("coach");
  assert.deepEqual([(await a.get("plan")).state, (await a.get("plan")).key], ["active", key]);
  assert.equal((await a.post("start", { offer: "coach", pence: 1900 })).why, "already");
  a.fake.down = 4;
  assert.deepEqual(await leave(a.env, me.id, a.options), { ok: false });
  assert.deepEqual(await leave(a.env, me.id, a.options), { ok: true });
  assert.equal((await a.post("look", { key })).state, "ending");
  assert.deepEqual(await leave(a.env, me.id, a.options), { ok: true });
  assert.deepEqual(await leave({}, me.id, a.options), { ok: true });
  const late = shop({ me });
  await late.buy("coach");
  late.fake.behind = true; // paid a moment ago, so Stripe's search doesn't know yet
  assert.equal((await late.post("start", { offer: "coach", pence: 1900 })).why, "already");
  late.fake.cardFails();
  assert.deepEqual(await leave(late.env, me.id, late.options), { ok: true });
  assert.deepEqual([[...late.fake.subs.values()][0].status, [...late.fake.bills.values()][1].status], ["canceled", "void"]);

  const b = shop();
  const paidFirst = await b.buy("coach");
  assert.equal((await b.get("plan")).why, "signin");
  assert.equal((await b.post("link", { key: paidFirst })).why, "signin");
  b.at.me = me;
  assert.equal((await b.get("plan")).state, "none");
  assert.equal((await b.post("link", { key: paidFirst })).state, "active");
  assert.equal((await b.get("plan")).key, paidFirst);
  assert.equal((await b.post("link", { key: await b.buy("fix") })).why, "none"); // a player's order belongs to nobody's account
  b.at.me = { id: "somebody_else_0123456789" };
  assert.equal((await b.post("link", { key: paidFirst })).why, "taken");
  assert.equal((await b.get("plan")).state, "none");
});

test("a coach who shuts every other device out keeps their payment under the new id", async () => {
  const { fake, get, buy, env, options, at } = shop();
  at.me = { id: "old-old-old-1" };
  await buy("coach");
  assert.deepEqual(await follow(env, "old-old-old-1", "new-new-new-2", options), { ok: true });
  assert.equal((await get("plan")).state, "none");
  at.me = { id: "new-new-new-2" };
  assert.equal((await get("plan")).state, "active");
  assert.deepEqual(await follow(env, "nobody-here-1", "new-new-new-2", options), { ok: true }); // not paying: nothing to do
  assert.deepEqual(await follow({}, "old-old-old-1", "new-new-new-2", options), { ok: true });
  assert.deepEqual(await follow(env, "new-new-new-2", "no good", options), { ok: false });
  fake.down = 9;
  assert.deepEqual(await follow(env, "new-new-new-2", "old-old-old-1", options), { ok: false });
});

test("ready says what is still missing in Stripe, and changes nothing", async () => {
  const { fake, get } = shop();
  assert.deepEqual([(await get("ready")).ready, (await get("ready")).problems], [true, []]);
  fake.termsSet = false;
  fake.denied.add("write refunds");
  const got = await get("ready");
  assert.equal(got.ready, false);
  assert.equal(got.problems.length, 2);
  assert.match(got.problems.join(), /isn't allowed to make refunds/);
  assert.match(got.problems.join(), /can't start a payment: .*terms of service/);
  assert.deepEqual((await shop({ settings: settingsFrom({ ...raw, mode: "test" }) }).get("ready")).problems, ["no offer has a price"]);
  assert.equal(fake.intents.size + fake.subs.size + fake.prices.size, 0);
  // On a live site anybody can ask, so Stripe hears about it once a minute.
  const live = shop({ mode: "live", key: "rk_live_pretend" });
  await live.get("ready");
  const asked = live.fake.asked.length;
  assert.deepEqual([(await live.get("ready")).ready, live.fake.asked.length], [true, asked]);
  live.fake.clock += 60_000;
  await live.get("ready");
  assert.equal(live.fake.asked.length, asked * 2);
});
