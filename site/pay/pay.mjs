// Everything under /api/pay/: start a payment, look at an order, cancel it and get the money back. Stripe takes the money
// and holds the only record of who paid. This site keeps no list of buyers, no card number and no secret of its own but
// one Stripe key, STRIPE_KEY, which is typed into Cloudflare and never into the repository.
//
// It does nothing at all while "mode" in offers.json is "off": pay() answers null, and the front door carries on as if
// this file didn't exist.
//
// An order is a Stripe Checkout Session. Its id is long and random, and works as the key to the order: Stripe hands it
// to the buyer's browser when they've paid. On another phone, the order number and the buyer's email find it again.
// Whoever holds one can cancel, which only ever sends money back to the card it came from, and can open Stripe's receipt,
// which can show a name, an email and the last four digits of a card. The privacy notice says so.

import address from "../address.json" with { type: "json" };
import raw from "./offers.json" with { type: "json" };
import { ORDER, lastMoment, onSale, orderNumber, pounds, readOrder, settingsFrom } from "./rules.mjs";
import { StripeError, stripe } from "./stripe.mjs";

const HOME = address.new;
const SETTINGS = settingsFrom(raw);
const ACCOUNT = /^[A-Za-z0-9_-]{8,100}$/;
const OVER = ["canceled", "incomplete_expired"];
const LATE = ["past_due", "unpaid", "incomplete"];
const NEW = 3 * 86_400_000; // how long after paying the page says what happens next. After that, it has happened

/** A plain "no" the page has words for. Anything else that goes wrong is "down". */
class No extends Error {
  constructor(why, status = 400) {
    super(why);
    Object.assign(this, { why, status });
  }
}
const answer = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", "cache-control": "no-store", "x-content-type-options": "nosniff" } });

/** Only a restricted key, and only one for the mode the site says it is in, so a test can't charge a real card and a
 *  live page can't pretend to. */
const keyFits = (key, mode) => (mode === "live" ? /^rk_live_/ : /^(rk|sk)_test_/).test(key ?? "");

function setUp(env, { settings = SETTINGS, fetch, wait, now = Date.now } = {}) {
  const key = env.STRIPE_KEY?.trim();
  if (!keyFits(key, settings.mode)) throw new No("closed", 503);
  return { settings, now, call: stripe(key, { fetch, wait }) };
}

const HELD = { expand: ["payment_intent.latest_charge.refunds", "subscription.latest_invoice"] };

/** What the buyer sees of their own order. No name, no email and no card. */
function view(session, { settings, now }) {
  const { order, offer: id } = session.metadata;
  const offer = settings.offers.find((o) => o.id === id);
  const base = { key: session.id, number: order, offer: { id, name: offer?.name ?? "Regroove", for: offer?.for ?? "coach", every: offer?.every ?? null, next: now() - session.created * 1000 < NEW ? (offer?.next ?? "") : "", money: offer?.money ?? "", terms: offer?.terms ?? "terms" }, test: !session.livemode };
  const sub = session.subscription;
  if (session.status !== "complete" || (!sub && session.payment_status !== "paid")) return { ...base, state: "unfinished" };
  if (sub) {
    const item = sub.items.data[0];
    const paidTo = item.current_period_end;
    const last = sub.cancel_at ?? (sub.cancel_at_period_end ? paidTo : Infinity); // an end set further off still has payments before it
    const state = OVER.includes(sub.status) ? "ended" : LATE.includes(sub.status) ? "unpaid" : last <= paidTo ? "ending" : "active";
    const bill = sub.latest_invoice; // its page is a receipt once it's paid. Until then it's a page to pay it on
    return { ...base, state, pence: item.price.unit_amount, at: sub.start_date * 1000, until: Math.min(last, paidTo) * 1000, receipt: bill?.status === "paid" ? bill.hosted_invoice_url : null };
  }
  const charge = session.payment_intent.latest_charge;
  const at = charge.created * 1000;
  const until = lastMoment(at, offer?.refundDays ?? 14);
  // Counted from the refunds themselves: a bank can turn one down days later, and then the money hasn't gone back.
  const sent = charge.refunds.data.filter((r) => !["failed", "canceled"].includes(r.status));
  const back = sent.reduce((sum, r) => sum + r.amount, 0);
  const state = back >= charge.amount ? "refunded" : sent.length < charge.refunds.data.length ? "stuck" : "paid";
  return { ...base, state, pence: charge.amount, back, backAt: sent.length ? Math.max(...sent.map((r) => r.created)) * 1000 : null, at, until, open: state === "paid" && now() <= until, receipt: charge.receipt_url };
}

/** A payment page's own record: `for` a payment, or for a new card. */
async function pageOf(key, { call, settings }, card = false) {
  if (typeof key !== "string" || !new RegExp(`^cs_${settings.mode}_[A-Za-z0-9]{10,200}$`).test(key)) throw new No("none", 404);
  const session = await call("GET", `checkout/sessions/${key}`, card ? {} : HELD).catch((e) => {
    throw e instanceof StripeError && e.status === 404 ? new No("none", 404) : e;
  });
  // Something else paid to the same Stripe account isn't an order here.
  if (!ORDER.test(session.metadata?.order ?? "") || (session.mode === "setup") !== card) throw new No("none", 404);
  return session;
}
const sessionOf = (key, shop) => pageOf(key, shop);

/** The payments an account is labelled on. Stripe's search can be minutes behind, so what it finds is read again by its id,
 *  and the newest hundred are looked through as well. */
async function ofAccount(id, call) {
  if (!ACCOUNT.test(id)) throw new Error("an account id has only letters, digits, - and _");
  const [found, newest] = await Promise.all([
    call("GET", "subscriptions/search", { query: `metadata["account"]:"${id}"`, limit: 20 }),
    call("GET", "subscriptions", { status: "all", limit: 100 }),
  ]);
  const mine = newest.data.filter((s) => s.metadata.account === id);
  const older = found.data.filter((s) => !newest.data.some((n) => n.id === s.id));
  return [...mine, ...(await Promise.all(older.map((s) => call("GET", `subscriptions/${s.id}`))))];
}
const running = (subs) => subs.filter((s) => !OVER.includes(s.status));

/** Ends a monthly payment now, and tears up any bill that hasn't been paid, so nobody can pay for something they've left. */
async function end(sub, call) {
  if (!OVER.includes(sub.status)) await call("DELETE", `subscriptions/${sub.id}`);
  const owed = await call("GET", "invoices", { subscription: sub.id, status: "open" });
  for (const bill of owed.data) await call("POST", `invoices/${bill.id}/void`);
}

/** What every page on Stripe has in common. It works for half an hour, so an old one can't be paid a second time, or at a
 *  price that has gone. */
const pageFor = (now) => ({
  allowed_payment_method_types: ["card"], // cards, Apple Pay and Google Pay: paid at once, and refunded to the same place
  locale: "en-GB",
  expires_at: Math.floor(now / 1000) + 31 * 60, // the shortest Stripe allows is 30 minutes from when it hears
});

/** What Stripe is asked for: one offer, at the price the page showed, with the order number on everything. */
function basket(offer, now, account) {
  const number = orderNumber();
  const label = { order: number, offer: offer.id, account };
  const about = { description: `${offer.name}. Order ${number}. See it or cancel it at ${new URL(HOME).host}/order`, metadata: label };
  return {
    ...pageFor(now),
    mode: offer.every ? "subscription" : "payment",
    line_items: [{ quantity: 1, price_data: { currency: "gbp", unit_amount: offer.pence, product_data: { name: offer.name, description: `Order ${number}` }, recurring: offer.every ? { interval: offer.every } : undefined } }],
    adaptive_pricing: { enabled: false },
    consent_collection: { terms_of_service: "required" },
    custom_text: { terms_of_service_acceptance: { message: `${offer.agree} [Read the terms](${HOME}${offer.terms}/).` } },
    custom_fields: offer.ask ? [{ key: "ask", type: "text", label: { type: "custom", custom: offer.ask }, text: { maximum_length: 120 } }] : undefined,
    phone_number_collection: offer.phone ? { enabled: true } : undefined,
    metadata: label,
    ...(offer.every ? { subscription_data: { ...about, invoice_settings: { custom_fields: [{ name: "Order", value: number }] } } } : { payment_intent_data: about }),
    success_url: `${HOME}order/?paid={CHECKOUT_SESSION_ID}`,
    cancel_url: `${HOME}pay/`,
  };
}

async function start(body, { settings, call, now }, who) {
  const offer = onSale(settings).find((o) => o.id === body.offer);
  if (!offer) throw new No("closed", 409);
  if (body.pence !== offer.pence) throw new No("changed", 409); // the page they are looking at has an old price
  const me = offer.every ? await who() : null;
  if (me && running(await ofAccount(me.id, call)).length) throw new No("already", 409);
  const { url } = await call("POST", "checkout/sessions", basket(offer, now(), me?.id));
  return { url };
}

/** An order number and the email it was bought with. Every way of not finding it gives the same answer. */
async function find(body, shop) {
  const number = readOrder(body.number);
  const email = String(body.email ?? "").trim().toLowerCase();
  if (!number || !email) throw new No("none", 404);
  const query = { query: `metadata["order"]:"${number}"`, limit: 1 };
  const [once, monthly] = await Promise.all([shop.call("GET", "payment_intents/search", query), shop.call("GET", "subscriptions/search", query)]);
  const at = once.data[0] ? { payment_intent: once.data[0].id } : monthly.data[0] ? { subscription: monthly.data[0].id } : null;
  const session = at && (await shop.call("GET", "checkout/sessions", { ...at, limit: 1 })).data[0];
  if (!session || session.customer_details?.email?.toLowerCase() !== email) throw new No("none", 404);
  return look({ key: session.id }, shop);
}

const look = async (body, shop) => view(await sessionOf(body.key, shop), shop);

/** One payment: all the money back. A monthly one: no more payments after the month already paid for. */
async function cancel(body, shop) {
  const session = await sessionOf(body.key, shop);
  const now = view(session, shop);
  if (now.state === "paid") {
    if (!now.open) throw new No("late", 409);
    await shop.call("POST", "refunds", { payment_intent: session.payment_intent.id, reason: "requested_by_customer", metadata: { order: now.number } }).catch((e) => {
      if (e.code === "charge_already_refunded") return;
      const why = { charge_disputed: "bank", refund_disputed_payment: "bank", charge_not_refundable: "byhand" }[e.code];
      throw why ? new No(why, 409) : e;
    });
  } else if (now.state === "active") {
    await shop.call("POST", `subscriptions/${session.subscription.id}`, { cancel_at_period_end: true });
  } else if (session.subscription && ["unpaid", "ended"].includes(now.state)) {
    await end(session.subscription, shop.call); // nothing is paid for, so it ends now
  } else if (now.state === "unfinished") throw new No("unfinished", 409);
  return look(body, shop); // read back, so the page never says something Stripe doesn't
}

/** A coach changes their mind before the last month is over. */
async function resume(body, shop) {
  const session = await sessionOf(body.key, shop);
  if (view(session, shop).state !== "ending") throw new No("late", 409);
  await shop.call("POST", `subscriptions/${session.subscription.id}`, session.subscription.cancel_at_period_end ? { cancel_at_period_end: false } : { cancel_at: "" });
  return look(body, shop);
}

/** Stripe's page for putting in a new card when a month hasn't been paid. It comes back to the order, which then asks for
 *  `charge`. It shows the buyer's email, so it doesn't open at any other time. */
async function card(body, shop) {
  const session = await sessionOf(body.key, shop);
  const { state, number, pence, offer } = view(session, shop);
  if (state !== "unpaid") throw new No("none", 404);
  const { url } = await shop.call("POST", "checkout/sessions", {
    ...pageFor(shop.now()),
    mode: "setup",
    customer: session.customer,
    metadata: { order: number },
    custom_text: { submit: { message: `When you save this card, we charge it ${pounds(pence)} for the payment that didn't go through, and then ${pounds(pence)} every ${offer.every} until you stop.` } },
    success_url: `${HOME}order/?order=${session.id}&card={CHECKOUT_SESSION_ID}`,
    cancel_url: `${HOME}order/`,
  });
  return { url };
}

/** The new card has been saved: it takes over the monthly payment, and pays the month that is owed. */
async function charge(body, shop) {
  const [session, saved] = await Promise.all([sessionOf(body.key, shop), pageOf(body.card, shop, true)]);
  if (!session.subscription || saved.status !== "complete" || saved.customer !== session.customer) throw new No("none", 404);
  if (view(session, shop).state === "unpaid") {
    const { payment_method } = await shop.call("GET", `setup_intents/${saved.setup_intent}`);
    await shop.call("POST", `subscriptions/${session.subscription.id}`, { default_payment_method: payment_method });
    const bill = session.subscription.latest_invoice;
    if (bill?.status === "open") {
      await shop.call("POST", `invoices/${bill.id}/pay`).catch((e) => {
        throw e.status === 402 || e.code === "invoice_payment_intent_requires_action" ? new No("declined", 409) : e;
      });
    }
  }
  return look(body, shop);
}

/** Puts a payment made without signing in onto the account of whoever is signed in and holds the order. Once it's on one,
 *  it stays there. */
async function link(body, shop, who) {
  const me = await who();
  if (!me) throw new No("signin", 401);
  const session = await sessionOf(body.key, shop);
  if (!session.subscription) throw new No("none", 404);
  const held = session.subscription.metadata.account;
  if (held && held !== me.id) throw new No("taken", 409);
  await shop.call("POST", `subscriptions/${session.subscription.id}`, { metadata: { account: me.id } });
  return look(body, shop);
}

/** Is whoever is signed in paying? */
async function plan(shop, who) {
  const me = await who();
  if (!me) throw new No("signin", 401);
  const [sub] = running(await ofAccount(me.id, shop.call));
  if (!sub) return { state: "none" };
  const { data } = await shop.call("GET", "checkout/sessions", { subscription: sub.id, limit: 1 });
  return look({ key: data[0]?.id }, shop);
}

const told = new WeakMap(); // what ready() last said for these settings. On a live site it is asked of Stripe once a minute.

/** Is Stripe set up? Asks for each thing the site will need, in ways that change nothing, and lists what is missing. */
async function ready({ call, settings, now }) {
  const before = told.get(settings);
  if (settings.mode === "live" && before && now() - before.at < 60_000) return before.said;
  const offer = onSale(settings)[0];
  const problems = offer ? [] : ["no offer has a price"];
  const nobody = { query: 'metadata["order"]:"none"', limit: 1 };
  await Promise.all([
    ["read payments", "GET", "payment_intents/search", nobody],
    ["read charges", "GET", "charges", { limit: 1 }],
    ["read subscriptions", "GET", "subscriptions/search", nobody],
    ["read invoices", "GET", "invoices", { limit: 1 }],
    ["charge or cancel invoices", "POST", "invoices/in_none/void"],
    ["make refunds", "POST", "refunds", { payment_intent: "pi_none" }],
    ["change subscriptions", "POST", "subscriptions/sub_none", { cancel_at_period_end: true }],
    ["read new cards", "GET", "setup_intents", { limit: 1 }],
    ...(offer ? [["start a payment", "POST", "checkout/sessions", basket(offer, now())]] : []), // nobody opens it, and it lapses in half an hour
  ].map(([what, ...ask]) => call(...ask).catch((e) => {
    if (e.status === 401) problems.push("Stripe doesn't know the key");
    else if (e.status === 403) problems.push(`the key isn't allowed to ${what}`);
    else if (e.status !== 404 && e.code !== "resource_missing") problems.push(`it can't ${what}: ${e.message}`);
  })));
  const said = { mode: settings.mode, ready: !problems.length, problems: [...new Set(problems)] };
  told.set(settings, { at: now(), said });
  return said;
}

// One phone tapping is a few asks a minute. More than this from one address is a script guessing order numbers, or using up
// what Stripe allows so that nobody else can pay. Held in memory for a minute, and never written down.
const MANY = 40;
const lately = new Map();
function tooMany(from, now) {
  if (!from) return false;
  for (const [k, v] of lately) if (v.since <= now - 60_000) lately.delete(k);
  const mine = lately.get(from) ?? { since: now, n: 0 };
  mine.n += 1;
  lately.set(from, mine);
  return mine.n > MANY;
}

const DO = { start, find, look, cancel, resume, card, charge, link };

/** `who(request, env)` says who is signed in: {id}, or null. */
export async function pay(request, env, options = {}) {
  const settings = options.settings ?? SETTINGS;
  if (settings.mode === "off") return null;
  try {
    if (tooMany(request.headers.get("cf-connecting-ip"), (options.now ?? Date.now)())) throw new No("busy", 429);
    const what = new URL(request.url).pathname.slice("/api/pay/".length);
    const who = async () => (await options.who?.(request, env)) ?? null;
    if (request.method === "GET" && ["plan", "ready"].includes(what)) return answer({ ok: true, ...(await (what === "plan" ? plan : ready)(setUp(env, options), who)) });
    if (!Object.hasOwn(DO, what)) throw new No("none", 404);
    if (request.method !== "POST") throw new No("post", 405);
    // Another website can't make a browser send this kind of request here without asking first, and nothing answers it.
    if (!request.headers.get("content-type")?.startsWith("application/json") || !["same-origin", null].includes(request.headers.get("sec-fetch-site"))) throw new No("elsewhere", 403);
    const text = await request.text();
    const body = text.length <= 2000 ? await new Response(text).json().catch(() => null) : null;
    if (!body || typeof body !== "object") throw new No("none", 400);
    return answer({ ok: true, ...(await DO[what](body, setUp(env, options), who)) });
  } catch (e) {
    return e instanceof No ? answer({ ok: false, why: e.why }, e.status) : answer({ ok: false, why: "down" }, 502);
  }
}

/** Called before an account is deleted: its monthly payment stops at the end of the month already paid for. {ok: false}
 *  means Stripe didn't answer, and the account should stay until it does. It works whatever the mode, as long as there
 *  is a key: turning payments off must never leave somebody paying. */
export async function leave(env, id, options = {}) {
  const key = env.STRIPE_KEY?.trim();
  if (!key) return { ok: true };
  try {
    const call = stripe(key, options);
    for (const sub of running(await ofAccount(id, call))) {
      if (LATE.includes(sub.status)) await end(sub, call);
      else if (!sub.cancel_at_period_end) await call("POST", `subscriptions/${sub.id}`, { cancel_at_period_end: true });
    }
    return { ok: true };
  } catch {
    return { ok: false };
  }
}
