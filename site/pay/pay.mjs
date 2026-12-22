// Everything under /api/pay/: start a payment, look at an order, cancel it and get the money back. Stripe takes the money
// and holds the only record of who paid. This site keeps no list of buyers, no card number and no secret of its own but
// one Stripe key, STRIPE_KEY, which is typed into Cloudflare and never into the repository.
//
// It does nothing at all while "mode" in offers.json is "off": pay() answers null, and the front door carries on as if
// this file didn't exist.
//
// An order is a Stripe Checkout Session. Its id is long and random, and works as the key to the order: Stripe hands it
// to the buyer's browser when they've paid. On another phone, the order number and the buyer's email find it again. The
// most a stolen one allows is to cancel, which sends the money back to the card it came from.

import address from "../address.json" with { type: "json" };
import raw from "./offers.json" with { type: "json" };
import { ORDER, lastMoment, onSale, orderNumber, readOrder, settingsFrom } from "./rules.mjs";
import { StripeError, stripe } from "./stripe.mjs";

const HOME = address.new;
const SETTINGS = settingsFrom(raw);
const ACCOUNT = /^[A-Za-z0-9_-]{8,100}$/;
const OVER = ["canceled", "incomplete_expired"];
const LATE = ["past_due", "unpaid", "incomplete"];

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

const HELD = { expand: ["payment_intent.latest_charge", "subscription.latest_invoice"] };

/** What the buyer sees of their own order. No name, no email and no card. */
function view(session, { settings, now }) {
  const { order, offer: id } = session.metadata;
  const offer = settings.offers.find((o) => o.id === id);
  const base = { key: session.id, number: order, offer: { id, name: offer?.name ?? "Regroove", for: offer?.for ?? "coach", every: offer?.every ?? null, next: offer?.next ?? "", money: offer?.money ?? "" }, test: !session.livemode };
  const sub = session.subscription;
  if (session.status !== "complete" || (!sub && session.payment_status !== "paid")) return { ...base, state: "unfinished" };
  if (sub) {
    const item = sub.items.data[0];
    const state = OVER.includes(sub.status) ? "ended" : LATE.includes(sub.status) ? "unpaid" : sub.cancel_at_period_end || sub.cancel_at ? "ending" : "active";
    return { ...base, state, pence: item.price.unit_amount, at: sub.start_date * 1000, until: item.current_period_end * 1000, receipt: sub.latest_invoice?.hosted_invoice_url ?? null };
  }
  const charge = session.payment_intent.latest_charge;
  const at = charge.created * 1000;
  const until = lastMoment(at, offer?.refundDays ?? 14);
  return { ...base, state: charge.refunded ? "refunded" : "paid", pence: charge.amount, back: charge.amount_refunded, at, until, open: !charge.refunded && now() <= until, receipt: charge.receipt_url };
}

async function sessionOf(key, { call, settings }) {
  if (typeof key !== "string" || !new RegExp(`^cs_${settings.mode}_[A-Za-z0-9]{10,200}$`).test(key)) throw new No("none", 404);
  const session = await call("GET", `checkout/sessions/${key}`, HELD).catch((e) => {
    throw e instanceof StripeError && e.status === 404 ? new No("none", 404) : e;
  });
  if (!ORDER.test(session.metadata?.order ?? "")) throw new No("none", 404); // paid to the same Stripe account for something else
  return session;
}

/** The payments an account is labelled on. A search can be a minute behind, so each is read again by its id. */
async function ofAccount(id, call) {
  if (!ACCOUNT.test(id)) throw new Error("an account id has only letters, digits, - and _");
  const found = await call("GET", "subscriptions/search", { query: `metadata["account"]:"${id}"`, limit: 20 });
  return Promise.all(found.data.map((s) => call("GET", `subscriptions/${s.id}`)));
}
const running = (subs) => subs.filter((s) => !OVER.includes(s.status));

/** What Stripe is asked for: one offer, at the price the page showed, with the order number on everything. */
function basket(offer, account) {
  const number = orderNumber();
  const label = { order: number, offer: offer.id, account };
  const about = { description: `${offer.name}. Order ${number}. See it or cancel it at ${new URL(HOME).host}/order`, metadata: label };
  return {
    mode: offer.every ? "subscription" : "payment",
    line_items: [{ quantity: 1, price_data: { currency: "gbp", unit_amount: offer.pence, product_data: { name: offer.name, description: `Order ${number}` }, recurring: offer.every ? { interval: offer.every } : undefined } }],
    allowed_payment_method_types: ["card"], // cards, Apple Pay and Google Pay: paid at once, and refunded to the same place
    adaptive_pricing: { enabled: false },
    locale: "en-GB",
    consent_collection: { terms_of_service: "required" },
    custom_text: { terms_of_service_acceptance: { message: `${offer.agree} [Read the terms](${HOME}${offer.terms}/).` } },
    custom_fields: offer.ask ? [{ key: "ask", type: "text", label: { type: "custom", custom: offer.ask }, text: { maximum_length: 120 } }] : undefined,
    phone_number_collection: offer.phone ? { enabled: true } : undefined,
    metadata: label,
    ...(offer.every ? { subscription_data: about } : { payment_intent_data: about }),
    success_url: `${HOME}order/?paid={CHECKOUT_SESSION_ID}`,
    cancel_url: `${HOME}pay/`,
  };
}

async function start(body, { settings, call }, who) {
  const offer = onSale(settings).find((o) => o.id === body.offer);
  if (!offer) throw new No("closed", 409);
  if (body.pence !== offer.pence) throw new No("changed", 409); // the page they are looking at has an old price
  const me = offer.every ? await who() : null;
  if (me && running(await ofAccount(me.id, call)).length) throw new No("already", 409);
  const { url } = await call("POST", "checkout/sessions", basket(offer, me?.id));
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
      if (e.code !== "charge_already_refunded") throw e.code === "charge_disputed" ? new No("bank", 409) : e;
    });
  } else if (now.state === "active") {
    await shop.call("POST", `subscriptions/${session.subscription.id}`, { cancel_at_period_end: true });
  } else if (now.state === "unpaid") {
    await shop.call("DELETE", `subscriptions/${session.subscription.id}`); // nothing is paid for, so it ends now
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

/** Stripe's own page for putting in a new card. */
async function card(body, shop) {
  const session = await sessionOf(body.key, shop);
  if (!session.subscription) throw new No("none", 404);
  const { url } = await shop.call("POST", "billing_portal/sessions", { customer: session.customer, return_url: `${HOME}order/`, flow_data: { type: "payment_method_update" } });
  return { url };
}

/** Puts a payment made without signing in onto the account of whoever is signed in and holds the order. */
async function link(body, shop, who) {
  const me = await who();
  if (!me) throw new No("signin", 401);
  const session = await sessionOf(body.key, shop);
  if (!session.subscription) throw new No("none", 404);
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

/** Is Stripe set up? Asks for each thing the site will need, in ways that change nothing, and lists what is missing. */
async function ready({ call, settings }) {
  const offer = onSale(settings)[0];
  const problems = offer ? [] : ["no offer has a price"];
  const nobody = { query: 'metadata["order"]:"none"', limit: 1 };
  await Promise.all([
    ["read payments", "GET", "payment_intents/search", nobody],
    ["read charges", "GET", "charges", { limit: 1 }],
    ["read subscriptions", "GET", "subscriptions/search", nobody],
    ["read invoices", "GET", "invoices", { limit: 1 }],
    ["make refunds", "POST", "refunds", { payment_intent: "pi_none" }],
    ["change subscriptions", "POST", "subscriptions/sub_none", { cancel_at_period_end: true }],
    ["open the page for a new card", "POST", "billing_portal/sessions", { customer: "cus_none" }],
    ...(offer ? [["start a payment", "POST", "checkout/sessions", basket(offer)]] : []), // nobody opens it, and it lapses in a day
  ].map(([what, ...ask]) => call(...ask).catch((e) => {
    if (e.status === 401) problems.push("Stripe doesn't know the key");
    else if (e.status === 403) problems.push(`the key isn't allowed to ${what}`);
    else if (e.status !== 404 && e.code !== "resource_missing") problems.push(`it can't ${what}: ${e.message}`);
  })));
  return { mode: settings.mode, ready: !problems.length, problems: [...new Set(problems)] };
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

const DO = { start, find, look, cancel, resume, card, link };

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
      if (LATE.includes(sub.status)) await call("DELETE", `subscriptions/${sub.id}`);
      else if (!sub.cancel_at_period_end) await call("POST", `subscriptions/${sub.id}`, { cancel_at_period_end: true });
    }
    return { ok: true };
  } catch {
    return { ok: false };
  }
}
