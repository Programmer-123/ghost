// MOCK. A pretend Stripe that lives in memory, for the tests and for playing the whole thing in a browser. It moves no
// money and talks to nobody. It answers the calls site/pay makes, in the shape of version 2026-12-16.endive, and refuses
// anything it doesn't know, so a misspelt or removed setting fails here before it reaches the real one.
//
// Set STRIPE_MOCK=http://127.0.0.1:12111 to also show every call to Stripe's own test server (github.com/stripe/
// stripe-mock), which checks the names and types of everything sent against Stripe's published description of itself.

const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
const bad = (status, code, message) => json({ error: { code, type: "invalid_request_error", message } }, status);
const list = (data) => json({ object: "list", data, has_more: false });

/** a[b]=1&c[0]=x back into {a: {b: "1"}, c: {0: "x"}}. */
function unform(text) {
  const out = {};
  for (const [name, value] of new URLSearchParams(text)) {
    const path = name.split(/\[|\]/).filter(Boolean);
    let at = out;
    for (const k of path.slice(0, -1)) at = at[k] ??= {};
    at[path.at(-1)] = value;
  }
  return out;
}

const SESSION = ["mode", "line_items", "allowed_payment_method_types", "adaptive_pricing", "locale", "consent_collection", "custom_text", "custom_fields", "phone_number_collection", "metadata", "subscription_data", "payment_intent_data", "expires_at", "success_url", "cancel_url", "customer"];
const LASTS = { month: 30 * 86_400, year: 365 * 86_400 };
const MOVE = ["items", "proration_behavior", "proration_date"];

export class FakeStripe {
  constructor({ key = "rk_test_pretend", at = Date.now(), check = process.env.STRIPE_MOCK } = {}) {
    Object.assign(this, { key, clock: at, check, n: 0, sessions: new Map(), intents: new Map(), subs: new Map(), bills: new Map(), cards: new Map(), prices: new Map(), done: new Map(), asked: [], denied: new Set(), down: 0, termsSet: true, behind: false, refuses: false, checks: false });
    this.fetch = this.fetch.bind(this);
  }
  seconds() {
    return Math.floor(this.clock / 1000);
  }
  id(what) {
    this.n += 1;
    return `${what}_${String(this.n).padStart(4, "0")}${"pretend".repeat(2)}`;
  }

  async fetch(url, { method, headers, body } = {}) {
    const at = new URL(url);
    this.asked.push(`${method} ${at.pathname.slice(4)}`);
    if (this.down > 0) {
      this.down -= 1;
      throw new TypeError("the line went dead");
    }
    if (this.check) await this.check_(at, method, headers, body);
    if (headers.authorization !== `Bearer ${this.key}`) return bad(401, "api_key_invalid", "Invalid API Key provided");
    if (method !== "GET") {
      const once = headers["idempotency-key"];
      if (!once) throw new Error("a change was sent with no key of its own");
      if (this.done.has(once)) return json(this.done.get(once));
      const got = this.answer(method, at.pathname.slice(4), unform(body));
      if (got.ok) this.done.set(once, await got.clone().json());
      return got;
    }
    return this.answer(method, at.pathname.slice(4), unform(at.search));
  }

  async check_(at, method, headers, body) {
    const got = await fetch(`${this.check}${at.pathname}${at.search}`, { method, headers: { ...headers, authorization: "Bearer rk_test_123" }, body: body || undefined });
    if (!got.ok) throw new Error(`Stripe's own test server refused ${method} ${at.pathname}: ${await got.text()}`);
  }

  answer(method, path, given) {
    const [what, id, more] = path.split("/");
    const area = `${method === "GET" ? "read" : "write"} ${what}`;
    if (this.denied.has(area)) return bad(403, "more_permissions_required", "The provided key does not have the required permissions");
    if (path === "checkout/sessions" && method === "POST") return this.newSession(given);
    if (path === "checkout/sessions") {
      const found = [...this.sessions.values()].filter((s) => (given.payment_intent ? s.payment_intent === given.payment_intent : s.subscription === given.subscription && s.subscription));
      return list(found.map((s) => this.show(s)));
    }
    if (what === "checkout") return this.sessions.has(more) ? json(this.show(this.sessions.get(more), given.expand)) : bad(404, "resource_missing", `No such checkout.session: '${more}'`);
    if (path === "payment_intents/search") return list(this.search(this.intents, given.query));
    if (path === "subscriptions/search") return list(this.search(this.subs, given.query));
    if (path === "charges") return list([]);
    if (path === "invoices") return list([...this.bills.values()].filter((b) => (!given.subscription || b.subscription === given.subscription) && (!given.status || b.status === given.status)).map((b) => structuredClone(b)));
    if (path === "invoices/create_preview") return this.preview(given);
    if (what === "invoices") return this.settle(id, more);
    if (path === "invoice_payments") return list([...this.bills.values()].filter((b) => b.id === given.invoice && b.intent && given.status === "paid").map((b) => ({ object: "invoice_payment", invoice: b.id, status: "paid", payment: { type: "payment_intent", payment_intent: b.intent } })));
    if (what === "prices") return this.price(method, id, given);
    if (path === "setup_intents") return list([]);
    if (what === "setup_intents") return json({ id, object: "setup_intent", status: "succeeded", payment_method: this.cards.get(id) });
    if (path === "refunds") return method === "POST" ? this.refund(given) : list(structuredClone(this.intents.get(given.payment_intent)?.latest_charge.refunds.data ?? []));
    if (path === "subscriptions") return list([...this.subs.values()].reverse().slice(0, Number(given.limit)).map((s) => structuredClone(s)));
    if (what === "subscriptions") return this.sub(method, id, given);
    return bad(404, "unknown_url", `Unrecognized request URL (${method} ${path})`);
  }

  newSession(given) {
    const odd = Object.keys(given).filter((k) => !SESSION.includes(k));
    if (odd.length) return bad(400, "parameter_unknown", `Received unknown parameter: ${odd[0]}`);
    if (given.consent_collection?.terms_of_service === "required" && !this.termsSet) return bad(400, "invalid_request_error", "You cannot collect consent to your terms of service unless a URL is set in the Stripe Dashboard");
    if (!(Number(given.expires_at) >= this.seconds() + 1800 && Number(given.expires_at) <= this.seconds() + 86_400)) return bad(400, "invalid_request_error", "The `expires_at` timestamp must be between 30 minutes and 24 hours from Checkout Session creation.");
    const id = `cs_${this.key.includes("_live_") ? "live" : "test"}_${this.id("a").replace("_", "")}`;
    const s = { id, object: "checkout.session", created: this.seconds(), livemode: id.startsWith("cs_live"), status: "open", payment_status: "unpaid", mode: given.mode, metadata: given.metadata, customer: given.customer ?? null, setup_intent: null, customer_details: null, payment_intent: null, subscription: null, url: `https://checkout.stripe.com/c/pay/${id}`, asked: given };
    this.sessions.set(id, s);
    return json(this.show(s));
  }

  /** What Stripe does when the buyer presses Pay on its page. */
  payFor(id, { email = "buyer@example.com" } = {}) {
    const s = this.sessions.get(id);
    if (this.seconds() >= Number(s.asked.expires_at)) throw new Error("this payment page has expired");
    if (s.mode === "setup") {
      Object.assign(s, { status: "complete", payment_status: "no_payment_required", setup_intent: this.id("seti") });
      this.cards.set(s.setup_intent, this.id("pm"));
      return s.asked.success_url.replace("{CHECKOUT_SESSION_ID}", id);
    }
    const item = s.asked.line_items[0].price_data;
    const pence = Number(item.unit_amount);
    s.status = "complete";
    s.payment_status = "paid";
    s.customer_details = { email, name: "Pretend Buyer" };
    if (s.mode === "payment") {
      s.payment_intent = this.took(pence, s.asked.payment_intent_data.metadata);
    } else {
      s.customer = this.id("cus");
      const sub = { id: this.id("sub"), object: "subscription", customer: s.customer, status: "active", metadata: { ...s.asked.subscription_data.metadata }, start_date: this.seconds(), cancel_at_period_end: false, cancel_at: null, pending_update: null, items: { data: [{ id: this.id("si"), current_period_start: this.seconds(), current_period_end: this.seconds() + LASTS[item.recurring.interval], price: { unit_amount: pence, recurring: { interval: item.recurring.interval } } }] }, default_payment_method: this.id("pm"), asked: s.asked.subscription_data };
      this.subs.set(sub.id, sub);
      this.bill(sub, "paid", pence);
      s.subscription = sub.id;
    }
    return s.asked.success_url.replace("{CHECKOUT_SESSION_ID}", id);
  }

  /** Money taken: the payment, whose id is on whatever was paid for. */
  took(pence, metadata = {}) {
    const charge = { id: this.id("ch"), amount: pence, refunds: { data: [] }, disputed: false, created: this.seconds(), receipt_url: "https://pay.stripe.com/receipts/pretend" };
    const pi = { id: this.id("pi"), object: "payment_intent", metadata, latest_charge: charge };
    this.intents.set(pi.id, pi);
    return pi.id;
  }

  bill(sub, status, pence = sub.items.data[0].price.unit_amount) {
    const id = this.id("in");
    this.bills.set(id, { id, object: "invoice", subscription: sub.id, status: "open", amount_due: pence, amount_paid: 0, status_transitions: { paid_at: null }, hosted_invoice_url: `https://invoice.stripe.com/i/${id}`, custom_fields: Object.values(sub.asked.invoice_settings.custom_fields) });
    sub.latest_invoice = id;
    if (status === "paid") this.paid(this.bills.get(id));
  }
  paid(bill) {
    Object.assign(bill, { status: "paid", amount_paid: bill.amount_due, status_transitions: { paid_at: this.seconds() }, intent: this.took(bill.amount_due) });
  }
  /** The next month comes, and the card is refused. */
  cardFails(sub = [...this.subs.values()][0]) {
    this.bill(sub, "open");
    sub.status = "past_due";
  }
  settle(id, how) {
    const bill = this.bills.get(id);
    if (!bill) return bad(404, "resource_missing", `No such invoice: '${id}'`);
    if (bill.status !== "open") return bad(400, "invoice_not_editable", `This invoice is ${bill.status}`);
    if (how === "pay" && this.refuses) return bad(402, "card_declined", "Your card was declined.");
    const sub = this.subs.get(bill.subscription);
    if (how === "pay") this.paid(bill);
    else bill.status = "void";
    if (sub.pending_update && sub.latest_invoice === id) {
      if (how === "pay") this.move(sub, sub.pending_update.items);
      sub.pending_update = null;
    }
    if (sub.status === "past_due") sub.status = "active"; // Stripe does this for a torn-up bill too, so end it first
    return json(structuredClone(bill));
  }

  /** A price that exists by itself, found again by its name. */
  price(method, id, given) {
    if (id) return this.prices.has(id) ? json(this.prices.get(id)) : bad(404, "resource_missing", `No such price: '${id}'`);
    if (method === "GET") return list([...this.prices.values()].filter((p) => Object.values(given.lookup_keys ?? {}).includes(p.lookup_key)));
    if ([...this.prices.values()].some((p) => p.lookup_key === given.lookup_key)) return bad(400, "resource_already_exists", "A price already uses that lookup key.");
    if (!given.product_data?.name || !given.recurring?.interval) return bad(400, "parameter_missing", "Missing required param: product_data[name]");
    const price = { id: this.id("price"), object: "price", active: true, lookup_key: given.lookup_key, unit_amount: Number(given.unit_amount), recurring: { interval: given.recurring.interval } };
    this.prices.set(price.id, price);
    return json(price);
  }

  /** What a change of price costs at that second: the new time, less what's left of the time already paid for. */
  owed(sub, { items, proration_date: at }) {
    const odd = Object.keys(items[0]).filter((k) => !["id", "price"].includes(k));
    const was = sub.items.data[0];
    const price = this.prices.get(items[0].price);
    if (odd.length || items[0].id !== was.id || !price) throw new Error("that isn't this subscription's item, with a price that exists");
    if (!(Number(at) >= was.current_period_start && Number(at) <= was.current_period_end)) return null;
    return price.unit_amount - Math.round((was.price.unit_amount * (was.current_period_end - Number(at))) / (was.current_period_end - was.current_period_start));
  }
  preview({ subscription, subscription_details: move, ...odd }) {
    const sub = this.subs.get(subscription);
    if (!sub) return bad(404, "resource_missing", `No such subscription: '${subscription}'`);
    if (Object.keys(odd).length || Object.keys(move).some((k) => !MOVE.includes(k)) || move.proration_behavior !== "always_invoice") throw new Error("a preview of something else");
    const total = this.owed(sub, move);
    return total === null ? bad(400, "invalid_request_error", "proration_date must be inside the current period") : json({ object: "invoice", total, amount_due: total });
  }
  move(sub, items) {
    const item = sub.items.data[0];
    item.price = structuredClone(this.prices.get(items[0].price));
    Object.assign(item, { current_period_start: this.seconds(), current_period_end: this.seconds() + LASTS[item.price.recurring.interval] });
  }
  /** What Stripe does when somebody pays a bill on its page. */
  payBill(url) {
    const got = this.settle(url.split("/").at(-1), "pay");
    if (!got.ok) throw new Error("that bill can't be paid");
  }

  /** Time passes. A month or a year that ends is either the last one or paid for again. */
  later(days) {
    this.clock += days * 86_400_000;
    for (const s of this.subs.values()) {
      const item = s.items.data[0];
      while (s.status === "active" && item.current_period_end <= this.seconds()) {
        if (s.cancel_at && s.cancel_at <= item.current_period_end) s.status = "canceled";
        else {
          item.current_period_start = item.current_period_end;
          item.current_period_end += LASTS[item.price.recurring.interval];
        }
      }
    }
  }

  show(s, expand = {}) {
    const out = structuredClone(s);
    delete out.asked;
    const wants = Object.values(expand).join(" ");
    if (s.payment_intent && wants.includes("payment_intent.latest_charge.refunds")) out.payment_intent = structuredClone(this.intents.get(s.payment_intent));
    if (s.subscription && wants.includes("subscription.latest_invoice")) {
      out.subscription = structuredClone(this.subs.get(s.subscription));
      out.subscription.latest_invoice = structuredClone(this.bills.get(out.subscription.latest_invoice));
    }
    return out;
  }

  search(where, query) {
    const [, field, value] = /^metadata\["(\w+)"\]:"([^"\\]+)"$/.exec(query) ?? [];
    if (!field) throw new Error(`a search Stripe wouldn't understand: ${query}`);
    if (this.behind) return []; // a search can take minutes to notice something new
    return [...where.values()].filter((o) => o.metadata[field] === value).map((o) => structuredClone(o));
  }

  refund({ payment_intent: id }) {
    const charge = this.intents.get(id)?.latest_charge;
    if (!charge) return bad(404, "resource_missing", `No such payment_intent: '${id}'`);
    if (charge.refunds.data.some((r) => r.status === "succeeded")) return bad(400, "charge_already_refunded", "Charge has already been refunded.");
    if (charge.refused) return bad(400, charge.refused, "This can't be refunded.");
    const refund = { id: this.id("re"), object: "refund", status: "succeeded", amount: charge.amount, created: this.seconds() };
    charge.refunds.data.push(refund);
    return json(structuredClone(refund));
  }

  sub(method, id, given) {
    const s = this.subs.get(id);
    if (!s) return bad(404, "resource_missing", `No such subscription: '${id}'`);
    if (given.default_payment_method) s.default_payment_method = given.default_payment_method;
    if (method === "DELETE") Object.assign(s, { status: "canceled" });
    if (method === "POST") {
      if (s.status === "canceled") return bad(400, "resource_missing", "A canceled subscription can only update its cancellation_details and metadata.");
      if (given.cancel_at_period_end) Object.assign(s, given.cancel_at_period_end === "true" ? { cancel_at_period_end: true, cancel_at: s.items.data[0].current_period_end } : { cancel_at_period_end: false, cancel_at: null });
      if (given.cancel_at === "") s.cancel_at = null;
      if (given.items) {
        const odd = Object.keys(given).filter((k) => ![...MOVE, "payment_behavior"].includes(k));
        if (odd.length || given.payment_behavior !== "pending_if_incomplete") return bad(400, "invalid_request_error", `Pending updates don't support ${odd[0]}`);
        const pence = this.owed(s, given);
        if (pence === null) return bad(400, "invalid_request_error", "proration_date must be inside the current period");
        this.bill(s, "open", pence);
        s.pending_update = { expires_at: this.seconds() + 23 * 3600, items: given.items };
        if (!this.checks && !this.refuses) this.settle(s.latest_invoice, "pay");
      }
      Object.assign(s.metadata, given.metadata);
    }
    return json(structuredClone(s));
  }
}
