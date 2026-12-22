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

const SESSION = ["mode", "line_items", "allowed_payment_method_types", "adaptive_pricing", "locale", "consent_collection", "custom_text", "custom_fields", "phone_number_collection", "metadata", "subscription_data", "payment_intent_data", "success_url", "cancel_url"];
const MONTH = 30 * 86_400;

export class FakeStripe {
  constructor({ key = "rk_test_pretend", at = Date.now(), check = process.env.STRIPE_MOCK } = {}) {
    Object.assign(this, { key, clock: at, check, n: 0, sessions: new Map(), intents: new Map(), subs: new Map(), done: new Map(), asked: [], denied: new Set(), down: 0, termsSet: true });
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
    const area = `${method === "GET" ? "read" : "write"} ${what === "billing_portal" ? "portal" : what === "checkout" ? "checkout" : what}`;
    if (this.denied.has(area)) return bad(403, "more_permissions_required", "The provided key does not have the required permissions");
    if (path === "checkout/sessions" && method === "POST") return this.newSession(given);
    if (path === "checkout/sessions") {
      const found = [...this.sessions.values()].filter((s) => (given.payment_intent ? s.payment_intent === given.payment_intent : s.subscription === given.subscription && s.subscription));
      return list(found.map((s) => this.show(s)));
    }
    if (what === "checkout") return this.sessions.has(more) ? json(this.show(this.sessions.get(more), given.expand)) : bad(404, "resource_missing", `No such checkout.session: '${more}'`);
    if (path === "payment_intents/search") return list(this.search(this.intents, given.query));
    if (path === "subscriptions/search") return list(this.search(this.subs, given.query));
    if (path === "charges" || path === "invoices") return list([]);
    if (path === "refunds") return this.refund(given);
    if (what === "subscriptions") return this.sub(method, id, given);
    if (path === "billing_portal/sessions") return [...this.subs.values()].some((s) => s.customer === given.customer) ? json({ object: "billing_portal.session", url: "https://billing.stripe.com/p/session/test_pretend" }) : bad(404, "resource_missing", "No such customer");
    return bad(404, "unknown_url", `Unrecognized request URL (${method} ${path})`);
  }

  newSession(given) {
    const odd = Object.keys(given).filter((k) => !SESSION.includes(k));
    if (odd.length) return bad(400, "parameter_unknown", `Received unknown parameter: ${odd[0]}`);
    if (given.consent_collection?.terms_of_service === "required" && !this.termsSet) return bad(400, "invalid_request_error", "You cannot collect consent to your terms of service unless a URL is set in the Stripe Dashboard");
    const id = `cs_${this.key.includes("_live_") ? "live" : "test"}_${this.id("a").replace("_", "")}`;
    const s = { id, object: "checkout.session", livemode: id.startsWith("cs_live"), status: "open", payment_status: "unpaid", mode: given.mode, metadata: given.metadata, customer: null, customer_details: null, payment_intent: null, subscription: null, url: `https://checkout.stripe.com/c/pay/${id}`, asked: given };
    this.sessions.set(id, s);
    return json(this.show(s));
  }

  /** What Stripe does when the buyer presses Pay on its page. */
  payFor(id, { email = "buyer@example.com" } = {}) {
    const s = this.sessions.get(id);
    const item = s.asked.line_items[0].price_data;
    const pence = Number(item.unit_amount);
    s.status = "complete";
    s.payment_status = "paid";
    s.customer_details = { email, name: "Pretend Buyer" };
    const charge = { id: this.id("ch"), amount: pence, amount_refunded: 0, refunded: false, disputed: false, created: this.seconds(), receipt_url: "https://pay.stripe.com/receipts/pretend" };
    if (s.mode === "payment") {
      const pi = { id: this.id("pi"), object: "payment_intent", metadata: s.asked.payment_intent_data.metadata, latest_charge: charge };
      this.intents.set(pi.id, pi);
      s.payment_intent = pi.id;
    } else {
      s.customer = this.id("cus");
      const sub = { id: this.id("sub"), object: "subscription", customer: s.customer, status: "active", metadata: { ...s.asked.subscription_data.metadata }, start_date: this.seconds(), cancel_at_period_end: false, cancel_at: null, items: { data: [{ current_period_end: this.seconds() + MONTH, price: { unit_amount: pence, recurring: { interval: item.recurring.interval } } }] }, latest_invoice: { hosted_invoice_url: "https://invoice.stripe.com/i/pretend" } };
      this.subs.set(sub.id, sub);
      s.subscription = sub.id;
    }
    return s.asked.success_url.replace("{CHECKOUT_SESSION_ID}", id);
  }

  /** Time passes. A month that ends is either the last one or paid for again. */
  later(days) {
    this.clock += days * 86_400_000;
    for (const s of this.subs.values()) {
      const item = s.items.data[0];
      while (s.status === "active" && item.current_period_end <= this.seconds()) {
        if (s.cancel_at) s.status = "canceled";
        else item.current_period_end += MONTH;
      }
    }
  }

  show(s, expand = {}) {
    const out = structuredClone(s);
    delete out.asked;
    const wants = Object.values(expand).join(" ");
    if (s.payment_intent && wants.includes("payment_intent.latest_charge")) out.payment_intent = structuredClone(this.intents.get(s.payment_intent));
    if (s.subscription && wants.includes("subscription.latest_invoice")) out.subscription = structuredClone(this.subs.get(s.subscription));
    return out;
  }

  search(where, query) {
    const [, field, value] = /^metadata\["(\w+)"\]:"([^"\\]+)"$/.exec(query) ?? [];
    if (!field) throw new Error(`a search Stripe wouldn't understand: ${query}`);
    return [...where.values()].filter((o) => o.metadata[field] === value).map((o) => structuredClone(o));
  }

  refund({ payment_intent: id }) {
    const charge = this.intents.get(id)?.latest_charge;
    if (!charge) return bad(404, "resource_missing", `No such payment_intent: '${id}'`);
    if (charge.refunded) return bad(400, "charge_already_refunded", "Charge has already been refunded.");
    if (charge.disputed) return bad(400, "charge_disputed", "Charge has been charged back; cannot issue a refund.");
    charge.amount_refunded = charge.amount;
    charge.refunded = true;
    return json({ id: this.id("re"), object: "refund", status: "succeeded", amount: charge.amount });
  }

  sub(method, id, given) {
    const s = this.subs.get(id);
    if (!s) return bad(404, "resource_missing", `No such subscription: '${id}'`);
    if (method === "DELETE") Object.assign(s, { status: "canceled" });
    if (method === "POST") {
      if (s.status === "canceled") return bad(400, "resource_missing", "A canceled subscription can only update its cancellation_details and metadata.");
      if (given.cancel_at_period_end) Object.assign(s, given.cancel_at_period_end === "true" ? { cancel_at_period_end: true, cancel_at: s.items.data[0].current_period_end } : { cancel_at_period_end: false, cancel_at: null });
      if (given.cancel_at === "") s.cancel_at = null;
      Object.assign(s.metadata, given.metadata);
    }
    return json(structuredClone(s));
  }
}
