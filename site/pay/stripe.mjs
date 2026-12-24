// The few calls this site makes to Stripe, over plain HTTPS. The version is fixed, so a change at Stripe changes nothing
// here until somebody edits this line. Its own library would add a dependency to do the same.

const API = "https://api.stripe.com";
export const VERSION = "2026-12-16.endive";

/** {a: {b: 1}, c: ["x"]} as a[b]=1&c[0]=x, the way Stripe reads it. Things left undefined are left out. */
export function form(params, at = "") {
  return Object.entries(params).flatMap(([k, v]) => {
    const name = at ? `${at}[${k}]` : k;
    if (v === undefined || v === null) return [];
    return typeof v === "object" ? form(v, name) : [[name, String(v)]];
  });
}

export class StripeError extends Error {
  constructor(status, { code, type, message, param } = {}) {
    super(message ?? `Stripe answered ${status}`);
    Object.assign(this, { status, code: code ?? type ?? "unknown", param });
  }
}

/** `key` is a Stripe key. Answers what Stripe sent, or throws a StripeError. A lost answer is asked for once more: each
 *  change carries a key of its own, so Stripe does it once however often it hears about it. */
export function stripe(key, { fetch: ask = fetch, api = API, wait = 400 } = {}) {
  return async (method, path, params = {}) => {
    const body = new URLSearchParams(form(params)).toString();
    const read = method === "GET";
    const request = {
      method,
      headers: { authorization: `Bearer ${key}`, "stripe-version": VERSION, ...(read ? {} : { "content-type": "application/x-www-form-urlencoded", "idempotency-key": crypto.randomUUID() }) },
      ...(read ? {} : { body }),
    };
    const url = `${api}/v1/${path}${read && body ? `?${body}` : ""}`;
    for (let go = 1; ; go += 1) {
      const got = await ask(url, { ...request, signal: AbortSignal.timeout(10_000) }).catch(() => null);
      const answer = await got?.json().catch(() => null);
      if (got?.ok && answer) return answer;
      const again = !got || got.status >= 500 || got.status === 429 || answer?.error?.code === "lock_timeout";
      if (!again || go === 2) throw new StripeError(got?.status ?? 0, answer?.error ?? { code: "no_answer", message: "Stripe didn't answer" });
      await new Promise((done) => setTimeout(done, wait));
    }
  };
}
