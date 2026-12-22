// Runs on Cloudflare before a page is sent, and not for scripts, styles, fonts or pictures (run_worker_first in
// wrangler.jsonc). A browser keeps saved players apart for http, https and www, so there is one way in: https, no www.
// It keeps no record of anyone. Under /api/keep/ is the store a signed-in coach's players are saved in, locked. Payments
// answer under /api/pay/, once they are switched on (pay/offers.json).

import address from "./address.json" with { type: "json" };
import { keep, storeOf, who } from "./keep/keep.mjs";
import { follow, leave, pay } from "./pay/pay.mjs";

const HOME = new URL(address.new);

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.protocol !== HOME.protocol || url.host !== HOME.host) {
      url.protocol = HOME.protocol;
      url.port = "";
      url.host = HOME.host;
      return Response.redirect(url.href, 301); // a browser puts the part after # back on by itself, so a plan survives
    }
    // Answers its own mistakes, and no page comes this way. A coach's payment stops before what they saved is deleted, and
    // goes with them to a new id when they shut a lost phone out.
    if (url.pathname.startsWith("/api/keep/")) return keep(request, () => storeOf(env), { leaving: (id) => leave(env, id), moving: (from, to) => follow(env, from, to) });
    if (url.pathname.startsWith("/api/pay/")) {
      const answer = await pay(request, env, { who });
      if (answer) return answer;
    }
    const found = await env.ASSETS.fetch(request);
    const page = new Response(found.body, found);
    // no-transform stops Cloudflare adding its visitor counter to the page. The privacy notice says there isn't one.
    page.headers.set("cache-control", "public, max-age=0, must-revalidate, no-transform");
    return page;
  },
};
