// What Cloudflare sends beside each file (out/coach/_headers).

const ALWAYS = ["X-Content-Type-Options: nosniff", "X-Frame-Options: DENY", "Referrer-Policy: no-referrer", "Strict-Transport-Security: max-age=31536000"];
const YEAR = "Cache-Control: public, max-age=31536000, immutable";
// These carry a build's stamp or a fingerprint in their names, so what a name holds never changes. Pages are never kept:
// front-door.mjs says so.
const STAMPED = /^((coach|boot|offline)-\w+\.(js|css)|part-\w+\.js|site-\w+\.css|move\/receive-\w+\.js|pay\/(pay|buy)-\w+\.(js|css)|order\/order-\w+\.js|tracker\/pose-heavy-[\w.]+\.bin)$/;

/** The service worker answers for the site, so it is held to the same promise: it can reach this site and nothing else. */
const WORKER = ["Cache-Control: no-cache", "Content-Security-Policy: default-src 'none'; connect-src 'self'"];

/** The security policy written in a page, which may let it talk to this site and nobody else. */
export function policyOf({ at, page }) {
  const policy = /http-equiv="Content-Security-Policy" content="([^"]+)"/.exec(page)?.[1];
  if (!policy) throw new Error(`${at} has no security policy`);
  const others = policy.split(";").flatMap((rule) => rule.trim().split(/\s+/).slice(1)).filter((from) => !/^('(none|self|wasm-unsafe-eval)'|blob:|data:)$/.test(from));
  if (others.length || !policy.startsWith("default-src 'none'")) throw new Error(`${at} may load or send something elsewhere: ${others.join(" ") || policy}`);
  return policy;
}

/** Each page's own policy goes out as a header too, so a later edit to the page can't quietly drop it. Files are named one
 *  by one and not as "part-*", because Cloudflare sends these with a 404 as well: a phone that asked for a missing file
 *  would remember for a year that there isn't one. */
export const headersFor = (pages, files) =>
  [["/*", ...ALWAYS], ...files.filter((f) => f === "sw.js").map((f) => [`/${f}`, ...WORKER]), ...files.filter((f) => STAMPED.test(f)).sort().map((f) => [`/${f}`, YEAR]), ...files.filter((f) => /^fonts\/.+\.woff2$/.test(f)).sort().map((f) => [`/${f}`, "Cache-Control: public, max-age=2592000"]), ...pages.map((p) => [p.at, `Content-Security-Policy: ${policyOf(p)}`])]
    .map(([at, ...lines]) => `${at}\n${lines.map((l) => `  ${l}\n`).join("")}`).join("");
