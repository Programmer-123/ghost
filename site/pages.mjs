// The terms and the privacy notice as pages, from the words in site/legal. The seller's own details are never in the
// repository: they come from build settings, and without all three there are no terms, because terms that don't say who
// is selling are worse than none. What happens to a player's name and video needs no seller, so that is always there.

import { readFile } from "node:fs/promises";

export const LEGAL = [
  { at: "terms", file: "player-terms.md", link: "Player terms" },
  { at: "coach-terms", file: "coach-terms.md", link: "Coach terms" },
  { at: "privacy", file: "privacy.md", link: "Privacy" },
];

/** Until there is a seller: where names, videos and links go, at the address the full privacy notice will take over. */
export const KEPT = [{ at: "privacy", file: "kept.md", link: "What stays on your phone" }];
export const legalFor = (seller, keep = false) => (seller ? LEGAL : keep ? KEPT.map((k) => ({ ...k, link: "Privacy" })) : KEPT);

const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
const setting = (env, k) => (env[k] ?? "").trim().replace(/\s+/g, " ");
/** Who to write to, before there is a seller: an email, and the name of whoever runs the site once that is given too. */
export const contactFrom = (env) => ({ name: setting(env, "SELLER_NAME"), email: setting(env, "SELLER_EMAIL") });

/** Name, address and email, or null until all three are there. They come in the order email, name, address. One given
 *  without those before it is a mistake, so it stops the build. */
export function sellerFrom(env) {
  const { name, email } = contactFrom(env);
  const [address, ico] = ["SELLER_ADDRESS", "SELLER_ICO"].map((k) => setting(env, k));
  if (email && !EMAIL.test(email)) throw new Error("SELLER_EMAIL doesn't look like an email address");
  if ((name && !email) || (address && !name)) throw new Error("set SELLER_EMAIL first, then SELLER_NAME, then SELLER_ADDRESS");
  if (!address) return null;
  return { name, address, email, ico: ico ? ` We're registered with the Information Commissioner's Office, number ${ico}.` : "" };
}

export const escape = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const inline = (s) =>
  escape(s)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(.+?)\]\(((?:https:\/\/|\.\.\/)[^\s)]*)\)/g, '<a href="$2">$1</a>')
    .replace(/(^|[\s(])([^\s@<>"(]+@[^\s@<>"]+\.[a-z]{2,})(?=[\s.,)]|$)/gi, '$1<a href="mailto:$2">$2</a>');
const cells = (row) => row.replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

/** Just what site/legal uses: headings, paragraphs, one-line list items, quotes and tables. */
export function html(markdown) {
  return markdown.trim().split(/\n{2,}/).map((block) => {
    const lines = block.split("\n");
    const heading = /^(#{1,2}) (.+)$/.exec(block);
    if (heading) return `<h${heading[1].length}>${inline(heading[2])}</h${heading[1].length}>`;
    if (lines.every((l) => l.startsWith("- "))) return `<ul>${lines.map((l) => `<li>${inline(l.slice(2))}</li>`).join("")}</ul>`;
    if (lines.every((l) => /^\d+\. /.test(l))) return `<ol>${lines.map((l) => `<li>${inline(l.replace(/^\d+\. /, ""))}</li>`).join("")}</ol>`;
    if (lines.every((l) => l.startsWith(">"))) return `<blockquote>${html(lines.map((l) => l.replace(/^> ?/, "")).join("\n"))}</blockquote>`;
    if (lines[0].startsWith("|")) {
      const [head, , ...rows] = lines.map(cells);
      return `<div class="table"><table><thead><tr>${head.map((c) => `<th scope="col">${inline(c)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c, i) => `<td data-label="${escape(head[i])}">${inline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
    }
    return `<p>${inline(lines.join(" "))}</p>`;
  }).join("\n");
}

/** Lines that start with [pay] are only for a site that takes payments, [email] for one with an address to write to,
 *  [name] for one that says who runs it, and [keep] for one where a coach can save their players. [no pay] and [no keep]
 *  are for the others. A line can have two. */
export const only = (words, is) =>
  words.split("\n").flatMap((l) => {
    const [, not, what, rest] = /^\[(no )?(\w+)\] (.*)$/.exec(l) ?? [];
    return !what || !(what in is) ? [l] : Boolean(is[what]) === !not ? [only(rest, is)].filter(Boolean) : [];
  }).join("\n");

/** The words with the seller's details in. A placeholder nothing fills stops the build. */
export function fill(words, seller) {
  return words.replace(/\{(\w+)\}/g, (_, k) => {
    if (!(k in seller)) throw new Error(`nothing to put in {${k}}`);
    return seller[k];
  });
}

/** `more` is other pages to link beside the legal ones: the prices, once anything is for sale. */
export const links = (up, seller, { more = [], keep = false } = {}) => [...more, ...legalFor(seller, keep)].map(({ at, link }) => `<a href="${up}${at}/">${link}</a>`).join("");

/** One plain page. `up` is the way back to the front page, which is also where the styles and fonts are. */
export function shell({ title, up, css, body, script = "", index = true, connect = false }) {
  const policy = `default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self'; ${connect ? "connect-src 'self'; " : ""}base-uri 'none'; form-action 'none'`;
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="${policy}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta name="theme-color" content="#000000">${index ? "" : '\n<meta name="robots" content="noindex">'}
<title>${escape(title)}</title>
<link rel="icon" href="${up}favicon.ico">
${[css].flat().map((c) => `<link rel="stylesheet" href="${up}${c}">`).join("\n")}
</head>
<body class="site">
${body}${script ? `\n<script src="${script}"></script>` : ""}
</body>
</html>
`;
}

/** With `pay`: `free` is how many players a coach has before paying, in words, and `back` the days in which a coach who has
 *  paid for a year can have it all back. `keep` is for a site where a coach can save their players. */
export async function legalPages(dir, seller, css, { pay = false, free = "", back = 0, contact = seller ?? { name: "", email: "" }, more = [], keep = false } = {}) {
  const read = (file) => readFile(new URL(file, dir), "utf8");
  const saved = keep ? await read("saved.md") : ""; // what is said about saving, the same wherever it's said
  return Promise.all(legalFor(seller, keep).map(async ({ at, file, link }) => {
    const all = (await read(file)).replace(/^\[saved\]$/m, () => saved.trim());
    const words = html(fill(only(all, { pay, free, back, email: contact.email, name: contact.name, keep }), { ...(seller ?? contact), free, back }));
    return { at, page: shell({ title: `${link} | Regroove`, up: "../", css, body: `<a class="mark" href="../#/about" aria-label="Regroove, front page">REGROOVE</a>\n<main class="words">\n${words}\n</main>\n${footer(seller, { more, up: "../", keep })}` }) };
  }));
}

export const footer = (seller, { more = [], up = "", keep = false } = {}) => `<footer class="foot">${seller && !up ? `<span>Regroove is run by ${escape(seller.name)}.</span>` : ""}${links(up, seller, { more, keep })}</footer>`;
