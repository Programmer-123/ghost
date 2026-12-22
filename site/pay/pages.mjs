// /pay/, the prices, and /order/, what a buyer sees of their own order. Neither is made while "mode" in offers.json is
// "off". In "test" they carry a yellow band, nothing links to them and search engines are asked to leave them alone.

import { escape, shell } from "../pages.mjs";
import { onSale, pounds } from "./rules.mjs";

const EVERY = { month: "a month", year: "a year" };
export const PAY_LINKS = [{ at: "pay", link: "Prices" }, { at: "order", link: "Your order" }];

const offerBlock = (o) => `<section class="offer" aria-labelledby="${o.id}">
<p class="for">${o.for === "coach" ? "For coaches" : "For players"}</p>
<h2 id="${o.id}">${escape(o.name)}</h2>
<p>${escape(o.line)}</p>
<p class="price"><strong>${pounds(o.pence)}</strong> <span>${o.every ? EVERY[o.every] : "one payment"}</span></p>
<ul>${o.includes.map((l) => `<li>${escape(l)}</li>`).join("")}</ul>
${o.money ? `<p class="money">${escape(o.money)}</p>\n` : ""}<button type="button" data-offer="${o.id}" data-pence="${o.pence}"${o.every ? ` data-every="${o.every}"` : ""}>Pay ${pounds(o.pence)}${o.every ? ` ${EVERY[o.every]}` : ""}</button>
<p class="said" role="alert"></p>
<p class="small">${escape(o.small)} <a href="../${o.terms}/">Read the terms</a></p>
</section>`;

const band = (mode, page) => (mode === "test" ? `<div class="test" id="test"><p><b>TEST</b> No money moves here. Pay with card 4242 4242 4242 4242, any later date and any three digits.</p>${page === "pay" ? '<p id="ready"></p>' : ""}</div>\n` : "");

/** The two pages. `css` is the names of the styles, `scripts` the names of each page's script, `foot` the line under both. */
export function payPages(settings, { css, scripts, foot, email }) {
  const offers = onSale(settings);
  const index = settings.mode === "live";
  const top = '<a class="mark" href="../" aria-label="Regroove, front page">REGROOVE</a>\n';
  const page = (at, title, main) => ({ at, page: shell({ title: `${title} | Regroove`, up: "../", css, script: scripts[at], index: index && at === "pay", connect: true, body: `${band(settings.mode, at)}${top}${main}\n${foot}` }) });
  const none = "<p>Nothing is on sale at the moment.</p>";
  return [
    page("pay", "Prices", `<main class="pay">
<h1>Prices</h1>
<noscript><p>Turn on JavaScript to pay.</p></noscript>
<div class="offers">
${offers.map(offerBlock).join("\n") || none}
</div>
<p class="small">You pay on Stripe's page, by card, Apple Pay or Google Pay. Your card number goes to Stripe and never to us. <a href="../order/">See or cancel an order</a></p>
</main>`),
    page("order", "Your order", `<main class="order" id="page" data-email="${escape(email)}"><noscript><p>Turn on JavaScript to see your order, or email us its number.</p></noscript></main>`),
  ];
}
