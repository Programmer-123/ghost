// The prices page: a tap on Pay asks for a payment page and goes to it.

import { el } from "../move/bits";
import { ask, goToStripe, isRunning, readKeys, type Order, type Why } from "./orders";

const SAY: Partial<Record<Why, string>> = {
  closed: "This isn't on sale at the moment. Nothing has been charged.",
  changed: "The price has changed since you opened this page. Reload the page to see the new one.",
  already: "You already pay for this.",
  busy: "That's a lot of tries in one minute. Nothing has been charged. Wait a minute, then try again.",
};
const DOWN = "We couldn't reach Stripe. Nothing has been charged. Try again in a minute.";

// Somebody sent the address of one offer sees that one, and nothing beside it.
const only = document.getElementById(window.location.hash.slice(1))?.closest<HTMLElement>(".offer[hidden]");
if (only) {
  for (const other of document.querySelectorAll(".offer, #none")) if (other !== only) other.remove();
  only.hidden = false;
}
window.addEventListener("hashchange", () => window.location.reload());

const buttons = [...document.querySelectorAll<HTMLButtonElement>("button[data-offer]")];
const words = new Map(buttons.map((b) => [b, b.textContent]));
const free = () => {
  for (const b of buttons) {
    b.disabled = false;
    b.textContent = words.get(b) ?? "Pay";
  }
};

/** Is a monthly or yearly payment already on this phone? A second one, either way, would take the money twice. */
async function already() {
  const mine = await Promise.all(readKeys().map((key) => ask<Order>("look", { key })));
  return mine.some((o) => o.ok && o.offer.every && isRunning(o));
}

for (const button of buttons) {
  const said = button.parentElement!.querySelector<HTMLElement>(".said")!;
  button.addEventListener("click", async () => {
    for (const b of buttons) b.disabled = true; // one payment at a time
    button.textContent = "Opening Stripe";
    said.textContent = "";
    const { offer = "", pence, every } = button.dataset;
    const got = every && (await already()) ? ({ ok: false, why: "already" } as const) : await ask<{ url: string }>("start", { offer, pence: Number(pence) });
    if (got.ok && goToStripe(got.url)) return;
    free();
    said.textContent = (!got.ok && SAY[got.why]) || DOWN;
    if (!got.ok && got.why === "already") said.append(" ", el("a", { href: "../order/" }, "See your order, or change how you pay"));
  });
}
// Coming back with the back button can bring the page back exactly as it was left, with its buttons off.
window.addEventListener("pageshow", (e) => e.persisted && free());

/** While testing: is Stripe set up yet? */
const ready = document.getElementById("ready");
if (ready) {
  ready.textContent = "Checking the Stripe settings.";
  void ask<{ ready: boolean; problems: string[] }>("ready").then((got) => {
    if (!got.ok) ready.textContent = got.why === "closed" ? "Still to do: the site has no Stripe key for testing yet." : "Stripe didn't answer.";
    else ready.textContent = got.ready ? "Stripe is set up. Try a payment." : `Still to do: ${got.problems.join(". ")}.`;
  });
}
