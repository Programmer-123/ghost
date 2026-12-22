// Your order: what was paid, the receipt, and the button to cancel. Stripe sends a buyer here when they've paid, or saved a
// new card, with the order's key in the address. It's taken out at once, so it isn't in a screenshot or a shared link.

import { el } from "../move/bits";
import { ask, coach, goToStripe, isKey, readKeys, saveKeys, withKey, type Order, type Why } from "./orders";
import { pounds } from "./rules.mjs";

const page = document.getElementById("page")!;
const EMAIL = page.dataset.email ?? "";
const day = (at: number) => new Date(at).toLocaleDateString("en-GB", { timeZone: "Europe/London", day: "numeric", month: "long", year: "numeric" });
const mail = (words: string, number?: string) => el("a", { href: `mailto:${EMAIL}${number ? `?subject=${encodeURIComponent(`Order ${number}`)}` : ""}` }, words);

let keys = readKeys();
const orders = new Map<string, Order>();
let justPaid: string | null = null; // and the one just cancelled, so the page can say what they did
let justCancelled: string | null = null;
let justCharged: string | null = null;
let signedIn = false;
let account: string | null = null; // the monthly payment on the account of whoever is signed in. It's shown, and not kept on this phone
let justLinked = false;
const RUNNING = ["active", "ending", "unpaid"];

const BUSY = "That's a lot of tries in one minute. Wait a minute, then try again.";
/** Why something wasn't done. Each one ends with a way to write to us. */
const NOT_DONE: Partial<Record<Why, string>> = {
  late: "It's too late to do that here.",
  bank: "Your bank is already looking into this payment, so we can't refund it here.",
  byhand: "Stripe can't send this one back by itself. We'll refund it another way.",
  declined: "The new card was turned down, so nothing has been paid. Try another card, or ask your bank.",
  taken: "This payment is already on another coach's account.",
  signin: "You're not signed in any more. Sign in on the coach page, then try again.",
};
/** An answer can get lost after the thing is done, so this never says that nothing has changed. */
const LOST = "We couldn't check whether that went through. Reload this page in a minute to see.";

/** Fills the red line under the buttons. */
function tell(said: HTMLElement, why: Why, number: string) {
  if (why === "busy") said.replaceChildren(BUSY);
  else said.replaceChildren(NOT_DONE[why] ?? LOST, " ", mail("Email us", number));
}

const button = (words: string, press: (b: HTMLButtonElement) => void, className = "") => {
  const b = el("button", { type: "button", className }, words);
  b.addEventListener("click", () => press(b));
  return b;
};

/** The heading and the sentence under it. */
function telling(o: Order): [string, string] {
  const until = o.until ? day(o.until) : "";
  switch (o.state) {
    case "paid":
      return [o.key === justPaid ? "Paid. Thank you." : "Your order", o.offer.next];
    case "active":
      if (o.key === justCharged) return ["Paid. Thank you.", `We'll use your new card from now on. The next payment is on ${until}.`];
      return o.key === justPaid ? ["Paid. Thank you.", o.offer.next] : ["You're all set", `The next payment is on ${until}.`];
    case "refunded":
      return [o.key === justCancelled ? "Cancelled" : "Refunded", `We sent ${pounds(o.back!)} back to the card you paid with${o.backAt && o.key !== justCancelled ? ` on ${day(o.backAt)}` : ""}. Banks usually take 5 to 10 working days.`];
    case "stuck":
      return ["Your refund didn't arrive", "Your bank sent the money back to us, often because the card has been closed. Email us and we'll pay you another way."];
    case "ending":
      return ["Stopped", `You won't be charged again. It's yours until ${until}.`];
    case "unpaid":
      return ["Your last payment didn't go through", `Pay ${pounds(o.pence!)} with a new card to carry on, or stop paying. Your players stay where they are either way.`];
    case "ended":
      return ["This has ended", "You won't be charged again. Your players stay where they are."];
    case "unfinished":
      return ["This payment wasn't finished", "You haven't been charged."];
  }
}

function facts(o: Order) {
  const rows: [string, string][] = [["Order", o.number], ["For", o.offer.name]];
  if (o.pence) rows.push(["Price", pounds(o.pence) + (o.offer.every ? ` a ${o.offer.every}` : "")]);
  if (o.at) rows.push([o.offer.every ? "Since" : "Paid", day(o.at)]);
  if (o.back && o.state !== "refunded") rows.push(["Refunded", pounds(o.back)]);
  if (o.state === "paid" && o.open) rows.push(["Cancel by", day(o.until!)]);
  return el("dl", {}, ...rows.map(([k, v]) => el("div", {}, el("dt", {}, k), el("dd", {}, v))));
}

function block(o: Order, first: boolean): HTMLElement {
  const [title, words] = telling(o);
  const box = el("section", { className: "one" });
  const said = el("p", { className: "said", role: "alert" });
  const actions = el("div", { className: "actions" });

  /** Does one thing, then draws what Stripe says is true now. */
  const act = async (what: "cancel" | "resume", b: HTMLButtonElement) => {
    const all = box.querySelectorAll("button");
    for (const each of all) each.disabled = true;
    b.textContent = "One moment";
    const got = await ask<Order>(what, { key: o.key });
    if (got.ok) {
      justPaid = null;
      justCancelled = what === "cancel" ? o.key : null;
      orders.set(o.key, got);
      draw(o.key);
    } else {
      for (const each of all) each.disabled = false;
      rest();
      tell(said, got.why, o.number);
    }
  };
  /** Asks once more, in place, before anything is cancelled. */
  const sure = (question: string, yes: string, no: string) => {
    const keep = button(no, rest, "plain");
    said.textContent = "";
    actions.replaceChildren(el("p", { className: "sure" }, question), button(yes, (b) => void act("cancel", b)), keep);
    keep.focus();
  };
  /** Puts a payment made without signing in on the coach's account. */
  const add = async (b: HTMLButtonElement) => {
    b.disabled = true;
    said.textContent = "";
    const got = await ask<Order>("link", { key: o.key });
    b.disabled = false;
    if (!got.ok) return tell(said, got.why, o.number);
    account = o.key;
    justLinked = true;
    orders.set(o.key, got);
    draw(o.key);
  };
  function rest() {
    const all: HTMLElement[] = [];
    if (o.state === "ending") all.push(button("Keep paying after all", (b) => void act("resume", b)));
    if (o.state === "unpaid")
      all.push(
        button("Pay with a new card", async (b) => {
          b.disabled = true;
          said.textContent = "";
          const got = await ask<{ url: string }>("card", { key: o.key });
          if (got.ok && goToStripe(got.url)) return;
          b.disabled = false;
          said.textContent = !got.ok && got.why === "busy" ? BUSY : "We couldn't open Stripe's page. Nothing has been charged. Try again in a minute.";
        }),
      );
    if (o.receipt?.startsWith("https://")) all.push(el("a", { className: "button plain", href: o.receipt, target: "_blank", rel: "noopener noreferrer" }, "Receipt"));
    if (o.state === "paid" && o.open) all.push(button("Cancel and get a refund", () => sure(`Cancel this order and get ${pounds(o.pence! - (o.back ?? 0))} back?`, "Yes, cancel it", "Keep my order"), "plain"));
    if (o.state === "active") all.push(button("Stop paying", () => sure(`Stop paying? You keep it until ${day(o.until!)}, and you won't be charged again.`, "Yes, stop", "Keep paying"), "plain"));
    if (o.state === "unpaid") all.push(button("Stop paying", () => sure("Stop now? You won't be charged again.", "Yes, stop", "Not yet"), "plain"));
    if (o.state === "unfinished") all.push(el("a", { className: "button", href: "../pay/" }, "See the prices"));
    actions.replaceChildren(...all);
  }
  rest();

  box.append(first ? el("h1", { tabIndex: -1 }, title) : el("h2", { tabIndex: -1 }, title), ...(words ? [el("p", {}, words)] : []), facts(o), actions, said);
  if (o.state === "stuck") actions.prepend(el("a", { className: "button", href: mail("", o.number).href }, "Email us"));
  if (o.offer.money && o.state === "paid") box.append(el("p", { className: "small" }, `${o.offer.money} `, mail("Email us", o.number)));
  if (o.state === "paid" && !o.open) box.append(el("p", { className: "small" }, `Your time to change your mind ended on ${day(o.until!)}. The `, el("a", { href: `../${o.offer.terms}/` }, "terms"), " say when you can still have your money back."));
  if (signedIn && !account && o.offer.every && RUNNING.includes(o.state)) box.append(el("p", { className: "small" }, "You're signed in, and this payment isn't on your account yet. ", button("Add it to my account", (b) => void add(b), "word")));
  if (o.key === account) box.append(el("p", { className: "small", role: justLinked ? "status" : null }, "This is on your account, so it's here on every device you sign in on."));
  if (o.state !== "unfinished" && keys.includes(o.key))
    box.append(
      el(
        "p",
        { className: "small" },
        "Keep the order number. With your email address, it opens this page on any phone. ",
        button("Forget it on this phone", () => {
          keys = keys.filter((k) => k !== o.key);
          saveKeys(keys);
          orders.delete(o.key);
          draw();
        }, "word"),
      ),
    );
  return box;
}

function finder(first: boolean) {
  const field = (id: string, type: string, fills: string) => {
    const input = document.createElement("input");
    Object.assign(input, { id, type, required: true });
    input.setAttribute("autocomplete", fills);
    return input;
  };
  const number = field("number", "text", "off");
  number.placeholder = "RG-0000-0000";
  number.autocapitalize = "characters";
  number.spellcheck = false;
  const email = field("email", "email", "email");
  const said = el("p", { className: "said", role: "alert" });
  const go = el("button", { type: "submit" }, "Find it");
  const form = document.createElement("form");
  form.className = "find";
  form.append(el("label", { htmlFor: "number" }, "Order number"), number, el("label", { htmlFor: "email" }, "The email you paid with"), email, go, said);
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    go.disabled = true;
    said.textContent = "";
    const got = await ask<Order>("find", { number: number.value, email: email.value });
    go.disabled = false;
    if (!got.ok) return void (said.textContent = got.why === "none" ? "We couldn't find an order with that number and that email. Check both against your receipt. If you've only just paid, wait a few minutes and try again." : got.why === "busy" ? BUSY : "We can't look that up right now. Try again in a minute.");
    keys = withKey(keys, got.key);
    saveKeys(keys);
    orders.set(got.key, got);
    draw(got.key);
  });
  return first
    ? el("section", { className: "one" }, el("h1", { tabIndex: -1 }, "Find your order"), el("p", {}, "The number starts with RG. It's on your receipt, and on the page you saw when you'd paid."), form)
    : el("details", { className: "one" }, el("summary", {}, "Find another order"), form);
}

/** Draws every order this phone knows, newest first, then moves to the one that changed. The one on the coach's account
 *  comes before them, on a phone that hasn't seen it. */
function draw(at?: string) {
  const known = (account && !keys.includes(account) ? [account, ...keys] : keys).flatMap((k) => orders.get(k) ?? []);
  const boxes = known.map((o, i) => block(o, i === 0));
  page.replaceChildren(...boxes, finder(!known.length));
  const heading = at ? boxes[known.findIndex((o) => o.key === at)]?.querySelector<HTMLElement>("h1, h2") : null;
  heading?.focus();
}

async function start() {
  const here = new URL(window.location.href);
  const [paid, order, card] = ["paid", "order", "card"].map((k) => here.searchParams.get(k));
  if (here.search) window.history.replaceState(null, "", here.pathname);
  const from = isKey(paid) ? paid : isKey(order) && isKey(card) ? order : null; // the order they've just come back from Stripe with
  if (from) {
    if (from === paid) justPaid = from;
    keys = withKey(keys, from);
    saveKeys(keys);
  }
  signedIn = (await coach()) !== null;
  if (!keys.length && !signedIn) return draw();
  const wait = (words: string) => page.replaceChildren(el("section", { className: "one" }, el("h1", {}, "Your order"), el("p", { role: "status" }, words)));
  let refused: Why | null = null;
  if (from && from !== paid) {
    wait("Paying with your new card.");
    const got = await ask<Order>("charge", { key: from, card });
    if (got.ok) justCharged = from;
    else refused = got.why;
  }
  wait("Looking it up.");
  const [plan, ...got] = await Promise.all([signedIn ? ask<Order | { state: "none" }>("plan") : null, ...keys.map(async (key) => ({ key, answer: await ask<Order>("look", { key }) }))]);
  if (plan?.ok && plan.state !== "none") {
    account = plan.key;
    orders.set(plan.key, plan);
  }
  signedIn &&= plan?.ok === true; // the server may not know them any more
  const down = got.some(({ answer }) => !answer.ok && answer.why !== "none") || (plan?.ok === false && plan.why !== "signin");
  // A payment page left half way isn't an order, unless it's the one they have just come from.
  for (const { key, answer } of got) if (answer.ok && (answer.state !== "unfinished" || key === justPaid)) orders.set(key, answer);
  if (!down) {
    keys = keys.filter((k) => orders.has(k));
    saveKeys(keys.filter((k) => orders.get(k)?.state !== "unfinished"));
  } else if (!orders.size) {
    const again = button("Try again", () => window.location.reload());
    return page.replaceChildren(el("section", { className: "one" }, el("h1", {}, "We can't look that up right now"), el("p", {}, "Your order is safe. Try again in a few minutes, or ", mail("email us"), " its number."), el("div", { className: "actions" }, again)));
  }
  draw(from ?? undefined);
  const said = refused && page.querySelector<HTMLElement>(".said"); // the order they came back with is the first one
  if (said) tell(said, refused!, orders.get(from!)?.number ?? "");
}
void start();
