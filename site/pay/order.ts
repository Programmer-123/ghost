// Your order: what was paid, the receipt, and the button to cancel. Stripe sends a buyer here when they've paid, with the
// order's key in the address. The key is taken out of the address at once, so it isn't in a screenshot or a shared link.

import { el } from "../move/bits";
import { ask, goToStripe, isKey, readKeys, saveKeys, withKey, type Order, type Why } from "./orders";
import { pounds } from "./rules.mjs";

const page = document.getElementById("page")!;
const EMAIL = page.dataset.email ?? "";
const day = (at: number) => new Date(at).toLocaleDateString("en-GB", { timeZone: "Europe/London", day: "numeric", month: "long", year: "numeric" });
const mail = (words: string, number?: string) => el("a", { href: `mailto:${EMAIL}${number ? `?subject=${encodeURIComponent(`Order ${number}`)}` : ""}` }, words);

let keys = readKeys();
const orders = new Map<string, Order>();
let justPaid: string | null = null; // and the one just cancelled, so the page can say what they did
let justCancelled: string | null = null;

const SAY: Partial<Record<Why, string>> = {
  none: "We couldn't find an order with that number and that email. Check both against your receipt.",
  late: "It's too late to do that here.",
  bank: "Your bank is already looking into this payment, so we can't refund it here.",
  closed: "Orders can't be opened at the moment.",
  busy: "That's a lot of tries in one minute. Wait a minute, then try again.",
};
const DOWN = "We couldn't reach Stripe, so nothing has changed. Try again in a minute.";
const sayWhy = (why: Why) => SAY[why] ?? DOWN;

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
      return o.key === justPaid ? ["Paid. Thank you.", o.offer.next] : ["Your order", o.offer.next];
    case "active":
      return o.key === justPaid ? ["Paid. Thank you.", o.offer.next] : ["You're all set", `The next payment is on ${until}.`];
    case "refunded":
      return [o.key === justCancelled ? "Cancelled" : "Refunded", `${pounds(o.pence!)} is on its way back to the card you paid with. Banks usually take 5 to 10 working days.`];
    case "ending":
      return ["Stopped", `You won't be charged again. It's yours until ${until}.`];
    case "unpaid":
      return ["Your last payment didn't go through", "Put in a new card to carry on, or stop paying. Your players stay where they are either way."];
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
    for (const each of box.querySelectorAll("button")) each.disabled = true;
    b.textContent = "One moment";
    const got = await ask<Order>(what, { key: o.key });
    if (got.ok) {
      justPaid = null;
      justCancelled = what === "cancel" ? o.key : null;
      orders.set(o.key, got);
      draw(o.key);
    } else {
      rest();
      said.textContent = sayWhy(got.why);
    }
  };
  /** Asks once more, in place, before anything is cancelled. */
  const sure = (question: string, yes: string, no: string) => {
    const keep = button(no, rest, "plain");
    said.textContent = "";
    actions.replaceChildren(el("p", { className: "sure" }, question), button(yes, (b) => void act("cancel", b)), keep);
    keep.focus();
  };
  function rest() {
    const all: HTMLElement[] = [];
    if (o.state === "ending") all.push(button("Keep paying after all", (b) => void act("resume", b)));
    if (o.state === "unpaid")
      all.push(
        button("Put in a new card", async (b) => {
          b.disabled = true;
          const got = await ask<{ url: string }>("card", { key: o.key });
          if (got.ok && goToStripe(got.url)) return;
          b.disabled = false;
          said.textContent = got.ok ? DOWN : sayWhy(got.why);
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

  box.append(first ? el("h1", { tabIndex: -1 }, title) : el("h2", { tabIndex: -1 }, title), el("p", {}, words), facts(o), actions, said);
  if (o.offer.money && o.state === "paid") box.append(el("p", { className: "small" }, `${o.offer.money} `, mail("Email us", o.number)));
  if (o.state === "paid" && !o.open) box.append(el("p", { className: "small" }, `Your time to change your mind ended on ${day(o.until!)}.`));
  if (o.state !== "unfinished")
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
    if (!got.ok) return void (said.textContent = got.why === "down" ? "We couldn't reach Stripe. Try again in a minute." : sayWhy(got.why));
    keys = withKey(keys, got.key);
    saveKeys(keys);
    orders.set(got.key, got);
    draw(got.key);
  });
  return first
    ? el("section", { className: "one" }, el("h1", { tabIndex: -1 }, "Find your order"), el("p", {}, "The number is on your receipt, and starts with RG."), form)
    : el("details", { className: "one" }, el("summary", {}, "Find another order"), form);
}

/** Draws every order this phone knows, newest first, then moves to the one that changed. */
function draw(at?: string) {
  const known = keys.flatMap((k) => orders.get(k) ?? []);
  const boxes = known.map((o, i) => block(o, i === 0));
  page.replaceChildren(...boxes, finder(!known.length));
  const heading = at ? boxes[known.findIndex((o) => o.key === at)]?.querySelector<HTMLElement>("h1, h2") : null;
  heading?.focus();
}

async function start() {
  const here = new URL(window.location.href);
  const paid = here.searchParams.get("paid");
  if (paid !== null) window.history.replaceState(null, "", here.pathname);
  if (isKey(paid)) {
    justPaid = paid;
    keys = withKey(keys, paid);
    saveKeys(keys);
  }
  if (!keys.length) return draw();
  page.replaceChildren(el("section", { className: "one" }, el("h1", {}, "Your order"), el("p", { role: "status" }, "Looking it up.")));
  const got = await Promise.all(keys.map(async (key) => ({ key, answer: await ask<Order>("look", { key }) })));
  const down = got.some(({ answer }) => !answer.ok && answer.why !== "none");
  // A payment page left half way isn't an order, unless it's the one they have just come from.
  for (const { key, answer } of got) if (answer.ok && (answer.state !== "unfinished" || key === justPaid)) orders.set(key, answer);
  if (!down) {
    keys = keys.filter((k) => orders.has(k));
    saveKeys(keys.filter((k) => orders.get(k)?.state !== "unfinished"));
  } else if (!orders.size) {
    const again = button("Try again", () => window.location.reload());
    return page.replaceChildren(el("section", { className: "one" }, el("h1", {}, "We can't look that up right now"), el("p", {}, "Stripe isn't answering. Your order is safe, and nothing about it has changed."), el("div", { className: "actions" }, again)));
  }
  draw(justPaid ?? undefined);
}
void start();
