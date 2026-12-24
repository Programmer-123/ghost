// What can be sold, and until when a buyer can have their money back. Used by the server, the page builder and the tests.

const EVERY = [null, "month", "year"];
const WORDS = ["name", "line", "small", "money", "next", "agree", "terms", "ask"];

const NUMBERS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
export const inWords = (n) => NUMBERS[n] ?? String(n);

/** offers.json, checked. A mistake in it stops the build rather than reaching a buyer. */
export function settingsFrom({ mode, freePlayers = 0, offers }) {
  const wrong = (what) => {
    throw new Error(`site/pay/offers.json: ${what}`);
  };
  if (!["off", "test", "live"].includes(mode)) wrong(`"mode" is "off", "test" or "live", not ${JSON.stringify(mode)}`);
  if (!Number.isInteger(freePlayers) || freePlayers < 0) wrong('"freePlayers" is a whole number: how many players a coach has before being asked to pay');
  const ids = new Set();
  for (const o of offers) {
    if (!/^[a-z][a-z0-9-]{1,30}$/.test(o.id) || ids.has(o.id)) wrong(`every offer needs its own short id (${JSON.stringify(o.id)})`);
    ids.add(o.id);
    if (!["player", "coach"].includes(o.for)) wrong(`${o.id}: "for" is "player" or "coach"`);
    if (![undefined, true, false].includes(o.link)) wrong(`${o.id}: "link" is true for something only shown to people sent /pay/#${o.id}`);
    if (!EVERY.includes(o.every)) wrong(`${o.id}: "every" is null, "month" or "year"`);
    if (o.pence !== null && !(Number.isInteger(o.pence) && o.pence >= 100 && o.pence <= 200_000)) wrong(`${o.id}: "pence" is null, or whole pence from 100 (£1) to 200000 (£2,000). £40 is 4000`);
    for (const k of WORDS) if (typeof o[k] !== "string") wrong(`${o.id}: "${k}" is missing`);
    if (!Array.isArray(o.includes) || !o.includes.every((l) => typeof l === "string" && l)) wrong(`${o.id}: "includes" is a list of lines`);
    if (!["terms", "coach-terms"].includes(o.terms)) wrong(`${o.id}: "terms" is "terms" or "coach-terms"`);
    if (!Number.isInteger(o.refundDays) || o.refundDays < 0) wrong(`${o.id}: "refundDays" is a whole number`);
    // The law gives someone buying for themselves 14 days. Fewer would be a mistake, not a choice.
    if (o.for === "player" && (o.every || o.refundDays < 14)) wrong(`${o.id}: a player pays once, and has at least 14 days to change their mind`);
  }
  return { mode, freePlayers, offers: offers.map((o) => ({ ...o, line: o.line.replace("{free}", inWords(freePlayers)) })) };
}

/** An offer with no price can't be bought, but somebody who bought it before can still see and cancel their order. */
export const onSale = (settings) => (settings.mode === "off" ? [] : settings.offers.filter((o) => o.pence !== null));

/** The offer that is the same thing, paid for by the month or by the year. */
export const paidBy = (every, offer, offers) => offers.find((o) => o.for === offer?.for && o.every === every);

/** What a year saves, worked out from the two prices so that it can't be wrong when one of them changes. */
export function saving(year, offers) {
  const month = year.every === "year" ? paidBy("month", year, offers) : null;
  const saved = month?.pence ? 12 * month.pence - year.pence : 0;
  if (saved <= 0) return "";
  const months = year.pence / month.pence;
  return Number.isInteger(months) ? `12 months for the price of ${months}` : `${pounds(saved)} less than 12 months paid one by one`;
}

export const pounds = (pence) => `£${pence % 100 ? (pence / 100).toFixed(2) : (pence / 100).toLocaleString("en-GB")}`;

// No I, L, O or U, so a number read off a receipt can't be mistyped into another one.
const LETTERS = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
export const ORDER = /^RG-[0-9A-HJKMNP-TV-Z]{4}-[0-9A-HJKMNP-TV-Z]{4}$/;
export function orderNumber(random = (n) => crypto.getRandomValues(new Uint8Array(n))) {
  const c = [...random(8)].map((b) => LETTERS[b & 31]).join("");
  return `RG-${c.slice(0, 4)}-${c.slice(4)}`;
}
/** What somebody typed, as an order number, or null. */
export function readOrder(typed) {
  const c = String(typed).toUpperCase().replace(/[^0-9A-Z]/g, "").replace(/^RG/, "").replace(/O/g, "0").replace(/[IL]/g, "1");
  const got = `RG-${c.slice(0, 4)}-${c.slice(4)}`;
  return ORDER.test(got) ? got : null;
}

const LONDON = new Intl.DateTimeFormat("en-GB", { timeZone: "Europe/London", year: "numeric", month: "numeric", day: "numeric", hour: "numeric", hourCycle: "h23" });
const inLondon = (at) => Object.fromEntries(LONDON.formatToParts(at).map((p) => [p.type, Number(p.value)]));

/** The last moment to cancel: the end of the day, in London, that many days after the day they paid. */
export function lastMoment(paidAt, days) {
  const { year, month, day } = inLondon(paidAt);
  const after = Date.UTC(year, month - 1, day + days + 1);
  return after - inLondon(after).hour * 3_600_000 - 1; // that midnight is an hour earlier in summer time
}
