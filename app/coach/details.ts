// What players see of their coach besides the name: one line, a WhatsApp number and a booking page. The coach types
// them once. All three go on the reports and pictures the coach makes. Only the number and the page go in a link, and
// they are checked again when it is opened: anyone can change what a link says, so it never carries a club or a face,
// and what it does carry is shown for what it is. No React, no browser calls and nothing imported, so details.test.ts
// can run it and plan.ts can use it.

export type Details = {
  /** One line under the name: "Head coach, your club". */
  line?: string;
  /** Country code and number with nothing round them, as WhatsApp's own links want it: "447700900123". */
  phone?: string;
  /** Always starts with https:// and has a host with a dot in it. */
  book?: string;
};

/** The longest address kept. The longest one a calendar gives out is about 150. */
const MOST_ADDRESS = 200;
const HTTPS = "https://";

// ---- the number ---------------------------------------------------------------------------------------------------

/** The number if it could be one, or "": 7 to 15 digits that start with a country code (E.164). A British number's own
 *  length is known, so one with a digit missing isn't taken either. */
export const phoneFrom = (v: unknown): string =>
  typeof v === "string" && /^[1-9]\d{6,14}$/.test(v) && (!v.startsWith("44") || /^44(7\d{9}|[1-689]\d{8,9})$/.test(v)) ? v : "";

/** What was typed, read, and what is wrong with it when it can't be. Both are "" for an empty field. */
export type Typed = { value: string; trouble: string };

/** A number as people write them: spaces, dashes, brackets, 00 for +, the (0) nobody abroad dials, and the marks nobody
 *  sees that a phone puts round one it copies. A number with no country code is never guessed at: it could be a stranger's. */
export function typedPhone(said: string): Typed {
  const bare = said.normalize("NFKC").replace(/\(0\)/g, "").replace(/[\s\p{Cf}().\-\u2010-\u2015/]/gu, "").replace(/^00/, "+");
  if (!bare) return { value: "", trouble: "" };
  if (!bare.startsWith("+")) return { value: "", trouble: "Start with + and your country code. In the UK, 07700 900123 is +44 7700 900123." };
  const value = phoneFrom(bare.slice(1).replace(/^440/, "44"));
  return { value, trouble: value ? "" : "That isn't a whole number. Check every digit after the country code." };
}

/** Where a country's code ends (E.164): one digit, two, or three for all the rest. */
const CODE = /^(?:1|7|2[07]|3[0-469]|4[013-9]|5[1-8]|6[0-6]|8[1246]|9[0-58]|\d{3})/;
/** How a British number is spaced: a mobile, a two-digit area, a three-digit one, and the rest. */
const BRITISH = [[/^7/, [4, 6]], [/^2/, [2, 4, 4]], [/^(?:[389]|11|1\d1)/, [3, 3, 4]], [/^/, [4, 6]]] as const;

/** A number as it's shown, so whoever taps the button can see who it goes to: spaced, because a wrong digit hides in a
 *  row of twelve. */
export function shownPhone(phone: string): string {
  const code = CODE.exec(phone)?.[0] ?? "";
  let rest = phone.slice(code.length);
  const sizes = code === "44" ? BRITISH.find(([starts]) => starts.test(rest))![1] : code === "1" ? [3, 3, 4] : [];
  const parts = [code];
  // Threes where there is no way of writing it that everybody knows, with no digit left on its own at the end.
  for (let i = 0; rest; i += 1) {
    const size = sizes[i] ?? (rest.length === 4 ? 4 : 3);
    parts.push(rest.slice(0, size));
    rest = rest.slice(size);
  }
  return `+${parts.join(" ")}`;
}

/** The coach's own chat, with `text` ready to send in it. */
export const chatUrl = (phone: string, text = "") => `${HTTPS}wa.me/${phone}${text ? `?text=${encodeURIComponent(text)}` : ""}`;

// ---- the booking page ---------------------------------------------------------------------------------------------

/** The address if it's a real web page's, or "". Anything that isn't https is refused, and so is one with a name before
 *  an @, which can make it look like somebody else's. */
export function bookFrom(v: unknown): string {
  if (typeof v !== "string" || v.length > 2 * MOST_ADDRESS) return "";
  let u: URL;
  try {
    u = new URL(v);
  } catch {
    return "";
  }
  if (u.protocol !== "https:" || u.username || u.password || !/\.([a-z]{2,}|xn--[a-z0-9-]+)$/.test(u.hostname)) return "";
  const at = u.pathname === "/" && !u.search && !u.hash ? u.origin : u.href;
  return at.length <= MOST_ADDRESS ? at : "";
}

export function typedBook(said: string): Typed {
  const at = said.trim();
  if (!at) return { value: "", trouble: "" };
  if (/^http:/i.test(at)) return { value: "", trouble: "That page isn't secure. Use an address that starts with https." };
  const value = bookFrom(/^[a-z][a-z\d+.-]*:/i.test(at) ? at : `${HTTPS}${at}`);
  return { value, trouble: value ? "" : at.length > MOST_ADDRESS ? "That address is too long. Look for a shorter one to share." : "That isn't a web page's address. It looks like yourclub.co.uk/lessons." };
}

/** The address as it's shown on its button: all of it when it's short, or whose page it is. The end of a host says who
 *  runs it, so a long one loses its start. */
export function shownBook(book: string, most = 40): string {
  const { host, pathname, search, hash } = new URL(book);
  const all = `${host}${pathname === "/" && !search && !hash ? "" : `${pathname}${search}${hash}`}`;
  if (all.length <= most) return all;
  return `${host.length > most - 2 ? `\u2026${host.slice(3 - most)}` : host}/\u2026`;
}

// ---- a link that says something else -------------------------------------------------------------------------------

const WAYS = ["phone", "book"] as const;
/** The number or the page in a newer link that would take the place of the one this phone already has, or null when
 *  nothing would. Whoever passes a link on can change it, and the count a player sends would go to them, so the player
 *  is asked first. A coach may add one or take one off: there is nothing to compare it with, or nowhere new to go. */
export function otherWays(had: Details | undefined, now: Details | undefined): Pick<Details, "phone" | "book"> | null {
  if (!had || !now) return null;
  const within = (a: Details, b: Details) => WAYS.every((k) => !a[k] || a[k] === b[k]);
  if (within(had, now) || within(now, had)) return null;
  return Object.fromEntries(WAYS.flatMap((k) => (now[k] && now[k] !== had[k] ? [[k, now[k]]] : [])));
}

// ---- in a link ----------------------------------------------------------------------------------------------------

/** As short as they go: the number as a number, or 0, then the address without its https when there is one. Null when
 *  there is neither. The line stays behind: it names a club, and a link can be changed to name another. */
export function packed(d: Details | undefined): (string | number)[] | null {
  if (!d?.phone && !d?.book) return null;
  return [Number(d.phone ?? 0), ...(d.book ? [d.book.slice(HTTPS.length)] : [])];
}
/** The same back again, not checked yet: readPlan does that. */
export const unpacked = (v: unknown): Record<"phone" | "book", unknown> | null =>
  Array.isArray(v) ? { phone: typeof v[0] === "number" ? String(v[0]) : "", book: typeof v[1] === "string" ? `${HTTPS}${v[1]}` : "" } : null;
