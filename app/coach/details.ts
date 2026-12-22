// What players see of their coach besides the name: one line, a WhatsApp number and a booking page. The coach types
// them once. They go in the links and reports the coach sends, and they are checked again when a link is opened, because
// a link can come from anyone. No React, no browser calls and nothing imported, so details.test.ts can run it and
// plan.ts can use it.

export type Details = {
  /** One line under the name: "Head coach, Wimbledon Squash". */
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
  return { value, trouble: value ? "" : at.length > MOST_ADDRESS ? "That address is too long. Look for a shorter one to share." : "That isn't a web page's address. It looks like calendly.com/your-name." };
}

/** Whose page it is, for beside the button. The end of a host says who runs it, so a long one loses its start. */
export function hostOf(book: string, most = 40): string {
  const host = new URL(book).host.replace(/^www\./, "");
  return host.length > most ? `\u2026${host.slice(1 - most)}` : host;
}

// ---- in a link ----------------------------------------------------------------------------------------------------

/** As short as they go: the line, the number as a number and the address without its https, with 0 for one that isn't
 *  there and nothing after the last that is. Null when there are none. */
export function packed(d: Details | undefined): (string | number)[] | null {
  const all = [d?.line || 0, Number(d?.phone ?? 0), d?.book?.slice(HTTPS.length) || 0];
  while (all.length && !all[all.length - 1]) all.pop();
  return all.length ? all : null;
}
/** The same back again, not checked yet: readPlan does that. */
export const unpacked = (v: unknown): Record<keyof Details, unknown> | null =>
  Array.isArray(v) ? { line: v[0], phone: typeof v[1] === "number" ? String(v[1]) : "", book: typeof v[2] === "string" ? `${HTTPS}${v[2]}` : "" } : null;
