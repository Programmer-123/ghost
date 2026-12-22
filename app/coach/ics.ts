// A reminder for the coach's own calendar: every Monday at nine, with the address of the week. The file is made on the
// phone and holds nobody's name. No React, so ics.test.ts can run it.

/** Commas, semicolons, backslashes and line ends mean something in a calendar file (RFC 5545, 3.3.11). */
const text = (s: string) => s.replace(/[\\;,]/g, "\\$&").replace(/\r?\n/g, "\\n");

/** Lines are at most 75 bytes, and a longer one carries on after a space (RFC 5545, 3.1). */
function fold(line: string): string {
  const out: string[] = [];
  let now = "", size = 0;
  for (const c of line) {
    const bytes = new TextEncoder().encode(c).length;
    if (size + bytes > 75) {
      out.push(now);
      [now, size] = [" ", 1];
    }
    now += c;
    size += bytes;
  }
  return [...out, now].join("\r\n");
}

const two = (n: number) => String(n).padStart(2, "0");
const utc = (at: number) => new Date(at).toISOString().replace(/[-:]|\.\d+/g, "");

/** The next Monday at nine, by this phone's clock: today, when that is still to come. */
export function nextMonday(now: number): Date {
  const d = new Date(now);
  const monday = (add: number) => new Date(d.getFullYear(), d.getMonth(), d.getDate() + add, 9);
  const add = (8 - d.getDay()) % 7;
  return monday(add).getTime() > now ? monday(add) : monday(add + 7);
}

/** The file. Its time has no place in it, so it is nine o'clock wherever the coach is, summer and winter. It has one id,
 *  so a calendar that is given it twice still holds one. */
export function mondayFile({ url, title, host }: { url: string; title: string; /** The site's own, for the id. */ host: string }, now: number): string {
  const at = nextMonday(now);
  return [
    "BEGIN:VCALENDAR", "VERSION:2.0", `PRODID:-//${host}//week//EN`, "CALSCALE:GREGORIAN", "METHOD:PUBLISH",
    "BEGIN:VEVENT", `UID:week@${host}`, `DTSTAMP:${utc(now)}`,
    `DTSTART:${at.getFullYear()}${two(at.getMonth() + 1)}${two(at.getDate())}T090000`, "DURATION:PT10M", "RRULE:FREQ=WEEKLY;BYDAY=MO",
    `SUMMARY:${text(title)}`, `DESCRIPTION:${text(url)}`, `URL:${url}`, "TRANSP:TRANSPARENT",
    "BEGIN:VALARM", "ACTION:DISPLAY", `DESCRIPTION:${text(title)}`, "TRIGGER:PT0M", "END:VALARM",
    "END:VEVENT", "END:VCALENDAR", "",
  ].map(fold).join("\r\n");
}
