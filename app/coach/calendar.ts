// The re-test, as a day in somebody's own calendar. Nothing here can remind anyone: there's no server to send a
// message and the page isn't open in two weeks, so the phone's calendar does it. The file is made on the phone (RFC
// 5545, iCalendar) and holds the link that brings them back, which works even if the browser has cleared the page.

import { BRAND, BRAND_FILE } from "./brand";
import { TEST_BALLS, nextRetest, retestsOf, type Plan, type Team } from "./plan";
import { day, shotWords } from "./words";

export type Reminder = {
  /** The same one put in twice is one event, where the calendar goes by it. Not every calendar does, so the page never
   *  says a new one takes the old one's place. */
  uid: string;
  /** Any time on the day, on this phone's clock. */
  on: number;
  title: string;
  /** What to do, a line each. */
  notes: readonly string[];
  /** The link that brings them back. */
  url: string;
};

/** Text as a value may hold it: a comma, a semicolon and a backslash have jobs of their own in the file. */
const escaped = (s: string) =>
  s.replace(/\r\n?/g, "\n").replace(/[\u0000-\u0009\u000b-\u001f\u007f]+/g, " ").replace(/[\\;,]/g, "\\$&").replace(/\n/g, "\\n");

const bytesOf = (char: string) => new TextEncoder().encode(char).length;
/** One line cut into pieces of 75 bytes at most, each after the first led by a space, and never through a letter. */
export function fold(line: string): string {
  let [out, used] = ["", 0];
  for (const char of line) {
    const n = bytesOf(char);
    if (used + n > 75) {
      out += "\r\n ";
      used = 1; // the space counts
    }
    out += char;
    used += n;
  }
  return out;
}

const two = (n: number) => String(n).padStart(2, "0");
/** The calendar's day here, not in Greenwich: an all-day event has no time zone. */
const dayOf = (at: number, plus = 0) => {
  const d = new Date(at);
  const on = new Date(d.getFullYear(), d.getMonth(), d.getDate() + plus);
  return `${on.getFullYear()}${two(on.getMonth() + 1)}${two(on.getDate())}`;
};
const stampOf = (at: number) => `${new Date(at).toISOString().slice(0, 19).replace(/[-:]/g, "")}Z`;
/** Which of two with one uid is the newer. Seconds since 2020 always go up, even on a phone that has forgotten how many
 *  it made, and fit the 31 bits a calendar keeps this in. */
const sequenceOf = (at: number) => Math.max(0, Math.floor((at - Date.UTC(2020, 0, 1)) / 1000));

/** The file's text: one all-day event, with an alert at nine that morning. */
export function calendarText(r: Reminder, now: number): string {
  const link = /^https?:\/\/[\x21-\x7e]+$/.test(r.url) ? r.url : "";
  return `${[
    "BEGIN:VCALENDAR",
    "VERSION:2.0",
    `PRODID:-//${BRAND}//Re-test//EN`,
    "CALSCALE:GREGORIAN",
    "BEGIN:VEVENT",
    `UID:${escaped(r.uid)}`,
    `DTSTAMP:${stampOf(now)}`,
    `SEQUENCE:${sequenceOf(now)}`,
    `DTSTART;VALUE=DATE:${dayOf(r.on)}`,
    `DTEND;VALUE=DATE:${dayOf(r.on, 1)}`, // the day after: an all-day event stops as its last day ends
    `SUMMARY:${escaped(r.title)}`,
    `DESCRIPTION:${escaped([...r.notes, link].filter(Boolean).join("\n"))}`,
    ...(link ? [`URL:${link}`] : []),
    "TRANSP:TRANSPARENT", // it doesn't make them look busy all day
    "BEGIN:VALARM",
    "ACTION:DISPLAY",
    `DESCRIPTION:${escaped(r.title)}`,
    "TRIGGER;RELATED=START:PT9H",
    "END:VALARM",
    "END:VEVENT",
    "END:VCALENDAR",
  ].map(fold).join("\r\n")}\r\n`;
}

/** A player's own re-test. The link has their counts in it. */
export function playerReminder(p: Plan, url: string): Reminder | null {
  const on = nextRetest(p);
  if (on === null) return null;
  return {
    uid: `${p.id}-${retestsOf(p).length + 1}@${BRAND_FILE}`, on, url,
    title: `Count ${TEST_BALLS} again: ${shotWords(p)}`,
    notes: [`Same shot, same target, ${TEST_BALLS} balls. See if it moved.`, "This link brings you back, with your counts in it:"],
  };
}

/** The day a captain gets everyone to count again. The link has the whole list in it (list-link.ts), because an iPhone
 *  has cleared the page by then if nobody has tapped it for a week. Without a list it's only the team's link, for a
 *  calendar other people see. A team has one event, so either kind takes the place of the last where a calendar can.
 *  No player is named in what a calendar shows. */
export const teamReminder = (t: Team, on: number, url: string, /** When the list in the link was made. Null = there's none in it. */ listed: number | null): Reminder => ({
  uid: `${t.id}@${BRAND_FILE}`, on, url,
  title: `${t.team.name}: count ${TEST_BALLS} again`,
  notes: [
    `Everyone counts ${TEST_BALLS} of the same shot at the same target, and you see if the team moved.`,
    ...(listed === null
      ? ["On the phone that has the team on it, open this, tap Open your list, then Run a session. If that phone has forgotten them, bring back the copy you kept:"]
      : [`Open this, then Run a session. It has everyone's names and counts from ${day(listed)} in it, to bring them back if your phone has forgotten them, so keep it to yourself:`]),
  ],
});

/** An iPhone, or an iPad, which says it is a Mac. */
const isApplePhone = () => /iP(hone|ad|od)/.test(navigator.userAgent) || (/Mac/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);

/**
 * Hands the file to the calendar. Not the way sendFile (picture.ts) hands over a picture: on an iPhone the share sheet
 * only previews a calendar file, with nothing to add it, and a download opens as plain text. What people report working
 * on a real iPhone, in Safari, is going straight to the file, which opens Calendar's own "Add" sheet over the page:
 * https://github.com/z9bl/gpk-calculator/pull/114 (and 116). WebKit refuses the same as a data: address. Everywhere
 * else it's a download, which opens in whatever calendar the phone or laptop has.
 *
 * TRIED: the download, in Chromium. NOT TRIED by us: a real iPhone, in Safari or from a Home Screen icon, other
 * browsers on an iPhone, and Android's own Calendar. So the page says what to do if nothing opens.
 */
export function openInCalendar(text: string, name: string): "went" | "saved" {
  const url = URL.createObjectURL(new Blob([text], { type: "text/calendar;charset=utf-8" }));
  window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
  if (isApplePhone()) {
    window.location.href = url;
    return "went";
  }
  const a = document.createElement("a");
  a.href = url;
  a.download = `${name}.ics`;
  a.click();
  return "saved";
}
