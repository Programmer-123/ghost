// How the saving is going, in the coach's words. No React.

import { DAY_MS } from "../coach/plan";
import { day } from "../coach/words";
import type { EngineTrouble, Status } from "./engine";

/** Troubles that end by themselves. The others need the coach to do something. */
const PASSING: readonly EngineTrouble[] = ["offline", "later", "busy", "gate", "soon"];

/** One word for the top of every screen, or "" while it isn't known. */
export function shortWords(s: Status): string {
  if (s.signed === null) return "";
  if (!s.signed) return "Sign in";
  if (s.trouble && !PASSING.includes(s.trouble)) return "Not saved";
  return isSaved(s) ? "Saved" : s.trouble ? "Not saved" : "Saving";
}
/** Everything but swing pictures, and something that opens it on another phone. */
export const isSaved = (s: Status) => !s.owed && s.at !== null;

/** When it was, to follow "Saved". */
export function savedWords(at: number, now: number): string {
  const minutes = Math.floor((now - at) / 60_000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes === 1 ? "a minute" : `${minutes} minutes`} ago`;
  return now - at < DAY_MS / 2 ? `at ${clockTime(at)}` : `on ${day(at)}`;
}
export const clockTime = (at: number) => new Date(at).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });

/** For the saving, which carries on by itself. */
export const TROUBLE_WORDS: Record<EngineTrouble, string> = {
  offline: "You're offline. It saves by itself when you're back.",
  later: "Nothing is answering just now. It tries again by itself, and nothing here is lost.",
  busy: "Another device is saving. It tries again by itself, and nothing here is lost.",
  gate: "A lot of coaches are starting at once. It tries again by itself, and nothing here is lost.",
  clash: "This browser is already saving somebody else's players. Sign out there first, then open this again.",
  full: "Your space is full, so some swing pictures are on this device only. Remove a few, or a player who has finished.",
  soon: "That's a lot of swing pictures for one day. The rest go up by themselves over the next few, and they're all on this device.",
  size: "Something here is too big to save. Keep a copy of your players as well, to be safe.",
  last: "That's the only thing that opens your players on another phone, so it stays. Add another first.",
  doors: "That's as many as there can be. Remove one first.",
  gone: "On another of your devices, everything saved was deleted, or this one was shut out. The players here haven't been touched. Carry on, and you can sign in again.",
  newer: "Another of your devices has a newer version of this page. Load this one again and it carries on.",
  locked: "What came back doesn't open with this device's key, so nothing here has been touched. Keep a copy of your players, then write to us.",
};

/** For something they tapped, which doesn't try again unless they do. */
const TAPPED: Partial<Record<EngineTrouble, string>> = {
  offline: "You're offline, so that hasn't happened. Try again when you're back.",
  later: "Nothing is answering just now, so that hasn't happened. Try again in a minute.",
  busy: "That was too much at once, so it hasn't happened. Try again in a minute.",
};
export const tappedWords = (why: EngineTrouble) => TAPPED[why] ?? TROUBLE_WORDS[why];
