// How the saving is going, in the coach's words. No React.

import { DAY_MS } from "../coach/plan";
import { day } from "../coach/words";
import type { EngineTrouble, Status } from "./engine";

/** Troubles that end by themselves. The others need the coach to do something. */
const PASSING: readonly EngineTrouble[] = ["offline", "later", "busy"];

/** One word for the top of every screen, or "" while it isn't known. */
export function shortWords(s: Status): string {
  if (s.signed === null) return "";
  if (!s.signed) return "Sign in";
  if (s.trouble && !PASSING.includes(s.trouble)) return "Not saved";
  return !s.owed ? "Saved" : s.trouble ? "Not saved" : "Saving";
}

export function savedWords(at: number | null, now: number): string {
  if (at === null) return "";
  const minutes = Math.floor((now - at) / 60_000);
  if (minutes < 1) return "Saved just now";
  if (minutes < 60) return `Saved ${minutes === 1 ? "a minute" : `${minutes} minutes`} ago`;
  return now - at < DAY_MS / 2 ? `Saved at ${clockTime(at)}` : `Saved ${day(at)}`;
}
export const clockTime = (at: number) => new Date(at).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });

export const TROUBLE_WORDS: Record<EngineTrouble, string> = {
  offline: "You're offline. It saves by itself when you're back.",
  later: "Nothing is answering just now. It tries again by itself, and nothing here is lost.",
  busy: "Another device is saving. It tries again by itself, and nothing here is lost.",
  clash: "This browser is already saving somebody else's players. Sign out there first, then open this again.",
  full: "Your space is full, so some swing pictures are on this device only. Remove a few, or a player who has finished.",
  size: "Something here is too big to save. Keep a copy of your players as well, to be safe.",
  gone: "What was saved has been deleted from one of your devices. The players here haven't been touched.",
  newer: "Another of your devices has a newer version of this page. Load this one again and it carries on.",
  locked: "What came back doesn't open with this device's key, so nothing here has been touched. Keep a copy of your players, then write to us.",
};
