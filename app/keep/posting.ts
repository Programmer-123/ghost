// A player's side of a count that goes to their coach by itself. A count is *due* once the player has finished it on a
// page that says where it goes; from then on this phone sends it as soon as it can, and remembers which counts have gone.
// A letter always holds every count this phone has for that coach, so one that never arrives is made good by the next.
//
// One letter waits for each player's phone: a new one takes the place of the last, by a name (`slot`) only this phone
// knows. No React and no browser storage of its own, so posting.test.ts can run it.

import { encode, type Count, type CountId, type Plan } from "../coach/plan";
import { Trouble, api, type Fetch, type Why } from "./api";
import { addressOf, lockLetter } from "./letter";
import { random, toText } from "./lock";

/** What this phone remembers for one plan: its place in the letterbox, the counts that have gone, and those to send. */
type Place = { slot: string; sent: string[]; due: string[] };
export type Posted = Record<string, Place>;
const SLOT = /^[\w-]{22}$/;
/** Twice what a plan holds. */
const MOST = 160;

const names = (v: unknown): string[] => (Array.isArray(v) ? v.filter((c): c is string => typeof c === "string").slice(-MOST) : []);
export function parsePosted(raw: string | null): Posted {
  try {
    const v: unknown = JSON.parse(raw ?? "{}");
    return Object.fromEntries(Object.entries(v && typeof v === "object" ? v : {}).flatMap(([id, o]) => (SLOT.test(o?.slot) ? [[id, { slot: o.slot, sent: names(o.sent), due: names(o.due) }]] : [])));
  } catch {
    return {};
  }
}

/** Which count it is, in a word. */
const nameOf = (c: CountId) => `${c.at / 60_000}${c.kind[0]}${c.other ? "o" : ""}`;
const placeOf = (posted: Posted, id: string): Place => posted[id] ?? { slot: toText(random(16)), sent: [], due: [] };

/** The counts on this phone that the coach hasn't been sent: not in the link they made, and not in a letter since. */
export function unsent(p: Plan, link: Plan, posted: Posted): Count[] {
  const there = new Set([...link.counts.map(nameOf), ...(posted[p.id]?.sent ?? [])]);
  return p.counts.filter((c) => !there.has(nameOf(c)));
}
export const isDue = (p: Plan, posted: Posted) => p.counts.some((c) => posted[p.id]?.due.includes(nameOf(c)));
/** These are to go. */
export function setDue(posted: Posted, id: string, counts: readonly Count[]): Posted {
  const place = placeOf(posted, id);
  return { ...posted, [id]: { ...place, due: [...new Set([...place.due, ...counts.map(nameOf)])] } };
}
/** Everything in this plan has gone. What was counted meanwhile is still due. */
export function setSent(posted: Posted, p: Plan): Posted {
  const place = placeOf(posted, p.id);
  const gone = p.counts.map(nameOf);
  return { ...posted, [p.id]: { slot: place.slot, sent: [...new Set([...place.sent, ...gone])].slice(-MOST), due: place.due.filter((c) => !gone.includes(c)) } };
}
/** Nothing here is waiting to go: there is nowhere for it to. */
export const notDue = (posted: Posted, id: string): Posted => ({ ...posted, [id]: { ...placeOf(posted, id), due: [] } });
export const withoutPosted = (posted: Posted, ids: readonly string[]): Posted => Object.fromEntries(Object.entries(posted).filter(([id]) => !ids.includes(id)));

/** A letter locked and ready to go, so that a phone being put away only has to let go of it. */
export type Letter = { address: string; slot: string; body: string; plan: Plan };
/** Every count this phone has for that coach, who knows their own details. Something in it has to be due. */
export async function writeLetter(fetch: Fetch, posted: Posted, p: Plan): Promise<Letter> {
  const address = p.post!;
  const key = await api(fetch, null).postKey(address);
  if ((await addressOf(key)) !== address) throw new Trouble("gone"); // not the coach's own key, so nobody gets it
  return { address, slot: posted[p.id].slot, body: await lockLetter(key, encode({ ...p, post: undefined, by: undefined })), plan: p };
}
/** `away` = the coach hasn't looked for a week or more. */
export const sendLetter = (fetch: Fetch, l: Letter, last = false): Promise<{ away: boolean }> => api(fetch, null).drop(l.address, l.slot, l.body, last);

/** Troubles that end by themselves. After the others, the player sends the link as they always could. */
export const passing = (why: Why) => why === "offline" || why === "later" || why === "busy";
