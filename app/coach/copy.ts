// One file with a coach's players, their matches, swing pictures and body checks, and the coach's own details in it, for a new
// phone, a laptop, or a browser that has cleared itself: an iPhone empties a page nobody has tapped for seven days
// (webkit.org/tracking-prevention). What comes back is checked field by field, as a link is, because a file can come
// from anyone. No React, so copy.test.ts can run it.

import { readMatch, type Match } from "../game/match";
import { readBody } from "../swing/read-kept";
import type { Kept, Side } from "../swing/store";
import { INKS, TOOLS, keepIn, type Mark, type Point } from "./frame";
import { DAY_MS, called, merge, parseStore, planOf, putBack, putPlan, sameName, underName, unsigned, type Plan, type Store } from "./plan";
import { SLOTS, type Slot, type Still } from "./stills";

/** One picture, and whose it is. */
export type Owned = { id: string; slot: Slot; still: Still };
/** One video's body check, and whose it is. */
export type OwnedBody = { id: string; side: Side; kept: Kept };
export type Copied = { store: Store; stills: Owned[]; bodies: OwnedBody[]; /** Tapped in, with each player's name in them. */ matches: Match[]; /** The coach's own. */ photo: Blob | null };

const MOST_BYTES = 300_000_000;
const MOST_SIDE = 4096;
const MOST_POINTS = 5000;
/** The most letters a coach's photo takes up: one this page made is a tenth of it. */
const MOST_PHOTO = 2_000_000;

async function toText(image: Blob): Promise<string> {
  const bytes = new Uint8Array(await image.arrayBuffer());
  let out = "";
  for (let i = 0; i < bytes.length; i += 0x8000) out += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(out);
}

/** The file's text. Made-up players and matches are left out. */
export async function writeCopy(store: Store, stills: readonly Owned[], checks: readonly OwnedBody[] = [], photo: Blob | null = null, matches: readonly Match[] = []): Promise<string> {
  const played = matches.filter((m) => !m.sample);
  const pictures = await Promise.all(stills.map(async ({ id, slot, still }) => ({ id, slot, ...still, image: await toText(still.image) })));
  const bodies = await Promise.all(checks.map(async ({ id, side, kept }) => ({ id, side, body: kept.body, frame: await toText(kept.frame) })));
  return JSON.stringify({ ghost: "players", coach: store.coach, by: store.by, was: store.was, ...(photo ? { photo: await toText(photo) } : {}), plans: store.plans.filter((p) => !p.sample), ...(store.teams ? { teams: store.teams } : {}), pictures, ...(bodies.length ? { bodies } : {}), ...(played.length ? { matches: played } : {}) });
}

const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
const number = (v: unknown): number => (typeof v === "number" && Number.isFinite(v) ? v : NaN);

function readMark(v: unknown): Mark[] {
  const o = (v ?? {}) as Record<string, unknown>;
  const ink = INKS.find((i) => i === o.ink);
  const tool = TOOLS.find((t) => t === o.tool);
  const at = list(o.at).slice(0, MOST_POINTS).map((p): Point => [number(list(p)[0]), number(list(p)[1])]);
  return ink && tool && at.length >= 2 && !at.flat().some(Number.isNaN) ? [{ ink, tool, at }] : [];
}

/** What each kind of picture starts with. */
const STARTS = { "image/jpeg": [0xff, 0xd8], "image/png": [0x89, 0x50, 0x4e, 0x47] } as const;
/** Every kept picture is a JPEG, but for a coach's badge, which can be a PNG. Nothing else is let in as one. */
function readImage(v: unknown, types: readonly (keyof typeof STARTS)[]): Blob | null {
  if (typeof v !== "string") return null;
  try {
    const bytes = Uint8Array.from(atob(v), (c) => c.charCodeAt(0));
    const type = types.find((t) => STARTS[t].every((b, i) => bytes[i] === b));
    return type ? new Blob([bytes], { type }) : null;
  } catch {
    return null;
  }
}
const readJpeg = (v: unknown) => readImage(v, ["image/jpeg"]);

function readPicture(v: unknown): Owned[] {
  const o = (v ?? {}) as Record<string, unknown>;
  const slot = SLOTS.find((s) => s === o.slot);
  const [w, h] = [number(o.w), number(o.h)];
  const view = (o.view ?? {}) as Record<string, unknown>;
  const [zoom, x, y] = [number(view.zoom), number(view.x), number(view.y)];
  if (typeof o.id !== "string" || !slot || !(w >= 1 && w <= MOST_SIDE && h >= 1 && h <= MOST_SIDE) || Number.isNaN(zoom + x + y)) return [];
  const image = readJpeg(o.image);
  return image ? [{ id: o.id, slot, still: { image, w, h, view: keepIn({ zoom, x, y }, { w, h }), marks: list(o.marks).flatMap(readMark), ...(Number.isNaN(number(o.of)) ? {} : { of: number(o.of) }) } }] : [];
}

function readCheck(v: unknown): OwnedBody[] {
  const o = (v ?? {}) as Record<string, unknown>;
  const [body, frame] = [readBody(o.body), readJpeg(o.frame)];
  return typeof o.id === "string" && (o.side === "before" || o.side === "after") && body && frame ? [{ id: o.id, side: o.side, kept: { body, frame } }] : [];
}

/** What is in a copy, or null when the file isn't one. */
export async function readCopy(file: Blob): Promise<Copied | null> {
  if (file.size > MOST_BYTES) return null;
  const text = await file.text();
  let v: Record<string, unknown>;
  try {
    v = JSON.parse(text);
  } catch {
    return null;
  }
  if (v?.ghost !== "players") return null;
  const store = unsigned(parseStore(JSON.stringify({ coach: v.coach, by: v.by, was: v.was, plans: v.plans, teams: v.teams })));
  const known = (o: { id: string }) => Boolean(planOf(store, o.id));
  const photo = typeof v.photo === "string" && v.photo.length <= MOST_PHOTO ? readImage(v.photo, ["image/jpeg", "image/png"]) : null;
  return { store, stills: list(v.pictures).flatMap(readPicture).filter(known), bodies: list(v.bodies).flatMap(readCheck).filter(known), matches: list(v.matches).flatMap((m) => readMatch(m) ?? []).filter((m) => !m.sample), photo };
}

/** Two copies of one player: every count from both, this browser's words where it has some, and ended if either is. */
function join(mine: Plan, theirs: Plan): Plan {
  const both = merge(mine, theirs);
  return {
    ...both,
    ...(mine.cue ? {} : { fix: theirs.fix, cue: theirs.cue, drill: theirs.drill }),
    ...(mine.ended || theirs.ended ? { ended: true } : {}),
  };
}

/** Is this copy from the coach whose browser it is? Another coach's players can come in without their number and face. */
export const sameOwner = (store: Store, copy: Store) => !store.coach || namesOf(copy).some((n) => namesOf(store).some((o) => sameName(n, o)));
const namesOf = (s: Store) => [s.coach, ...(s.was ?? [])].filter(Boolean);

/** This browser's players and teams with the copy's added to them, and the coach's details where it has none. */
export function bring(store: Store, copy: Store): Store {
  const all = copy.plans.reduce((s, p) => {
    const mine = planOf(s, p.id);
    return putPlan(s, mine ? join(mine, p) : underName(s, p));
  }, store);
  const teams = [...(store.teams ?? []), ...(copy.teams ?? []).filter((t) => !store.teams?.some((o) => o.id === t.id))];
  const mine = sameOwner(store, copy);
  const next = { ...called(putBack(all, teams.map((t) => t.id)), store.coach || copy.coach, mine ? namesOf(copy) : []), ...(teams.length ? { teams } : {}) };
  return mine && copy.by ? { ...next, by: { ...copy.by, ...store.by } } : next;
}

/** How long a coach can go without a copy before the page says so: an iPhone may clear the page after seven days. */
export const COPY_DAYS = 6;

/**
 * Is a new copy due? Only when there is something real to lose: a count, a match, or a player set up, that no copy has,
 * and the oldest of them has been here a while. `since` and `matches` are how many the last copy doesn't have.
 */
export function copyDue(store: Store, now: number, matches: readonly Match[] = []): { since: number; matches?: number } | null {
  const last = store.copied ?? 0;
  const plans = store.plans.filter((p) => !p.sample);
  const fresh = plans.flatMap((p) => p.counts.filter((c) => c.at > last));
  const played = matches.filter((m) => !m.sample && m.at > last);
  const oldest = Math.min(...fresh.map((c) => c.at), ...played.map((m) => m.at), ...plans.filter((p) => p.made > last).map((p) => p.made));
  return Number.isFinite(oldest) && now - Math.max(oldest, last) >= COPY_DAYS * DAY_MS ? { since: fresh.length, ...(played.length ? { matches: played.length } : {}) } : null;
}
