// One file with a coach's players in it, their swing pictures, their body checks and their blind checks, for a new
// phone, a laptop, or a browser that has cleared itself: an iPhone empties a page nobody has tapped for seven days
// (webkit.org/tracking-prevention). What comes back is checked field by field, as a link is, because a file can come
// from anyone. No React, so copy.test.ts can run it.

import { readDone, type Done } from "../blind/trial";
import { readBody } from "../swing/read-kept";
import type { Kept, Side } from "../swing/store";
import { INKS, TOOLS, keepIn, type Mark, type Point } from "./frame";
import { DAY_MS, merge, parseStore, planOf, putBack, putPlan, type Plan, type Store } from "./plan";
import { SLOTS, type Slot, type Still } from "./stills";

/** One picture, and whose it is. */
export type Owned = { id: string; slot: Slot; still: Still };
/** One video's body check, and whose it is. */
export type OwnedBody = { id: string; side: Side; kept: Kept };
/** A blind check, and whose it is. */
export type OwnedBlind = { id: string; done: Done };
export type Copied = { store: Store; stills: Owned[]; bodies: OwnedBody[]; blind: OwnedBlind[] };

const MOST_BYTES = 300_000_000;
const MOST_SIDE = 4096;
const MOST_POINTS = 5000;
const MOST_LEFT = 200;

async function toText(image: Blob): Promise<string> {
  const bytes = new Uint8Array(await image.arrayBuffer());
  let out = "";
  for (let i = 0; i < bytes.length; i += 0x8000) out += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(out);
}

/** The file's text. Made-up players are left out. */
export async function writeCopy(store: Store, stills: readonly Owned[], checks: readonly OwnedBody[] = [], blind: readonly OwnedBlind[] = []): Promise<string> {
  const pictures = await Promise.all(stills.map(async ({ id, slot, still }) => ({ id, slot, ...still, image: await toText(still.image) })));
  const bodies = await Promise.all(checks.map(async ({ id, side, kept }) => ({ id, side, body: kept.body, frame: await toText(kept.frame), left: kept.left, frozen: kept.frozen })));
  return JSON.stringify({ ghost: "players", coach: store.coach, plans: store.plans.filter((p) => !p.sample), ...(store.teams ? { teams: store.teams } : {}), pictures, ...(bodies.length ? { bodies } : {}), ...(blind.length ? { blind } : {}) });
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

/** Every kept picture is a JPEG, and nothing else is let in as one. */
function readJpeg(v: unknown): Blob | null {
  if (typeof v !== "string") return null;
  try {
    const bytes = Uint8Array.from(atob(v), (c) => c.charCodeAt(0));
    return bytes[0] === 0xff && bytes[1] === 0xd8 ? new Blob([bytes], { type: "image/jpeg" }) : null;
  } catch {
    return null;
  }
}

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
  // How many swings were left out. Not in a copy made before that was counted, and then nothing is said about it.
  const count = (name: "left" | "frozen") => (Number.isInteger(o[name]) && number(o[name]) >= 0 && number(o[name]) <= MOST_LEFT ? { [name]: number(o[name]) } : {});
  return typeof o.id === "string" && (o.side === "before" || o.side === "after") && body && frame ? [{ id: o.id, side: o.side, kept: { body, frame, ...count("left"), ...count("frozen") } }] : [];
}

function readBlind(v: unknown): OwnedBlind[] {
  const o = (v ?? {}) as Record<string, unknown>;
  const done = readDone(o.done);
  return typeof o.id === "string" && done ? [{ id: o.id, done }] : [];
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
  const store = parseStore(JSON.stringify({ coach: v.coach, plans: v.plans, teams: v.teams }));
  const known = (o: { id: string }) => Boolean(planOf(store, o.id));
  return { store, stills: list(v.pictures).flatMap(readPicture).filter(known), bodies: list(v.bodies).flatMap(readCheck).filter(known), blind: list(v.blind).flatMap(readBlind).filter(known) };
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

/** This browser's players and teams with the copy's added to them. */
export function bring(store: Store, copy: Store): Store {
  const all = copy.plans.reduce((s, p) => {
    const mine = planOf(s, p.id);
    return putPlan(s, mine ? join(mine, p) : p);
  }, store);
  const teams = [...(store.teams ?? []), ...(copy.teams ?? []).filter((t) => !store.teams?.some((o) => o.id === t.id))];
  return { ...putBack(all, teams.map((t) => t.id)), coach: store.coach || copy.coach, ...(teams.length ? { teams } : {}) };
}

/** How long a coach can go without a copy before the page says so: an iPhone may clear the page after seven days. */
export const COPY_DAYS = 6;

/**
 * Is a new copy due? Only when there is something real to lose: a count, or a player set up, that no copy has, and the
 * oldest of them has been here a while. `since` is how many counts the last copy doesn't have.
 */
export function copyDue(store: Store, now: number): { since: number } | null {
  const last = store.copied ?? 0;
  const plans = store.plans.filter((p) => !p.sample);
  const fresh = plans.flatMap((p) => p.counts.filter((c) => c.at > last));
  const oldest = Math.min(...fresh.map((c) => c.at), ...plans.filter((p) => p.made > last).map((p) => p.made));
  return Number.isFinite(oldest) && now - Math.max(oldest, last) >= COPY_DAYS * DAY_MS ? { since: fresh.length } : null;
}
