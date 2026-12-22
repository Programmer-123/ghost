// One file with a coach's players and their swing pictures in it, for a new phone, a laptop, or a browser that has
// cleared itself: an iPhone empties a page nobody has tapped for seven days (webkit.org/tracking-prevention). What
// comes back is checked field by field, as a link is, because a file can come from anyone. No React, so copy.test.ts
// can run it.

import { INKS, TOOLS, keepIn, type Mark, type Point } from "./frame";
import { merge, parseStore, planOf, putBack, putPlan, type Plan, type Store } from "./plan";
import { SLOTS, type Slot, type Still } from "./stills";

/** One picture, and whose it is. */
export type Owned = { id: string; slot: Slot; still: Still };
export type Copied = { store: Store; stills: Owned[] };

const MOST_BYTES = 300_000_000;
const MOST_SIDE = 4096;
const MOST_POINTS = 5000;

async function toText(image: Blob): Promise<string> {
  const bytes = new Uint8Array(await image.arrayBuffer());
  let out = "";
  for (let i = 0; i < bytes.length; i += 0x8000) out += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(out);
}

/** The file's text. Made-up players are left out. */
export async function writeCopy(store: Store, stills: readonly Owned[]): Promise<string> {
  const pictures = await Promise.all(stills.map(async ({ id, slot, still }) => ({ id, slot, ...still, image: await toText(still.image) })));
  return JSON.stringify({ ghost: "players", coach: store.coach, plans: store.plans.filter((p) => !p.sample), ...(store.teams ? { teams: store.teams } : {}), pictures });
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

function readPicture(v: unknown): Owned[] {
  const o = (v ?? {}) as Record<string, unknown>;
  const slot = SLOTS.find((s) => s === o.slot);
  const [w, h] = [number(o.w), number(o.h)];
  const view = (o.view ?? {}) as Record<string, unknown>;
  const [zoom, x, y] = [number(view.zoom), number(view.x), number(view.y)];
  if (typeof o.id !== "string" || !slot || typeof o.image !== "string" || !(w >= 1 && w <= MOST_SIDE && h >= 1 && h <= MOST_SIDE) || Number.isNaN(zoom + x + y)) return [];
  let bytes: Uint8Array<ArrayBuffer>;
  try {
    bytes = Uint8Array.from(atob(o.image), (c) => c.charCodeAt(0));
  } catch {
    return [];
  }
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return []; // every kept picture is a JPEG
  return [{ id: o.id, slot, still: { image: new Blob([bytes], { type: "image/jpeg" }), w, h, view: keepIn({ zoom, x, y }, { w, h }), marks: list(o.marks).flatMap(readMark) } }];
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
  return { store, stills: list(v.pictures).flatMap(readPicture).filter((s) => planOf(store, s.id)) };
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
