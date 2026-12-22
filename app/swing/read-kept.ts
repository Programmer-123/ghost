// A kept body check read back from a file, checked field by field, because a file can come from anyone. What it can't
// be sure of is left out, and a number the page no longer shows is dropped. No React, so app/coach/copy.test.ts runs it.

import type { Body } from "./body";
import type { NoContact, Refused } from "./contact";
import { LM, METRICS, WHY, type MetricId, type Spot, type Summary, type SwingRead, type Why } from "./measure";

type Loose = Record<string, unknown>;
const obj = (v: unknown): Loose => (v && typeof v === "object" ? (v as Loose) : {});
const list = (v: unknown, most: number): unknown[] => (Array.isArray(v) ? v.slice(0, most) : []);
const num = (v: unknown, from = -1e6, to = 1e6): number | null => (typeof v === "number" && v >= from && v <= to ? v : null);
const why = (v: unknown): Why | null => (typeof v === "string" && Object.hasOwn(WHY, v) ? (v as Why) : null);
const way = (v: unknown): -1 | 0 | 1 => (v === 1 ? 1 : v === -1 ? -1 : 0);

const MOST_SWINGS = 200;
const DAY = 86_400_000;

function readSwing(v: unknown): SwingRead[] {
  const o = obj(v);
  const t = num(o.t, 0, DAY);
  if (t === null) return [];
  const values: SwingRead["values"] = {};
  const whys: SwingRead["why"] = {};
  for (const { id } of METRICS) {
    const n = num(obj(o.values)[id]);
    const y = why(obj(o.why)[id]);
    if (n !== null) values[id] = n;
    if (y) whys[id] = y;
  }
  return [{ t, forward: way(o.forward), values, why: whys }];
}

/** One for every number the page shows, so a file with one missing still opens. */
function readSummary(all: unknown[], id: MetricId): Summary {
  const o = obj(all.find((s) => obj(s).id === id));
  const values = list(o.values, MOST_SWINGS).flatMap((x) => num(x) ?? []);
  return { id, read: num(o.read, 0, MOST_SWINGS) ?? 0, of: num(o.of, 0, MOST_SWINGS) ?? 0, middle: num(o.middle), spread: num(o.spread), why: why(o.why), values };
}

function readSpot(v: unknown): Spot[] {
  const [x, y, seen] = [num(obj(v).x, -20, 20), num(obj(v).y, -20, 20), num(obj(v).v, 0, 1.001)];
  return x === null || y === null || seen === null ? [] : [{ x, y, v: seen }];
}

function readShown(v: unknown): Body["shown"] {
  const o = obj(v);
  const t = num(o.t, 0, DAY);
  const points = list(o.points, 40).flatMap(readSpot);
  return t !== null && points.length > LM.rAnkle ? { t, points, forward: way(o.forward) } : null;
}

const REFUSED: Record<NoContact, true> = { still: true, unheard: true, unseen: true, twice: true, mark: true };
function readRefused(v: unknown): Refused[] {
  const heard = num(obj(v).heard, 0, DAY), y = obj(v).why;
  return heard !== null && typeof y === "string" && Object.hasOwn(REFUSED, y) ? [{ heard, why: y as NoContact }] : [];
}

/** A body check with every field checked, or null when it can't be one. */
export function readBody(v: unknown): Body | null {
  const o = obj(v);
  const [made, aspect, fps] = [num(o.made, 0, 1e14), num(o.aspect, 0.05, 20), num(o.fps, 0, 10_000)];
  if (made === null || aspect === null || fps === null || !Array.isArray(o.swings) || !Array.isArray(o.summary)) return null;
  return {
    made,
    hand: o.hand === "left" ? "left" : "right",
    aspect,
    fps,
    byHand: o.byHand === true,
    swings: list(o.swings, MOST_SWINGS).flatMap(readSwing),
    summary: METRICS.map(({ id }) => readSummary(list(o.summary, 40), id)),
    // Left out when it isn't there, not made up as empty: without it the body was measured the old way and isn't compared.
    ...(Array.isArray(o.refused) && { refused: list(o.refused, MOST_SWINGS).flatMap(readRefused) }),
    shown: readShown(o.shown),
  };
}
