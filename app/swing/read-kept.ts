// A kept body check read back from a file, checked field by field, because a file can come from anyone. What it can't
// be sure of is left out, and a number the page no longer shows is dropped. No React, so app/coach/copy.test.ts runs it.

import type { Body, Moving, View } from "./body";
import type { NoContact, Refused } from "./contact";
import { LM, METRICS, WHY, type MetricId, type Spot, type Summary, type SwingRead, type Told, type Why } from "./measure";

type Loose = Record<string, unknown>;
const obj = (v: unknown): Loose => (v && typeof v === "object" ? (v as Loose) : {});
const list = (v: unknown, most: number): unknown[] => (Array.isArray(v) ? v.slice(0, most) : []);
const num = (v: unknown, from = -1e6, to = 1e6): number | null => (typeof v === "number" && v >= from && v <= to ? v : null);
const why = (v: unknown): Why | null => (typeof v === "string" && Object.hasOwn(WHY, v) ? (v as Why) : null);
const way = (v: unknown): -1 | 0 | 1 => (v === 1 ? 1 : v === -1 ? -1 : 0);

const TOLD: readonly Told[] = ["left", "right", "neither"];

const MOST_SWINGS = 200;
/** More pictures of one swing than the tracker ever reads. */
const MOST_PICTURES = 200;
const DAY = 86_400_000;

function readNumbers(v: unknown): Pick<SwingRead, "values" | "why"> {
  const o = obj(v);
  const values: SwingRead["values"] = {};
  const whys: SwingRead["why"] = {};
  for (const { id } of METRICS) {
    const n = num(obj(o.values)[id]);
    const y = why(obj(o.why)[id]);
    if (n !== null) values[id] = n;
    if (y) whys[id] = y;
  }
  return { values, why: whys };
}

function readSwing(v: unknown): SwingRead[] {
  const o = obj(v);
  const t = num(o.t, 0, DAY);
  if (t === null) return [];
  const turn = num(o.turn, -180, 180);
  const either = obj(o.either);
  const own = way(either.own);
  return [{
    t, forward: way(o.forward), ...readNumbers(o), ...(turn !== null && { turn }),
    ...(either.left && either.right ? { either: { left: readNumbers(either.left), right: readNumbers(either.right), ...(own && { own }) } } : {}),
  }];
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

/** Every point of one picture, or nothing: a point left out would move the ones after it to other joints. */
function readPoints(v: unknown): Spot[] | null {
  const from = list(v, 40);
  const points = from.flatMap(readSpot);
  return points.length === from.length && points.length > LM.rAnkle ? points : null;
}

function readMoving(v: unknown): Moving[] {
  const t = num(obj(v).t, -DAY, DAY);
  const points = readPoints(obj(v).points);
  return t !== null && points ? [{ t, points }] : [];
}

function readShown(v: unknown): Body["shown"] {
  const o = obj(v);
  const t = num(o.t, 0, DAY);
  const points = readPoints(o.points);
  if (t === null || !points) return null;
  const motion = list(o.motion, MOST_PICTURES).flatMap(readMoving);
  return { t, points, forward: way(o.forward), ...(motion.length > 1 && { motion }) };
}

function readView(v: unknown): View | null {
  const o = obj(v);
  const turn = num(o.turn, -180, 180);
  return turn !== null && (o.arm === "near" || o.arm === "far") ? { turn, arm: o.arm } : null;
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
  const view = readView(o.view);
  const told = TOLD.find((w) => w === o.told);
  return {
    made,
    hand: o.hand === "left" ? "left" : "right",
    aspect,
    fps,
    byHand: o.byHand === true,
    swings: list(o.swings, MOST_SWINGS).flatMap(readSwing),
    summary: METRICS.map(({ id }) => readSummary(list(o.summary, 40), id)),
    ...(view && { view }),
    ...(told && { told }),
    // Left out when it isn't there, not made up as empty: without it the body was measured the old way and isn't compared.
    ...(Array.isArray(o.refused) && { refused: list(o.refused, MOST_SWINGS).flatMap(readRefused) }),
    shown: readShown(o.shown),
  };
}
