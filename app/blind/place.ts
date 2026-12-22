// Puts every swing in the same frame: the player the same size, their feet on the same line, in the same number of
// cells, whichever video it came from. How near the phone stood, and how sharp its picture was, would otherwise give
// the video away. No browser calls, so place.test.ts can run it.

import { LM, SEEN, type Pose } from "../swing/measure";
import { grid, type Grid } from "./outline";

/**
 * What is read round each hit, ms from it: about 15 pictures a second while the racket goes back, 30 from there to just
 * past the hit, and 15 for the follow-through.
 */
export const MOMENTS: readonly number[] = [
  ...Array.from({ length: 8 }, (_, i) => -900 + i * (1000 / 15)),
  ...Array.from({ length: 19 }, (_, i) => -400 + i * (1000 / 30)),
  ...Array.from({ length: 3 }, (_, i) => 200 + (i + 1) * (1000 / 15)),
].map(Math.round);

/** A player's body is shoulders to ankles, and everything is drawn in shares of that. Cells to one body: */
const CELLS = 90;
/** How much is drawn, in bodies: room for a racket at full stretch either side and overhead. */
const WIDE = 2.8, HIGH = 1.8, UNDER = 0.14;
export const VIEW = { w: Math.round(WIDE * CELLS), h: Math.round(HIGH * CELLS) } as const;

/** Where the floor is drawn, in cells from the top: just under the ankles. */
export const FLOOR = Math.round((HIGH - UNDER + 0.05) * CELLS);

/** A piece of a picture, in its own pixels from `x`, `y`: how sure we are of each that it's the player. */
export type Patch = { x: number; y: number; w: number; h: number; v: Uint8Array };
/** Where one swing sits in its pictures, all in pixels: `body` long, and the middle and the floor at a time. */
export type Place = { body: number; middle: (t: number) => number; floor: (t: number) => number };

const at = (sorted: readonly number[], share: number) => sorted[Math.min(sorted.length - 1, Math.floor(share * sorted.length))];

/** The straight line that fits best, or the middle when there's too little to fit. */
function line(points: readonly (readonly [number, number])[]): (t: number) => number {
  const n = points.length, mt = points.reduce((s, p) => s + p[0], 0) / n, mv = points.reduce((s, p) => s + p[1], 0) / n;
  const over = points.reduce((s, p) => s + (p[0] - mt) ** 2, 0), rise = over ? points.reduce((s, p) => s + (p[0] - mt) * (p[1] - mv), 0) / over : 0;
  return (t) => mv + rise * (t - mt);
}

/** Further than this across the picture in one swing, in bodies, and the view goes along with the player. */
const TRAVEL = 0.75;

/** Where a swing sits, from its bodies. `w` and `h` are the picture's size. Null when too little of the player was seen. */
export function placeOf(poses: readonly Pose[], w: number, h: number): Place | null {
  const seen = (p: Pose, ...i: number[]) => i.every((k) => (p.p[k]?.v ?? 0) >= SEEN);
  const apart = (p: Pose, a: number, b: number) => Math.hypot((p.p[a].x - p.p[b].x) * w, (p.p[a].y - p.p[b].y) * h);
  const mid = (p: Pose, a: number, b: number) => ({ x: ((p.p[a].x + p.p[b].x) / 2) * w, y: ((p.p[a].y + p.p[b].y) / 2) * h });
  const torsos: number[] = [], thighs: number[] = [], shins: number[] = [];
  const hips: [number, number][] = [], feet: [number, number][] = [];
  for (const p of poses) {
    if (seen(p, LM.lHip, LM.rHip)) {
      const hip = mid(p, LM.lHip, LM.rHip);
      hips.push([p.t, hip.x]);
      if (seen(p, LM.lShoulder, LM.rShoulder)) {
        const sh = mid(p, LM.lShoulder, LM.rShoulder);
        torsos.push(Math.hypot(sh.x - hip.x, sh.y - hip.y));
      }
    }
    for (const [hip, knee, ankle] of [[LM.lHip, LM.lKnee, LM.lAnkle], [LM.rHip, LM.rKnee, LM.rAnkle]]) {
      if (seen(p, hip, knee)) thighs.push(apart(p, hip, knee));
      if (seen(p, knee, ankle)) shins.push(apart(p, knee, ankle));
    }
    const low = [LM.lAnkle, LM.rAnkle].filter((k) => seen(p, k)).map((k) => p.p[k].y * h);
    if (low.length) feet.push([p.t, Math.max(...low)]);
  }
  if (Math.min(torsos.length, thighs.length, shins.length, feet.length) < 5) return null;
  // A part pointing at the camera looks short and never long, so its real length is near the most it ever showed.
  const long = (all: number[]) => at(all.sort((a, b) => a - b), 0.9);
  const body = long(torsos) + long(thighs) + long(shins);
  const xs = hips.map(([, x]) => x), going = Math.max(...xs) - Math.min(...xs) > TRAVEL * body;
  const middle = (Math.max(...xs) + Math.min(...xs)) / 2, floor = at(feet.map(([, y]) => y).sort((a, b) => a - b), 0.8);
  return { body, middle: going ? line(hips) : () => middle, floor: going ? line(feet) : () => floor };
}

/** One picture's patch in the shared frame. */
export function put(patch: Patch, place: Place, t: number): Grid {
  const out = grid(VIEW.w, VIEW.h), cell = place.body / CELLS;
  const x0 = place.middle(t) - (WIDE / 2) * place.body - patch.x, y0 = place.floor(t) - (HIGH - UNDER) * place.body - patch.y;
  const get = (x: number, y: number) => (x < 0 || y < 0 || x >= patch.w || y >= patch.h ? 0 : patch.v[y * patch.w + x]);
  for (let j = 0; j < VIEW.h; j += 1) {
    const y = y0 + (j + 0.5) * cell - 0.5, yy = Math.floor(y), b = y - yy;
    if (yy < -1 || yy >= patch.h) continue;
    for (let i = 0; i < VIEW.w; i += 1) {
      const x = x0 + (i + 0.5) * cell - 0.5, xx = Math.floor(x), a = x - xx;
      if (xx < -1 || xx >= patch.w) continue;
      out.v[j * VIEW.w + i] = ((get(xx, yy) * (1 - a) + get(xx + 1, yy) * a) * (1 - b) + (get(xx, yy + 1) * (1 - a) + get(xx + 1, yy + 1) * a) * b) / 255;
    }
  }
  return out;
}

