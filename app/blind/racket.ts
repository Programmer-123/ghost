// The body tracker cuts out the player and leaves their racket behind. This finds it: with the phone standing still, the
// empty court can be put together from pictures where the player is somewhere else, and what differs from it and is
// joined to the playing hand is the racket. A phone that moved has no empty court to compare with, so then it says it
// can't. No browser calls, so racket.test.ts can run it.

import type { Patch } from "./place";

/** A colour picture, red green blue for each pixel. */
export type Colour = { w: number; h: number; rgb: Uint8Array };
/** One look at the court, and where the player was in it (1 where they may have been). */
export type Look = { rgb: Uint8Array; player: Uint8Array };
export type Court = {
  w: number;
  h: number;
  /** How far these three colours are from the empty court at a pixel, added up, or 0 where it was never seen empty. */
  differs: (k: number, r: number, g: number, b: number) => number;
  /** Did the phone stand still? */
  still: boolean;
};

/** Pictures the empty court must have been seen in. */
const FEWEST = 4;
/** This far from the empty court is something else, out of 765. Video noise and faint shadows stay under it. */
const ELSE = 66;
/** A step in colour as big as this, two pixels apart, is an edge in the picture: a line, a door, a seam in the wall. */
const STEP = 90;
/** With a phone standing still, no more than this share of the court's edges are out of place in a middling picture. */
const RESTLESS = 0.3;

export function courtFrom(looks: readonly Look[], w: number, h: number): Court {
  const known = new Int16Array(w * h * 3).fill(-1), done = new Uint8Array(w * h);
  const find = (k: number) => {
    done[k] = 1;
    for (let c = 0; c < 3; c += 1) {
      const all: number[] = [];
      for (const { rgb, player } of looks) if (!player[k]) all.push(rgb[k * 3 + c]);
      if (all.length < FEWEST) return;
      known[k * 3 + c] = all.sort((a, b) => a - b)[all.length >> 1];
    }
  };
  const differs = (k: number, r: number, g: number, b: number) => {
    if (!done[k]) find(k);
    return known[k * 3 + 2] < 0 ? 0 : Math.abs(r - known[k * 3]) + Math.abs(g - known[k * 3 + 1]) + Math.abs(b - known[k * 3 + 2]);
  };
  // A plain wall looks the same from anywhere, so only the edges can say whether the phone moved: the upright ones when
  // it turned, the level ones when it tipped.
  const restless = looks.map(({ rgb, player }) => {
    const off = [0, 0], all = [0, 0];
    for (let y = 0; y < h - 2; y += 3) for (let x = y % 2; x < w - 2; x += 2) {
      const k = y * w + x;
      if (player[k]) continue;
      [k + 2, k + 2 * w].forEach((n, way) => {
        if (Math.abs(rgb[k * 3] - rgb[n * 3]) + Math.abs(rgb[k * 3 + 1] - rgb[n * 3 + 1]) + Math.abs(rgb[k * 3 + 2] - rgb[n * 3 + 2]) < STEP) return;
        all[way] += 1;
        if (differs(k, rgb[k * 3], rgb[k * 3 + 1], rgb[k * 3 + 2]) > ELSE) off[way] += 1;
      });
    }
    return Math.max(...all) < 20 ? 1 : Math.max(...all.map((n, way) => (n < 20 ? 0 : off[way] / n)));
  });
  return { w, h, differs, still: looks.length >= FEWEST && restless.sort((a, b) => a - b)[restless.length >> 1] < RESTLESS };
}

export type Hand = { x: number; y: number; /** Hips to shoulders, in pixels: what every distance here is measured in. */ torso: number };
/** As far from the hand as a racket reaches, and how far one must stick out to be one. */
export const REACH = 1.6;
const OUT = 0.45;
/** What's joined to the hand by nothing but court for longer than this isn't held in it. */
const GAP = 0.4;
/** Less than this, in torsos squared, is the ball or a speck. More in all, and it's the light or somebody else. */
const LEAST = 0.012, MOST = 1.3;

/**
 * The racket in one picture, as a patch, or null when there isn't one to see. `piece` is the picture round the hand and
 * `player` the tracker's cut-out over the same pixels, 0 to 255.
 */
export function racketIn(piece: Colour & { x: number; y: number }, player: Uint8Array, hand: Hand, court: Court): Patch | null {
  const { w, h, rgb } = piece, { torso } = hand;
  const hx = hand.x - piece.x, hy = hand.y - piece.y;
  const far = (k: number) => Math.hypot((k % w) - hx, Math.floor(k / w) - hy);
  // Right beside the cut-out is still the player: its edge is soft, and a fringe all round them isn't a racket.
  const theirs = (x: number, y: number) => {
    for (let j = y - 1; j <= y + 1; j += 1) for (let i = x - 1; i <= x + 1; i += 1) if (i >= 0 && j >= 0 && i < w && j < h && player[j * w + i] >= 60) return true;
    return false;
  };
  const other = new Uint8Array(w * h);
  for (let y = 0, k = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1, k += 1) {
      const cx = piece.x + x, cy = piece.y + y;
      if (cx < 0 || cy < 0 || cx >= court.w || cy >= court.h || far(k) > REACH * torso || theirs(x, y)) continue;
      if (court.differs(cy * court.w + cx, rgb[k * 3], rgb[k * 3 + 1], rgb[k * 3 + 2]) > ELSE) other[k] = 1;
    }
  }
  const got = new Uint8Array(w * h);
  let size = 0, out = 0;
  for (const bit of bitsOf(other, w, h)) {
    if (bit.length < LEAST * torso * torso) continue;
    const near = bit.reduce((best, k) => (far(k) < far(best) ? k : best));
    // A thin shaft can vanish in a blur, and a racket can pass behind the player and come out the far side. Either way
    // the line from the hand to it crosses hardly any empty court.
    const line = between(hx, hy, near, w, h);
    if (line.filter((k) => player[k] < 128).length > GAP * torso) continue;
    size += bit.length;
    for (const k of bit) out = Math.max(out, far(k));
    // A pixel wider all round, or a racket seen edge on is too thin to draw.
    for (const k of [...bit, ...line]) for (const n of [k, k - 1, k + 1, k - w, k + w]) if (n >= 0 && n < got.length) got[n] = 255;
  }
  return out < OUT * torso || size > MOST * torso * torso ? null : { x: piece.x, y: piece.y, w, h, v: got };
}

/** The bits that hang together, a step of two apart at most. */
function bitsOf(on: Uint8Array, w: number, h: number): number[][] {
  const seen = new Uint8Array(on.length), bits: number[][] = [];
  for (let from = 0; from < on.length; from += 1) {
    if (!on[from] || seen[from]) continue;
    const bit = [from];
    seen[from] = 1;
    for (let at = 0; at < bit.length; at += 1) {
      const x = bit[at] % w, y = (bit[at] - x) / w;
      for (let j = Math.max(0, y - 2); j <= Math.min(h - 1, y + 2); j += 1) for (let i = Math.max(0, x - 2); i <= Math.min(w - 1, x + 2); i += 1) {
        const n = j * w + i;
        if (on[n] && !seen[n]) { seen[n] = 1; bit.push(n); }
      }
    }
    bits.push(bit);
  }
  return bits;
}

/** The pixels on the straight line from a point to a pixel. */
function between(x: number, y: number, to: number, w: number, h: number): number[] {
  const tx = to % w, ty = Math.floor(to / w), n = Math.ceil(Math.hypot(tx - x, ty - y));
  return Array.from({ length: n }, (_, i) => [Math.round(x + ((tx - x) * i) / n), Math.round(y + ((ty - y) * i) / n)]).flatMap(([i, j]) => (i >= 0 && j >= 0 && i < w && j < h ? [j * w + i] : []));
}
