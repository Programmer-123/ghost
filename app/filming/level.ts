// Was the phone tipped to one side between two videos? A lean is measured against the picture's own upright, so a
// phone leant 6 degrees over in the second video turns up as 6 degrees of "lean" the player never did (README). This
// finds the same marks on the walls and floor in both pictures, leaving the player out, and says how far the second
// phone was turned against the first. When too few marks agree on one answer it says null, and nothing is guessed.
//
// It says how two phones stood against each other, never whether either was level. Plain sums, no browser, so
// filming.test.ts can run it.

/** A grey picture, one number a pixel, 0 to 255. */
export type Grey = { width: number; height: number; data: ArrayLike<number> };
/** A part of the picture to leave out, as shares of its width and height: the player, who moves. */
export type Box = { x0: number; y0: number; x1: number; y1: number };
export type Turn = {
  /** Degrees the scene is turned in the second picture against the first, clockwise +. Tipping the phone does the opposite. */
  turn: number;
  /** How much bigger the scene is in the second picture. */
  zoom: number;
  /** How far the middle of the scene moved, in picture heights. */
  shift: number;
  /** Marks that agree on this answer. */
  marks: number;
};

/** The long side everything is worked at: enough for a scuff on a wall, quick enough for a phone. */
const LONG = 640;
const MARKS = 700, CELL = 32;
/** A mark is described by GRID x GRID samples, STEP pixels apart, of the smoothed picture round it. */
const GRID = 8, STEP = 5, REACH = Math.ceil(((GRID - 1) / 2) * STEP * 1.45) + 2;
/** The first picture's marks are described at these turns too, so a tipped phone still matches. */
const TURNS = [-10, 0, 10] as const;
/** A match must be this much closer than the next best mark elsewhere. */
const RATIO = 0.8;
/** Marks that agree land within this many pixels of each other. */
const NEAR = 3.5;
/** Fewest agreeing marks to answer, the most the scene may have grown or shrunk, and how widely the marks must be spread. */
export const CLEAR = { marks: 18, zoom: 1.45, spread: 0.12, share: 0.18 } as const;

type Plane = { w: number; h: number; v: Float32Array };

function shrink(g: Grey): Plane {
  const s = Math.min(1, LONG / Math.max(g.width, g.height)), w = Math.round(g.width * s), h = Math.round(g.height * s), v = new Float32Array(w * h);
  for (let y = 0; y < h; y += 1) {
    const y0 = Math.floor((y * g.height) / h), y1 = Math.max(y0 + 1, Math.floor(((y + 1) * g.height) / h));
    for (let x = 0; x < w; x += 1) {
      const x0 = Math.floor((x * g.width) / w), x1 = Math.max(x0 + 1, Math.floor(((x + 1) * g.width) / w));
      let sum = 0;
      for (let j = y0; j < y1; j += 1) for (let i = x0; i < x1; i += 1) sum += g.data[j * g.width + i];
      v[y * w + x] = sum / ((y1 - y0) * (x1 - x0));
    }
  }
  return { w, h, v };
}

/** Each pixel the average of the (2r+1) square round it, twice over. */
function smooth(p: Plane, r: number): Plane {
  let from = p.v;
  for (let pass = 0; pass < 4; pass += 1) {
    const to = new Float32Array(from.length), across = pass % 2 === 0;
    const lines = across ? p.h : p.w, n = across ? p.w : p.h, by = across ? 1 : p.w, next = across ? p.w : 1;
    for (let l = 0; l < lines; l += 1) {
      const at = l * next;
      let sum = 0;
      for (let i = -r; i <= r; i += 1) sum += from[at + Math.min(n - 1, Math.max(0, i)) * by];
      for (let i = 0; i < n; i += 1) {
        to[at + i * by] = sum / (2 * r + 1);
        sum += from[at + Math.min(n - 1, i + r + 1) * by] - from[at + Math.max(0, i - r) * by];
      }
    }
    from = to;
  }
  return { w: p.w, h: p.h, v: from };
}

type Mark = { x: number; y: number; strength: number };

/** Corners and scuffs: places that look different from their surroundings whichever way you move. The strongest few of each patch. */
function marksIn(p: Plane, out: Box | null): Mark[] {
  const { w, h, v } = p, xx = new Float32Array(w * h), yy = new Float32Array(w * h), xy = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y += 1) {
    for (let x = 1; x < w - 1; x += 1) {
      const k = y * w + x, gx = v[k + 1] - v[k - 1], gy = v[k + w] - v[k - w];
      xx[k] = gx * gx; yy[k] = gy * gy; xy[k] = gx * gy;
    }
  }
  const [a, b, c] = [xx, yy, xy].map((q) => smooth({ w, h, v: q }, 2).v);
  const score = new Float32Array(w * h);
  for (let k = 0; k < score.length; k += 1) {
    const half = (a[k] + b[k]) / 2, gap = Math.hypot((a[k] - b[k]) / 2, c[k]);
    score[k] = half - gap; // the weaker direction's strength
  }
  const cells = new Map<number, Mark[]>();
  for (let y = REACH; y < h - REACH; y += 1) {
    for (let x = REACH; x < w - REACH; x += 1) {
      const k = y * w + x, s = score[k];
      if (s < 0.6) continue;
      const u = x / w, t = y / h;
      if (out && u > out.x0 && u < out.x1 && t > out.y0 && t < out.y1) continue;
      let top = true;
      for (let j = -3; j <= 3 && top; j += 1) for (let i = -3; i <= 3; i += 1) if (score[k + j * w + i] > s) { top = false; break; }
      if (!top) continue;
      const cell = Math.floor(y / CELL) * 1000 + Math.floor(x / CELL);
      cells.set(cell, [...(cells.get(cell) ?? []), { x, y, strength: s }]);
    }
  }
  const few = [...cells.values()].flatMap((m) => m.sort((p1, p2) => p2.strength - p1.strength).slice(0, 8));
  return few.sort((p1, p2) => p2.strength - p1.strength).slice(0, MARKS);
}

/** What a mark looks like, turned by `turn` degrees: brightness round it with the average taken out, all marks on one scale. */
function describe(p: Plane, marks: readonly Mark[], turn: number): Float32Array {
  const size = GRID * GRID, out = new Float32Array(marks.length * size), c = Math.cos((turn * Math.PI) / 180), s = Math.sin((turn * Math.PI) / 180);
  marks.forEach((m, i) => {
    let sum = 0;
    for (let j = 0; j < GRID; j += 1) {
      for (let k = 0; k < GRID; k += 1) {
        const dx = (k - (GRID - 1) / 2) * STEP, dy = (j - (GRID - 1) / 2) * STEP, x = m.x + dx * c + dy * s, y = m.y - dx * s + dy * c;
        const x0 = Math.floor(x), y0 = Math.floor(y), a = x - x0, b = y - y0, q = y0 * p.w + x0;
        const value = (p.v[q] * (1 - a) + p.v[q + 1] * a) * (1 - b) + (p.v[q + p.w] * (1 - a) + p.v[q + p.w + 1] * a) * b;
        out[i * size + j * GRID + k] = value;
        sum += value;
      }
    }
    let length = 0;
    for (let k = i * size; k < (i + 1) * size; k += 1) { out[k] -= sum / size; length += out[k] * out[k]; }
    length = Math.sqrt(length) || 1;
    for (let k = i * size; k < (i + 1) * size; k += 1) out[k] /= length;
  });
  return out;
}

type Pair = { ax: number; ay: number; bx: number; by: number };

/** Marks in one picture that look like one mark in the other, and like no other. */
function pairsOf(pa: Plane, ma: readonly Mark[], pb: Plane, mb: readonly Mark[]): Pair[] {
  const size = GRID * GRID, B = describe(pb, mb, 0), best = ma.map(() => ({ j: -1, d: Infinity }));
  const back = mb.map(() => ({ i: -1, d: Infinity })), second = new Float32Array(ma.length).fill(Infinity);
  const far = ((pa.h + pa.w) * 0.3) ** 2; // a mark this far from where it was isn't "about the same spot"
  for (const turn of TURNS) {
    const A = describe(pa, ma, turn);
    for (let i = 0; i < ma.length; i += 1) {
      for (let j = 0; j < mb.length; j += 1) {
        if ((ma[i].x - mb[j].x) ** 2 + (ma[i].y - mb[j].y) ** 2 > far) continue;
        let dot = 0;
        for (let k = 0; k < size; k += 1) dot += A[i * size + k] * B[j * size + k];
        const d = 2 - 2 * dot;
        if (d < best[i].d) {
          if (best[i].j !== j) second[i] = best[i].d;
          best[i] = { j, d };
        } else if (best[i].j !== j && d < second[i]) second[i] = d;
        if (d < back[j].d) back[j] = { i, d };
      }
    }
  }
  return ma.flatMap((m, i) => {
    const { j, d } = best[i];
    return j >= 0 && back[j].i === i && d < second[i] * RATIO * RATIO ? [{ ax: m.x, ay: m.y, bx: mb[j].x, by: mb[j].y }] : [];
  });
}

/** Turn, zoom and shift as x' = c x - s y + e, y' = s x + c y + f. */
type Move = { c: number; s: number; e: number; f: number };
function fit(ps: readonly Pair[]): Move | null {
  const n = ps.length;
  let ax = 0, ay = 0, bx = 0, by = 0;
  for (const p of ps) { ax += p.ax / n; ay += p.ay / n; bx += p.bx / n; by += p.by / n; }
  let c = 0, s = 0, size = 0;
  for (const p of ps) {
    const x = p.ax - ax, y = p.ay - ay, u = p.bx - bx, v = p.by - by;
    c += x * u + y * v; s += x * v - y * u; size += x * x + y * y;
  }
  if (size < 1) return null;
  c /= size; s /= size;
  return { c, s, e: bx - c * ax + s * ay, f: by - s * ax - c * ay };
}
const agreeing = (m: Move, ps: readonly Pair[], near: number) => ps.filter((p) => Math.hypot(m.c * p.ax - m.s * p.ay + m.e - p.bx, m.s * p.ax + m.c * p.ay + m.f - p.by) <= near);

/**
 * How far the scene is turned in the second picture against the first, or null when the two don't clearly show the
 * same place from about the same spot.
 */
export function turnBetween(first: Grey, second: Grey, leaveOut: { first?: Box | null; second?: Box | null } = {}): Turn | null {
  const pa = shrink(first), pb = shrink(second), sa = smooth(pa, 1), sb = smooth(pb, 1);
  const pairs = pairsOf(smooth(pa, 2), marksIn(sa, leaveOut.first ?? null), smooth(pb, 2), marksIn(sb, leaveOut.second ?? null));
  if (pairs.length < CLEAR.marks) return null;
  let seed = 9, best: Pair[] = [];
  const roll = () => (seed = (seed * 48271) % 2147483647) % pairs.length;
  for (let n = 0; n < 1500; n += 1) {
    const p = pairs[roll()], q = pairs[roll()];
    if (Math.hypot(p.ax - q.ax, p.ay - q.ay) < 40) continue;
    const m = fit([p, q]);
    if (!m) continue;
    const zoom = Math.hypot(m.c, m.s);
    if (zoom > CLEAR.zoom || zoom < 1 / CLEAR.zoom) continue;
    const ok = agreeing(m, pairs, NEAR);
    if (ok.length > best.length) best = ok;
  }
  for (let n = 0; n < 4 && best.length >= 2; n += 1) {
    const m = fit(best);
    if (!m) break;
    best = agreeing(m, pairs, NEAR);
  }
  const m = best.length >= CLEAR.marks && best.length >= pairs.length * CLEAR.share ? fit(best) : null;
  if (!m) return null;
  // Marks bunched in one corner fix the place but not the turn.
  const mx = best.reduce((t, p) => t + p.ax, 0) / best.length, my = best.reduce((t, p) => t + p.ay, 0) / best.length;
  if (Math.sqrt(best.reduce((t, p) => t + (p.ax - mx) ** 2 + (p.ay - my) ** 2, 0) / best.length) < CLEAR.spread * pa.h) return null;
  const x = pa.w / 2, y = pa.h / 2;
  return {
    turn: (Math.atan2(m.s, m.c) * 180) / Math.PI,
    zoom: Math.hypot(m.c, m.s),
    shift: Math.hypot(m.c * x - m.s * y + m.e - x, m.s * x + m.c * y + m.f - y) / pa.h,
    marks: best.length,
  };
}
