// Turns "how sure are we that this bit of the picture is the player" into the edge of a plain shape: a few closed
// lines, with nothing in them but where the body was. No clothes, face, court, light or sharpness gets through, which
// is what makes the blind check blind. No browser calls, so outline.test.ts can run it.

/** Numbers from 0 to 1 in rows, `w` across. */
export type Grid = { w: number; h: number; v: Float32Array };
/** One closed line, x then y for each corner, in whole tenths of a cell. */
export type Ring = number[];

export const grid = (w: number, h: number): Grid => ({ w, h, v: new Float32Array(w * h) });
/** Everything at least this sure is the player. */
const EDGE = 0.5;

/** Drops the bits that aren't joined to anything bigger than `least` cells, and fills holes smaller than `hole`. */
export function tidy({ w, h, v }: Grid, least: number, hole: number): Grid {
  const out = v.slice(), seen = new Uint8Array(w * h), bit = new Int32Array(w * h);
  for (let from = 0; from < seen.length; from += 1) {
    if (seen[from]) continue;
    const inside = v[from] >= EDGE;
    let n = 1, edge = false;
    const step = (k: number) => {
      if (seen[k] || v[k] >= EDGE !== inside) return;
      seen[k] = 1;
      bit[n++] = k;
    };
    seen[from] = 1;
    bit[0] = from;
    for (let i = 0; i < n; i += 1) {
      const k = bit[i], x = k % w;
      if (x > 0) step(k - 1); else edge = true;
      if (x < w - 1) step(k + 1); else edge = true;
      if (k >= w) step(k - w); else edge = true;
      if (k < w * (h - 1)) step(k + w); else edge = true;
    }
    if (inside ? n < least : !edge && n < hole) for (let i = 0; i < n; i += 1) out[bit[i]] = inside ? 0 : 1;
  }
  return { w, h, v: out };
}

/** Every cell the average of the three by three round it, so a cut-out's steps don't show. */
export function soften({ w, h, v }: Grid): Grid {
  const across = new Float32Array(v.length), out = new Float32Array(v.length);
  for (let y = 0, k = 0; y < h; y += 1) for (let x = 0; x < w; x += 1, k += 1) across[k] = (x > 0 ? v[k - 1] : 0) + v[k] + (x < w - 1 ? v[k + 1] : 0);
  for (let k = 0; k < v.length; k += 1) out[k] = ((k >= w ? across[k - w] : 0) + across[k] + (k < v.length - w ? across[k + w] : 0)) / 9;
  return { w, h, v: out };
}

/** The lines round everything in the grid (marching squares). A hole is a line too: filled "even-odd", it stays empty. */
export function edges({ w, h, v }: Grid): Ring[] {
  // One cell of nothing all round, so a shape that runs off the side still closes.
  const at = (x: number, y: number) => (x < 0 || y < 0 || x >= w || y >= h ? 0 : v[y * w + x]);
  const next = new Map<number, number>(), where = new Map<number, [number, number]>();
  const wide = w + 2, on = new Uint8Array(wide * (h + 2));
  for (let y = 0, k = 0; y < h; y += 1) for (let x = 0; x < w; x += 1, k += 1) if (v[k] >= EDGE) on[(y + 1) * wide + x + 1] = 1;
  /** The point where the edge crosses between two neighbours, known by the first one and which way the other is. */
  const cross = (x: number, y: number, down: 0 | 1): number => {
    const id = ((y + 1) * wide + x + 1) * 2 + down;
    if (!where.has(id)) {
      const a = at(x, y), b = down ? at(x, y + 1) : at(x + 1, y), t = (EDGE - a) / (b - a);
      where.set(id, down ? [x, y + t] : [x + t, y]);
    }
    return id;
  };
  for (let y = -1; y < h; y += 1) {
    for (let x = -1; x < w; x += 1) {
      const k = (y + 1) * wide + x + 1, a = on[k], b = on[k + 1], c = on[k + wide + 1], d = on[k + wide];
      if (a === b && b === c && c === d) continue;
      const top = () => cross(x, y, 0), right = () => cross(x + 1, y, 1), foot = () => cross(x, y + 1, 0), left = () => cross(x, y, 1);
      // Each line runs with the player on its right, so the end of one is the start of the next.
      const go = (from: number, to: number) => void next.set(from, to);
      if (a && c && !b && !d) { go(left(), top()); go(right(), foot()); }
      else if (b && d && !a && !c) { go(top(), right()); go(foot(), left()); }
      else {
        const start = a && !d ? left() : b && !a ? top() : c && !b ? right() : foot();
        const end = a && !b ? top() : b && !c ? right() : c && !d ? foot() : left();
        go(start, end);
      }
    }
  }
  const rings: Ring[] = [];
  while (next.size) {
    const first = next.keys().next().value!, points: [number, number][] = [];
    for (let k: number | undefined = first; k !== undefined && next.has(k); ) {
      const to: number = next.get(k)!;
      points.push(where.get(k)!);
      next.delete(k);
      k = to;
    }
    if (points.length > 3) rings.push(fewer(points).flatMap(([x, y]) => [Math.round(x * 10), Math.round(y * 10)]));
  }
  return rings;
}

/** How far a corner may move from the true edge, in cells: too little to see, and about a fifth of the corners. */
const SLACK = 0.3;
/** The same line with the corners that hardly bend it taken out (Douglas and Peucker's way). */
function fewer(p: [number, number][]): [number, number][] {
  // A closed line is cut at its first corner and the one furthest from it.
  let far = 0, most = -1;
  p.forEach(([x, y], i) => {
    const d = Math.hypot(x - p[0][0], y - p[0][1]);
    if (d > most) { most = d; far = i; }
  });
  const all = [...p, p[0]], keep = new Set([0, far]), todo: [number, number][] = [[0, far], [far, p.length]];
  while (todo.length) {
    const [i, j] = todo.pop()!, [ax, ay] = all[i], [bx, by] = all[j], long = Math.hypot(bx - ax, by - ay);
    let at = -1, worst = SLACK;
    for (let k = i + 1; k < j; k += 1) {
      const [x, y] = all[k];
      const off = long ? Math.abs((bx - ax) * (ay - y) - (ax - x) * (by - ay)) / long : Math.hypot(x - ax, y - ay);
      if (off > worst) { worst = off; at = k; }
    }
    if (at >= 0) { keep.add(at); todo.push([i, at], [at, j]); }
  }
  return [...keep].sort((a, b) => a - b).map((i) => p[i]);
}

/** The lines as an SVG path, in cells. */
export const pathOf = (rings: readonly Ring[]): string =>
  rings.map((r) => Array.from({ length: r.length / 2 }, (_, i) => `${i ? "L" : "M"}${r[i * 2] / 10} ${r[i * 2 + 1] / 10}`).join("") + "Z").join("");
