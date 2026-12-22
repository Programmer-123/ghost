// Has the phone been knocked since the practice began? A lean is read against the picture's own upright, so a phone
// tipped 6 degrees looks like 6 degrees of lean the player never did. This keeps a small grey copy of the first
// picture and, at each swing, asks whether the background in each corner has shifted. The player is left out. It only
// says "moved" when the corners agree strongly; a dark or blank wall says nothing. No browser calls.

export const SMALL = { w: 160, h: 90 } as const;
export type Small = Float32Array;
/** The player, as shares of the picture. */
export type Box = { x0: number; y0: number; x1: number; y1: number };

/** RGBA pixels of a SMALL picture to grey. */
export function grey(rgba: ArrayLike<number>): Small {
  const out = new Float32Array(SMALL.w * SMALL.h);
  for (let i = 0; i < out.length; i += 1) out[i] = 0.3 * rgba[i * 4] + 0.59 * rgba[i * 4 + 1] + 0.11 * rgba[i * 4 + 2];
  return out;
}

const REACH = 7;
/** A corner must match this much better somewhere else than where it was, and there must be something in it to match. */
const BETTER = 0.6, TEXTURE = 3;
/** Shift that counts, in small pixels: about 1.3% of the picture's width. */
const FAR = 2;

/** Mean difference of a patch when the new picture is shifted, brightness evened out. Null when too much is covered. */
function gap(a: Small, b: Small, x0: number, y0: number, pw: number, ph: number, dx: number, dy: number, out: readonly Box[]): number | null {
  let n = 0, sa = 0, sb = 0;
  const pa: number[] = [], pb: number[] = [];
  for (let y = y0; y < y0 + ph; y += 1) {
    for (let x = x0; x < x0 + pw; x += 1) {
      const X = x + dx, Y = y + dy;
      if (X < 0 || Y < 0 || X >= SMALL.w || Y >= SMALL.h) continue;
      const hid = (px: number, py: number) => out.some((o) => px >= o.x0 * SMALL.w && px <= o.x1 * SMALL.w && py >= o.y0 * SMALL.h && py <= o.y1 * SMALL.h);
      if (hid(x, y) || hid(X, Y)) continue;
      const va = a[y * SMALL.w + x], vb = b[Y * SMALL.w + X];
      pa.push(va); pb.push(vb); sa += va; sb += vb; n += 1;
    }
  }
  if (n < pw * ph * 0.4) return null;
  let sum = 0;
  for (let i = 0; i < n; i += 1) sum += Math.abs(pa[i] - sa / n - (pb[i] - sb / n));
  return sum / n;
}

/** True when at least two corners say the background has shifted, and none of the others says it hasn't. */
export function moved(first: Small, now: Small, players: readonly Box[]): boolean {
  const pw = 52, ph = 34, m = REACH;
  let yes = 0, no = 0;
  for (const [x0, y0] of [[m, m], [SMALL.w - m - pw, m], [m, SMALL.h - m - ph], [SMALL.w - m - pw, SMALL.h - m - ph]]) {
    const here = gap(first, now, x0, y0, pw, ph, 0, 0, players);
    if (here === null) continue;
    let best = here, at = 0, worst = here;
    for (let dy = -REACH; dy <= REACH; dy += 1) {
      for (let dx = -REACH; dx <= REACH; dx += 1) {
        const g = gap(first, now, x0, y0, pw, ph, dx, dy, players);
        if (g === null) continue;
        worst = Math.max(worst, g);
        if (g < best) { best = g; at = Math.hypot(dx, dy); }
      }
    }
    if (worst < TEXTURE) continue; // nothing to go on
    if (at >= FAR && best < here * BETTER) yes += 1;
    else if (at < FAR) no += 1;
  }
  return yes >= 2 && no === 0;
}
