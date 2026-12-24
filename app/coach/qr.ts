// A QR code for a link, so a team can scan it off a screen or a noticeboard. Bytes only and the lowest level of error
// correction, which keeps the squares as big as they can be. ISO/IEC 18004. 74 codes from 1 to 2,953 bytes were read
// back by ZXing and match python-qrcode square for square; qr.test.ts holds it to that.

/** Check bytes in each block, and how many blocks, for versions 1 to 40 at level L. */
const CHECKS = [7, 10, 15, 20, 26, 18, 20, 24, 30, 18, 20, 24, 26, 30, 22, 24, 28, 30, 28, 28, 28, 28, 30, 30, 26, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30];
const BLOCKS = [1, 1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 4, 6, 6, 6, 6, 7, 8, 8, 9, 9, 10, 12, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 24, 25];

/** Every byte a version holds, checks included: the squares left once the fixed patterns are drawn. */
function roomIn(v: number): number {
  let bits = (16 * v + 128) * v + 64;
  if (v >= 2) {
    const n = Math.floor(v / 7) + 2;
    bits -= (25 * n - 10) * n - 55;
    if (v >= 7) bits -= 36;
  }
  return Math.floor(bits / 8);
}
const dataIn = (v: number) => roomIn(v) - CHECKS[v - 1] * BLOCKS[v - 1];

/** Multiplying in the field the check bytes are worked out in. */
function times(a: number, b: number): number {
  let z = 0;
  for (let i = 7; i >= 0; i -= 1) z = (z << 1) ^ ((z >>> 7) * 0x11d) ^ (((b >>> i) & 1) * a);
  return z & 0xff;
}
function checker(size: number): number[] {
  const out = Array<number>(size).fill(0);
  out[size - 1] = 1;
  let root = 1;
  for (let i = 0; i < size; i += 1) {
    for (let j = 0; j < size; j += 1) out[j] = times(out[j], root) ^ (out[j + 1] ?? 0);
    root = times(root, 2);
  }
  return out;
}
function checksOf(data: readonly number[], by: readonly number[]): number[] {
  const left = Array<number>(by.length).fill(0);
  for (const byte of data) {
    const f = byte ^ left.shift()!;
    left.push(0);
    for (let i = 0; i < by.length; i += 1) left[i] ^= times(by[i], f);
  }
  return left;
}

/** The bytes in the order they are drawn: the blocks' data woven together, then their checks. */
function woven(data: readonly number[], v: number): number[] {
  const [blocks, size] = [BLOCKS[v - 1], CHECKS[v - 1]];
  const short = Math.floor(roomIn(v) / blocks) - size;
  const shorts = blocks - (roomIn(v) % blocks);
  const by = checker(size);
  let at = 0;
  const parts = Array.from({ length: blocks }, (_, i) => {
    const d = data.slice(at, (at += short + (i < shorts ? 0 : 1)));
    return { d, c: checksOf(d, by) };
  });
  const out: number[] = [];
  for (let i = 0; i <= short; i += 1) for (const { d } of parts) if (i < d.length) out.push(d[i]);
  for (let i = 0; i < size; i += 1) for (const { c } of parts) out.push(c[i]);
  return out;
}

const MASKS: ((x: number, y: number) => boolean)[] = [
  (x, y) => (x + y) % 2 === 0,
  (_, y) => y % 2 === 0,
  (x) => x % 3 === 0,
  (x, y) => (x + y) % 3 === 0,
  (x, y) => (Math.floor(x / 3) + Math.floor(y / 2)) % 2 === 0,
  (x, y) => ((x * y) % 2) + ((x * y) % 3) === 0,
  (x, y) => (((x * y) % 2) + ((x * y) % 3)) % 2 === 0,
  (x, y) => (((x + y) % 2) + ((x * y) % 3)) % 2 === 0,
];

/** How hard a pattern would be to read: long runs, solid squares, lookalikes of the corners, too much of one colour. */
function trouble(m: readonly boolean[][]): number {
  const n = m.length;
  let bad = 0;
  let dark = 0;
  for (const turned of [false, true]) {
    for (let a = 0; a < n; a += 1) {
      const line = Array.from({ length: n }, (_, b) => (turned ? m[b][a] : m[a][b]));
      for (let b = 0, run = 0; b < n; b += 1) {
        run = b && line[b] === line[b - 1] ? run + 1 : 1;
        if (run === 5) bad += 3;
        else if (run > 5) bad += 1;
      }
      const text = line.map(Number).join("");
      for (let b = 0; b + 11 <= n; b += 1) {
        const s = text.slice(b, b + 11);
        if (s === "10111010000" || s === "00001011101") bad += 40;
      }
    }
  }
  for (let y = 0; y < n; y += 1) {
    for (let x = 0; x < n; x += 1) {
      if (m[y][x]) dark += 1;
      if (x && y && m[y][x] === m[y][x - 1] && m[y][x] === m[y - 1][x] && m[y][x] === m[y - 1][x - 1]) bad += 3;
    }
  }
  return bad + 10 * Math.floor(Math.abs((20 * dark) / (n * n) - 10));
}

/** The code's rows, true = dark, with no border. Null when the text is too long for any code. */
export function qrOf(text: string): boolean[][] | null {
  const bytes = [...new TextEncoder().encode(text)];
  const head = (v: number) => (v < 10 ? 8 : 16);
  const v = CHECKS.findIndex((_, i) => 4 + head(i + 1) + 8 * bytes.length <= 8 * dataIn(i + 1)) + 1;
  if (v === 0) return null;

  const bits: number[] = [];
  const put = (value: number, n: number) => {
    for (let i = n - 1; i >= 0; i -= 1) bits.push((value >>> i) & 1);
  };
  put(4, 4);
  put(bytes.length, head(v));
  for (const b of bytes) put(b, 8);
  const room = 8 * dataIn(v);
  put(0, Math.min(4, room - bits.length));
  put(0, (8 - (bits.length % 8)) % 8);
  for (let pad = 0xec; bits.length < room; pad ^= 0xec ^ 0x11) put(pad, 8);
  const drawn = woven(Array.from({ length: bits.length / 8 }, (_, i) => bits.slice(8 * i, 8 * i + 8).reduce((a, b) => 2 * a + b, 0)), v);

  const n = 4 * v + 17;
  const m = Array.from({ length: n }, () => Array<boolean>(n).fill(false));
  const fixed = Array.from({ length: n }, () => Array<boolean>(n).fill(false));
  const set = (x: number, y: number, on: boolean) => {
    if (x < 0 || y < 0 || x >= n || y >= n) return;
    m[y][x] = on;
    fixed[y][x] = true;
  };
  for (let i = 0; i < n; i += 1) {
    set(6, i, i % 2 === 0);
    set(i, 6, i % 2 === 0);
  }
  for (const [cx, cy] of [[3, 3], [n - 4, 3], [3, n - 4]]) {
    for (let dy = -4; dy <= 4; dy += 1) for (let dx = -4; dx <= 4; dx += 1) set(cx + dx, cy + dy, ![2, 4].includes(Math.max(Math.abs(dx), Math.abs(dy))));
  }
  const count = v === 1 ? 0 : Math.floor(v / 7) + 2;
  const step = v === 32 ? 26 : Math.ceil((4 * v + 4) / (2 * count - 2)) * 2;
  const spots = count ? [6, ...Array.from({ length: count - 1 }, (_, i) => n - 7 - step * (count - 2 - i))] : [];
  spots.forEach((cy, j) => spots.forEach((cx, i) => {
    if ((i === 0 && j === 0) || (i === 0 && j === count - 1) || (i === count - 1 && j === 0)) return;
    for (let dy = -2; dy <= 2; dy += 1) for (let dx = -2; dx <= 2; dx += 1) set(cx + dx, cy + dy, Math.max(Math.abs(dx), Math.abs(dy)) !== 1);
  }));
  const format = (mask: number) => {
    const data = (1 << 3) | mask; // 1 = level L
    let left = data;
    for (let i = 0; i < 10; i += 1) left = (left << 1) ^ ((left >>> 9) * 0x537);
    const code = ((data << 10) | left) ^ 0x5412;
    const bit = (i: number) => ((code >>> i) & 1) === 1;
    for (let i = 0; i <= 5; i += 1) set(8, i, bit(i));
    set(8, 7, bit(6));
    set(8, 8, bit(7));
    set(7, 8, bit(8));
    for (let i = 9; i < 15; i += 1) set(14 - i, 8, bit(i));
    for (let i = 0; i < 8; i += 1) set(n - 1 - i, 8, bit(i));
    for (let i = 8; i < 15; i += 1) set(8, n - 15 + i, bit(i));
    set(8, n - 8, true);
  };
  format(0);
  if (v >= 7) {
    let left = v;
    for (let i = 0; i < 12; i += 1) left = (left << 1) ^ ((left >>> 11) * 0x1f25);
    const code = (v << 12) | left;
    for (let i = 0; i < 18; i += 1) {
      const [a, b, on] = [n - 11 + (i % 3), Math.floor(i / 3), ((code >>> i) & 1) === 1];
      set(a, b, on);
      set(b, a, on);
    }
  }

  let i = 0;
  for (let right = n - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5;
    for (let k = 0; k < n; k += 1) {
      const y = ((right + 1) & 2) === 0 ? n - 1 - k : k;
      for (const x of [right, right - 1]) {
        if (fixed[y][x] || i >= 8 * drawn.length) continue;
        m[y][x] = ((drawn[i >>> 3] >>> (7 - (i & 7))) & 1) === 1;
        i += 1;
      }
    }
  }
  const flip = (mask: number) => {
    for (let y = 0; y < n; y += 1) for (let x = 0; x < n; x += 1) if (!fixed[y][x] && MASKS[mask](x, y)) m[y][x] = !m[y][x];
  };
  const scores = MASKS.map((_, mask) => {
    flip(mask);
    format(mask);
    const bad = trouble(m);
    flip(mask);
    return bad;
  });
  const best = scores.indexOf(Math.min(...scores));
  flip(best);
  format(best);
  return m;
}

/** The most squares across that a phone reads off another phone at once: 3 points each, where the code is 280 wide. */
export const EASY = 85;
/** The code of the first of these links that is easy to scan, or of the last one when none is. */
export function easiest(links: readonly string[]): boolean[][] | null {
  const codes = links.map(qrOf);
  return codes.find((c) => c && c.length <= EASY) ?? codes.at(-1) ?? null;
}

/** The dark squares as one SVG path, a unit each. */
export const qrPath = (m: readonly boolean[][]) => m.flatMap((row, y) => row.flatMap((on, x) => (on ? [`M${x} ${y}h1v1h-1z`] : []))).join("");
