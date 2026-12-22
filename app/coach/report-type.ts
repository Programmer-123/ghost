// Setting words on a report's page, and the blocks a page is stacked from. Everything written is also noted down with
// its place, so the PDF can hold the same words behind the picture for searching, copying and reading out.

import { INK, M, lines, start, type Faces } from "./picture";
import type { Link, Words } from "./pdf";

/** `flat` = a picture and not a PDF, so nothing on it can be tapped. */
export type Pen = NonNullable<ReturnType<typeof start>> & { f: Faces; words: Words[]; links: Link[]; flat: boolean };
/** Something `high` tall that can be drawn with its top at `y`. `flat` is what a picture has in its place, where some of
 *  it is only there to be tapped. */
export type Block = { high: number; draw: (pen: Pen, y: number) => void | Promise<void>; flat?: Block };

export type Type = { size: number; high?: number; weight?: number; serif?: boolean; colour?: string };
const fontOf = (f: Faces, t: Type) => (t.serif ? `italic 400 ${t.size}px ${f.serif}` : `${t.weight ?? 300} ${t.size}px ${f.body}`);

/** The words cut into as few lines as they need, with the breaks where they read best: lines of about the same length,
 *  after a full stop or a comma where there is one, and never between a number and what it counts. */
function even(g: CanvasRenderingContext2D, said: string, wide: number, most: number): string[] {
  const plain = lines(g, said, wide, most);
  const n = plain.length;
  const words = said.split(" ");
  if (n < 2 || n > 6 || plain[n - 1].endsWith("…")) return plain;
  const long = (from: number, to: number) => g.measureText(words.slice(from, to).join(" ")).width;
  if (words.some((_, i) => long(i, i + 1) > wide)) return plain;
  const about = Math.min(wide, (long(0, words.length) / n) * 1.04);
  const cost = (from: number, to: number) => {
    const w = long(from, to);
    if (w > wide) return Infinity;
    const last = words[to - 1];
    const stop = to === words.length ? 0 : /[.!?]$/.test(last) ? -0.12 : /[,;:]$/.test(last) ? -0.015 : /^\d+$/.test(last) || last.length < 3 ? 0.1 : 0;
    return ((w - about) / wide) ** 2 + stop;
  };
  // best[i] = the cheapest way to set the first i + 1 words in the lines so far, and where each line after the first starts.
  let best: { cost: number; cuts: number[] }[] = words.map((_, i) => ({ cost: cost(0, i + 1), cuts: [] }));
  for (let k = 1; k < n; k++) {
    best = words.map((_, i) => {
      let pick = { cost: Infinity, cuts: [] as number[] };
      for (let from = k; from <= i; from++) {
        const c = best[from - 1].cost + cost(from, i + 1);
        if (c < pick.cost) pick = { cost: c, cuts: [...best[from - 1].cuts, from] };
      }
      return pick;
    });
  }
  const { cost: total, cuts } = best[words.length - 1];
  return total === Infinity ? plain : [0, ...cuts].map((from, i) => words.slice(from, cuts[i] ?? words.length).join(" "));
}

/** Words in a column, `most` lines at the most. */
export function text(g: CanvasRenderingContext2D, f: Faces, said: string, t: Type, x: number, wide: number, most: number): Block {
  const font = fontOf(f, t);
  const high = t.high ?? Math.round(t.size * 1.4);
  g.font = font;
  const all = said ? even(g, said, wide, most) : [];
  return {
    high: all.length * high,
    draw: ({ g, words }, y) => {
      g.font = font;
      g.fillStyle = t.colour ?? INK;
      all.forEach((l, i) => {
        const at = y + i * high + high / 2 + t.size * 0.34;
        g.fillText(l, x, at, wide);
        words.push({ text: l, x, y: at, size: t.size });
      });
    },
  };
}

/** The smallest a label gets, in the page's units: about 10 points on a phone. */
export const SMALL = 26;
type Said = NonNullable<Parameters<Pen["label"]>[3]>;
/** A small label with its baseline at `y`. */
export function tag(pen: Pen, said: string, x: number, y: number, how: Said = {}) {
  const size = how.size ?? SMALL;
  const long = pen.label(said, x, y, { space: 0.12, ...how, size });
  pen.words.push({ text: said, x: how.right ? x - long : x, y, size });
  return long;
}
/** How wide a label will be. */
export function tagWide(g: CanvasRenderingContext2D, f: Faces, said: string, size = SMALL, space = 0.12) {
  g.font = `400 ${size}px ${f.mono}`;
  return [...said.toUpperCase()].reduce((n, c) => n + g.measureText(c).width + size * space, 0);
}
/** Labels one after another, on the next line when the first is full. Cut where the coach's own words are too long. */
export function tags(g: CanvasRenderingContext2D, f: Faces, said: readonly string[], colour: string, x: number, wide: number, size = SMALL): Block {
  const rows: string[] = [];
  for (const s of said) {
    const more = rows.length ? `${rows[rows.length - 1]} · ${s}` : s;
    if (rows.length && tagWide(g, f, more, size) <= wide) rows[rows.length - 1] = more;
    else rows.push(s);
  }
  const high = Math.round(size * 1.6);
  return {
    high: rows.length * high,
    draw: (pen, y) =>
      rows.forEach((r, i) => {
        const room = Math.min(1, wide / tagWide(pen.g, f, r, size));
        tag(pen, r, x, y + i * high + size, { colour, size: size * room });
      }),
  };
}

/** One big thin line, made smaller until it fits, with something small after it. */
export function big(pen: Pen, said: string, after: string, x: number, y: number, size: number, wide: number, colour: string, least = 40) {
  const { g, f, words } = pen;
  let s = size;
  const set = (share: number) => (g.font = `200 ${s * share}px ${f.body}`);
  const long = () => {
    set(1);
    const a = g.measureText(said).width;
    set(0.36);
    return [a, after ? g.measureText(after).width + s * 0.12 : 0] as const;
  };
  let [a, b] = long();
  while (a + b > wide && s > least) {
    s -= 2;
    [a, b] = long();
  }
  g.fillStyle = colour;
  set(1);
  g.fillText(said, x - s * 0.04, y, wide);
  if (after) {
    set(0.36);
    g.fillText(after, x + a + s * 0.08, y);
  }
  words.push({ text: after ? `${said} ${after}` : said, x, y, size: s });
}

/** Blocks one under the other. */
export const stack = (gap: number, ...blocks: (Block | null)[]): Block => {
  const all = blocks.filter((b): b is Block => Boolean(b?.high));
  return {
    high: all.reduce((n, b) => n + b.high, 0) + gap * Math.max(0, all.length - 1),
    draw: async (pen, y) => {
      for (const b of all) {
        await b.draw(pen, y);
        y += b.high + gap;
      }
    },
  };
};
/** Blocks side by side, their tops level. */
export const beside = (...all: Block[]): Block => ({
  high: Math.max(...all.map((b) => b.high)),
  draw: async (pen, y) => {
    for (const b of all) await b.draw(pen, y);
  },
});
const HEAD = 62;
/** A part with its label above it. */
export const under = (said: string, block: Block, x = M): Block => ({
  high: HEAD + block.high,
  draw: async (pen, y) => {
    tag(pen, said, x, y + SMALL - 4);
    await block.draw(pen, y + HEAD);
  },
});
