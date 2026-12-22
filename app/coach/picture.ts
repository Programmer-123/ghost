// The pictures a coach can send: a reply drawn on a frame of the player's video, and the before and after, 1080 by 1350,
// the shape Instagram shows whole. The before and after says what the result page says and no more, with COUNTED BY
// HAND (and MOCK for a made-up player) written on it, because a picture travels without the page. Drawn in the
// browser; nothing is uploaded.

import { YOU_COLOUR } from "../ghost/colours";
import { BRAND } from "./brand";
import { INKS, INK_COLOUR, WINDOW, drawMarks, place } from "./frame";
import type { Words } from "./pdf";
import { rate, retestsOf, type Count, type Plan } from "./plan";
import type { Still } from "./stills";
import { INK_WORDS, VERDICT_WORDS, capital, day, outcome, retestName, shotWords } from "./words";

export const W = 1080;
export const H = 1350;
export const M = 84;
export const INK = "#edeff5";
export const SOFT = "#a9b0be";
export const QUIET = "#8a92a3";
export const RULE = "rgb(237 239 245 / 0.22)";
export const MOCK = "#ffd236";

export type Faces = { body: string; mono: string; serif: string };
/** The page's own typefaces, loaded in the weights the pictures use. */
export async function faces(): Promise<Faces> {
  const root = document.querySelector(".ghost-theme") ?? document.documentElement;
  const read = (name: string, spare: string) => `${getComputedStyle(root).getPropertyValue(name).trim() || spare}, ${spare}`;
  const f = { body: read("--ghost-body", "sans-serif"), mono: read("--ghost-mono", "monospace"), serif: read("--ghost-serif", "serif") };
  await Promise.all([`200 100px ${f.body}`, `300 40px ${f.body}`, `400 24px ${f.mono}`, `italic 400 60px ${f.serif}`].map((font) => document.fonts.load(font).catch(() => [])));
  return f;
}

/** The text cut into lines no wider than `max`, at most `most` of them. A word too long for a line, or a language
 *  written without spaces, is cut where the line ends. */
export function lines(g: CanvasRenderingContext2D, text: string, max: number, most: number): string[] {
  const out: string[] = [];
  let line = "";
  for (const word of text.split(" ")) {
    const next = line ? `${line} ${word}` : word;
    if (g.measureText(next).width <= max) {
      line = next;
      continue;
    }
    if (line) out.push(line);
    line = "";
    for (const c of word) {
      if (line && g.measureText(line + c).width > max) {
        out.push(line);
        line = "";
      }
      line += c;
    }
  }
  out.push(line);
  return out.length > most ? [...out.slice(0, most - 1), `${out[most - 1]}…`] : out;
}

/** Words the coach wrote, as big as they can be and still all there: a cue with its end cut off is no cue. */
function fitted(g: CanvasRenderingContext2D, face: string, text: string, max: number, sizes: readonly { size: number; most: number }[]) {
  for (const { size, most } of sizes) {
    g.font = `italic 400 ${size}px ${face}`;
    const said = lines(g, text, max, Infinity);
    if (said.length <= most) return { size, said };
  }
  return { size: sizes[sizes.length - 1].size, said: lines(g, text, max, sizes[sizes.length - 1].most) };
}

type Said = { colour?: string; size?: number; right?: boolean; space?: number };
/** Words whose letters can be spaced out one at a time. Letters that join up, run the other way, or sit on one another
 *  only read right drawn together. */
const APART = /^[\p{Script=Latin}\p{Script=Cyrillic}\p{Script=Greek}\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Nd}\p{P}\p{Zs}\p{Sm}\p{Sc}]*$/u;
/** A black picture, with the two things every one of them draws the same way. `sharp` = pixels to each of its units. */
export function start(high: number, f: Faces, sharp = 1) {
  const canvas = document.createElement("canvas");
  canvas.width = W * sharp;
  canvas.height = high * sharp;
  const g = canvas.getContext("2d");
  if (!g) return null;
  g.scale(sharp, sharp);
  g.fillStyle = "#000";
  g.fillRect(0, 0, W, high);
  g.textBaseline = "alphabetic";
  /** Mono capitals, spaced out by hand because older iPhones ignore a canvas's letter spacing. */
  const label = (text: string, x: number, y: number, { colour = QUIET, size = 23, right = false, space = 0.18 }: Said = {}) => {
    g.font = `400 ${size}px ${f.mono}`;
    g.fillStyle = colour;
    const said = text.toUpperCase();
    const chars = APART.test(said) ? [...said] : [said];
    const step = chars.map((c) => g.measureText(c).width + size * space);
    const wide = step.reduce((a, b) => a + b, 0);
    let at = right ? x - wide + size * space : x;
    chars.forEach((c, i) => {
      g.fillText(c, at, y);
      at += step[i];
    });
    return wide;
  };
  const rule = (y: number) => {
    g.fillStyle = RULE;
    g.fillRect(M, y, W - 2 * M, 1.5);
  };
  /** Our name, and where it ends. */
  const name = (x: number, y: number) => {
    g.font = `300 34px ${f.body}`;
    g.fillStyle = INK;
    let at = x;
    for (const c of BRAND.toUpperCase()) {
      g.fillText(c, at, y);
      at += g.measureText(c).width + 21;
    }
    return at - 21;
  };
  /** The line along the top: our name, and the coach's, which gets smaller sooner than touch it. */
  const top = (coach: string, mock?: boolean) => {
    const room = W - M - name(M, 112) - 56;
    if (mock) return label("[ mock ]", W - M, 110, { colour: MOCK, right: true });
    let size = 23;
    g.font = `400 ${size}px ${f.mono}`;
    const wide = g.measureText(coach.toUpperCase()).width + coach.length * size * 0.18;
    if (wide > room) size *= room / wide;
    return label(coach, W - M, 110, { colour: SOFT, right: true, size });
  };
  return { canvas, g, label, rule, name, top };
}

/** Is there more to say about the coach than their name? Then what they send opens with them, and our name goes small. */
export const hasFace = (plan: Plan, photo: Blob | null) => Boolean(photo || plan.by?.line);
/** Who it's from: their photo, `side` high, with their name and line beside it, made smaller where they are long. What
 *  was written is given back with its place, for a PDF to hold. */
export async function drawFrom(g: CanvasRenderingContext2D, f: Faces, plan: Plan, photo: Blob | null, x: number, y: number, side: number, wide: number): Promise<Words[]> {
  let at = x;
  if (photo) {
    const url = URL.createObjectURL(photo);
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      g.imageSmoothingQuality = "high";
      // A badge as wide as three squares still leaves the name more than half of the line.
      const across = Math.min(side * (image.naturalWidth / image.naturalHeight), wide * 0.45);
      const high = (across * image.naturalHeight) / image.naturalWidth;
      g.drawImage(image, x, y + (side - high) / 2, across, high);
      at += across + side * 0.24;
    } finally {
      URL.revokeObjectURL(url);
    }
  }
  const said = ([[plan.coach, 0.36, INK], [plan.by?.line ?? "", 0.25, SOFT]] as const).filter(([text]) => text);
  return said.map(([text, share, colour], i) => {
    const font = (size: number) => (g.font = `300 ${size}px ${f.body}`);
    font(side * share);
    const size = side * share * Math.min(1, (x + wide - at) / g.measureText(text).width);
    font(size);
    g.fillStyle = colour;
    const base = y + side * (said.length === 1 ? 0.5 + share * 0.36 : i ? 0.82 : 0.44);
    g.fillText(text, at, base);
    return { text, x: at, y: base, size };
  });
}

/** A kept frame, as it was framed, in a window `wide` across. */
export async function drawStill(g: CanvasRenderingContext2D, still: Omit<Still, "marks"> & Partial<Still>, x: number, y: number, wide: number, marks: boolean) {
  const url = URL.createObjectURL(still.image);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const high = (wide * WINDOW[1]) / WINDOW[0];
    const b = place(still.view, still, wide, high);
    g.save();
    g.beginPath();
    g.rect(x, y, wide, high);
    g.clip();
    g.imageSmoothingQuality = "high";
    g.drawImage(image, x + b.left, y + b.top, b.width, b.height);
    if (marks && still.marks) drawMarks(g, still.marks, { ...b, left: x + b.left, top: y + b.top }, wide / 100);
    g.restore();
  } finally {
    URL.revokeObjectURL(url);
  }
}

/** The coach's reply: the frame with their drawing on it, what the colours mean, the cue, and who it's from. */
export async function drawReply(plan: Plan, still: Still, photo: Blob | null = null): Promise<HTMLCanvasElement | null> {
  const f = await faces();
  const ruler = document.createElement("canvas").getContext("2d");
  if (!ruler) return null;
  const pad = 60;
  ruler.font = `italic 400 76px ${f.serif}`;
  const said = plan.cue ? lines(ruler, plan.cue, W - 2 * pad, 4) : [];
  const used = INKS.filter((ink) => still.marks.some((m) => m.ink === ink));
  const top = H + (used.length ? 128 : 60);
  const face = hasFace(plan, photo);
  const d = start(top + said.length * 82 + 96 + (face ? 150 : 0), f);
  if (!d) return null;
  const { canvas, g, label } = d;
  await drawStill(g, still, 0, 0, W, true);
  let x = pad;
  for (const ink of used) {
    g.fillStyle = INK_COLOUR[ink];
    g.fillRect(x, H + 56, 52, 6);
    x += 76;
    x += label(INK_WORDS[ink].player, x, H + 68, { colour: INK, size: 27 }) + 56;
  }
  g.font = `italic 400 76px ${f.serif}`;
  g.fillStyle = INK;
  said.forEach((l, i) => g.fillText(l, pad, top + 58 + i * 82));
  const foot = canvas.height - 42;
  if (face) await drawFrom(g, f, plan, photo, pad, foot - 158, 100, W - 2 * pad);
  label(plan.coach && !face ? `${plan.coach} · ${shotWords(plan)}` : shotWords(plan), pad, foot, { space: 0.12 });
  if (plan.sample) label("[ mock ]", W - pad, foot, { colour: MOCK, right: true });
  return canvas;
}

/** The before and after. With a picture of both swings, they take the place of the squares that stand for the balls. */
export async function drawResult(plan: Plan, swings: { before: Still; after: Still } | null = null, photo: Blob | null = null): Promise<HTMLCanvasElement | null> {
  const o = outcome(plan);
  if (!o) return null;
  const f = await faces();
  const d = start(H, f);
  if (!d) return null;
  const { canvas, g, label, rule, top } = d;
  if (hasFace(plan, photo)) {
    const side = swings ? 96 : 108;
    const mock = plan.sample ? label("[ mock ]", W - M, 110, { colour: MOCK, right: true }) + 40 : 0;
    await drawFrom(g, f, plan, photo, M, swings ? 48 : 56, side, W - 2 * M - mock);
    label(`Made with ${BRAND}`, W - M, H - 64, { size: 20, right: true });
  } else top(plan.coach, plan.sample);

  // Who and what. With no name on it, the shot takes the name's place.
  const title = plan.player || capital(shotWords(plan));
  let size = swings ? 84 : 132;
  do g.font = `200 ${size}px ${f.body}`;
  while (g.measureText(title).width > W - 2 * M && (size -= 4) > 48);
  g.fillStyle = INK;
  g.fillText(title, M - (swings ? 3 : 5), swings ? 226 : 300);
  if (plan.player) label(shotWords(plan), M, swings ? 274 : 358, { colour: SOFT });

  const between = swings ? 36 : 72;
  const half = (W - 2 * M - between) / 2;
  const number = (c: Count, x: number, y: number, big: number, now: boolean) => {
    g.font = `200 ${big}px ${f.body}`;
    g.fillStyle = now ? YOU_COLOUR : "rgb(237 239 245 / 0.6)";
    const n = String(rate(c));
    g.fillText(n, x - big * 0.042, y);
    const wide = g.measureText(n).width;
    g.font = `200 ${big * 0.45}px ${f.body}`;
    g.fillText("%", x - big * 0.01 + wide, y);
  };
  const tally = (c: Count) => `${c.hit} of ${c.of} in · ${day(c.at)}`;
  const column = async (x: number, c: Count, said: string, now: boolean) => {
    if (swings) {
      const y = 320;
      await drawStill(g, now ? swings.after : swings.before, x, y, half, false);
      g.strokeStyle = RULE;
      g.lineWidth = 1.5;
      g.strokeRect(x, y, half, (half * WINDOW[1]) / WINDOW[0]);
      label(said, x, 924);
      number(c, x, 1040, 124, now);
      label(tally(c), x, 1086, { colour: SOFT, space: 0.04, size: 22 });
      return;
    }
    label(said, x, 462);
    number(c, x, 660, c.hit === c.of ? 176 : 214, now); // three figures have to fit the column too
    label(tally(c), x, 726, { colour: SOFT, space: 0.08 });
    const cell = half / 10;
    for (let i = 0; i < c.of; i++) {
      const [cx, cy] = [x + (i % 10) * cell, 762 + Math.floor(i / 10) * cell];
      const hit = i < c.hit;
      g.globalAlpha = (hit ? 1 : 0.45) * (now ? 1 : 0.5);
      g.strokeStyle = YOU_COLOUR;
      g.fillStyle = YOU_COLOUR;
      g.lineWidth = 2;
      if (hit) g.fillRect(cx, cy, cell - 9, cell - 9);
      else g.strokeRect(cx + 1, cy + 1, cell - 11, cell - 11);
    }
    g.globalAlpha = 1;
  };
  await column(M, o.before, "First count", false);
  await column(M + half + between, o.after, retestName(plan, retestsOf(plan).length - 1), true);

  g.font = `300 ${swings ? 28 : 30}px ${f.body}`;
  g.fillStyle = SOFT;
  g.fillText(VERDICT_WORDS[o.means], M, swings ? 1142 : 1010, W - 2 * M);
  rule(swings ? 1168 : 1050);
  g.fillStyle = INK;
  const cue = fitted(g, f.serif, plan.cue, W - 2 * M, swings
    ? [{ size: 50, most: 1 }, { size: 40, most: 2 }, { size: 34, most: 2 }, { size: 28, most: 3 }]
    : [{ size: 62, most: 2 }, { size: 50, most: 3 }, { size: 42, most: 3 }, { size: 36, most: 4 }]);
  // The first line's place, then one line under another: two at 62, or three at 50, fill the same space.
  const first = swings ? (cue.said.length === 1 ? 1228 : 1174 + cue.size * 0.85) : 1070 + cue.size;
  cue.said.forEach((l, i) => g.fillText(l, M, first + i * cue.size * (swings ? 1.05 : 1.1)));
  label("[ counted by hand ]", M, H - 64);
  return canvas;
}

/** A picture as a file to send. A frame of a video is a photo, so it goes as one: a tenth of the size. */
export async function fileOf(canvas: HTMLCanvasElement | null, name: string, photo: boolean): Promise<File | null> {
  const type = photo ? "image/jpeg" : "image/png";
  const blob = canvas && (await new Promise<Blob | null>((done) => canvas.toBlob(done, type, 0.9)));
  return blob && new File([blob], `${name}.${photo ? "jpg" : "png"}`, { type });
}

/** Whether files go through a phone's share sheet. A laptop saves them instead, even where its browser could share. */
const shares = (files: File[]) => window.matchMedia("(pointer: coarse)").matches && Boolean(navigator.canShare?.({ files }));
export const sharesPdf = () => shares([new File(["%PDF-"], "a.pdf", { type: "application/pdf" })]);
/** Opens a phone's share sheet with the files. A laptop saves them instead, ready to drop into a chat. */
export async function sendFile(...files: File[]): Promise<void> {
  if (shares(files)) {
    await navigator.share({ files }).catch(() => {}); // closing the share sheet isn't an error
    return;
  }
  for (const file of files) {
    const url = URL.createObjectURL(file);
    const a = document.createElement("a");
    a.href = url;
    a.download = file.name;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
  }
}
