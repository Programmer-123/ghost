// The before and after as a picture a coach can post: 1080 by 1350, the shape Instagram shows whole. It says what the
// result page says and no more, with COUNTED BY HAND (and MOCK for a made-up player) written on it, because a picture
// travels without the page. Drawn in the browser; nothing is uploaded.

import { YOU_COLOUR } from "../ghost/colours";
import { rate, retestsOf, type Count, type Plan } from "./plan";
import { VERDICT_WORDS, capital, day, outcome, retestName, shotWords } from "./words";

const W = 1080;
const H = 1350;
const M = 84;
const INK = "#edeff5";
const SOFT = "#a9b0be";
const QUIET = "#8a92a3";
const RULE = "rgb(237 239 245 / 0.22)";

type Faces = { body: string; mono: string; serif: string };
/** The page's own typefaces, loaded in the weights the picture uses. */
async function faces(): Promise<Faces> {
  const root = document.querySelector(".ghost-theme") ?? document.documentElement;
  const read = (name: string, spare: string) => `${getComputedStyle(root).getPropertyValue(name).trim() || spare}, ${spare}`;
  const f = { body: read("--ghost-body", "sans-serif"), mono: read("--ghost-mono", "monospace"), serif: read("--ghost-serif", "serif") };
  await Promise.all([`200 100px ${f.body}`, `300 40px ${f.body}`, `400 24px ${f.mono}`, `italic 400 60px ${f.serif}`].map((font) => document.fonts.load(font).catch(() => [])));
  return f;
}

/** The text cut into lines no wider than `max`, at most `most` of them. */
function lines(g: CanvasRenderingContext2D, text: string, max: number, most: number): string[] {
  const out: string[] = [];
  let line = "";
  for (const word of text.split(" ")) {
    const next = line ? `${line} ${word}` : word;
    if (line && g.measureText(next).width > max) {
      out.push(line);
      line = word;
    } else line = next;
  }
  out.push(line);
  return out.length > most ? [...out.slice(0, most - 1), `${out[most - 1]}…`] : out;
}

export async function drawResult(plan: Plan): Promise<HTMLCanvasElement | null> {
  const o = outcome(plan);
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const g = canvas.getContext("2d");
  if (!o || !g) return null;
  const f = await faces();
  g.fillStyle = "#000";
  g.fillRect(0, 0, W, H);
  g.textBaseline = "alphabetic";

  /** Mono capitals, spaced out by hand because older iPhones ignore a canvas's letter spacing. */
  const label = (text: string, x: number, y: number, { colour = QUIET, size = 23, right = false, space = 0.18 } = {}) => {
    g.font = `400 ${size}px ${f.mono}`;
    g.fillStyle = colour;
    const chars = [...text.toUpperCase()];
    const step = chars.map((c) => g.measureText(c).width + size * space);
    let at = right ? x - step.reduce((a, b) => a + b, 0) + size * space : x;
    chars.forEach((c, i) => {
      g.fillText(c, at, y);
      at += step[i];
    });
  };
  const rule = (y: number) => {
    g.fillStyle = RULE;
    g.fillRect(M, y, W - 2 * M, 1.5);
  };

  g.font = `300 34px ${f.body}`;
  g.fillStyle = INK;
  [..."GHOST"].forEach((c, i) => g.fillText(c, M + i * 48, 112));
  if (plan.sample) label("[ mock ]", W - M, 110, { colour: "#ffd236", right: true });
  else if (plan.coach) label(plan.coach, W - M, 110, { colour: SOFT, right: true });

  // Who and what. With no name on it, the shot takes the name's place.
  const title = plan.player || capital(shotWords(plan));
  let size = 132;
  do g.font = `200 ${size}px ${f.body}`;
  while (g.measureText(title).width > W - 2 * M && (size -= 4) > 48);
  g.fillStyle = INK;
  g.fillText(title, M - 5, 300);
  if (plan.player) label(shotWords(plan), M, 358, { colour: SOFT });

  const half = (W - 2 * M - 72) / 2;
  const column = (x: number, c: Count, name: string, now: boolean) => {
    label(name, x, 462);
    const big = c.hit === c.of ? 176 : 214; // three figures have to fit the column too
    g.font = `200 ${big}px ${f.body}`;
    g.fillStyle = now ? YOU_COLOUR : "rgb(237 239 245 / 0.6)";
    const n = String(rate(c));
    g.fillText(n, x - 9, 660);
    const wide = g.measureText(n).width;
    g.font = `200 ${big * 0.45}px ${f.body}`;
    g.fillText("%", x - 2 + wide, 660);
    label(`${c.hit} of ${c.of} in · ${day(c.at)}`, x, 726, { colour: SOFT, space: 0.08 });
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
  column(M, o.before, "First count", false);
  column(M + half + 72, o.after, retestName(plan, retestsOf(plan).length - 1), true);

  g.font = `300 30px ${f.body}`;
  g.fillStyle = SOFT;
  g.fillText(VERDICT_WORDS[o.means], M, 1010, W - 2 * M);
  rule(1050);
  g.font = `italic 400 62px ${f.serif}`;
  g.fillStyle = INK;
  lines(g, plan.cue, W - 2 * M, 2).forEach((l, i) => g.fillText(l, M, 1132 + i * 68));
  label("[ counted by hand ]", M, H - 64);
  return canvas;
}

export async function resultFile(plan: Plan): Promise<File | null> {
  const canvas = await drawResult(plan);
  const blob = canvas && (await new Promise<Blob | null>((done) => canvas.toBlob(done, "image/png")));
  return blob && new File([blob], "ghost-result.png", { type: "image/png" });
}

/** Opens the phone's share sheet with the picture, or saves it where there isn't one. */
export async function sendPicture(plan: Plan): Promise<void> {
  const file = await resultFile(plan);
  if (!file) return;
  if (navigator.canShare?.({ files: [file] })) {
    await navigator.share({ files: [file] }).catch(() => {}); // closing the share sheet isn't an error
    return;
  }
  const url = URL.createObjectURL(file);
  const a = document.createElement("a");
  a.href = url;
  a.download = file.name;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
