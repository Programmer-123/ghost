// Draws the before and after film and turns it into an MP4, on this phone. Each picture is drawn on one canvas and
// handed to the phone's own video encoder, and only the two pictures being shown are ever unpacked, so it takes little
// memory however long the film is. Nothing is uploaded.

import { INK, MOCK, SOFT, faces, lines } from "../coach/picture";
import { BRAND } from "../coach/brand";
import { GHOST_COLOUR, YOU_COLOUR } from "../ghost/colours";
import { BONES } from "../swing/body";
import { FILM, FROM, PANEL, SEEN, TO, bodyAt, figureOf, nearestTo, shotsOf, slowFor, windowsFor, type Box, type Moments, type Shot } from "./layout";
import { mp4, type Sample } from "./mp4";

/** What is written on the film. */
export type Words = { title: string; under: string; cue: string; coach: string; mock?: boolean };
/** When each video was filmed, in words, or empty. */
export type Dates = { before: string; after: string };
export type Pair = { before: Moments; after: Moments };

const { wide: W, fps: FPS } = FILM;
/** What goes under the two swings: whose they are, the line through the swing, the cue, and who it's from. */
const FOOT = 320;
const PAD = 48, BITRATE = 5_000_000;
const QUIET = "#8a92a3", RULE = "rgb(237 239 245 / 0.22)";
const SIDES = ["before", "after"] as const;
const COLOUR = { before: YOU_COLOUR, after: GHOST_COLOUR } as const;
const SAID = { before: "Before", after: "After" } as const;

/** H.264 as every iPhone, Android and WhatsApp plays it, the best the phone's encoder will do first. */
const CODECS = ["avc1.640028", "avc1.4D0028", "avc1.42E028"];
const settings = (codec: string, high: number): VideoEncoderConfig => ({ codec, width: W, height: high, framerate: FPS, bitrate: BITRATE, avc: { format: "avc" } });
async function codecHere(): Promise<string | null> {
  if (typeof VideoEncoder === "undefined") return null;
  for (const codec of CODECS) if ((await VideoEncoder.isConfigSupported(settings(codec, PANEL.y + PANEL.most + FOOT)).catch(() => null))?.supported) return codec;
  return null;
}
export const canFilm = async () => (await codecHere()) !== null;

/** Everything that stays the same all through, and a way to draw one moment over it. */
async function stage(pair: Pair, words: Words, dates: Dates) {
  const f = await faces();
  const { high, windows } = windowsFor(SIDES.map((s) => ({ figure: figureOf(pair[s].poses, pair[s].aspect)!, aspect: pair[s].aspect, forward: pair[s].forward })));
  const panels = SIDES.map((_, i) => ({ x: i * (W - PANEL.wide), y: PANEL.y, w: PANEL.wide, h: high }));
  const H = PANEL.y + high + FOOT, BAR = PANEL.y + high + 74;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const g = canvas.getContext("2d", { alpha: false })!;
  const label = (text: string, x: number, y: number, { colour = QUIET, size = 22, right = false }: { colour?: string; size?: number; right?: boolean } = {}) => {
    g.font = `400 ${size}px ${f.mono}`;
    g.fillStyle = colour;
    // Spaced by hand: older iPhones ignore a canvas's letter spacing.
    const step = [...text.toUpperCase()].map((c) => ({ c, w: g.measureText(c).width + size * 0.14 }));
    let at = right ? x - step.reduce((n, s) => n + s.w, -size * 0.14) : x;
    for (const { c, w } of step) { g.fillText(c, at, y); at += w; }
  };

  const from = Math.max(FROM, ...SIDES.map((s) => pair[s].times[0])), to = Math.min(TO, ...SIDES.map((s) => pair[s].times.at(-1)!));
  const slow = slowFor(Math.max(...SIDES.map((s) => (pair[s].times.at(-1)! - pair[s].times[0]) / Math.max(1, pair[s].times.length - 1))));

  g.fillStyle = "#000";
  g.fillRect(0, 0, W, H);
  g.textBaseline = "alphabetic";
  let size = 60;
  do g.font = `200 ${size}px ${f.body}`;
  while (g.measureText(words.title).width > W - 2 * PAD - 330 - (words.mock ? 190 : 0) && (size -= 2) > 34);
  g.fillStyle = INK;
  g.fillText(words.title, PAD - 2, 82);
  const after = PAD + g.measureText(words.title).width + 28;
  label(words.under, PAD, 122, { colour: SOFT });
  label(slow === 4 ? "[ quarter speed ]" : "[ a third of the speed ]", W - PAD, 80, { colour: SOFT, right: true });
  if (words.mock) label("[ mock ]", after, 80, { colour: MOCK });
  SIDES.forEach((s, i) => label(dates[s] ? `${SAID[s]} · ${dates[s]}` : SAID[s], panels[i].x + (i ? 0 : PAD), PANEL.y + high + 40, { colour: COLOUR[s], size: 24 }));

  g.fillStyle = INK;
  if (words.cue) {
    let cue = 58, said: string[] = [];
    do { g.font = `italic 400 ${cue}px ${f.serif}`; said = lines(g, words.cue, W - 2 * PAD, 9); } while (said.length > 2 && (cue -= 2) > 36);
    // Lines of about the same length, not one full one and a word on its own.
    for (let across = W - 2 * PAD; across > W / 3; across -= 20) {
      const even = lines(g, words.cue, across, 9);
      if (even.length > said.length) break;
      said = even;
    }
    said.slice(0, 3).forEach((l, i) => g.fillText(l, PAD, BAR + 82 + i * cue * 1.06));
  }
  label(words.coach, PAD, H - 34, { colour: SOFT });
  label(`Made with ${BRAND}`, W - PAD, H - 34, { right: true });

  const held: ({ at: number; image: ImageBitmap } | null)[] = [null, null];
  const picture = async (i: number, t: number) => {
    const m = pair[SIDES[i]], at = nearestTo(m.times, t);
    if (held[i]?.at !== at) {
      const image = await createImageBitmap(m.pictures[at]);
      held[i]?.image.close();
      held[i] = { at, image };
    }
    return held[i]!.image;
  };
  const draw = async (shot: Shot) => {
    for (let i = 0; i < 2; i += 1) {
      const m = pair[SIDES[i]], win = windows[i], p = panels[i], k = p.h / win.h;
      const image = await picture(i, shot.t);
      const put = (b: Box) => [p.x + (b.x - win.x) * k, p.y + (b.y - win.y) * k, b.w * k, b.h * k] as const;
      g.save();
      g.beginPath();
      g.rect(p.x, p.y, p.w, p.h);
      g.clip();
      g.fillStyle = "#000";
      g.fillRect(p.x, p.y, p.w, p.h);
      g.imageSmoothingQuality = "high";
      g.drawImage(image, ...put(m.crop));
      const body = shot.lines > 0 ? bodyAt(m.poses, shot.t) : null;
      if (body) {
        g.globalAlpha = shot.lines;
        g.lineCap = "round";
        const at = (n: number) => [p.x + (body[n].x * m.aspect - win.x) * k, p.y + (body[n].y - win.y) * k] as const;
        g.beginPath();
        for (const [a, b] of BONES) {
          if (body[a].v < SEEN || body[b].v < SEEN) continue;
          g.moveTo(...at(a));
          g.lineTo(...at(b));
        }
        // A dark edge first, so the line can be read on a white wall as well as on a dark shirt.
        g.strokeStyle = "rgb(0 0 0 / 0.55)";
        g.lineWidth = 9;
        g.stroke();
        g.strokeStyle = COLOUR[SIDES[i]];
        g.lineWidth = 5;
        g.stroke();
      }
      g.restore();
    }
    // Said while they are on: the lines are a program's reading, not something in the video.
    g.fillStyle = "#000";
    g.fillRect(W / 2, 98, W / 2, 40);
    if (shot.lines) label("Lines by a body tracker", W - PAD, 122, { right: true });
    // How far through the swing it is, with the hit marked.
    const x = (t: number) => PAD + ((t - from) / (to - from)) * (W - 2 * PAD);
    g.fillStyle = "#000";
    g.fillRect(0, BAR - 26, W, 40);
    g.fillStyle = RULE;
    g.fillRect(PAD, BAR, W - 2 * PAD, 2);
    g.fillStyle = INK;
    g.fillRect(PAD, BAR, x(shot.t) - PAD, 2);
    g.fillRect(x(0) - 1, BAR - 9, 2, 20);
  };
  return { canvas, draw, shots: shotsOf(from, to, slow), close: () => { held.forEach((h) => h?.image.close()); canvas.width = canvas.height = 0; } };
}

const rest = () => new Promise<void>((ok) => setTimeout(ok, 4));

/** The film as a file to send. `onShare` hears how much is done, from 0 to 1. Null when this browser has no encoder for it. */
export async function makeFilm(pair: Pair, words: Words, dates: Dates, name: string, onShare: (share: number) => void, stop?: AbortSignal): Promise<File | null> {
  const codec = await codecHere();
  if (!codec) return null;
  const { canvas, draw, shots, close } = await stage(pair, words, dates);
  const samples: Sample[] = [], H = canvas.height;
  let avcC: Uint8Array | null = null, trouble: unknown = null;
  const encoder = new VideoEncoder({
    output: (chunk, about) => {
      const data = new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      samples.push({ data, key: chunk.type === "key", at: Math.round((chunk.timestamp * FPS) / 1e6) });
      const d = about?.decoderConfig?.description;
      if (d && !avcC) avcC = ArrayBuffer.isView(d) ? new Uint8Array(d.buffer, d.byteOffset, d.byteLength).slice() : new Uint8Array(d).slice();
    },
    error: (e) => { trouble = e; },
  });
  try {
    encoder.configure(settings(codec, H));
    for (let i = 0; i < shots.length; i += 1) {
      stop?.throwIfAborted();
      if (trouble) throw trouble;
      const was = shots[i - 1];
      if (!was || was.t !== shots[i].t || was.lines !== shots[i].lines) await draw(shots[i]);
      const picture = new VideoFrame(canvas, { timestamp: Math.round((i * 1e6) / FPS), duration: Math.round(1e6 / FPS) });
      encoder.encode(picture, { keyFrame: i % (2 * FPS) === 0 });
      picture.close();
      // The page gets a turn, and the encoder isn't handed more than it can hold.
      do await rest(); while (encoder.encodeQueueSize > 4 && !trouble);
      onShare((i + 1) / shots.length);
    }
    await encoder.flush();
    if (trouble) throw trouble;
    if (!avcC || samples.length !== shots.length) throw new Error(`the encoder gave ${samples.length} of ${shots.length} pictures`);
    return new File([mp4({ wide: W, high: H, fps: FPS, avcC, samples })], `${name}.mp4`, { type: "video/mp4" });
  } finally {
    if (encoder.state !== "closed") encoder.close();
    close();
  }
}
