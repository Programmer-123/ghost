// Reads one video for the blind check: every hit found by its sound, and the player cut out of the pictures round each
// one as a plain shape. It uses the body check's own reader (app/swing/tracker.ts), so everything it knows about
// phones, and its rule that nothing leaves the phone, holds here too. The video is let go when this is done, and so
// are its pictures: all that's left is lines.

import { LM, forwardOf, type Hand, type Pose } from "../swing/measure";
import { ClipError, Stopped, readClip, type Clip, type Cutout, type Step } from "../swing/tracker";
import { edges, soften, tidy, type Grid, type Ring } from "./outline";
import { MOMENTS, placeOf, put, type Patch } from "./place";
import { REACH, courtFrom, racketIn, type Colour, type Look } from "./racket";
import type { Filmed } from "./trial";

/** One moment of a swing: the lines round the player, and round the player with their racket. */
export type Shape = { body: Ring[]; whole: Ring[] };
export type Video = Filmed & {
  /** Each swing's shapes, one for each of MOMENTS. */
  swings: Shape[][];
  /** Whether the racket could be found well enough to draw. */
  racket: boolean;
  /** Knows this video again, without keeping anything of it. */
  mark: string;
};

/** The long side pictures are kept at while this works. */
const LONG = 640;
/** A swing is used when the player was found in this share of its pictures, and in all of the ones at the hit. */
const SEEN = 0.8, AT_HIT = 70;
/** The racket is drawn when it was found in this share of the pictures. Side on it can be behind the player for most of a swing. */
const RACKETS = 0.25;
/** One picture in this many is kept whole, to put the empty court together from: about 30 for a full video. */
const EVERY = 12;
/** Specks smaller than this, in cells, aren't the player, and holes smaller than this aren't holes. */
const SPECK = 45, HOLE = 30;

/** One picture while the video is being read. */
export type Seen = { t: number; body: Patch; pose: Pose; hand: (Colour & { x: number; y: number }) | null };

export async function readSwings(file: Blob, hand: Hand, onStep: (s: Step) => void, stop?: AbortSignal): Promise<Video> {
  const read = await cutOuts(file, hand, onStep, stop);
  onStep({ stage: "draw" });
  return { ...(await shapesOf(read, stop)), mark: `${file.size}.${Math.round(read.seconds * 1000)}` };
}

/** What was cut out of a video's pictures, `w` by `h`: everything the shapes are made from. */
export type Read = Pick<Clip, "fps" | "seconds" | "hits" | "leftOut"> & { seen: ReadonlyMap<number, Seen>; looks: Look[]; w: number; h: number; wrist: number };

export async function cutOuts(file: Blob, hand: Hand, onStep: (s: Step) => void, stop?: AbortSignal): Promise<Read> {
  const small = document.createElement("canvas");
  const ctx = small.getContext("2d", { willReadFrequently: true })!;
  const seen = new Map<number, Seen>(), looks: Look[] = [];
  const wrist = hand === "right" ? LM.rWrist : LM.lWrist;
  let w = 0, h = 0;
  const onShape = (cut: Cutout, body: { p: Pose["p"]; w?: Pose["w"] }, canvas: HTMLCanvasElement, t: number) => {
    if (!w) {
      const scale = Math.min(1, LONG / Math.max(canvas.width, canvas.height));
      small.width = w = Math.round(canvas.width * scale);
      small.height = h = Math.round(canvas.height * scale);
    }
    ctx.drawImage(canvas, 0, 0, w, h);
    const sure = shrink(cut, w, h), [sh, hip] = [mid(body.p, LM.lShoulder, LM.rShoulder), mid(body.p, LM.lHip, LM.rHip)];
    const torso = Math.hypot((sh.x - hip.x) * w, (sh.y - hip.y) * h), reach = Math.ceil(torso * REACH) + 2;
    const at = body.p[wrist], x = Math.round(at.x * w) - reach, y = Math.round(at.y * h) - reach;
    // Where the tracker isn't sure of the hand it still guesses well, and a wrong guess has no racket joined to it.
    const piece = torso > 0 && reach < LONG / 2 ? { x, y, w: reach * 2, h: reach * 2, rgb: colours(ctx.getImageData(x, y, reach * 2, reach * 2).data) } : null;
    seen.set(t, { t, body: trim(sure, w, h), pose: { t, ...body }, hand: piece });
    if (seen.size % EVERY === 1) looks.push({ rgb: colours(ctx.getImageData(0, 0, w, h).data), player: grown(sure, w, h, 4) });
  };
  try {
    const clip = await readClip(file, onStep, { stop, moments: MOMENTS, onShape });
    if (clip.heldBack) throw new ClipError("others");
    const { fps, seconds, hits, leftOut } = clip;
    return { fps, seconds, hits, leftOut, seen, looks, w, h, wrist };
  } finally {
    small.width = small.height = 0;
  }
}

export async function shapesOf({ fps, hits, leftOut, seen, looks, w, h, wrist }: Read, stop?: AbortSignal): Promise<Omit<Video, "mark">> {
  const turn = () => new Promise((ok) => setTimeout(ok, 30)); // the page gets one before each swing, so Stop works
  await turn();
  const each = 1000 / fps, gone = new Set(leftOut.map((o) => o.hit));
  const court = courtFrom(looks, w, h);
  const swings: Shape[][] = [], ways: number[] = [];
  let found = 0, asked = 0, cut = 0, all = 0;
  for (const [i, hit] of hits.entries()) {
    if (gone.has(i)) continue;
    await turn();
    if (stop?.aborted) throw new Stopped();
    const pictures = MOMENTS.map((m) => seen.get((Math.floor((hit + m) / each) + 0.5) * each) ?? null);
    const there = pictures.filter((p) => p !== null);
    if (there.length < MOMENTS.length * SEEN || pictures.some((p, j) => !p && Math.abs(MOMENTS[j]) <= AT_HIT)) continue;
    const poses = there.map((p) => p.pose), place = placeOf(poses, w, h);
    if (!place) continue;
    all += there.length;
    cut += there.filter(({ body: b }) => b.x < 2 || b.y < 2 || b.x + b.w > w - 2 || b.y + b.h > h - 2).length;
    ways.push(forwardOf(poses, poses.findIndex((p) => p.t >= hit), wrist, w / h, place.body / h / 2.7));
    let last: Shape | null = null;
    const shapes = pictures.map((p): Shape | null => {
      if (!p) return last;
      const racket = court.still ? racketOf(p, court, w, h, wrist) : null;
      if (p.hand) asked += 1;
      if (racket) found += 1;
      const body = tidy(soften(put(p.body, place, p.t)), SPECK, HOLE), plain = edges(body);
      return (last = { body: plain, whole: racket ? edges(tidy(both(body, soften(put(racket, place, p.t))), 1, HOLE)) : plain });
    });
    const first = shapes.find((s) => s !== null)!;
    swings.push(shapes.map((s) => s ?? first));
  }
  const way = ways.filter((x) => x > 0).length > ways.length * 0.6 ? 1 : ways.filter((x) => x < 0).length > ways.length * 0.6 ? -1 : 0;
  return { swings, racket: court.still && asked > 0 && found / asked >= RACKETS, way, cut: all ? cut / all : 0, fps };
}

function racketOf(p: Seen, court: ReturnType<typeof courtFrom>, w: number, h: number, wrist: number): Patch | null {
  if (!p.hand) return null;
  const { x, y, w: pw, h: ph } = p.hand, player = new Uint8Array(pw * ph), { body } = p;
  for (let j = 0; j < ph; j += 1) {
    const by = y + j - body.y;
    if (by < 0 || by >= body.h) continue;
    for (let i = 0; i < pw; i += 1) {
      const bx = x + i - body.x;
      if (bx >= 0 && bx < body.w) player[j * pw + i] = body.v[by * body.w + bx];
    }
  }
  const q = p.pose.p, sh = mid(q, LM.lShoulder, LM.rShoulder), hip = mid(q, LM.lHip, LM.rHip);
  return racketIn(p.hand, player, { x: q[wrist].x * w, y: q[wrist].y * h, torso: Math.hypot((sh.x - hip.x) * w, (sh.y - hip.y) * h) }, court);
}

const both = (a: Grid, b: Grid): Grid => ({ ...a, v: a.v.map((n, k) => Math.max(n, b.v[k])) });

const mid = (p: Pose["p"], a: number, b: number) => ({ x: (p[a].x + p[b].x) / 2, y: (p[a].y + p[b].y) / 2 });

/** The cut-out at the size this works at, 0 to 255. */
function shrink({ width, height, sure }: Cutout, w: number, h: number): Uint8Array {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y += 1) {
    const y0 = Math.floor((y * height) / h), y1 = Math.max(y0 + 1, Math.floor(((y + 1) * height) / h));
    for (let x = 0; x < w; x += 1) {
      const x0 = Math.floor((x * width) / w), x1 = Math.max(x0 + 1, Math.floor(((x + 1) * width) / w));
      let sum = 0;
      for (let j = y0; j < y1; j += 1) for (let i = x0; i < x1; i += 1) sum += sure[j * width + i];
      out[y * w + x] = Math.round((255 * sum) / ((y1 - y0) * (x1 - x0)));
    }
  }
  return out;
}

/** The part with the player in it. */
function trim(v: Uint8Array, w: number, h: number): Patch {
  let [x0, y0, x1, y1] = [w, h, 0, 0];
  for (let y = 0, k = 0; y < h; y += 1) for (let x = 0; x < w; x += 1, k += 1) if (v[k] > 40) {
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  }
  if (x1 < x0) return { x: 0, y: 0, w: 1, h: 1, v: new Uint8Array(1) };
  const out: Patch = { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1, v: new Uint8Array((x1 - x0 + 1) * (y1 - y0 + 1)) };
  for (let y = 0; y < out.h; y += 1) out.v.set(v.subarray((y0 + y) * w + x0, (y0 + y) * w + x0 + out.w), y * out.w);
  return out;
}

/** 1 wherever the player may be, `r` pixels wider than the cut-out. */
function grown(v: Uint8Array, w: number, h: number, r: number): Uint8Array {
  let from = Uint8Array.from(v, (n) => (n > 40 ? 1 : 0));
  for (const by of [1, w]) {
    const to = from.slice();
    for (let k = 0; k < from.length; k += 1) if (from[k]) for (let d = -r; d <= r; d += 1) if (k + d * by >= 0 && k + d * by < to.length) to[k + d * by] = 1;
    from = to;
  }
  return from;
}

function colours(rgba: Uint8ClampedArray): Uint8Array {
  const out = new Uint8Array((rgba.length / 4) * 3);
  for (let i = 0, k = 0; i < rgba.length; i += 4) {
    out[k++] = rgba[i];
    out[k++] = rgba[i + 1];
    out[k++] = rgba[i + 2];
  }
  return out;
}
