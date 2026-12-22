// Where everything in the before and after film goes, and when: which part of each video is shown, so that both players
// stand on the same line at the same size, and which moment each picture of the film shows. No browser calls, so
// film.test.ts can run it. Lengths are in the video's own height, so a body measured across is as long as one measured up.

import { LM, type Hand, type Pose, type Spot } from "../swing/measure";

/** x to the right and y down, both in heights of the video's picture. */
export type Box = { x: number; y: number; w: number; h: number };
/** One swing's pictures, round its hit. Every time is ms from the hit, so the hit is at 0 in both swings. */
export type Moments = {
  /** `made` of the body check these pictures were read with, so they are never shown beside another one's numbers. */
  made: number;
  /** When the video says it was filmed, ms since 1970. A copy sent by a chat app can say when it was sent instead. */
  filmed: number | null;
  hand: Hand;
  /** Which way the swing goes across the picture, 0 when that couldn't be told. */
  forward: -1 | 0 | 1;
  aspect: number;
  /** The part of the video that was kept. */
  crop: Box;
  times: number[];
  pictures: Blob[];
  poses: Pose[];
};

/** What the film shows of a swing, ms from the hit. The hit is where both are lined up. */
export const FROM = -650, TO = 350;
/** Where the picture of one swing goes in the film, in the film's own pixels. */
export const FILM = { wide: 1080, fps: 30 } as const;
export const PANEL = { y: 150, wide: 534, most: 880, least: 560 } as const;
/** Below this the tracker was guessing where a joint is. The body check draws by the same line. */
export const SEEN = 0.3;

const middle = (xs: number[]) => xs.sort((a, b) => a - b)[xs.length >> 1];
const flat = (s: Spot, aspect: number) => ({ x: s.x * aspect, y: s.y });
const JOINTS = [LM.lShoulder, LM.rShoulder, LM.lElbow, LM.rElbow, LM.lWrist, LM.rWrist, LM.lHip, LM.rHip, LM.lKnee, LM.rKnee, LM.lAnkle, LM.rAnkle];

export type Figure = {
  /** Shoulders to hips to knees to ankles: how big the player is in the picture, however low they are bending. */
  size: number;
  /** Every joint seen, over the whole swing. */
  box: Box;
  /** The lower foot at the hit: what the player stands on. */
  ground: number;
};
export function figureOf(poses: readonly Pose[], aspect: number): Figure | null {
  const near = poses.filter((p) => p.t >= FROM && p.t <= TO);
  if (!near.length) return null;
  const size = middle(near.map(({ p }) => {
    const q = p.map((s) => flat(s, aspect));
    const far = (a: number, b: number) => Math.hypot(q[a].x - q[b].x, q[a].y - q[b].y);
    const half = (a: number, b: number) => ({ x: (q[a].x + q[b].x) / 2, y: (q[a].y + q[b].y) / 2 });
    const sh = half(LM.lShoulder, LM.rShoulder), hip = half(LM.lHip, LM.rHip);
    return Math.hypot(sh.x - hip.x, sh.y - hip.y) + (far(LM.lHip, LM.lKnee) + far(LM.rHip, LM.rKnee) + far(LM.lKnee, LM.lAnkle) + far(LM.rKnee, LM.rAnkle)) / 2;
  }));
  const seen = near.flatMap(({ p }) => JOINTS.filter((i) => p[i].v >= SEEN).map((i) => flat(p[i], aspect)));
  if (!(size > 0.05) || !seen.length) return null;
  const xs = seen.map((s) => s.x), ys = seen.map((s) => s.y);
  const x = Math.min(...xs), y = Math.min(...ys);
  const hit = near.reduce((a, b) => (Math.abs(b.t) < Math.abs(a.t) ? b : a)).p;
  return { size, box: { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y }, ground: Math.max(hit[LM.lAnkle].y, hit[LM.rAnkle].y) };
}

/**
 * How wide a view may be, in player sizes: close enough to see the body, wide enough for the racket. Most of the room is
 * left on the side the swing goes to, where the racket head is at the hit. The joints say nothing about the racket.
 */
const ACROSS = { least: 1.25, most: 1.65 }, ROOM = { front: 0.6, back: 0.15, either: 0.35, above: 0.35, below: 0.16 };

const tallest = (across: number) => (across * PANEL.most) / PANEL.wide;

/** The most any film could show of this swing, cut to the video's own picture. This is what's kept. */
export function keepOf({ size, box, ground }: Figure, aspect: number): Box {
  const x = Math.max(0, box.x - size * ACROSS.most), y = Math.max(0, ground - size * tallest(ACROSS.most));
  return { x, y, w: Math.min(aspect, box.x + box.w + size * ACROSS.most) - x, h: Math.min(1, ground + size * 0.25) - y };
}

/**
 * The part of each video the film shows: the same size of player, standing the same distance from the bottom. `high` is
 * how tall that is in the film's pixels: less where a video has no more above the player's head to show, so there is
 * never a black bar over one of them.
 */
export function windowsFor(sides: readonly { figure: Figure; aspect: number; forward: -1 | 0 | 1 }[]): { high: number; windows: Box[] } {
  const roomTo = (way: -1 | 1, forward: -1 | 0 | 1) => (!forward ? ROOM.either : forward === way ? ROOM.front : ROOM.back);
  const across = Math.min(ACROSS.most, Math.max(ACROSS.least, ...sides.map(({ figure: { size, box }, forward }) => box.w / size + roomTo(-1, forward) + roomTo(1, forward))));
  // Feet near the bottom of one video leave less floor to show, and then both show less, to keep them on one line.
  const below = Math.max(0, Math.min(ROOM.below, ...sides.map(({ figure: { size, ground } }) => (1 - ground) / size)));
  const there = Math.min(...sides.map(({ figure: { size, ground } }) => ground / size + below));
  const perSize = PANEL.wide / across;
  const high = 2 * Math.round(Math.min(PANEL.most, Math.max(PANEL.least, there * perSize)) / 2); // H.264 takes even sizes
  const windows = sides.map(({ figure: { size, box, ground }, aspect, forward }) => {
    const w = across * size, h = (high / perSize) * size;
    // Where it doesn't all fit, the side the swing goes to is kept and the other is cut.
    const left = box.x - roomTo(-1, forward) * size, right = box.x + box.w + roomTo(1, forward) * size;
    const x = forward === -1 ? left : forward === 1 ? right - w : (left + right - w) / 2;
    return { x: w < aspect ? Math.min(aspect - w, Math.max(0, x)) : (aspect - w) / 2, y: ground + below * size - h, w, h };
  });
  return { high, windows };
}

/** One picture of the film: the moment it shows, how strongly the body's lines are drawn, and how far through it is. */
export type Shot = { t: number; lines: number };

/** Slow enough to see the swing. A video with fewer pictures a second is slowed less, or it would step, not move. */
export const slowFor = (each: number) => (each > 25 ? 3 : 4);

/**
 * The film: the swing slowed, with a short stop at the hit. Then again up to the hit, with the lines, ending there.
 * `from` and `to` are what both videos have.
 */
export function shotsOf(from: number, to: number, slow: number): Shot[] {
  const step = 1000 / FILM.fps / slow, shots: Shot[] = [];
  const run = (a: number, b: number, lines: (n: number) => number) => {
    const n = Math.max(1, Math.round((b - a) / step));
    for (let i = 0; i < n; i += 1) shots.push({ t: a + ((b - a) * i) / n, lines: lines(i) });
  };
  const hold = (seconds: number, lines: number) => { for (let i = 0; i < seconds * FILM.fps; i += 1) shots.push({ t: 0, lines }); };
  run(from, 0, () => 0);
  hold(0.5, 0);
  run(0, to, () => 0);
  run(from, 0, (i) => Math.min(1, i / 10));
  hold(2.5, 1);
  return shots;
}

/** The picture nearest a moment. */
export const nearestTo = (times: readonly number[], t: number) => times.reduce((best, x, i) => (Math.abs(x - t) < Math.abs(times[best] - t) ? i : best), 0);

/** The body at a moment between two that were read, or null when neither is close: for drawing only. */
export function bodyAt(poses: readonly Pose[], t: number): Spot[] | null {
  let a: Pose | null = null, b: Pose | null = null;
  for (const p of poses) {
    if (p.t <= t && (!a || p.t > a.t)) a = p;
    if (p.t >= t && (!b || p.t < b.t)) b = p;
  }
  const near = (p: Pose | null) => (p && Math.abs(p.t - t) <= 60 ? p : null);
  a = near(a); b = near(b);
  if (!a || !b) return (a ?? b)?.p ?? null;
  const k = b.t > a.t ? (t - a.t) / (b.t - a.t) : 0, to = b;
  return a.p.map((s, i) => ({ x: s.x + (to.p[i].x - s.x) * k, y: s.y + (to.p[i].y - s.y) * k, v: Math.min(s.v, to.p[i].v) }));
}

export type NoFilm = "hand" | "side" | "short";
/** Why these two can't be put side by side as if they matched, or null when they can. */
export function whyNot(a: Moments, b: Moments): NoFilm | null {
  if (a.hand !== b.hand) return "hand";
  if (a.forward && b.forward && a.forward !== b.forward) return "side";
  return Math.max(a.times[0], b.times[0]) > -200 ? "short" : null;
}

/**
 * The two days to offer for the film, as a date field holds them, or empty where a video doesn't say or can't be believed:
 * an iPhone and a chat app can stamp a copy with the moment it was made, and a "before" can't be the later of the two.
 */
export function filmedOn(before: Pick<Moments, "made" | "filmed">, after: Pick<Moments, "made" | "filmed">): { before: string; after: string } {
  const real = ({ made, filmed }: Pick<Moments, "made" | "filmed">) => (filmed && made - filmed > 120_000 ? filmed : null);
  const a = real(before), b = real(after);
  if (a && b && a > b) return { before: "", after: "" };
  const iso = (t: number | null) => {
    if (!t) return "";
    const d = new Date(t), two = (n: number) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}`;
  };
  return { before: iso(a), after: iso(b) };
}
