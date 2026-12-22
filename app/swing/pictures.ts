// Which pictures of a clip the body tracker has to look at. Every picture costs the phone the same, and most of the
// ones round a hit don't matter: the knee and the lean come from the few nearest the hit, and which way it went from the
// last fifth of a second.
//
// Rather than repeat measure.ts's rules here, this asks measure.ts itself. The pictures that would be read if reading
// were free are laid out round each hit, and the ones not read yet are filled in with made-up bodies as unlike each
// other as possible: nobody there, a body nobody could see, a big one with its hands up, a small one with its hands
// down, one facing the other way, hands sweeping across one way and then the other. While those give different numbers,
// the nearest picture that makes a difference is read. When they all give the same numbers, nothing left to read could
// change them, and the hit is done. So the numbers are the ones reading every picture would give, and a new measurement
// gets the pictures it needs by itself.
//
// No browser calls, so pictures.test.ts can run it.

import { LM, METRICS, acrossAt, readSwing, type Hand, type Pose, type Spot, type Spot3 } from "./measure";

/** What may be read round each hit, ms: back far enough to see the hand go up, and a little past it. */
export const BEFORE_MS = 1000, AFTER_MS = 100;
/** Pictures a second across that window. The hit and its two neighbours are always in it, at the clip's own rate. */
export const READ_RATE = 30;
/** Hits either side whose pictures are laid out too, because hits close together share some. */
const NEIGHBOURS = 1;

/** At most `most` of a clip's hits, spread evenly through it. */
export const spread = (hits: readonly number[], most: number): number[] =>
  hits.length <= most ? [...hits] : Array.from({ length: most }, (_, i) => hits[Math.round(most > 1 ? (i * (hits.length - 1)) / (most - 1) : (hits.length - 1) / 2)]);

/** One tracked body, or null for a picture with nobody in it. */
export type Look = { p: Spot[]; w?: Spot3[] } | null;

export type Plan = {
  /** The next picture to read for this hit (its number from the start of the clip), or null when the hit is done. */
  next: (hit: number) => number | null;
  saw: (picture: number, look: Look) => void;
  /** Every picture round this hit that would be read if reading were free, in time order. */
  round: (hit: number) => readonly number[];
  has: (picture: number) => boolean;
  /** Middle of a picture's time on screen, ms, so a seek lands on it whichever way it is rounded. */
  timeOf: (picture: number) => number;
  /** Everything read so far that had a body in it, in time order. */
  poses: () => Pose[];
};

type Clip = { hits: readonly number[]; fps: number; seconds: number; aspect: number; /** Without it every picture is read. */ hand?: Hand; /** The pictures laid out round each hit, ms from it, when they aren't for a number. */ moments?: readonly number[] };

export function planFor({ hits, fps, seconds, aspect, hand, moments }: Clip): Plan {
  const frame = 1000 / fps, step = Math.max(frame, 1000 / READ_RATE);
  const timeOf = (k: number) => (k + 0.5) * frame;
  const inClip = (k: number) => k >= 0 && k * frame < seconds * 1000;
  const rounds = hits.map((h) => {
    if (moments) return [...new Set(moments.map((m) => Math.floor((h + m) / frame)))].filter(inClip).sort((a, b) => a - b);
    const want = new Set<number>(), k = Math.floor(h / frame); // the picture showing when the ball was hit
    for (const d of [-1, 0, 1]) want.add(k + d);
    for (let t = h - BEFORE_MS; t <= h + AFTER_MS; t += step) want.add(Math.floor(t / frame));
    return [...want].filter(inClip).sort((a, b) => a - b);
  });
  const near = hits.map((_, i) => [...new Set(rounds.slice(Math.max(0, i - NEIGHBOURS), i + NEIGHBOURS + 1).flat())].sort((a, b) => a - b));
  const seen = new Map<number, Look>();
  /** Pictures that made no difference to a hit when last tried. They are tried again, but after the others. */
  const idle = hits.map(() => new Set<number>());

  const next = (i: number): number | null => {
    if (!hand) return rounds[i].find((k) => !seen.has(k)) ?? null;
    const at = hits[i], left = near[i].filter((k) => !seen.has(k)).sort((a, b) => Math.abs(timeOf(a) - at) - Math.abs(timeOf(b) - at));
    if (!left.length) return null;
    const kinds = standIns([...seen].filter(([, look]) => look).sort(([a], [b]) => Math.abs(timeOf(a) - at) - Math.abs(timeOf(b) - at))[0]?.[1] ?? null);
    /** The swing's numbers if every picture not read yet looked like `rest`, but `one` like `that`. */
    const read = (rest: StandIn, one?: number, that = rest) => {
      const poses: Pose[] = [];
      for (const k of near[i]) {
        const look = seen.has(k) ? seen.get(k)! : (k === one ? that : rest)(timeOf(k) - at);
        if (look) poses.push({ t: timeOf(k), ...look });
      }
      return written(poses, at, hits, hand, aspect);
    };
    const all = kinds.map((kind) => read(kind));
    if (all.every((x) => x === all[0])) return null;
    // The nearest picture that can change something by itself. When only several together can, the nearest of all.
    const matters = (k: number) => {
      const does = kinds.some((rest, j) => kinds.some((that) => that !== rest && read(rest, k, that) !== all[j]));
      if (!does) idle[i].add(k);
      return does;
    };
    return left.filter((k) => !idle[i].has(k)).find(matters) ?? left.filter((k) => idle[i].has(k)).find(matters) ?? left[0];
  };

  return {
    next, timeOf,
    saw: (k, look) => void seen.set(k, look),
    round: (i) => rounds[i],
    has: (k) => seen.has(k),
    poses: () => [...seen].sort(([a], [b]) => a - b).flatMap(([k, look]) => (look ? [{ t: timeOf(k), ...look }] : [])),
  };
}

/**
 * Everything one hit gives to its clip's numbers, so whatever that is next is covered too. The way the whole clip's hits
 * go decides which leg is in front, and the coach can be asked for it, so the swing is written down as read each way,
 * with this hit's own say in it.
 */
function written(poses: readonly Pose[], at: number, hits: readonly number[], hand: Hand, aspect: number): string {
  const across = [hits, [at]].map((h) => acrossAt(poses, at, hand, aspect, h));
  return JSON.stringify([across, ...([-1, 0, 1] as const).map((way) => readSwing(poses, at, hand, aspect, hits, METRICS, way))]);
}

/** Somebody standing side on, for when nobody has been seen yet. Every point not named sits at the hips. */
function somebody(): NonNullable<Look> {
  const p: Spot[] = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, v: 1 }));
  const put = (l: number, r: number, x: number, y: number) => { p[l] = { x: x + 0.02, y, v: 1 }; p[r] = { x: x - 0.02, y, v: 1 }; };
  put(LM.lShoulder, LM.rShoulder, 0.5, 0.3); put(LM.lElbow, LM.rElbow, 0.52, 0.4); put(LM.lWrist, LM.rWrist, 0.55, 0.48);
  put(LM.lKnee, LM.rKnee, 0.53, 0.68); put(LM.lAnkle, LM.rAnkle, 0.5, 0.85);
  return { p, w: p.map((s) => [s.x - 0.5, s.y - 0.5, 0]) };
}

/** What an unread picture might show, `ms` after the hit (before it is negative). */
type StandIn = (ms: number) => Look;

/**
 * Bodies as unlike each other as possible, made from one that was seen, so no rule in measure.ts takes them alike. The
 * last two move: when every unread picture held the same body nothing ever moved, and which way the swing goes, which
 * is how the hand moves from one picture to another, looked settled when it wasn't.
 */
function standIns(like: Look): StandIn[] {
  const { p } = like ?? somebody();
  const mid = (a: number, b: number) => ({ x: (p[a].x + p[b].x) / 2, y: (p[a].y + p[b].y) / 2 });
  const hip = mid(LM.lHip, LM.rHip), torso = Math.max(0.05, Math.abs(hip.y - mid(LM.lShoulder, LM.rShoulder).y));
  /** `up` and `across` are where the hands go, in torso lengths from the hips and from where they were. */
  const made = (size: number, up: number, across: number, v: number, depth: number, flip = 1): NonNullable<Look> => {
    const q = p.map((s): Spot => ({ x: hip.x + (s.x - hip.x) * size * flip, y: hip.y + (s.y - hip.y) * size, v }));
    for (const i of [LM.lWrist, LM.rWrist]) q[i] = { x: q[i].x + across * torso * size, y: hip.y - up * torso * size, v };
    return { p: q, w: q.map((s, i): Spot3 => [s.x - hip.x, s.y - hip.y, i % 2 ? depth : -depth]) };
  };
  const still = [null, made(1, 0.5, 0, 0, 0), made(2, 2, 3, 1, 0), made(0.5, 0, -6, 1, 1), made(1.3, 1, 0, 1, 0, -1)];
  return [...still.map((look) => () => look), ...[1, -1].map((way): StandIn => (ms) => made(1, 0.3, (way * ms) / 50, 1, 0))];
}
