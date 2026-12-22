// A target drawn where it is: the court, table, pitch or green as seen from behind and above the player, to scale, with
// what counts as in filled. One plain drawing for every sport but squash, worked out here as points and written down
// twice, as SVG on the page (scene-view.tsx) and on a canvas in the report. No React, so spots.test.ts can run it.

/** A place in metres: across (right is plus), away from the player, and up. */
export type At = readonly [x: number, z: number, up?: number];
/** line = painted, or the edge of something. faint = there to place it by. dash = the way the ball goes. ink = a thing put down. */
export type Tone = "line" | "faint" | "dash" | "ink";
export type Stroke = { pts: readonly At[]; tone: Tone; closed?: true };
export type Name = { at: At; text: string; /** Which side of the point the words go. */ side?: "left" | "right" | "middle" };
export type Scene = {
  /** Where it is seen from: metres behind z = 0, and above the floor. */
  eye: { back: number; up: number };
  /** What the picture shows: how wide it is at the front, how far it goes, and how high above its far end. */
  frame: { x: readonly [number, number]; z: readonly [number, number]; up?: number };
  strokes: readonly Stroke[];
  /** What counts as in. */
  target: readonly (readonly At[])[];
  /** The word on the target. */
  word: string;
  wordAt?: At;
  /** Where they play it from. */
  you?: At;
  names?: readonly Name[];
};

export type Point = readonly [x: number, y: number];
export type Said = { x: number; y: number; text: string; anchor: "start" | "middle" | "end" };
/** The same as points on a picture `WIDE` across. */
export type Drawing = { high: number; strokes: { pts: Point[]; tone: Tone; closed: boolean }[]; target: Point[][]; word: Said; you: (Said & { spot: Point }) | null; names: Said[] };

export const WIDE = 640;
/** The size of the words on it, for a picture `WIDE` across. */
export const LETTER = 19;

export function drawing(s: Scene, flip = false): Drawing {
  const across = ([x]: At) => (flip ? -x : x);
  const raw = (at: At): Point => {
    const far = s.eye.back + at[1];
    return [across(at) / far, (s.eye.up - (at[2] ?? 0)) / far];
  };
  const ends = s.frame.x.map((x) => raw([x, s.frame.z[0]])[0]);
  const left = Math.min(...ends);
  const by = WIDE / (Math.max(...ends) - left);
  const top = raw([0, s.frame.z[1], s.frame.up ?? 0])[1];
  const put = (at: At): Point => {
    const [x, y] = raw(at);
    return [(x - left) * by, (y - top) * by];
  };
  const high = put([0, s.frame.z[0]])[1];
  const target = s.target.map((ring) => ring.map(put));
  return {
    high,
    strokes: s.strokes.map(({ pts, tone, closed }) => ({ pts: pts.map(put), tone, closed: Boolean(closed) })),
    target,
    word: wordOn(target, s.word, s.wordAt && put(s.wordAt)),
    you: s.you ? youAt(put(s.you)) : null,
    names: (s.names ?? []).map(({ at, text, side = "right" }) => {
      const [x, y] = put(at);
      const way = side === "middle" ? "middle" : (side === "right") !== flip ? "start" : "end";
      return { x, y, text, anchor: way };
    }),
  };
}

/** Where they stand, with the word on the outside, clear of the lines in the middle. */
const youAt = ([x, y]: Point) => ({ spot: [x, y] as const, x: x < WIDE / 2 - 1 ? x - 14 : x + 14, y: y + 6, text: "YOU", anchor: x < WIDE / 2 - 1 ? ("end" as const) : ("start" as const) });

/** The word goes in the middle of what counts when there is room for it, under a wide strip, and beside anything else. */
function wordOn(target: readonly Point[][], text: string, at?: Point): Said {
  if (at) return { x: at[0], y: at[1], text, anchor: "middle" };
  const all = target[0];
  const [xs, ys] = [all.map((p) => p[0]), all.map((p) => p[1])];
  const [l, r, t, b] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const y = (t + b) / 2 + LETTER * 0.36;
  const long = text.length * LETTER * 0.74;
  // The slant of a box's sides leaves it narrower than it looks.
  if (r - l > WIDE * 0.45 && b - t < LETTER * 1.5) return { x: (l + r) / 2, y: b + LETTER * 1.2, text, anchor: "middle" };
  if (r - l > long * 1.35 && b - t > LETTER * 1.5) return { x: (l + r) / 2, y, text, anchor: "middle" };
  return (l + r) / 2 > WIDE / 2 ? { x: l - 12, y, text, anchor: "end" } : { x: r + 12, y, text, anchor: "start" };
}

// ---- things to draw -----------------------------------------------------------------------------------------------

export const seg = (tone: Tone, ...pts: At[]): Stroke => ({ pts, tone });
export const ring = (tone: Tone, pts: readonly At[]): Stroke => ({ pts, tone, closed: true });
/** A box on the floor, from one corner to the other. */
export const box = (x0: number, z0: number, x1: number, z1: number): At[] => [[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
export const round = (x: number, z: number, r: number, n = 48): At[] => Array.from({ length: n }, (_, i) => [x + r * Math.cos((2 * Math.PI * i) / n), z + r * Math.sin((2 * Math.PI * i) / n)]);
/** A cone, a marker or a tube, standing up. */
export const cone = (x: number, z: number, size: number): Stroke => ring("ink", [[x - size / 2, z], [x, z, size * 1.25], [x + size / 2, z]]);
export const flag = (x: number, z: number, high: number): Stroke[] => [seg("ink", [x, z], [x, z, high]), ring("ink", [[x, z, high], [x + high * 0.32, z, high * 0.86], [x, z, high * 0.72]])];
/** A net: its top edge, a little lower in the middle, its posts and its foot. */
export const net = (z: number, half: number, high: number, middle: number): Stroke[] => [
  seg("line", [-half, z], [-half, z, high], [0, z, middle], [half, z, high], [half, z]),
  seg("faint", [-half, z], [half, z]),
];
export const stumps = (z: number): Stroke[] => [-1, 0, 1].map((i) => seg("ink", [i * 0.0953, z], [i * 0.0953, z, 0.711]));
