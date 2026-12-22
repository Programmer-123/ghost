/**
 * What the body tracker's points say about you: whether you are well placed, which hand is up, and where your shoulders
 * and hips are. The swing itself is read in shape.ts.
 */

export type Hand = "left" | "right";
export interface Point { x: number; y: number; visibility?: number }

export interface Body {
  t: number;
  /** Shoulder centre and torso length in frame heights, not mirrored. */
  cx: number; cy: number; torso: number;
  /** The landmarks, x scaled by the frame's aspect so both axes share a unit. */
  points: Point[];
}

/** MediaPipe pose landmark numbers. */
export const LM = { nose: 0, lEar: 7, rEar: 8, lShoulder: 11, rShoulder: 12, lElbow: 13, rElbow: 14, lWrist: 15, rWrist: 16, lHip: 23, rHip: 24, lKnee: 25, rKnee: 26, lAnkle: 27, rAnkle: 28 } as const;
const MIN_VISIBLE = 0.3;

const mid = (a: Point, b: Point) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const seen = (p: Point | undefined, least = 0.5) => !!p && (p.visibility ?? 1) >= least;

/** Head, shoulders and room to swing: enough to play. */
export function framing(points: Point[] | null, aspect: number): "none" | "close" | "far" | "edge" | "top" | "ok" {
  if (!points || !seen(points[LM.lShoulder]) || !seen(points[LM.rShoulder]) || !seen(points[LM.nose])) return "none";
  const l = points[LM.lShoulder], r = points[LM.rShoulder];
  const width = Math.hypot((l.x - r.x) * aspect, l.y - r.y);
  const height = torsoOf(points.map((p) => ({ ...p, x: p.x * aspect })));
  const size = Math.max(width * 1.35, height);
  if (size > 0.45) return "close";
  if (size < 0.09) return "far";
  const c = mid(l, r);
  // Room for the hand to go back on one side and through on the other, inside the picture.
  if (c.x * aspect < size * 1.05 || (1 - c.x) * aspect < size * 1.05) return "edge";
  if (points[LM.nose].y < 0.08) return "top";
  return "ok";
}

function torsoOf(p: Point[]) {
  const sh = mid(p[LM.lShoulder], p[LM.rShoulder]);
  const wide = Math.hypot(p[LM.lShoulder].x - p[LM.rShoulder].x, p[LM.lShoulder].y - p[LM.rShoulder].y) * 1.35;
  if (!seen(p[LM.lHip], 0.4) && !seen(p[LM.rHip], 0.4)) return wide;
  const hp = mid(p[LM.lHip], p[LM.rHip]);
  return Math.max(wide, Math.hypot(sh.x - hp.x, sh.y - hp.y));
}

/** A hand held up beside the head, wrist above the chin and elbow below it. Returns which one, "both", or null. */
export function raisedHand(points: Point[] | null): Hand | "both" | null {
  if (!points || !seen(points[LM.nose])) return null;
  const chin = points[LM.nose].y * 0.65 + mid(points[LM.lShoulder], points[LM.rShoulder]).y * 0.35;
  const up = (wrist: number, elbow: number) => seen(points[wrist], 0.3) && points[wrist].y < chin && points[wrist].y < points[elbow].y;
  const l = up(LM.lWrist, LM.lElbow), r = up(LM.rWrist, LM.rElbow);
  return l && r ? "both" : l ? "left" : r ? "right" : null;
}

/** Turns each picture's points into a body, with a torso length that doesn't twitch from one picture to the next. */
export class BodyReader {
  private torso = 0;
  read(t: number, raw: Point[] | null, aspect: number): Body | null {
    if (!raw || !seen(raw[LM.lShoulder], MIN_VISIBLE) || !seen(raw[LM.rShoulder], MIN_VISIBLE)) return null;
    const points = raw.map((p) => ({ ...p, x: p.x * aspect })), size = torsoOf(points); if (!(size > 0.02)) return null;
    this.torso = this.torso ? this.torso + (size - this.torso) * 0.12 : size;
    const c = mid(points[LM.lShoulder], points[LM.rShoulder]); return { t, cx: c.x, cy: c.y, torso: this.torso, points };
  }
}
