/**
 * The body as thirteen points, measured in torso lengths from the middle of the shoulders, x to the screen's right and y
 * down. Yours comes from the camera, mirrored so that your right hand is on the right. The ghost's comes from your own
 * saved round, or is drawn by rule when the round came from a link or the computer (a link never carries a body).
 */
import { LM, type Body, type Hand, type Point } from "./swing";

/** nose, shoulders, elbows, wrists, hips, knees, ankles; left before right, as the player's own sides. */
export const JOINTS = [LM.nose, LM.lShoulder, LM.rShoulder, LM.lElbow, LM.rElbow, LM.lWrist, LM.rWrist, LM.lHip, LM.rHip, LM.lKnee, LM.rKnee, LM.lAnkle, LM.rAnkle] as const;
export const BONES: [number, number][] = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6], [1, 7], [2, 8], [7, 8], [7, 9], [9, 11], [8, 10], [10, 12]];
export interface Joint { x: number; y: number; on: boolean }
export type Figure = Joint[];

export function figureOf(body: Body): Figure {
  return JOINTS.map((k) => {
    const p: Point = body.points[k];
    return { x: -(p.x - body.cx) / body.torso, y: (p.y - body.cy) / body.torso, on: (p.visibility ?? 1) > 0.4 };
  });
}

export const wristOf = (hand: Hand) => (hand === "right" ? 6 : 5);

/** Ease one figure towards another, so 30 camera frames a second look smooth on a 60 or 120 Hz screen. */
export function ease(from: Figure | null, to: Figure, share: number): Figure {
  if (!from) return to;
  return to.map((p, i) => ({ x: from[i].x + (p.x - from[i].x) * share, y: from[i].y + (p.y - from[i].y) * share, on: p.on }));
}

// ---- A saved round's motion: twelve figures a second, two signed bytes a joint ----
const RATE = 1000 / 12, UNIT = 32;

export class Recorder {
  private bytes: number[] = [];
  private next = 0;
  private last: Figure | null = null;
  add(t: number, f: Figure) {
    if (t < 0) return;
    for (; this.next <= t; this.next += RATE) this.write(this.last ?? f);
    this.last = f;
  }
  private write(f: Figure) {
    if (this.bytes.length > 26 * 12 * 70) return;
    for (const p of f) this.bytes.push(p.on ? (Math.max(-127, Math.min(127, Math.round(p.x * UNIT))) & 255) : 128, Math.max(-127, Math.min(127, Math.round(p.y * UNIT))) & 255);
  }
  done(): string { let s = ""; for (let i = 0; i < this.bytes.length; i += 4096) s += String.fromCharCode(...this.bytes.slice(i, i + 4096)); return btoa(s); }
}

export class Playback {
  private bytes: Int8Array;
  constructor(text: string) { const raw = atob(text); this.bytes = Int8Array.from({ length: raw.length }, (_, i) => (raw.charCodeAt(i) << 24) >> 24); }
  at(t: number): Figure | null {
    const n = Math.floor(this.bytes.length / 26); if (n < 2) return null;
    const at = Math.max(0, Math.min(n - 1.001, t / RATE)), i = Math.floor(at), u = at - i;
    return JOINTS.map((_, k) => {
      const a = i * 26 + k * 2, b = a + 26, B = this.bytes, on = B[a] !== -128 && B[b] !== -128;
      return { on, x: (B[a] + (B[b] - B[a]) * u) / UNIT, y: (B[a + 1] + (B[b + 1] - B[a + 1]) * u) / UNIT };
    });
  }
}

// ---- A ghost with no recorded body: a standing player whose arm swings to meet each ball ----
const bend = (a: { x: number; y: number }, b: { x: number; y: number }, l1: number, l2: number, way: number) => {
  const dx = b.x - a.x, dy = b.y - a.y, d = Math.min(l1 + l2 - 0.001, Math.max(0.05, Math.hypot(dx, dy)));
  const along = (l1 * l1 - l2 * l2 + d * d) / (2 * d), off = Math.sqrt(Math.max(0, l1 * l1 - along * along)) * way, L = Math.hypot(dx, dy) || 1;
  return { x: a.x + (dx / L) * along - (dy / L) * off, y: a.y + (dy / L) * along + (dx / L) * off };
};
/** since: ms since the swing met the ball (negative before). */
export function drawnFigure(since: number, t: number, hand: Hand): Figure {
  const s = hand === "right" ? 1 : -1, sway = Math.sin(t / 900) * 0.03;
  const path: [number, number, number][] = [[-900, 0.72, 0.5], [-420, 1.35, -0.1], [-120, 1.3, 0.25], [0, 0.95, 0.5], [130, -0.1, 0.25], [300, -0.55, -0.15], [900, 0.72, 0.5]];
  let hx = path[0][1], hy = path[0][2];
  for (let i = 1; i < path.length; i++) if (since >= path[i - 1][0] && since < path[i][0]) {
    let u = (since - path[i - 1][0]) / (path[i][0] - path[i - 1][0]); if (i < 3 || i === 6) u = u * u * (3 - 2 * u);
    hx = path[i - 1][1] + (path[i][1] - path[i - 1][1]) * u; hy = path[i - 1][2] + (path[i][2] - path[i - 1][2]) * u;
  }
  const turn = Math.max(-1, Math.min(1, -(hx - 0.7) * 0.5)), w = 0.36 - Math.abs(turn) * 0.04;
  const near = { x: s * w + sway, y: 0.02 }, far = { x: -s * w + sway, y: 0 }, wrist = { x: s * hx + sway, y: hy }, idle = { x: -s * 0.75 + sway, y: 0.42 };
  const e1 = bend(near, wrist, 0.58, 0.56, -s), e2 = bend(far, idle, 0.58, 0.5, s);
  const hip = 1, foot = 2.75, p = (x: number, y: number): Joint => ({ x, y, on: true });
  const [L, R, LE, RE, LW, RW] = s === 1 ? [far, near, e2, e1, idle, wrist] : [near, far, e1, e2, wrist, idle];
  return [p(sway * 1.4, -0.46), p(L.x, L.y), p(R.x, R.y), p(LE.x, LE.y), p(RE.x, RE.y), p(LW.x, LW.y), p(RW.x, RW.y), p(-0.22, hip), p(0.22, hip), p(-0.42, 1.85), p(0.42, 1.85), p(-0.5, foot), p(0.5, foot)];
}
