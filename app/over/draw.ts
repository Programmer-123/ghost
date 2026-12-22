// The two bodies on a canvas: the miss as it was filmed, in orange, and the good one over it as a ghost, in cyan. Bodies
// are drawn in light: a see-through shape for the ghost, fine lines for the bones, and the playing hand's path. A joint
// the tracker didn't see isn't drawn.

import { DRAWN } from "../swing/body";
import { LM } from "../swing/measure";
import type { Put } from "./ghost";

type G = CanvasRenderingContext2D;
type P = { x: number; y: number; v: number };

const mid = (a: P, b: P): P => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, v: Math.min(a.v, b.v) });
const LIMBS: readonly (readonly [readonly number[], number])[] = [
  // The points along each limb, and how thick it is drawn, as a share of shoulders to hips.
  [[LM.lHip, LM.lKnee, LM.lAnkle], 0.2], [[LM.rHip, LM.rKnee, LM.rAnkle], 0.2],
  [[LM.lShoulder, LM.lElbow, LM.lWrist], 0.13], [[LM.rShoulder, LM.rElbow, LM.rWrist], 0.13],
];
const TRUNK = [LM.lShoulder, LM.rShoulder, LM.rHip, LM.lHip];
/** MediaPipe's numbers for the ears, which the measures don't use. */
const EARS = [7, 8] as const;

export type Look = { colour: string; /** The see-through shape under the lines. */ body: number; /** Lines, in the canvas's own units. */ line: number; /** A dark edge, to be read on a light wall. */ edge: boolean };

/** One body, its points already in the canvas's own units. */
export function drawBody(g: G, points: readonly P[], { colour, body, line, edge }: Look) {
  const seen = (...ix: number[]) => ix.every((i) => points[i].v >= DRAWN);
  const [neck, hips] = [mid(points[LM.lShoulder], points[LM.rShoulder]), mid(points[LM.lHip], points[LM.rHip])];
  const torso = Math.hypot(neck.x - hips.x, neck.y - hips.y);
  if (!(torso > 0)) return;
  const limbs = LIMBS.flatMap(([ix, thick]) => [[ix[0], ix[1]], [ix[1], ix[2]]].filter(([a, b]) => seen(a, b)).map(([a, b]) => ({ a: points[a], b: points[b], thick })));
  // Between the ears when they were seen, else back a little from the nose.
  const ears = seen(...EARS) && seen(LM.lShoulder, LM.rShoulder) ? mid(points[EARS[0]], points[EARS[1]]) : null, nose = points[LM.nose];
  const head = ears ?? (seen(LM.nose, LM.lShoulder, LM.rShoulder) ? { x: nose.x + (neck.x - nose.x) * 0.22, y: nose.y - torso * 0.05 } : null), round = torso * 0.21;
  const trunk = seen(...TRUNK) ? TRUNK.map((i) => points[i]) : null;
  g.save();
  g.lineCap = g.lineJoin = "round";
  if (body > 0) {
    // Drawn solid on a canvas of its own and laid on once, so where an arm crosses the body it isn't twice as bright.
    const sheet = sheetFor(g);
    const s = sheet.getContext("2d")!;
    s.setTransform(1, 0, 0, 1, 0, 0);
    s.clearRect(0, 0, sheet.width, sheet.height);
    s.setTransform(g.getTransform());
    s.lineCap = s.lineJoin = "round";
    s.strokeStyle = s.fillStyle = colour;
    for (const { a, b, thick } of limbs) stroke(s, [a, b], thick * torso);
    if (trunk) {
      shape(s, trunk);
      s.fill();
      s.lineWidth = 0.24 * torso;
      s.stroke();
    }
    if (head) { s.beginPath(); s.arc(head.x, head.y, round, 0, 7); s.fill(); }
    g.save();
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.globalAlpha = body;
    g.drawImage(sheet, 0, 0);
    g.restore();
  }
  for (const [ink, wide] of edge ? ([["rgb(0 0 0 / 0.5)", line * 2.4], [colour, line]] as const) : ([[colour, line]] as const)) {
    g.strokeStyle = ink;
    for (const { a, b } of limbs) stroke(g, [a, b], wide);
    if (trunk) { shape(g, trunk); g.lineWidth = wide; g.stroke(); }
    if (head) { g.beginPath(); g.arc(head.x, head.y, round, 0, 7); g.lineWidth = wide; g.stroke(); }
  }
  // Small hollow markers at the joints that have a line to sit on.
  for (const { b } of limbs) {
    g.beginPath();
    g.arc(b.x, b.y, line * 1.7, 0, 7);
    g.fillStyle = "#000";
    g.fill();
    g.strokeStyle = colour;
    g.lineWidth = line * 0.8;
    g.stroke();
  }
  g.restore();
}
/** A trunk seen side on is a line and not a box, so its corners go round the outside. */
function shape(g: G, corners: readonly P[]) {
  const c = corners.reduce((s, p) => ({ x: s.x + p.x / 4, y: s.y + p.y / 4 }), { x: 0, y: 0 });
  const round = [...corners].sort((a, b) => Math.atan2(a.y - c.y, a.x - c.x) - Math.atan2(b.y - c.y, b.x - c.x));
  g.beginPath();
  round.forEach((p, i) => (i ? g.lineTo(p.x, p.y) : g.moveTo(p.x, p.y)));
  g.closePath();
}
function stroke(g: G, pts: readonly { x: number; y: number }[], wide: number) {
  g.beginPath();
  pts.forEach((p, i) => (i ? g.lineTo(p.x, p.y) : g.moveTo(p.x, p.y)));
  g.lineWidth = wide;
  g.stroke();
}
let sheet: HTMLCanvasElement | null = null;
function sheetFor(g: G) {
  sheet ??= document.createElement("canvas");
  if (sheet.width !== g.canvas.width || sheet.height !== g.canvas.height) [sheet.width, sheet.height] = [g.canvas.width, g.canvas.height];
  return sheet;
}

/** How much of the playing hand's path is drawn behind it, ms: enough to see the shape of the swing it is in. */
const TAIL = 420;
/** The path the playing hand has just taken, fading behind it. */
export function drawTrail(g: G, runs: readonly { t: number; x: number; y: number }[][], now: number, colour: string, wide: number, put: Put) {
  g.save();
  g.lineCap = "round";
  g.strokeStyle = colour;
  // Only while the hand is in sight. Its path from before the tracker lost it, left hanging in the air, says nothing.
  for (const run of runs.filter((r) => r[0].t <= now && r[r.length - 1].t >= now - 70)) {
    for (let i = 1; i < run.length; i += 1) {
      const [a, b] = [run[i - 1], run[i]];
      if (a.t >= now || b.t < now - TAIL) continue;
      const share = Math.min(1, (now - a.t) / (b.t - a.t)), to = { x: a.x + (b.x - a.x) * share, y: a.y + (b.y - a.y) * share };
      g.globalAlpha = 0.9 * (1 - (now - Math.min(now, b.t)) / TAIL) ** 1.5;
      stroke(g, [put(a), put(to)], wide);
    }
  }
  g.restore();
}
