// A body drawn on a report's page: the lines the body check read, on its own or over the frame they were read from,
// and the angle a number is. Colours say whose it is: orange for what the player did before, cyan for after.

import { LM, sidesOf, type MetricId } from "../swing/measure";
import { WINDOW, keepIn, place, type Size, type View } from "./frame";
import { INK, RULE, drawStill } from "./picture";
import type { Plan } from "./plan";
import { SEEN_ENOUGH, angleOf, figureOf, typical, type Dot, type Figure, type Swing } from "./report";

const mid = (a: Dot, b: Dot): Dot => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, v: Math.min(a.v, b.v) });
export const edge = (g: CanvasRenderingContext2D, x: number, y: number, wide: number, high: number) => {
  g.strokeStyle = RULE;
  g.lineWidth = 1.5;
  g.strokeRect(x, y, wide, high);
};

/** The outside edge of a few points, so a trunk seen side on is a thin shape and not two crossing lines. */
function round(pts: readonly Dot[]): Dot[] {
  const by = [...pts].sort((a, b) => a.x - b.x || a.y - b.y);
  const half = (list: readonly Dot[]) => {
    const out: Dot[] = [];
    for (const p of list) {
      while (out.length > 1) {
        const [a, b] = [out[out.length - 2], out[out.length - 1]];
        if ((b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x) > 0) break;
        out.pop();
      }
      out.push(p);
    }
    return out.slice(0, -1);
  };
  return [...half(by), ...half([...by].reverse())];
}

/** Where each point of a figure goes, in the page's own units. */
type Put = (d: Dot) => Dot;

/** The hitting arm and the front leg are what a coach looks at, so the other two are drawn fainter. */
function drawBody(g: CanvasRenderingContext2D, figure: Figure, put: Put, hand: Plan["hand"], colour: string, thick: number, onPhoto: boolean) {
  const p = figure.pts.map(put);
  const seen = (...ix: number[]) => ix.every((i) => p[i].v >= SEEN_ENOUGH);
  const s = sidesOf(hand, figure.pts, figure.forward);
  const leftFront = s.frontAnkle === LM.lAnkle;
  const [left, right] = [[LM.lShoulder, LM.lElbow, LM.lWrist], [LM.rShoulder, LM.rElbow, LM.rWrist]];
  const [other, hitting] = hand === "right" ? [left, right] : [right, left];
  const [lLeg, rLeg] = [[LM.lHip, LM.lKnee, LM.lAnkle], [LM.rHip, LM.rKnee, LM.rAnkle]];
  const [back, front] = leftFront ? [rLeg, lLeg] : [lLeg, rLeg];
  const trunk = [LM.lShoulder, LM.rShoulder, LM.rHip, LM.lHip];
  const [neck, hips] = [mid(p[LM.lShoulder], p[LM.rShoulder]), mid(p[LM.lHip], p[LM.rHip])];
  const torso = Math.hypot(neck.x - hips.x, neck.y - hips.y);
  g.save();
  g.lineCap = "round";
  g.lineJoin = "round";
  const line = (path: Path2D, alpha: number, wide = thick) => {
    if (onPhoto) {
      g.globalAlpha = alpha * 0.45;
      g.strokeStyle = "#000";
      g.lineWidth = wide * 2;
      g.stroke(path);
    }
    g.globalAlpha = alpha;
    g.strokeStyle = colour;
    g.lineWidth = wide;
    g.stroke(path);
  };
  const limb = (ix: readonly number[], alpha: number) => {
    const path = new Path2D();
    for (const [a, b] of [[ix[0], ix[1]], [ix[1], ix[2]]]) {
      if (!seen(a, b)) continue;
      path.moveTo(p[a].x, p[a].y);
      path.lineTo(p[b].x, p[b].y);
    }
    line(path, alpha);
    g.fillStyle = colour;
    for (const [i, next] of [[ix[1], ix[0]], [ix[2], ix[1]]]) {
      if (!seen(i, next)) continue; // a dot with no line to it says nothing
      g.beginPath();
      g.arc(p[i].x, p[i].y, thick * 1.15, 0, Math.PI * 2);
      g.fill();
    }
  };
  const far = onPhoto ? 0.7 : 0.5;
  // Without the racket arm the other one would be taken for it, so then neither is drawn.
  const arms = seen(...hitting);
  if (arms) limb(other, far);
  limb(back, far);
  if (seen(...trunk)) {
    const path = new Path2D();
    round(trunk.map((i) => p[i])).forEach((d, i) => (i ? path.lineTo(d.x, d.y) : path.moveTo(d.x, d.y)));
    path.closePath();
    g.globalAlpha = onPhoto ? 0.18 : 0.24;
    g.fillStyle = colour;
    g.fill(path);
    line(path, 1);
  }
  if (!onPhoto && seen(LM.nose)) {
    // The nose is at the front of the head, so the head's middle is a little towards the neck.
    const path = new Path2D();
    path.arc(p[LM.nose].x + (neck.x - p[LM.nose].x) * 0.3, p[LM.nose].y - torso * 0.06, torso * 0.2, 0, Math.PI * 2);
    line(path, 1);
  }
  limb(front, 1);
  if (arms) limb(hitting, 1);
  g.restore();
}

/** The angle a number is: the line it is measured from, dashed, and the turn from there to the limb. */
function drawAngle(g: CanvasRenderingContext2D, id: MetricId, figure: Figure, put: Put, hand: Plan["hand"], scale: number, colour: string, onPhoto: boolean, tilt = 0) {
  const a = angleOf(id, figure, hand, tilt);
  if (!a) return;
  const [at, from, to] = [put(a.at), put(a.from), put(a.to)];
  const long = scale * 0.62;
  const way = (d: Dot) => Math.atan2(d.y - at.y, d.x - at.x);
  const [w0, w1] = [way(from), way(to)];
  const turn = Math.atan2(Math.sin(w1 - w0), Math.cos(w1 - w0));
  const [ray, arc] = [new Path2D(), new Path2D()];
  ray.moveTo(at.x, at.y);
  ray.lineTo(at.x + Math.cos(w0) * long, at.y + Math.sin(w0) * long);
  arc.arc(at.x, at.y, long * 0.6, w0, w0 + turn, turn < 0);
  g.save();
  if (onPhoto) {
    g.strokeStyle = "rgb(0 0 0 / 0.5)";
    g.lineWidth = 7;
    g.stroke(ray);
    g.lineWidth = 9;
    g.stroke(arc);
  }
  g.strokeStyle = INK;
  g.lineWidth = onPhoto ? 3 : 2.5;
  g.setLineDash([9, 9]);
  g.stroke(ray);
  g.setLineDash([]);
  g.strokeStyle = colour;
  g.lineWidth = 4;
  g.stroke(arc);
  g.restore();
}

/** Figures in a window: the same place and size for all of them, as big as they fit. */
function fitting(figures: readonly Figure[], x: number, y: number, wide: number, high: number, pad: number): { put: Put; scale: number } {
  const all = figures.flatMap((b) => b.pts.filter((d) => d.v >= SEEN_ENOUGH));
  const [x0, x1] = [Math.min(...all.map((d) => d.x)), Math.max(...all.map((d) => d.x))];
  const [y0, y1] = [Math.min(...all.map((d) => d.y)), Math.max(...all.map((d) => d.y)) + 0.2];
  const scale = Math.min((wide - 2 * pad) / (x1 - x0), (high - 2 * pad) / (y1 - y0));
  return { put: (d) => ({ x: x + wide / 2 + (d.x - (x0 + x1) / 2) * scale, y: y + high / 2 - (d.y - (y0 + y1) / 2) * scale, v: d.v }), scale };
}

/** A frame closed in on the body, so two filmed from different distances come out the same size. */
async function closeIn({ body, frame }: Swing): Promise<(Size & { image: Blob; view: View }) | null> {
  if (!frame || !body.shown) return null;
  const url = URL.createObjectURL(frame);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const size = { w: image.naturalWidth, h: image.naturalHeight };
    const p = body.shown.points;
    const [hip, sh] = [mid(p[LM.lHip], p[LM.rHip]), mid(p[LM.lShoulder], p[LM.rShoulder])];
    const torso = Math.hypot((sh.x - hip.x) * size.w, (sh.y - hip.y) * size.h);
    // Four and a half torsos top to bottom holds a whole body, with room in front for the racket.
    const whole = place({ zoom: 1, x: 0.5, y: 0.5 }, size, WINDOW[0], WINDOW[1]);
    const zoom = WINDOW[1] / 4.5 / ((torso * whole.height) / size.h);
    return { ...size, image: frame, view: keepIn({ zoom, x: hip.x + ((body.shown.forward || 0) * 0.4 * torso) / size.w, y: hip.y + (0.12 * torso) / size.h }, size) };
  } catch {
    return null;
  } finally {
    URL.revokeObjectURL(url);
  }
}

/** `tilt` = degrees clockwise the phone turned this picture against the other one. */
export type Drawn = { swing: Swing; colour: string; tilt?: number };
/** One swing in a window: over their picture where there is one and it may be shown, or as lines on black, at the same
 *  size as `all` the swings it is seen beside. The angle is left off where this swing isn't close to the number. */
export async function drawSwing(g: CanvasRenderingContext2D, { swing, colour, tilt = 0 }: Drawn, all: readonly Drawn[], hand: Plan["hand"], angle: MetricId | null, photo: boolean, x: number, y: number, wide: number) {
  // Over their picture the body stays where the picture has it. On black it is stood up level with the other one.
  const close = photo ? await closeIn(swing) : null;
  const figure = figureOf(swing.body, close ? 0 : tilt);
  if (!figure) return;
  const high = (wide * WINDOW[1]) / WINDOW[0];
  const arc = angle && typical(swing.body, angle) ? angle : null;
  g.save();
  if (close) {
    await drawStill(g, close, x, y, wide, false);
    const b = place(close.view, close, wide, high);
    const p = swing.body.shown!.points;
    const [hip, neck] = [mid(p[LM.lHip], p[LM.rHip]), mid(p[LM.lShoulder], p[LM.rShoulder])];
    const on = (d: { x: number; y: number }) => ({ x: x + b.left + d.x * b.width, y: y + b.top + d.y * b.height });
    const [h, n] = [on(hip), on(neck)];
    const torso = Math.hypot(n.x - h.x, n.y - h.y);
    const put: Put = (d) => ({ x: h.x + d.x * torso, y: h.y - d.y * torso, v: d.v });
    g.beginPath();
    g.rect(x, y, wide, high);
    g.clip();
    drawBody(g, figure, put, hand, colour, wide / 88, true);
    if (arc) drawAngle(g, arc, figure, put, hand, torso, colour, true, tilt);
  } else {
    const { put, scale } = fitting(all.flatMap((a) => figureOf(a.swing.body, a.tilt) ?? []), x, y, wide, high, wide / 10);
    drawBody(g, figure, put, hand, colour, wide / 73, false);
    if (arc) drawAngle(g, arc, figure, put, hand, scale, colour, false);
  }
  g.restore();
  edge(g, x, y, wide, high);
}
