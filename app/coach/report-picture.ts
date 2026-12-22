// The lesson report as pages: tall ones, so each fills a phone's screen, and each part goes on the next page when it
// would run off this one. Every number keeps the label that says where it came from, because a page travels without
// us. Drawn in the browser from what is on this phone; nothing is uploaded.

import { GHOST_COLOUR, YOU_COLOUR } from "../ghost/colours";
import { LOW_M, MID, project } from "../ghost/target/court-view";
import { FLOOR, WALL, drawnFloor } from "../ghost/target/target";
import { LM, metric, sidesOf, type MetricId } from "../swing/measure";
import { show } from "../swing/compare";
import { BRAND, BRAND_FILE } from "./brand";
import { INKS, INK_COLOUR, WINDOW, keepIn, place, type Size, type View } from "./frame";
import { INK, M, MOCK, QUIET, RULE, SOFT, W, drawStill, faces, fileOf, lines, start, type Faces } from "./picture";
import { pdfOf, type Link, type PdfPage, type Words } from "./pdf";
import { PRACTICE_BALLS, courtSide, firstOf, floorFor, nextRetest, practiceOf, rate, retestsOf, type CourtAim, type Lesson, type Plan, type Side } from "./plan";
import { SEEN_ENOUGH, SWING_TAGS, angleOf, basis, fileName, has, lessonDay, lined, measured, rows, type Dot, type Measured, type PartId, type Sources, type Swing } from "./report";
import type { Still } from "./stills";
import { INK_WORDS, VERDICT_WORDS, capital, coachName, day, outcome, retestName, shotWords, targetWords } from "./words";

/** A page is 9 by 16 at the most, which fills a phone's screen. One with less on it is shorter, so nobody scrolls
 *  through nothing. */
const PAGE_H = 1920;
const TOP = 178; // under the line along the top
const FOOT = 130; // what is left under the last part, for the line along the bottom
/** The space each side of the line between two parts: this, or less where that saves a page. */
const ROOM = [36, 58] as const;
const GAP = 36;
const HALF = (W - 2 * M - GAP) / 2;
const TALL = (HALF * WINDOW[1]) / WINDOW[0];
const RIGHT = M + HALF + GAP;
const FULL = W - 2 * M;
const COLOUR: Record<Side, string> = { before: YOU_COLOUR, after: GHOST_COLOUR };

type Pen = NonNullable<ReturnType<typeof start>> & { f: Faces; words: Words[]; links: Link[] };
/** Something `high` tall that can be drawn with its top at `y`. */
type Block = { high: number; draw: (pen: Pen, y: number) => void | Promise<void> };

// ---- words --------------------------------------------------------------------------------------------------------

type Type = { size: number; high?: number; weight?: number; serif?: boolean; colour?: string };
const fontOf = (f: Faces, t: Type) => (t.serif ? `italic 400 ${t.size}px ${f.serif}` : `${t.weight ?? 300} ${t.size}px ${f.body}`);

/** The words cut into as few lines as they need, with the breaks where they read best: lines of about the same length,
 *  after a full stop or a comma where there is one, and never between a number and what it counts. */
function even(g: CanvasRenderingContext2D, said: string, wide: number, most: number): string[] {
  const plain = lines(g, said, wide, most);
  const n = plain.length;
  const words = said.split(" ");
  if (n < 2 || n > 6 || plain[n - 1].endsWith("…")) return plain;
  const long = (from: number, to: number) => g.measureText(words.slice(from, to).join(" ")).width;
  const about = Math.min(wide, (long(0, words.length) / n) * 1.04);
  const cost = (from: number, to: number) => {
    const w = long(from, to);
    if (w > wide && to - from > 1) return Infinity;
    const last = words[to - 1];
    const stop = to === words.length ? 0 : /[.!?]$/.test(last) ? -0.12 : /[,;:]$/.test(last) ? -0.015 : /^\d+$/.test(last) || last.length < 3 ? 0.1 : 0;
    return ((w - about) / wide) ** 2 + stop;
  };
  // best[k][to] = the cheapest way to set the first `to` words in k lines, and where its last line starts.
  let best: { cost: number; cuts: number[] }[] = words.map((_, i) => ({ cost: cost(0, i + 1), cuts: [] }));
  for (let k = 1; k < n; k++) {
    best = words.map((_, i) => {
      let pick = { cost: Infinity, cuts: [] as number[] };
      for (let from = k; from <= i; from++) {
        const c = best[from - 1].cost + cost(from, i + 1);
        if (c < pick.cost) pick = { cost: c, cuts: [...best[from - 1].cuts, from] };
      }
      return pick;
    });
  }
  const { cost: total, cuts } = best[words.length - 1];
  return total === Infinity ? plain : [0, ...cuts].map((from, i) => words.slice(from, cuts[i] ?? words.length).join(" "));
}

/** Words in a column, `most` lines at the most. */
function text(g: CanvasRenderingContext2D, f: Faces, said: string, t: Type, x: number, wide: number, most: number): Block {
  const font = fontOf(f, t);
  const high = t.high ?? Math.round(t.size * 1.4);
  g.font = font;
  const all = said ? even(g, said, wide, most) : [];
  return {
    high: all.length * high,
    draw: ({ g, words }, y) => {
      g.font = font;
      g.fillStyle = t.colour ?? INK;
      all.forEach((l, i) => {
        const at = y + i * high + high / 2 + t.size * 0.34;
        g.fillText(l, x, at, wide);
        words.push({ text: l, x, y: at, size: t.size });
      });
    },
  };
}
/** A small label with its baseline at `y`. */
function tag(pen: Pen, said: string, x: number, y: number, how: Parameters<Pen["label"]>[3] = {}) {
  const long = pen.label(said, x, y, how);
  pen.words.push({ text: said, x: how.right ? x - long : x, y, size: how.size ?? 23 });
  return long;
}
/** One big thin line, made smaller until it fits. */
function big(pen: Pen, said: string, x: number, y: number, size: number, wide: number, colour: string, least = 40) {
  const { g, f, words } = pen;
  let s = size;
  do g.font = `200 ${s}px ${f.body}`;
  while (g.measureText(said).width > wide && (s -= 4) > least);
  g.fillStyle = colour;
  g.fillText(said, x - s * 0.04, y, wide);
  words.push({ text: said, x, y, size: s });
  return g.measureText(said).width;
}

/** Blocks one under the other. */
const stack = (gap: number, ...blocks: Block[]): Block => {
  const all = blocks.filter((b) => b.high > 0);
  return {
    high: all.reduce((n, b) => n + b.high, 0) + gap * Math.max(0, all.length - 1),
    draw: async (pen, y) => {
      for (const b of all) {
        await b.draw(pen, y);
        y += b.high + gap;
      }
    },
  };
};
/** Two blocks side by side, their tops level. */
const beside = (a: Block, b: Block): Block => ({
  high: Math.max(a.high, b.high),
  draw: async (pen, y) => {
    await a.draw(pen, y);
    await b.draw(pen, y);
  },
});
const HEAD = 62;
/** A part with its label above it. */
const under = (said: string, block: Block): Block => ({
  high: HEAD + block.high,
  draw: async (pen, y) => {
    tag(pen, said, M, y + 18);
    await block.draw(pen, y + HEAD);
  },
});

// ---- the swing ----------------------------------------------------------------------------------------------------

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

/** A body, from points already in the picture's own pixels. The hitting arm and the front leg are what a coach looks
 *  at, so the other two are drawn fainter. */
function drawBody(g: CanvasRenderingContext2D, p: readonly Dot[], hand: Plan["hand"], colour: string, thick: number, onPhoto: boolean) {
  const seen = (...ix: number[]) => ix.every((i) => p[i].v >= SEEN_ENOUGH);
  const s = sidesOf(hand, p, p[LM.nose].x >= (p[LM.lHip].x + p[LM.rHip].x) / 2 ? 1 : -1);
  const left = s.frontAnkle === LM.lAnkle;
  const arms = hand === "right" ? [[LM.lShoulder, LM.lElbow, LM.lWrist], [LM.rShoulder, LM.rElbow, LM.rWrist]] : [[LM.rShoulder, LM.rElbow, LM.rWrist], [LM.lShoulder, LM.lElbow, LM.lWrist]];
  const legs = left ? [[LM.rHip, LM.rKnee, LM.rAnkle], [LM.lHip, LM.lKnee, LM.lAnkle]] : [[LM.lHip, LM.lKnee, LM.lAnkle], [LM.rHip, LM.rKnee, LM.rAnkle]];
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
  limb(arms[0], far);
  limb(legs[0], far);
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
  limb(legs[1], 1);
  limb(arms[1], 1);
  g.restore();
}

/** The angle a number is, drawn on the body: the line it is measured from, dashed, and the turn from there to the limb. */
function drawAngle(g: CanvasRenderingContext2D, id: MetricId, pts: readonly Dot[], hand: Plan["hand"], put: (d: Dot) => Dot, scale: number, colour: string, onPhoto = false) {
  const a = angleOf(id, pts, hand);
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

/** Where lined-up bodies go in a window: the same place and size for all of them, as big as they fit. */
function fitting(bodies: readonly (readonly Dot[])[], x: number, y: number, wide: number, high: number, pad: number) {
  const all = bodies.flatMap((b) => b.filter((d) => d.v >= SEEN_ENOUGH));
  const [x0, x1] = [Math.min(...all.map((d) => d.x)), Math.max(...all.map((d) => d.x))];
  const [y0, y1] = [Math.min(...all.map((d) => d.y)), Math.max(...all.map((d) => d.y)) + 0.2];
  const scale = Math.min((wide - 2 * pad) / (x1 - x0), (high - 2 * pad) / (y1 - y0));
  const put = (d: Dot): Dot => ({ x: x + wide / 2 + (d.x - (x0 + x1) / 2) * scale, y: y + high / 2 - (d.y - (y0 + y1) / 2) * scale, v: d.v });
  return { put, scale };
}

const mid = (a: Dot, b: Dot): Dot => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, v: Math.min(a.v, b.v) });
const edge = (g: CanvasRenderingContext2D, x: number, y: number, wide: number, high: number) => {
  g.strokeStyle = RULE;
  g.lineWidth = 1.5;
  g.strokeRect(x, y, wide, high);
};

/** A frame closed in on the body, so two filmed from different distances come out the same size. */
async function closeIn(swing: Swing): Promise<(Size & { image: Blob; view: View }) | null> {
  const { body, frame } = swing;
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

/** Their picture, closed in on them, with the lines of their body over it. False when there's no picture to show. */
async function drawFilmed(g: CanvasRenderingContext2D, swing: Swing, hand: Plan["hand"], colour: string, angle: MetricId | undefined, x: number, y: number, wide: number): Promise<boolean> {
  const close = await closeIn(swing);
  const pts = lined(swing.body);
  if (!close || !pts) return false;
  const high = (wide * WINDOW[1]) / WINDOW[0];
  await drawStill(g, close, x, y, wide, false);
  const b = place(close.view, close, wide, high);
  const on = swing.body.shown!.points.map((p) => ({ x: x + b.left + p.x * b.width, y: y + b.top + p.y * b.height, v: p.v }));
  g.save();
  g.beginPath();
  g.rect(x, y, wide, high);
  g.clip();
  drawBody(g, on, hand, colour, wide / 88, true);
  if (angle) {
    // The angle is worked out on the lined-up body, then put back where the body is in the picture.
    const [hip, neck] = [mid(on[LM.lHip], on[LM.rHip]), mid(on[LM.lShoulder], on[LM.rShoulder])];
    const torso = Math.hypot(neck.x - hip.x, neck.y - hip.y);
    const flip = swing.body.shown!.forward === -1 ? -1 : 1;
    drawAngle(g, angle, pts, hand, (d) => ({ x: hip.x + d.x * flip * torso, y: hip.y - d.y * torso, v: d.v }), torso, colour, true);
  }
  g.restore();
  return true;
}

function pair(src: Sources, hand: Plan["hand"], photos: boolean, m: Measured | null): Block {
  const top = m?.kind === "both" ? m.real[0]?.id : undefined;
  return {
    high: 40 + TALL,
    draw: async (pen, y) => {
      const { g } = pen;
      const both = ([["before", M], ["after", RIGHT]] as const).map(([side, x]) => ({ side, x, swing: src.swings[side], still: src.stills[side] }));
      const bodies = both.map((b) => (b.swing ? lined(b.swing.body) : null));
      const drawn = bodies.every(Boolean) ? (bodies as Dot[][]) : null;
      for (const [i, { side, x, swing, still }] of both.entries()) {
        tag(pen, side === "before" ? "Before" : "After", x, y + 16, { colour: COLOUR[side] });
        const at = y + 40;
        if (drawn && photos && swing && (await drawFilmed(g, swing, hand, COLOUR[side], top, x, at, HALF))) {
          // drawn on their picture
        } else if (drawn) {
          const { put, scale } = fitting(drawn, x, at, HALF, TALL, 44);
          drawBody(g, drawn[i].map(put), hand, COLOUR[side], 6, false);
          if (top) drawAngle(g, top, drawn[i], hand, put, scale, COLOUR[side]);
        } else if (still) await drawStill(g, still, x, at, HALF, false);
        edge(g, x, at, HALF, TALL);
      }
    },
  };
}

/** Both bodies over each other, and beside them the numbers that really changed; or the one swing there is, and where
 *  each number starts from. `wide` = how wide the picture is. */
function changed(g: CanvasRenderingContext2D, f: Faces, plan: Plan, m: Measured, src: Sources, counted: boolean, photos: boolean, wide: number): Block {
  const bodies = (["before", "after"] as const).flatMap((side) => {
    const pts = src.swings[side] && lined(src.swings[side].body);
    return pts ? [{ side, pts }] : [];
  });
  const high = (wide * WINDOW[1]) / WINDOW[0];
  const [x, room] = bodies.length ? [M + wide + GAP, FULL - wide - GAP] : [M, FULL];
  const figure: Block = {
    high,
    draw: async ({ g }, y) => {
      // One swing on its own is best seen on their picture. Two are easier to compare without one behind them.
      const knee = m.kind === "one" ? m.rows.find((r) => r.id === "knee")?.id : undefined;
      const only = bodies.length === 1 && photos ? src.swings[bodies[0].side] : null;
      if (only && (await drawFilmed(g, only, plan.hand, COLOUR[bodies[0].side], knee, M, y, wide))) return edge(g, M, y, wide, high);
      const { put, scale } = fitting(bodies.map((b) => b.pts), M, y, wide, high, wide / 10);
      const top = m.kind === "both" ? m.real[0]?.id : undefined;
      for (const { side, pts } of bodies) {
        drawBody(g, pts.map(put), plan.hand, COLOUR[side], wide / 80, false);
        if (top) drawAngle(g, top, pts, plan.hand, put, scale, COLOUR[side]);
      }
      edge(g, M, y, wide, high);
    },
  };
  const said = rows(m);
  let list: Block[];
  if (m.kind === "one") {
    list = m.rows.map((r) => {
      const name = text(g, f, metric(r.id).name, { size: 27, high: 37, colour: SOFT }, x, room, 2);
      return {
        high: name.high + 46,
        draw: (pen, y) => {
          tag(pen, `${show(r.id, r.middle)}${r.spread === null ? "" : ` ± ${show(r.id, r.spread)}`}`, x, y + name.high + 36, { colour: INK, size: 32, space: 0 });
          return name.draw(pen, y);
        },
      };
    });
  } else if (said.length === 1) {
    // One thing changed, so it can be as big as it deserves.
    const [r] = said;
    const number = (n: string, name: string, colour: string): Block => ({
      high: 172,
      draw: (pen, y) => {
        tag(pen, name, x, y + 18, { colour, size: 21 });
        big(pen, n, x, y + 146, 140, room, colour);
      },
    });
    list = [text(g, f, r.name, { size: 34, high: 46 }, x, room, 2), number(r.before, "Before", YOU_COLOUR), number(r.after, "After", GHOST_COLOUR), text(g, f, `${capital(r.word)}.`, { size: 34, high: 46 }, x, room, 2)];
  } else if (said.length) {
    list = said.map((r) => {
      const name = text(g, f, r.name, { size: 28, high: 38, colour: SOFT }, x, room, 2);
      const word = text(g, f, `${capital(r.word)}.`, { size: 30 }, x, room, 1);
      return {
        high: name.high + 86 + word.high,
        draw: async (pen: Pen, y: number) => {
          await name.draw(pen, y);
          const at = y + name.high + 66;
          const g = pen.g;
          const parts: [string, string][] = [[r.before, YOU_COLOUR], ["→", QUIET], [r.after, GHOST_COLOUR]];
          let size = 74;
          const space = () => size * 0.22;
          const long = () => {
            g.font = `200 ${size}px ${f.body}`;
            return parts.reduce((n, [s]) => n + g.measureText(s).width, 0) + 2 * space();
          };
          while (long() > room && size > 34) size -= 2;
          let to = x - size * 0.04;
          for (const [s, colour] of parts) {
            g.fillStyle = colour;
            g.fillText(s, to, at);
            to += g.measureText(s).width + space();
          }
          pen.words.push({ text: `${r.before} to ${r.after}`, x, y: at, size });
          await word.draw(pen, at + 16);
        },
      };
    });
  } else list = [text(g, f, "Nothing moved by more than your swings normally vary.", { size: 34, high: 48 }, x, room, 8)];
  const tags: Block = {
    high: 26,
    draw: (pen, y) => {
      const to = M + tag(pen, `[ ${SWING_TAGS[0]} ]`, M, y + 20, { colour: YOU_COLOUR, size: 21, space: 0.12 }) + 26;
      tag(pen, `[ ${SWING_TAGS[1]} ]`, to, y + 20, { colour: SOFT, size: 21, space: 0.12 });
    },
  };
  const side = stack(said.length === 1 ? 30 : 34, ...list);
  return stack(28, bodies.length ? beside(figure, side) : side, tags, text(g, f, basis(m, counted), { size: 27, high: 40, colour: SOFT }, M, FULL, 3));
}

// ---- the rest -----------------------------------------------------------------------------------------------------

function count(g: CanvasRenderingContext2D, f: Faces, plan: Plan): Block | null {
  const o = outcome(plan);
  const first = firstOf(plan);
  if (!first) return null;
  const between = o ? practiceOf(plan).length : 0;
  const said = o
    ? `${VERDICT_WORDS[o.means]}${between ? ` ${between === 1 ? "1 practice count" : `${between} practice counts`} in between.` : ""}`
    : nextRetest(plan) === null ? "" : `The number to move. We count again around ${day(nextRetest(plan)!)}.`;
  const cols = o ? ([["First count", o.before, M, false], [retestName(plan, retestsOf(plan).length - 1), o.after, RIGHT, true]] as const) : ([["First count", first, M, true]] as const);
  const numbers: Block = {
    high: 208,
    draw: (pen, y) => {
      for (const [name, c, x, now] of cols) {
        const colour = now ? YOU_COLOUR : "rgb(237 239 245 / 0.6)";
        tag(pen, `${name} · ${day(c.at)}`, x, y + 18, { space: 0.1 });
        const long = big(pen, String(rate(c)), x, y + 154, 150, HALF - 90, colour);
        pen.g.font = `200 68px ${f.body}`;
        pen.g.fillText("%", x + long, y + 154);
        tag(pen, `${c.hit} of ${c.of} in`, x, y + 204, { colour: SOFT, space: 0.08, size: 25 });
      }
    },
  };
  const by = `[ counted by hand${plan.remote ? ", by the player" : plan.coach ? `, with ${plan.coach}` : ""} ]`;
  const how: Block = { high: 26, draw: (pen, y) => void tag(pen, by, M, y + 20, { size: 21, space: 0.12 }) };
  return stack(22, numbers, text(g, f, said, { size: 31, high: 44 }, M, FULL, 3), how);
}

/** The coach's drawing beside the cue, or the cue on its own, as big as it goes. */
function cue(g: CanvasRenderingContext2D, f: Faces, plan: Plan, reply: Still | null): Block | null {
  if (!plan.cue && !reply) return null;
  const name = outcome(plan) ? "Worked on" : "Your one thing";
  if (!reply) {
    const size = plan.cue.length > 60 ? 72 : 88;
    return under(name, text(g, f, plan.cue, { size, high: size * 1.08, serif: true }, M, FULL, 5));
  }
  const used = INKS.filter((ink) => reply.marks.some((k) => k.ink === ink));
  const picture: Block = {
    high: TALL + (used.length ? 52 : 0),
    draw: async (pen, y) => {
      await drawStill(pen.g, reply, M, y, HALF, true);
      edge(pen.g, M, y, HALF, TALL);
      let x = M;
      for (const ink of used) {
        pen.g.fillStyle = INK_COLOUR[ink];
        pen.g.fillRect(x, y + TALL + 34, 30, 5);
        x += 42;
        x += tag(pen, INK_WORDS[ink].player, x, y + TALL + 44, { colour: SOFT, size: 20, space: 0.08 }) + 26;
      }
    },
  };
  return under(name, beside(picture, text(g, f, plan.cue, { size: 66, high: 72, serif: true }, RIGHT, HALF, 7)));
}

/** The court from behind, with the box to land it in, as the page draws it. */
function court(plan: Plan, aim: CourtAim, x: number, wide: number): Block {
  const [left, foot] = project(0, 0, FLOOR.length_m);
  const top = project(0, LOW_M, 0)[1];
  const k = wide / (-2 * left);
  return {
    high: (foot - top) * k,
    draw: ({ g }, y) => {
      const w = FLOOR.width_m;
      const right = courtSide(plan.hand, aim.stroke) === "right";
      const at = (across: number, up: number, back: number): [number, number] => {
        const [px, py] = project(across, up, back);
        return [x + (px - left) * k, y + (py - top) * k];
      };
      const path = (pts: [number, number][], close: boolean) => {
        g.beginPath();
        pts.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p)));
        if (close) g.closePath();
      };
      g.save();
      g.beginPath();
      g.rect(x - 1, y, wide + 2, (foot - top) * k + 1);
      g.clip();
      g.strokeStyle = "rgb(237 239 245 / 0.4)";
      g.lineWidth = 1.75;
      const inner = FLOOR.box_m + FLOOR.line_m / 2;
      const [near, far] = [FLOOR.short_line_m, FLOOR.box_end_m - FLOOR.line_m / 2];
      const shapes: [[number, number, number][], boolean][] = [
        [[[0, 0, 0], [w, 0, 0], [w, 0, FLOOR.length_m], [0, 0, FLOOR.length_m]], true],
        [[[0, 0, near], [w, 0, near]], false],
        [[[MID, 0, near], [MID, 0, FLOOR.length_m]], false],
        [[[0, 0, near], [inner, 0, near], [inner, 0, far], [0, 0, far]], true],
        [[[w - inner, 0, near], [w, 0, near], [w, 0, far], [w - inner, 0, far]], true],
        [[[0, WALL.out_line_m, 0], [w, WALL.out_line_m, 0], [w, 0, 0], [0, 0, 0]], true],
        [[[0, WALL.service_line_m, 0], [w, WALL.service_line_m, 0]], false],
        [[[0, WALL.tin_m, 0], [w, WALL.tin_m, 0]], false],
      ];
      for (const [pts, close] of shapes) {
        path(pts.map((p) => at(...p)), close);
        g.stroke();
      }
      const d = drawnFloor(floorFor(aim));
      const side = (m: number) => (right ? w - m : m);
      path([at(side(d.lo_m), 0, d.near_m), at(side(d.hi_m), 0, d.near_m), at(side(d.hi_m), 0, d.far_m), at(side(d.lo_m), 0, d.far_m)], true);
      g.fillStyle = "rgb(91 231 240 / 0.28)";
      g.fill();
      g.strokeStyle = GHOST_COLOUR;
      g.lineWidth = 3;
      g.stroke();
      g.restore();
    },
  };
}

function practise(g: CanvasRenderingContext2D, f: Faces, plan: Plan, lesson: Lesson, url: string): Block {
  const aim = plan.aim;
  const what = stack(
    22,
    text(g, f, lesson.next, { size: 43, high: 59 }, M, FULL, 7),
    text(g, f, `${lesson.next ? "Then count" : "Count"} ${PRACTICE_BALLS} balls, twice a week, and send ${coachName(plan)} the number.`, { size: 31, high: 44, colour: SOFT }, M, FULL, 3),
  );
  const target = aim.on === "court"
    ? stack(24, court(plan, aim, M + 90, FULL - 180), text(g, f, `${targetWords(plan)}.`, { size: 29, high: 42, colour: SOFT }, M, FULL, 2))
    : stack(14, { high: 26, draw: (pen, y) => void tag(pen, "Target", M, y + 20) }, text(g, f, aim.target, { size: 50, high: 64, weight: 200, colour: GHOST_COLOUR }, M, FULL, 3));
  const button: Block = {
    high: 150,
    draw: (pen, y) => {
      const said = `Count ${PRACTICE_BALLS} balls`;
      pen.g.fillStyle = INK;
      pen.g.fillRect(M, y, FULL, 104);
      const size = 27;
      pen.g.font = `400 ${size}px ${f.mono}`;
      const long = [...said].reduce((n, c) => n + pen.g.measureText(c.toUpperCase()).width + size * 0.16, 0);
      tag(pen, said, (W - long) / 2, y + 62, { colour: "#000", size, space: 0.16 });
      pen.links.push({ url, x: M, y, w: FULL, h: 104 });
      tag(pen, "Tap it. Opens on your phone, no app and no login.", M, y + 144, { size: 21, space: 0.08 });
    },
  };
  return under("Until next time", stack(48, what, target, button));
}

function dates(g: CanvasRenderingContext2D, f: Faces, plan: Plan, lesson: Lesson): Block | null {
  const due = nextRetest(plan);
  const both = [...(lesson.when ? [["Next lesson", lesson.when]] : []), ...(due === null ? [] : [[retestName(plan), `Around ${lessonDay(due).replace(/ \d+$/, "")}`]])];
  if (!both.length) return null;
  return both
    .map(([name, said], i): Block => {
      const x = i ? RIGHT : M;
      const words = text(g, f, said, { size: 36, high: 50 }, x, both.length > 1 ? HALF : FULL, 3);
      return { high: HEAD - 8 + words.high, draw: async (pen, y) => { tag(pen, name, x, y + 18); await words.draw(pen, y + HEAD - 8); } };
    })
    .reduce(beside);
}

function title(g: CanvasRenderingContext2D, f: Faces, plan: Plan, at: number): Block {
  // With no name on it, the shot takes the name's place.
  const said = plan.player || capital(shotWords(plan));
  let size = 168;
  do g.font = `200 ${size}px ${f.body}`;
  while (g.measureText(said).width > FULL && (size -= 4) > 72);
  const base = Math.round(size * 0.76);
  return {
    high: base + 86,
    draw: (pen, y) => {
      big(pen, said, M, y + base, size, FULL, INK, 72);
      tag(pen, plan.player ? `${shotWords(plan)} · ${lessonDay(at)}` : lessonDay(at), M, y + base + 66, { colour: SOFT, space: 0.12, size: 25 });
    },
  };
}

// ---- the pages ----------------------------------------------------------------------------------------------------

export type Shown = { /** Parts the coach has left out. */ out: ReadonlySet<PartId>; /** Their picture, or only the lines of their body. */ photos: boolean };
type Page = { canvas: HTMLCanvasElement; high: number; words: Words[]; links: Link[] };

/** The pages one at a time, so a phone holds one big picture and not four. */
async function* drawReport(plan: Plan, lesson: Lesson, src: Sources, shown: Shown, url: string, sharp: number): AsyncGenerator<Page> {
  const f = await faces();
  const ruler = document.createElement("canvas").getContext("2d");
  if (!ruler) return;
  const there = has(plan, src);
  const on = (id: PartId) => there[id] && !shown.out.has(id);
  const m = measured(src.swings);
  const drawing = on("drawing") && shown.photos ? src.stills.reply : null;
  const parts: (Block | null)[] = [
    title(ruler, f, plan, lesson.at),
    on("swing") ? pair(src, plan.hand, shown.photos, m) : null,
    on("count") ? count(ruler, f, plan) : null,
    lesson.note ? under(`From ${coachName(plan)}`, text(ruler, f, lesson.note, { size: 47, high: 59, serif: true }, M, FULL, 12)) : null,
    cue(ruler, f, plan, drawing),
    on("changed") && m ? under(m.kind === "one" ? "Your swing at the hit" : m.real.length ? "What changed at the hit" : "At the hit, before and after", changed(ruler, f, plan, m, src, on("count") && Boolean(outcome(plan)), shown.photos, drawing ? HALF : 560)) : null,
    on("practise") ? practise(ruler, f, plan, lesson, url) : null,
    dates(ruler, f, plan, lesson),
  ];

  // Each part goes on the page that is open if it fits there, and on the next if not. The name and the two swings are
  // one part, with no line between them.
  const [name, swings, ...rest] = parts;
  const all = [swings ? stack(40, name!, swings) : name!, ...rest].filter((b): b is Block => Boolean(b?.high));
  const sheets: Block[][] = [];
  const tall = (sheet: readonly Block[], room: number) => TOP + sheet.reduce((n, b) => n + b.high, 0) + 2 * room * (sheet.length - 1) + FOOT;
  for (const b of all) {
    const open = sheets.at(-1);
    if (open && tall([...open, b], ROOM[0]) <= PAGE_H) open.push(b);
    else sheets.push([b]);
  }

  for (const [i, sheet] of sheets.entries()) {
    const over = tall(sheet, ROOM[1]) - PAGE_H;
    const room = over > 0 && sheet.length > 1 ? Math.max(ROOM[0], ROOM[1] - over / 2 / (sheet.length - 1)) : ROOM[1];
    const high = Math.round(tall(sheet, room));
    const d = start(high, f, sharp);
    if (!d) return;
    const pen: Pen = { ...d, f, words: [], links: [] };
    tag(pen, i ? plan.player || shotWords(plan) : plan.coach || "Lesson report", M, 112, { colour: INK, size: 26 });
    if (plan.sample) tag(pen, "[ mock ]", W - M, 112, { colour: MOCK, right: true });
    else if (i) tag(pen, day(lesson.at), W - M, 112, { colour: SOFT, right: true });
    let y = TOP;
    for (const [k, b] of sheet.entries()) {
      if (k) {
        pen.rule(y + room);
        y += 2 * room;
      }
      await b.draw(pen, y);
      y += b.high;
    }
    tag(pen, `Made with ${BRAND}`, M, high - 56, { size: 20 });
    if (sheets.length > 1) tag(pen, `${i + 1} / ${sheets.length}`, W - M, high - 56, { size: 20, right: true });
    yield { canvas: pen.canvas, high, words: pen.words, links: pen.links };
  }
}

export type Report = { pdf: File; pictures: File[] };
/** The report as a file to send, and as pictures of its pages. */
export async function makeReport(plan: Plan, lesson: Lesson, src: Sources, shown: Shown, url: string): Promise<Report | null> {
  const pictures: File[] = [];
  const made: PdfPage[] = [];
  for await (const p of drawReport(plan, lesson, src, shown, url, 2)) {
    const file = await fileOf(p.canvas, `${BRAND_FILE}-lesson-${pictures.length + 1}`, true);
    if (!file) return null;
    pictures.push(file);
    made.push({ jpeg: new Uint8Array(await file.arrayBuffer()), px: [p.canvas.width, p.canvas.height], size: [W, p.high], words: p.words, links: p.links });
    p.canvas.width = 0; // a phone has little room for pictures this size, and is slow to notice one is finished with
  }
  if (!made.length) return null;
  const name = fileName(plan, lesson.at);
  return { pdf: new File([pdfOf(made, { title: name, author: plan.coach || BRAND })], `${name}.pdf`, { type: "application/pdf" }), pictures };
}
