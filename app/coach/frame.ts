// The sums behind drawing on a video: which part of a picture is in the window, where a finger is on it, how far one
// step moves, and the marks themselves. A mark is kept in the picture's own 0 to 1, so it stays on the body part it
// was drawn on however the picture is framed. Nothing here measures anything: a mark is the coach's own line. No
// React, so frame.test.ts can run it.

import { GHOST_COLOUR, YOU_COLOUR } from "../ghost/colours";

/** A window's shape, wide by high: the one a swing is framed in, and the one a coach's photo is. */
export type Shape = readonly [wide: number, high: number];
export const WINDOW: Shape = [4, 5];
export const SQUARE: Shape = [1, 1];
export const MOST_ZOOM = 8;

/** What the window shows: how far in, and the point of the picture at its middle. */
export type View = { zoom: number; x: number; y: number };
export const WHOLE: View = { zoom: 1, x: 0.5, y: 0.5 };
export type Size = { w: number; h: number };
export type Box = { left: number; top: number; width: number; height: number };

/** Where the picture sits in a window `W` by `H`. At zoom 1 all of it shows. */
export function place(v: View, { w, h }: Size, W: number, H: number): Box {
  const k = Math.min(W / w, H / h) * v.zoom;
  return { left: W / 2 - v.x * w * k, top: H / 2 - v.y * h * k, width: w * k, height: h * k };
}

/** The view with no more empty edge than it needs: a side that fits is centred, one that doesn't fills the window. */
export function keepIn(v: View, size: Size, [W, H] = WINDOW): View {
  const zoom = Math.min(MOST_ZOOM, Math.max(1, v.zoom));
  const { width, height } = place({ ...v, zoom }, size, W, H);
  const hold = (at: number, long: number, room: number) => (long <= room ? 0.5 : Math.min(1 - room / 2 / long, Math.max(room / 2 / long, at)));
  return { zoom, x: hold(v.x, width, W), y: hold(v.y, height, H) };
}

/** Zoomed by `by`, with what is under (px, py) staying there. Both are 0 to 1 across the window. */
export function zoomAt(v: View, size: Size, by: number, px = 0.5, py = 0.5, win = WINDOW): View {
  const zoom = Math.min(MOST_ZOOM, Math.max(1, v.zoom * by));
  const [x, y] = toPicture(v, size, px, py, win);
  const next = place({ zoom, x: 0, y: 0 }, size, ...win);
  return keepIn({ zoom, x: x - ((px - 0.5) * win[0]) / next.width, y: y - ((py - 0.5) * win[1]) / next.height }, size, win);
}

/** How far in the picture has to be to fill the window. */
export function filling(size: Size, win = WINDOW): number {
  const { width, height } = place(WHOLE, size, ...win);
  return Math.max(win[0] / width, win[1] / height);
}

/** Closer in on what is under (px, py), with the window filled: what a tap on the player does. */
export function closeOn(v: View, size: Size, px: number, py: number, win = WINDOW): View {
  const [x, y] = toPicture(v, size, px, py, win);
  return keepIn({ zoom: filling(size, win) * 1.15, x, y }, size, win);
}

/** Dragged by (dx, dy), each a share of the window. */
export function panBy(v: View, size: Size, dx: number, dy: number, win = WINDOW): View {
  const { width, height } = place(v, size, ...win);
  return keepIn({ ...v, x: v.x - (dx * win[0]) / width, y: v.y - (dy * win[1]) / height }, size, win);
}

/** The point of the picture under (px, py) of the window. */
export function toPicture(v: View, size: Size, px: number, py: number, [W, H] = WINDOW): Point {
  const b = place(v, size, 1, H / W);
  return [(px - b.left) / b.width, ((py * H) / W - b.top) / b.height];
}

// ---- stepping through a video -------------------------------------------------------------------------------------

/** A step when the video's own rate isn't known yet: phones and WhatsApp mostly play at 30 a second. */
export const STEP_S = 1 / 30;

/** The time between frames, from the times of frames as they were shown: the usual gap, so a dropped frame is no matter. */
export function stepFrom(times: readonly number[]): number {
  const gaps = times.slice(1).map((t, i) => t - times[i]).filter((g) => g > 1 / 250 && g < 1 / 8).sort((a, b) => a - b);
  return gaps.length < 5 ? STEP_S : gaps[Math.floor(gaps.length / 4)];
}

/** One frame on or back: aimed at the middle of the frame, because a time on its edge can show the one before. */
export function stepTo(now: number, by: 1 | -1, step: number, long: number): number {
  const at = (Math.floor(now / step + 1e-3) + by + 0.5) * step;
  return Math.max(0, Math.min(at, Math.max(0, long - step / 2)));
}

// ---- marks --------------------------------------------------------------------------------------------------------

export type Point = [number, number];
export const INKS = ["did", "do"] as const;
/** `did` = what the player did, orange. `do` = what to do, cyan. */
export type Ink = (typeof INKS)[number];
export const INK_COLOUR: Record<Ink, string> = { did: YOU_COLOUR, do: GHOST_COLOUR };
export const TOOLS = ["line", "arrow", "circle", "pen"] as const;
export type Tool = (typeof TOOLS)[number];
/** `at`: both ends of a line, the tail and point of an arrow, two corners round a circle, or every point of the pen. */
export type Mark = { ink: Ink; tool: Tool; at: Point[] };

/** The mark a finger has made so far: the pen keeps its whole path, the rest only where it started and where it is. */
export const markFrom = (ink: Ink, tool: Tool, path: Point[]): Mark => ({ ink, tool, at: tool === "pen" ? path : [path[0], path[path.length - 1]] });

/** Too small to have been meant: a tap, or a finger that slipped. `view` because close in, a short mark is a real one. */
export function meant(m: Mark, v: View): boolean {
  const xs = m.at.map((p) => p[0]);
  const ys = m.at.map((p) => p[1]);
  return Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) * v.zoom > 0.025;
}

/** Draws the marks on a picture sitting at `box`. `thick` is the line's width; a dark edge keeps it clear of a bright court. */
export function drawMarks(g: CanvasRenderingContext2D, marks: readonly Mark[], box: Box, thick: number): void {
  g.lineCap = "round";
  g.lineJoin = "round";
  for (const m of marks) {
    const at = m.at.map(([x, y]): Point => [box.left + x * box.width, box.top + y * box.height]);
    const [a, b] = [at[0], at[at.length - 1]];
    const path = new Path2D();
    if (m.tool === "circle") {
      path.ellipse((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, Math.abs(b[0] - a[0]) / 2, Math.abs(b[1] - a[1]) / 2, 0, 0, Math.PI * 2);
    } else {
      path.moveTo(...a);
      for (const p of at.slice(1)) path.lineTo(...p);
      if (m.tool === "arrow") {
        const long = Math.min(thick * 5, Math.hypot(b[0] - a[0], b[1] - a[1]) * 0.6);
        const way = Math.atan2(b[1] - a[1], b[0] - a[0]);
        for (const side of [-0.5, 0.5]) {
          path.moveTo(b[0] - long * Math.cos(way + side), b[1] - long * Math.sin(way + side));
          path.lineTo(...b);
        }
      }
    }
    g.strokeStyle = "rgb(0 0 0 / 0.55)";
    g.lineWidth = thick * 1.9;
    g.stroke(path);
    g.strokeStyle = INK_COLOUR[m.ink];
    g.lineWidth = thick;
    g.stroke(path);
  }
}
