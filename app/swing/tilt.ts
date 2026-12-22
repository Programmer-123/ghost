// How far the phone was tipped between two kept videos, from their two saved frames. The body check and the lesson report
// both take it off the body's lean, so they never say two different things about the same swings. In the browser only.

import { turnBetween, type Box, type Grey } from "../filming/level";
import { DRAWN, type Body } from "./body";
import type { Kept } from "./store";

/** A kept frame in greys, no bigger than turnBetween looks at. */
async function greyOf(frame: Blob): Promise<Grey> {
  const picture = await createImageBitmap(frame), scale = Math.min(1, 640 / Math.max(picture.width, picture.height));
  const c = document.createElement("canvas");
  c.width = Math.round(picture.width * scale);
  c.height = Math.round(picture.height * scale);
  const g = c.getContext("2d", { willReadFrequently: true })!;
  g.drawImage(picture, 0, 0, c.width, c.height);
  picture.close();
  const { data } = g.getImageData(0, 0, c.width, c.height), grey = new Uint8Array(c.width * c.height);
  for (let i = 0; i < grey.length; i += 1) grey[i] = 0.3 * data[4 * i] + 0.59 * data[4 * i + 1] + 0.11 * data[4 * i + 2];
  return { width: c.width, height: c.height, data: grey };
}
/** Where the player is in their kept frame, and a little round them: they move between the videos, so they say nothing about the phone. */
function boxOf(b: Body): Box | null {
  const seen = b.shown?.points.filter((p) => p.v >= DRAWN) ?? [];
  if (!seen.length) return null;
  const x = seen.map((p) => p.x), y = seen.map((p) => p.y), more = 0.05;
  return { x0: Math.min(...x) - more, y0: Math.min(...y) - more, x1: Math.max(...x) + more, y1: Math.max(...y) + more };
}
/** Degrees the scene is turned in the second video against the first, clockwise +, from what is behind the player. Null when that can't be told. */
export async function tiltOf(before: Kept, after: Kept): Promise<number | null> {
  try {
    const [a, b] = await Promise.all([greyOf(before.frame), greyOf(after.frame)]);
    return turnBetween(a, b, { first: boxOf(before.body), second: boxOf(after.body) })?.turn ?? null;
  } catch {
    return null;
  }
}
