// How far the phone was tipped between a player's two videos, from the frame kept of each. In a file of its own so the
// lesson report asks it the same way as the body check, and never gives another answer.

import { turnBetween, type Box, type Grey } from "../filming/level";
import { DRAWN, type Body } from "./body";

type Filmed = { body: Body; frame: Blob };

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
export const tiltBetween = (before: Filmed, after: Filmed): Promise<number | null> =>
  Promise.all([greyOf(before.frame), greyOf(after.frame)])
    .then(([a, b]) => turnBetween(a, b, { first: boxOf(before.body), second: boxOf(after.body) })?.turn ?? null)
    .catch(() => null);
