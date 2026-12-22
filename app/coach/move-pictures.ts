// The pictures and the measured swings kept beside a plan, moved when that plan is joined into another. See twins.ts.

import { dropBodies, dropBody, getBody, putBody } from "../swing/store";
import { SLOTS, dropStill, dropStills, getStill, putStill, type Still } from "./stills";

/** What was moved, unless the captain has changed it or put in another since. */
const unchanged = (a: Still, b: Still | null) => b !== null && a.image.size === b.image.size && JSON.stringify([a.view, a.marks]) === JSON.stringify([b.view, b.marks]);

/**
 * Whatever `now` has of its own stays. The old ones are only dropped once the move is saved. What this gives back puts
 * each of them where it was, for when the joining is undone. The ones that had no room are held until the page closes.
 */
export async function movePictures(gone: string, now: string): Promise<() => Promise<void>> {
  const stills = await Promise.all(SLOTS.map(async (slot) => {
    const [old, own] = await Promise.all([getStill(gone, slot), getStill(now, slot)]);
    return { slot, old, own, saved: !old || own ? true : await putStill(now, slot, old) };
  }));
  const bodies = await Promise.all((["before", "after"] as const).map(async (side) => {
    const [old, own] = await Promise.all([getBody(gone, side), getBody(now, side)]);
    return { side, old, own, saved: !old || own ? true : await putBody(now, side, old) };
  }));
  if (stills.every((s) => s.saved)) await dropStills([gone]);
  if (bodies.every((b) => b.saved)) await dropBodies([gone]);
  return async () => {
    for (const { slot, old, own } of stills) {
      if (old && (await putStill(gone, slot, old)) && !own && unchanged(old, await getStill(now, slot))) await dropStill(now, slot);
    }
    for (const { side, old, own } of bodies) {
      if (old && (await putBody(gone, side, old)) && !own && (await getBody(now, side))?.body.made === old.body.made) await dropBody(now, side);
    }
  };
}
