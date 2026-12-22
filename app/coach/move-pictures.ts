// The pictures and the measured swings kept beside a plan, moved when that plan is joined into another. See twins.ts.

import { dropBodies, getBody, putBody } from "../swing/store";
import { SLOTS, dropStills, getStill, putStill } from "./stills";

/** Whatever `now` has of its own stays. The old ones are only dropped once the move is saved. */
export async function movePictures(gone: string, now: string): Promise<void> {
  const stills = await Promise.all(SLOTS.map(async (slot) => {
    const [old, own] = await Promise.all([getStill(gone, slot), getStill(now, slot)]);
    return !old || own ? true : putStill(now, slot, old);
  }));
  const bodies = await Promise.all((["before", "after"] as const).map(async (side) => {
    const [old, own] = await Promise.all([getBody(gone, side), getBody(now, side)]);
    return !old || own ? true : putBody(now, side, old);
  }));
  if (stills.every(Boolean)) await dropStills([gone]);
  if (bodies.every(Boolean)) await dropBodies([gone]);
}
