// The target in words a player can use on court, with no metres: where on the front wall, and where the first bounce
// should land. The exact numbers stay under "Change the target". No React, so player.test.ts can run it.

import { FLOOR, WALL, drawnFloor, partsOf, type Floor, type Target } from "./target";

const pick = (v: number, steps: readonly (readonly [number, string])[], last: string) => steps.find(([to]) => v < to)?.[1] ?? last;

/** How high on the front wall, against the lines painted on it. */
export function heightWords(y_m: number): string {
  return pick(
    y_m,
    [
      [WALL.tin_m + 0.45, "just above the tin"],
      [1.32, "halfway between the tin and the service line"],
      [WALL.service_line_m - 0.18, "just below the service line"],
      [WALL.service_line_m + 0.18, "on the service line"],
      [2.75, "above the service line"],
    ],
    "high on the wall",
  );
}

/** Which part of the court's width, from the forehand side wall. */
export function acrossWords(x_m: number): string {
  return pick(
    x_m,
    [
      [1.0, "close to your forehand side wall"],
      [2.4, "on your forehand side"],
      [4.0, "near the middle"],
      [5.2, "on your backhand side"],
    ],
    "close to your backhand side wall",
  );
}

/** How far back the first bounce lands, against the floor's lines: where the box's middle is, and for a deep box
 *  whether all of it is past the service boxes. */
export function depthWords(f: Floor): string {
  return pick(
    f.z_m,
    [
      [2.2, "short, near the front wall"],
      [FLOOR.short_line_m, "in front of the short line"],
      [6.6, "just behind the short line"],
      [8.4, drawnFloor(f).near_m > FLOOR.box_end_m - FLOOR.line_m ? "deep, behind the service box" : "deep, around the back of the service box"],
    ],
    "right at the back",
  );
}

export const wallWords = (t: Pick<Target, "x_m" | "y_m">) => `${heightWords(t.y_m)}, ${acrossWords(t.x_m)}`;
export const landWords = (f: Floor) => `${depthWords(f)}, ${acrossWords(f.x_m)}`;

/** What makes a shot count, in one sentence. */
export function countsWords(t: Target): string {
  const parts = partsOf(t);
  if (parts.length === 2) return "It counts when it hits the wall box and the first bounce lands in the floor box.";
  return parts[0] === "floor" ? "It counts when the first bounce lands in the floor box. The wall box is only a guide." : "It counts when it hits the wall box.";
}

/** What the partner is asked to judge for each ball. */
export function questionWords(t: Target): string {
  const parts = partsOf(t);
  if (parts.length === 2) return "Wall box, then floor box?";
  return parts[0] === "floor" ? "Did the first bounce land in the box?" : "Did it hit the wall box?";
}

/** The floor box's size as drawn, for marking it out: "1 m wide and 2 m long". */
export function floorSize(f: Floor): string {
  const d = drawnFloor(f);
  const m = (v: number) => `${Number(v.toFixed(1))} m`;
  return `${m(d.hi_m - d.lo_m)} wide and ${m(d.far_m - d.near_m)} long`;
}

/** The set's name as the player sees it: "Set 1" for the page's own names (B1), else the name they gave it. */
export function setName(name: string, index: number): string {
  if (!name) return `Set ${index + 1}`;
  const m = /^B(\d+)$/.exec(name);
  return m ? `Set ${m[1]}` : name;
}
