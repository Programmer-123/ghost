// The courts, seen from above with the front wall or the net at the top, and the positions the phone can call on each.
// Metres: x from the middle of the court (right is plus), z back from the front wall or the net. Another sport is
// another entry here, and one more place at the end of SPORT_IDS in drill.ts.

export type Sport = "squash" | "tennis";
/** Two letters each, because a link holds them. Never rename one. */
export type SpotId = "fl" | "fr" | "ml" | "mr" | "bl" | "br" | "sl" | "sr" | "wl" | "wr" | "dl" | "dr";
export type Spot = { id: SpotId; /** The first word said. */ depth: string; side: "left" | "right"; x: number; z: number };
type Line = [x1: number, z1: number, x2: number, z2: number];
export type Court = {
  label: string;
  /** What players of this sport call it. */
  what: string;
  /** Where they go back to, and what it's called. */
  base: { x: number; z: number; name: string };
  spots: readonly Spot[];
  /** Half the width drawn, and how far back. */
  half: number;
  length: number;
  lines: readonly Line[];
  /** What's at the top of the picture. */
  top: string;
  /** Where to leave the phone. */
  phone: string;
};

const pair = (id: string, depth: string, x: number, z: number): Spot[] => [
  { id: `${id}l` as SpotId, depth, side: "left", x: -x, z },
  { id: `${id}r` as SpotId, depth, side: "right", x, z },
];
/** Both halves of a line that is the same on each side. */
const both = (...l: Line): Line[] => [l, [-l[0], l[1], -l[2], l[3]]];

export const SPORTS: Record<Sport, Court> = {
  squash: {
    label: "Squash",
    what: "ghosting",
    base: { x: 0, z: 5.9, name: "the T" },
    spots: [...pair("f", "front", 2.25, 1.35), ...pair("m", "middle", 2.45, 4.75), ...pair("b", "back", 2.2, 8.4)],
    half: 3.2,
    length: 9.75,
    lines: [[-3.2, 5.465, 3.2, 5.465], [0, 5.465, 0, 9.75], ...both(1.6, 5.465, 1.6, 7.14), ...both(1.6, 7.14, 3.2, 7.14)],
    top: "Front wall",
    phone: "Outside the glass or the door, with the sound right up. If it has to be on court, put it against the middle of the front wall, never in a corner you're running to.",
  },
  tennis: {
    label: "Tennis",
    what: "shadow footwork",
    base: { x: 0, z: 12.5, name: "the middle" },
    spots: [...pair("s", "short", 2.7, 7.4), ...pair("w", "wide", 4.3, 12), ...pair("d", "deep", 2.7, 14.4)],
    half: 5.6,
    length: 15.4,
    lines: [...both(4.115, 0, 4.115, 11.885), ...both(5.485, 0, 5.485, 11.885), [-5.485, 11.885, 5.485, 11.885], [-4.115, 6.4, 4.115, 6.4], [0, 0, 0, 6.4], [0, 11.685, 0, 11.885]],
    top: "Net",
    phone: "By the net post or on the bench, with the sound right up. Clear the balls off the court first.",
  },
};
export const isSport = (v: unknown): v is Sport => typeof v === "string" && Object.hasOwn(SPORTS, v);
export const spotOf = (sport: Sport, id: SpotId) => SPORTS[sport].spots.find((s) => s.id === id)!;

/** "Front" and "left", or "front" and "backhand" for a player who thinks in strokes. */
export function namesOf(d: { sport: Sport; say: "sides" | "strokes"; hand: "right" | "left" }, id: SpotId): [string, string] {
  const s = spotOf(d.sport, id);
  return [s.depth, d.say === "sides" ? s.side : s.side === d.hand ? "forehand" : "backhand"];
}
