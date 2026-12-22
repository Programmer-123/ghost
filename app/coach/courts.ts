// The tennis court and the golf green in metres, for the drawings of the ready-made shots. A painted size is the
// sport's own rule, with its source beside it. What is only there to show where things are (a green's edge) says so.
// `z` runs away from the player: 0 is their own baseline, or the ball.
//
// Whatever a size is not from is OURS: how big a target is fair for a club player. Those are in spots.ts and README.md.

import { box, flag, net, ring, round, seg, type At, type Scene } from "./scene";

/**
 * ITF Rules of Tennis 2026, rule 1: https://www.world.tennis/media/7221/2026-rules-of-tennis-english.pdf
 * 23.77 long, 8.23 wide for singles and 10.97 for doubles, service lines 6.40 from the net, the net 0.914 high in the
 * middle and 1.07 at its posts, which stand 0.914 outside the court.
 */
export const TENNIS = { long: 23.77, single: 8.23 / 2, double: 10.97 / 2, net: 23.77 / 2, service: 6.4 };
/** The hole, 4 1/4 inches across: https://www.usga.org/etc/designs/usga/content/rule-book/rule-14253.html */
export const HOLE = 0.108 / 2;

type View = Pick<Scene, "eye" | "frame" | "strokes" | "names">;

export function tennis(): View {
  const { long, single, double, net: mid, service } = TENNIS;
  return {
    eye: { back: 44, up: 32 },
    frame: { x: [-double - 0.7, double + 0.7], z: [-1.6, long + 0.4] },
    strokes: [
      ring("line", box(-double, 0, double, long)),
      seg("line", [-single, 0], [-single, long]), seg("line", [single, 0], [single, long]),
      seg("line", [-single, mid - service], [single, mid - service]), seg("line", [-single, mid + service], [single, mid + service]),
      seg("line", [0, mid - service], [0, mid + service]),
      seg("line", [0, 0], [0, 0.35]), seg("line", [0, long], [0, long - 0.35]),
      ...net(mid, double + 0.914, 1.07, 0.914),
    ],
    names: [{ at: [double + 1.1, mid, 0.3], text: "NET" }],
  };
}

/** A green round the hole. Its edge is only there to look like one. */
export function green(hole: number, size: number, eye: Scene["eye"], frame: Scene["frame"], edge?: { x: number; z: number; rx: number; rz: number }): View {
  return {
    eye, frame,
    strokes: [
      ...(edge ? [ring("faint", round(0, 0, 1).map(([x, z]): At => [edge.x + x * edge.rx * (1 + 0.12 * Math.sin(3 * Math.atan2(z, x))), edge.z + z * edge.rz]))] : []),
      seg("dash", [0, 0], [0, hole]),
      ...flag(0, hole, size),
    ],
  };
}
