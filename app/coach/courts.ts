// Every sport's court, table, pitch and green in metres, for the drawings of the ready-made shots. A painted size is
// the sport's own rule, with its source beside it. What is only there to show where things are (a green's edge, a tee)
// says so. `z` runs away from the player: 0 is their own baseline, or the ball, or the stumps they bowl or bat at.
//
// Whatever a size is not from is OURS: how big a target is fair for a club player. Those are in spots.ts and README.md.

import { box, flag, net, ring, round, seg, stumps, type At, type Scene, type Stroke } from "./scene";

/**
 * ITF Rules of Tennis 2026, rule 1: https://www.world.tennis/media/7221/2026-rules-of-tennis-english.pdf
 * 23.77 long, 8.23 wide for singles and 10.97 for doubles, service lines 6.40 from the net, the net 0.914 high in the
 * middle and 1.07 at its posts, which stand 0.914 outside the court.
 */
export const TENNIS = { long: 23.77, single: 8.23 / 2, double: 10.97 / 2, net: 23.77 / 2, service: 6.4 };
/**
 * FIP Rules of Padel, rule 1: https://www.padelfip.com/wp-content/uploads/2025/12/FIP_Rules-of-Padel.pdf
 * 20 by 10 inside the walls, service lines 6.95 from the net, the centre line 0.20 past them, the net 0.88 high in the
 * middle and 0.92 at its ends. The back wall is 3 m of wall with 1 m of fence on it; the sides step down from it.
 */
export const PADEL = { long: 20, half: 5, net: 10, service: 6.95, wall: 3 };
/**
 * BWF Laws of Badminton, law 1: https://system.bwfbadminton.com/documents/folder_1_81/Regulations/Laws/Part%20II%20Section%201A%20-%20Laws%20of%20Badminton%20-%20June%202016%20Revised.pdf
 * with the lengths it draws, as https://olympics.com/en/news/badminton-court-size-dimension-measurement-length-width-net-height-service-line
 * gives them: 13.40 by 6.10, 5.18 wide for singles, short service lines 1.98 from the net, the long one for doubles
 * 0.76 in from the back, the net 1.524 high in the middle and 1.55 at its posts. A racket is 0.68 long at the most (law 4).
 */
export const BADMINTON = { long: 13.4, single: 5.18 / 2, double: 6.1 / 2, net: 6.7, short: 1.98, back: 0.76, racket: 0.68 };
/**
 * ITTF Laws as Table Tennis England prints them, law 2.1: https://www.tabletennisengland.co.uk/content/uploads/2026/07/Laws-of-Table-Tennis-2026-27.pdf
 * 2.74 by 1.525, the net 0.1525 high and as far again past each side.
 */
export const TABLE = { long: 2.74, half: 1.525 / 2, net: 1.37, high: 0.1525 };
/**
 * USA Pickleball: https://usapickleball.org/what-is-pickleball/layout-of-the-court/
 * 44 by 20 feet, the no-volley zone 7 feet deep with its line in it, the net 36 inches high at the sides and 34 in the
 * middle.
 */
const FOOT = 0.3048;
export const PICKLE = { long: 44 * FOOT, half: 10 * FOOT, net: 22 * FOOT, kitchen: 7 * FOOT };
/**
 * MCC Laws of Cricket, laws 6 and 7: https://lords.org/mcc/laws/the-pitch and https://lords.org/mcc/laws/the-creases
 * 20.12 between the stumps and 3.05 wide, bowling creases 2.64, popping creases 1.22 in front of them, return creases
 * 1.32 either side of middle stump.
 */
export const CRICKET = { long: 20.12, half: 3.05 / 2, bowling: 2.64 / 2, popping: 1.22, back: 2.44, return: 1.32 };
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

export function padel(): View {
  const { long, half, net: mid, service, wall } = PADEL;
  return {
    eye: { back: 34, up: 23 },
    frame: { x: [-half - 0.35, half + 0.35], z: [-0.7, long], up: wall + 0.2 },
    strokes: [
      ring("line", box(-half, 0, half, long)),
      seg("line", [-half, mid - service], [half, mid - service]), seg("line", [-half, mid + service], [half, mid + service]),
      seg("line", [0, mid - service - 0.2], [0, mid + service + 0.2]),
      ...net(mid, half, 0.92, 0.88),
      // The far glass, and the steps the side glass comes down in.
      ring("faint", [[-half, long], [-half, long, wall], [half, long, wall], [half, long]]),
      ...[-half, half].map((x): Stroke => seg("faint", [x, long, wall], [x, long - 2, wall], [x, long - 2, 2], [x, long - 4, 2], [x, long - 4])),
    ],
    names: [{ at: [half + 0.2, mid, 0.25], text: "NET" }, { at: [0, long, wall * 0.42], text: "GLASS", side: "middle" }],
  };
}

export function badminton(): View {
  const { long, single, double, net: mid, short, back } = BADMINTON;
  return {
    eye: { back: 25, up: 18 },
    frame: { x: [-double - 0.4, double + 0.4], z: [-0.7, long + 0.3] },
    strokes: [
      ring("line", box(-double, 0, double, long)),
      seg("line", [-single, 0], [-single, long]), seg("line", [single, 0], [single, long]),
      ...[mid - short, mid + short, back, long - back].map((z): Stroke => seg("line", [-double, z], [double, z])),
      seg("line", [0, 0], [0, mid - short]), seg("line", [0, mid + short], [0, long]),
      ...net(mid, double, 1.55, 1.524),
      seg("faint", [-double, mid, 0.79], [double, mid, 0.79]), // the net's lower edge: it is 0.76 deep
    ],
    names: [{ at: [double + 0.15, mid, 0.6], text: "NET" }],
  };
}

export function table(): View {
  const { long, half, net: mid, high } = TABLE;
  return {
    eye: { back: 4.6, up: 3.3 },
    frame: { x: [-half - 0.1, half + 0.1], z: [-0.36, long + 0.05], up: 0.02 },
    strokes: [
      ring("line", box(-half, 0, half, long)), seg("line", [0, 0], [0, long]),
      ring("faint", [[-half, 0], [half, 0], [half, 0, -0.04], [-half, 0, -0.04]]),
      ...net(mid, half + high, high, high),
    ],
    names: [{ at: [half + high + 0.04, mid, 0.04], text: "NET" }],
  };
}

export function pickleball(): View {
  const { long, half, net: mid, kitchen } = PICKLE;
  return {
    eye: { back: 25, up: 18 },
    frame: { x: [-half - 0.45, half + 0.45], z: [-1, long + 0.3] },
    strokes: [
      ring("line", box(-half, 0, half, long)),
      seg("line", [-half, mid - kitchen], [half, mid - kitchen]), seg("line", [-half, mid + kitchen], [half, mid + kitchen]),
      seg("line", [0, 0], [0, mid - kitchen]), seg("line", [0, mid + kitchen], [0, long]),
      ...net(mid, half + 0.3, 0.914, 0.864),
    ],
    names: [{ at: [half + 0.45, mid, 0.25], text: "NET" }],
  };
}

/** The creases at the end where the stumps stand at `z`. `on` = which way the pitch goes from there. */
function creases(z: number, on: 1 | -1): Stroke[] {
  const { bowling, popping, back, return: side } = CRICKET;
  const p = z + on * popping;
  return [
    seg("line", [-bowling, z], [bowling, z]),
    seg("line", [-1.83, p], [1.83, p]), // law 7.3: at least 6 feet either side of the middle
    ...[-side, side].map((x): Stroke => seg("line", [x, p], [x, p - on * back])),
  ];
}

/** The far half of the pitch, as a bowler sees it: the batter's stumps are at 0, and the box is measured from them. */
export function pitch(): View {
  const from = -13; // the picture starts part of the way down the pitch
  return {
    eye: { back: 18.2, up: 6.2 },
    frame: { x: [-2.15, 2.15], z: [-9.6, 1.6], up: 0.55 },
    strokes: [
      seg("faint", [-CRICKET.half, from], [-CRICKET.half, 1.22]), seg("faint", [CRICKET.half, from], [CRICKET.half, 1.22]),
      ...creases(0, -1), ...stumps(0),
    ],
    names: [{ at: [-1.95, -0.5], text: "OFF", side: "left" }, { at: [1.95, -0.5], text: "LEG" }],
  };
}

/** The pitch and the field in front of the batter, who stands at 0, seen from behind them. */
export function field(x: readonly [number, number], far: number): View {
  return {
    eye: { back: 17, up: 12.5 },
    frame: { x, z: [-2, far] },
    strokes: [
      ring("faint", box(-CRICKET.half, -1.22, CRICKET.half, CRICKET.long + 1.22)),
      ...creases(0, 1), ...creases(CRICKET.long, -1), ...stumps(0), ...stumps(CRICKET.long),
    ],
    names: [{ at: [2, 0.2], text: "YOU" }],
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
