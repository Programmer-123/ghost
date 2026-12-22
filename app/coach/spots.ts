// The ready-made shots: what a coach can pick in one tap in tennis and golf. Each has a target one person can judge by
// eye with what is already there, a drawing of it to scale, how the ball is put in play and who counts, an easier and a
// harder way to practise it, and the names of the cards its faults come from.
//
// The words are the player's: they read every one of them. The lines and sizes of the courts come from each sport's own
// rules (courts.ts). How big a target is fair for a club player is OURS, and so is how a drill is fed: README.md lists
// every one, for a coach to check.
//
// A shot's `id`, `shot` and `target` never change once it has shipped, because plans on people's phones hold them: a
// better target is a new shot with a new id. No React, so spots.test.ts can run it.

import { HOLE, TENNIS, green, tennis } from "./courts";
import type { Plan } from "./plan";
import type { Step } from "./practice";
import { box, cone, flag, ring, round, seg, type At, type Scene } from "./scene";
import type { WordSport } from "./sport";

/** Another way to practise the shot. `did` follows a count made that way. `scene` = what changes in the drawing, when
 *  anything does. */
export type Way = { name: string; did: string; how: string; scene?: Partial<Scene> };

/** Which side a serve is hit from, and which part of the box it goes to. */
export const SIDES = ["deuce", "ad"] as const;
export const PLACES = ["wide", "body", "T"] as const;
export type Side = (typeof SIDES)[number];
export type To = (typeof PLACES)[number];

export type Spot = {
  id: string;
  sport: WordSport;
  /** Its name, and what counts as in, on its own: an older copy of the page shows only these two. */
  shot: string;
  target: string;
  /** What whoever is tapping is asked for each ball. */
  ask: string;
  /** What to put down, and which side a ball on the edge is. */
  lay: string;
  /** How the ball is put in play, and who counts. */
  play: string;
  /** Drawn for a right-hander, and the other way round for a left-hander. */
  sided?: true;
  /** One of a set picked by where it's hit from and to, so a coach taps "first serve" and not one of twelve names. */
  set?: { name: string; side: Side; to: To };
  easier: Way;
  harder: Way;
  /** Where "a different spot" or "a different shot" would be the wrong thing to say. */
  move?: Way;
  mix?: Way;
  /** The shots its faults and cues are filed under, best first. Empty where there are no cards for it. */
  cards: readonly string[];
  /** Cards filed there that don't fit this one. */
  not?: readonly string[];
  scene: Scene;
};

const only = (target: readonly At[][]) => (target.length ? { scene: { target } } : {});
const bigger = (how: string, ...target: At[][]): Way => ({ name: "A bigger target", did: "on a bigger target", how, ...only(target) });
const smaller = (how: string, ...target: At[][]): Way => ({ name: "A smaller target", did: "on a smaller target", how, ...only(target) });
const nearer = (how: string, scene: Partial<Scene>): Way => ({ name: "From closer in", did: "from closer in", how, scene });
const further = (how: string, scene: Partial<Scene>): Way => ({ name: "From further away", did: "from further away", how, scene });

const T = TENNIS;
const [T_LINE, T_MID] = [T.net + T.service, T.net + T.service / 2];

/** A putt with no break in it, `far` from the hole. The picture is the longest one's, so it doesn't jump about. */
function putt(far: number, words: string): Pick<Scene, "eye" | "frame" | "strokes" | "names" | "you"> {
  const from = 1.8 - far;
  const { eye, frame, strokes } = green(1.8, 0.5, { back: 1.5, up: 1.25 }, { x: [-0.62, 0.62], z: [-0.18, 2.15], up: 0.42 });
  return { eye: from < 0 ? { back: 2.3, up: 1.9 } : eye, frame: from < 0 ? { ...frame, z: [from - 0.18, 2.15] } : frame, strokes: [...strokes.slice(1), seg("dash", [0, from], [0, 1.8])], names: [{ at: [0.07, from + far * 0.5], text: words }], you: [0, from] };
}
/** A long putt over a green, `far` from the hole. */
function lag(far: number): Pick<Scene, "eye" | "frame" | "strokes" | "target" | "you"> {
  const by = far / 9;
  const { eye, frame, strokes } = green(far, 1.9 * by, { back: 6.5 * by, up: 5.2 * by }, { x: [-2.6 * by, 2.6 * by], z: [-0.9 * by, far + 2.2 * by], up: 1.5 * by }, { x: 0.5, z: far * 0.62, rx: 4.2 * by, rz: far * 0.82 });
  return { eye, frame, strokes, target: [round(0, far, 0.87)], you: [0, 0] };
}

/** A serve goes to a third of the box: wide, at the body, or down the T. A third is 1.37 m, which is two rackets laid
 *  end to end, so anybody can measure it. The other side of the court is the same picture turned over. */
const THIRD = T.single / 3;
function serve(ball: "first" | "second", side: Side, to: To): Spot {
  const turn = side === "deuce" ? 1 : -1; // from the right of the middle, it goes to the box on the left
  const part = (outer: number, inner: number, from = T.net): At[] => box(-turn * outer, from, -turn * inner, T_LINE);
  const [outer, inner] = to === "wide" ? [T.single, T.single - THIRD] : to === "body" ? [T.single - THIRD, THIRD] : [THIRD, 0];
  const other = side === "deuce" ? "ad" : "deuce";
  /** The court with cones on it, each at so far from the middle line. */
  const coned = (...at: At[]): Pick<Scene, "strokes"> => ({ strokes: [...tennis().strokes, ...at.map(([x, z]) => cone(-turn * x, z, 0.42))] });
  const thirds: At[] = [[T.single - THIRD, T_LINE], [THIRD, T_LINE]];
  return {
    id: `te-serve-${ball === "first" ? 1 : 2}-${to.toLowerCase()}-${side}`, sport: "tennis", set: { name: `${ball} serve`, side, to },
    shot: `${ball} serve ${to === "wide" ? "wide" : to === "body" ? "into the body" : "down the T"} from ${side}`,
    target: to === "wide" ? "Lands in the outer third of the service box, by the sideline" : to === "body" ? "Lands in the middle third of the service box, between the cones" : "Lands in the inner third of the service box, by the middle line",
    ask: to === "wide" ? "In the outer third?" : to === "body" ? "In the middle third?" : "In the third by the middle?",
    lay: "Measure with your racket. Put one cone on the service line two racket lengths from the singles sideline, and another two racket lengths from the middle line. That splits the box into thirds. A ball on a line is in.",
    play: `Serve on your own from a basket, always from the ${side} side, ${side === "deuce" ? "right" : "left"} of the middle. ${ball === "first" ? "Hit it as you would a first serve in a match." : "Hit the second serve you'd trust at 30-40."} If one clips the net and lands in, play it again. You can see to count your own.`,
    easier: to === "body"
      ? { ...bigger("Anywhere in the service box counts."), scene: { ...coned(), target: [part(T.single, 0)] } }
      : { ...bigger(`Use one cone, halfway along the service line. The whole ${to === "wide" ? "outer" : "inner"} half of the box counts.`), scene: { ...coned([T.single / 2, T_LINE]), target: [to === "wide" ? part(T.single, T.single / 2) : part(T.single / 2, 0)] } },
    harder: { ...smaller("Put another cone on the middle line, halfway from the net to the service line. Only the back half of the same third counts."), scene: { ...coned(...thirds, [0, T_MID]), target: [part(outer, inner, T_MID)] } },
    // From a different spot, a serve is a different serve. What changes is the side, or the ball it's hit with.
    move: { name: "Swap sides", did: "swapping sides each time", how: `Hit one from the ${side} side, then one from the ${other} side, each to the same third of its own box. Count them all.` },
    mix: ball === "first"
      ? { name: "Mix in a second serve", did: "with a second serve in between", how: "Hit a second serve in between every one, as you would in a match, and only count the first serves." }
      : { name: "Hit a first serve before it", did: "straight after a first serve", how: "Hit a first serve before every one, as you would in a match, and only count the second serves." },
    cards: ball === "first" ? ["serve"] : ["serve", "kick serve", "slice serve"],
    scene: { ...tennis(), ...coned(...thirds), target: [part(outer, inner)], word: "LAND", you: [turn * 0.9, -0.3] },
  };
}
const serves = (ball: "first" | "second") => SIDES.flatMap((side) => PLACES.map((to) => serve(ball, side, to)));

const FULL_SWING = ["full swing", "any"];

export const SPOTS: readonly Spot[] = [
  // ---- tennis ---------------------------------------------------------------------------------------------------------
  ...serves("first"), ...serves("second"),
  {
    id: "te-forehand-cross", sport: "tennis", shot: "forehand cross-court", target: "Lands past the service line, in the half of the court across from you", ask: "Deep, and across court?", sided: true,
    lay: "The lines do the job. In is past the service line, over the middle, and inside the singles sideline. A ball on a line is in.",
    play: "Somebody feeds to your forehand from a basket, the same ball every time, and counts. On your own, drop it and hit.",
    easier: bigger("Anywhere in the half across from you counts, the service box too.", box(-T.single, T.net, 0, T.long)), harder: smaller("Put a cone halfway between the service line and the baseline, and only count past it.", box(-T.single, (T_LINE + T.long) / 2, 0, T.long)),
    cards: ["forehand", "topspin forehand", "any"],
    scene: { ...tennis(), target: [box(-T.single, T_LINE, 0, T.long)], word: "LAND", you: [2.6, -0.4] },
  },
  {
    id: "te-backhand-cross", sport: "tennis", shot: "backhand cross-court", target: "Lands past the service line, in the half of the court across from you", ask: "Deep, and across court?", sided: true,
    lay: "The lines do the job. In is past the service line, over the middle, and inside the singles sideline. A ball on a line is in.",
    play: "Somebody feeds to your backhand from a basket, the same ball every time, and counts. On your own, drop it and hit.",
    easier: bigger("Anywhere in the half across from you counts, the service box too.", box(0, T.net, T.single, T.long)), harder: smaller("Put a cone halfway between the service line and the baseline, and only count past it.", box(0, (T_LINE + T.long) / 2, T.single, T.long)),
    cards: ["backhand", "two-handed backhand", "one-handed backhand", "topspin backhand", "any"],
    scene: { ...tennis(), target: [box(0, T_LINE, T.single, T.long)], word: "LAND", you: [-2.6, -0.4] },
  },
  {
    id: "te-volley", sport: "tennis", shot: "volley", target: "Lands past the service line, inside the singles lines", ask: "Past the service line, and in?",
    lay: "The lines do the job. A ball on a line is in.",
    play: "Stand halfway between the net and the service line. Somebody feeds from the other baseline, the same ball every time, and counts.",
    easier: bigger("Anywhere in the singles court counts.", box(-T.single, T.net, T.single, T.long)), harder: smaller("Say left or right before you hit it. Only that half counts, still past the service line."),
    cards: ["volley", "forehand volley", "backhand volley", "high volley", "any"],
    scene: { ...tennis(), target: [box(-T.single, T_LINE, T.single, T.long)], word: "LAND", you: [0, T.net - 3] },
  },
  {
    id: "te-return", sport: "tennis", shot: "return of serve", target: "Lands past the service line, inside the singles lines", ask: "Past the service line, and in?",
    lay: "The lines do the job. A ball on a line is in. A serve that misses doesn't count, so leave it out.",
    play: "Somebody serves to you at the same pace every time, and counts. Stay on the same side for the whole count.",
    easier: { name: "Slower serves", did: "with slower serves", how: "The same target, with the serves at half pace." }, harder: smaller("Only the half across from you counts, still past the service line.", box(-T.single, T_LINE, 0, T.long)),
    cards: ["return of serve", "backhand return", "any"],
    scene: { ...tennis(), target: [box(-T.single, T_LINE, T.single, T.long)], word: "LAND", you: [3, -0.8] },
  },

  // ---- golf -----------------------------------------------------------------------------------------------------------
  {
    id: "go-7-iron", sport: "golf", shot: "7-iron", target: "Finishes between the two markers you picked, about 25 yards apart", ask: "Between your two markers?",
    lay: "At the range, pick two flags, posts or trees about as far apart as a green is wide. Use the same two every time. A ball you top along the ground is out.",
    play: "Hit on your own from a basket, the same club every time, and count each one as it finishes. Only the line counts, not how far it went.",
    easier: { ...bigger("Pick two markers twice as far apart."), scene: range(45.72, 130, "50 YARDS") }, harder: { ...smaller("Pick two markers half as far apart."), scene: range(10.97, 130, "12 YARDS") },
    cards: ["iron", ...FULL_SWING], not: ["go-level-swing-drill-1"],
    scene: range(22.86, 130, "25 YARDS"),
  },
  {
    id: "go-driver", sport: "golf", shot: "driver", target: "Finishes between the two markers you picked, about 30 yards apart", ask: "Between your two markers?",
    lay: "At the range, pick two flags, posts or trees about as far apart as a fairway is wide. Use the same two every time. A ball you top along the ground is out.",
    play: "Hit on your own from a basket, and count each one as it finishes. Only the line counts, not how far it went.",
    easier: { ...bigger("Pick two markers a bit further apart, about 45 yards."), scene: range(41.15, 180, "45 YARDS") }, harder: { ...smaller("Pick two markers half as far apart."), scene: range(13.72, 180, "15 YARDS") },
    cards: ["driver", ...FULL_SWING], not: ["go-shoulder-tilt-1"],
    scene: range(27.43, 180, "30 YARDS"),
  },
  {
    id: "go-pitch-40", sport: "golf", shot: "40-yard pitch", target: "Stops within five paces of the flag", ask: "Within five paces of the flag?",
    lay: "Pace out 40 yards from a flag, a bag or a towel. Count your paces from it to check a close one.",
    play: "Pitch ten at a time on your own, then walk up and count them.",
    easier: bigger("Within ten paces of the flag counts.", round(0, 36.6, 9.1)), harder: smaller("Only within three paces of the flag counts.", round(0, 36.6, 2.7)),
    cards: ["pitch", "wedge", "short pitch", "low pitch", "high pitch", "any"],
    scene: {
      ...green(36.6, 5.2, { back: 24, up: 19 }, { x: [-8.5, 8.5], z: [-3, 46], up: 3.4 }, { x: 1.5, z: 36, rx: 10.5, rz: 9.5 }), target: [round(0, 36.6, 4.6)], word: "STOP",
      names: [{ at: [1, 17], text: "40 YARDS" }], you: [0, 0],
    },
  },
  {
    id: "go-chip", sport: "golf", shot: "chip", target: "Stops within two club lengths of the hole, or drops in", ask: "Within two clubs of the hole?",
    lay: "Drop your balls just off the green, about twelve paces from the hole. Lay your driver down twice to check a close one. Touching it is in.",
    play: "Chip ten at a time on your own, then walk up and count them.",
    easier: bigger("Within three club lengths of the hole counts.", round(0, 11, 3.42)), harder: smaller("Only within one club length of the hole counts.", round(0, 11, 1.14)),
    cards: ["chip", "chip and run", "any"],
    scene: {
      ...green(11, 2.3, { back: 8, up: 7 }, { x: [-4.3, 4.3], z: [-1.2, 15], up: 1.7 }, { x: 0.8, z: 9.4, rx: 5.2, rz: 7 }), target: [round(0, 11, 2.28)], word: "STOP",
      names: [{ at: [0.4, 4.6], text: "12 PACES" }], you: [0, 0],
    },
  },
  {
    id: "go-putt-short", sport: "golf", shot: "6-foot putt", target: "Drops in the hole", ask: "Did it drop?",
    lay: "Lay your putter down twice from the hole and push a tee in there, off to one side. Putt every ball from level with it.",
    play: "Find a putt that's nearly flat. Putt four at a time on your own, and count each one.",
    easier: nearer("Lay your putter down once and a half, and putt from there.", putt(1.3, "A PUTTER AND A HALF")), harder: further("Lay your putter down three times, and putt from there.", putt(2.6, "THREE PUTTERS")),
    move: { name: "Move round the hole", did: "from all round the hole", how: "The same distance, from a different side of the hole every time." },
    mix: { name: "Mix in a long one", did: "with a long putt in between", how: "Hit one long putt in between every one, and only count the short ones." },
    cards: [],
    scene: {
      ...putt(1.8, "TWO PUTTERS"), target: [round(0, 1.8, HOLE)], word: "HOLE",
    },
  },
  {
    id: "go-putt-long", sport: "golf", shot: "long putt", target: "Stops within a putter length of the hole, or drops in", ask: "Within a putter of the hole?",
    lay: "Walk ten paces from the hole and push a tee in there. Lay your putter on the green to check a close one. Touching it is in.",
    play: "Putt four at a time on your own, then walk up and count them.",
    easier: nearer("The same circle round the hole, from six paces.", { ...lag(5.4), names: [{ at: [0.2, 2.6], text: "6 PACES" }] }), harder: further("The same circle round the hole, from fifteen paces.", { ...lag(13.5), names: [{ at: [0.3, 6.4], text: "15 PACES" }] }),
    move: { name: "Move round the hole", did: "from all round the hole", how: "Ten paces every time, from a different side of the hole." },
    mix: { name: "Mix in a short one", did: "with a short putt in between", how: "Hit one short putt in between every one, and only count the long ones." },
    cards: [],
    scene: {
      ...lag(9), word: "STOP", names: [{ at: [0.25, 4.2], text: "10 PACES" }],
    },
  },
];

/** Two markers down a range. How far away they are changes nothing about in or out, so it isn't written on it. */
function range(apart: number, away: number, words: string): Scene {
  const half = apart / 2;
  const [near, far] = [away * 0.72, away * 1.18];
  return {
    eye: { back: away * 0.5, up: away * 0.42 },
    frame: { x: [-away * 0.16, away * 0.16], z: [-away * 0.07, far], up: away * 0.1 },
    strokes: [
      seg("dash", [0, 0], [-half, away]), seg("dash", [0, 0], [half, away]),
      ...flag(-half, away, away * 0.09), ...flag(half, away, away * 0.09),
      ring("faint", box(-1.2, -1.2, 1.2, 1.2)),
    ],
    target: [box(-half, near, half, far)],
    word: "FINISH",
    names: [{ at: [-half - away * 0.02, (near + far) / 2], text: words, side: "left" }],
    you: [0, 0],
  };
}

export const spotsFor = (sport: WordSport) => SPOTS.filter((s) => s.sport === sport);

/** Its drawing, on the coach's target or on the easier or harder one. */
export function sceneOf(spot: Spot, step: Step): Scene {
  const way = step === 0 ? spot.easier : step === 4 ? spot.harder : null;
  return { ...spot.scene, ...way?.scene };
}

/** The ready-made shot this is, if it is one and still says what it said: a drawing never sits beside other words. */
export function spotOf({ aim }: Pick<Plan, "aim">): Spot | null {
  if (aim.on !== "words" || !aim.spot) return null;
  return SPOTS.find((s) => s.id === aim.spot && s.sport === aim.sport && s.shot === aim.shot && s.target === aim.target) ?? null;
}
