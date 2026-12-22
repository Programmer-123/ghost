// The ready-made shots: what a coach can pick in one tap in every sport but squash. Each has a target one person can
// judge by eye with what is already there, a drawing of it to scale, how the ball is put in play and who counts, an
// easier and a harder way to practise it, and the names of the cards its faults come from.
//
// The words are the player's: they read every one of them. The lines and sizes of the courts come from each sport's own
// rules (courts.ts). How big a target is fair for a club player is OURS, and so is how a drill is fed: README.md lists
// every one, for a coach to check.
//
// A shot's `id`, `shot` and `target` never change once it has shipped, because plans on people's phones hold them: a
// better target is a new shot with a new id. No React, so spots.test.ts can run it.

import { BADMINTON, HOLE, PADEL, PICKLE, TABLE, TENNIS, badminton, field, green, padel, pickleball, pitch, table, tennis } from "./courts";
import type { Plan } from "./plan";
import type { Step } from "./practice";
import { box, cone, flag, ring, round, seg, type At, type Scene, type Stroke } from "./scene";
import type { WordSport } from "./sport";

/** Another way to practise the shot. `did` follows a count made that way. `scene` = what changes in the drawing, when
 *  anything does. */
export type Way = { name: string; did: string; how: string; scene?: Partial<Scene> };
/** Balls in the first count and the re-test, in a practice count, and in the two parts of a practice before it. */
export type Numbers = { test: number; practice: number; warm: number; like: number };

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
  numbers?: Numbers;
  scene: Scene;
};

const only = (target: readonly At[][]) => (target.length ? { scene: { target, wordAt: undefined } } : {});
const bigger = (how: string, ...target: At[][]): Way => ({ name: "A bigger target", did: "on a bigger target", how, ...only(target) });
const smaller = (how: string, ...target: At[][]): Way => ({ name: "A smaller target", did: "on a smaller target", how, ...only(target) });
const nearer = (how: string, scene: Partial<Scene>): Way => ({ name: "From closer in", did: "from closer in", how, scene });
const further = (how: string, scene: Partial<Scene>): Way => ({ name: "From further away", did: "from further away", how, scene });

const T = TENNIS;
const [T_LINE, T_MID] = [T.net + T.service, T.net + T.service / 2];
const P = PADEL;
const [P_LINE, P_MID] = [P.net + P.service, P.net + P.service / 2];
const B = BADMINTON;
const [B_SHORT, B_BACK] = [B.net + B.short, B.long - B.back];
const K = PICKLE;
const K_LINE = K.net + K.kitchen;
const A4 = 0.297;
const marks = (corners: readonly At[], size: number): Stroke[] => corners.map(([x, z]) => cone(x, z, size));
/** The box a bowler aims at: a bat's length wide, from the outside of leg stump towards the off side, which is on the
 *  bowler's left when a right-hander bats. */
const LEG = 0.114;
const BAT = 0.9;
const onLength = (near: number, far: number): Pick<Scene, "strokes" | "target" | "names"> => {
  const target = box(LEG - BAT, -far, LEG, -near);
  return { target: [target], strokes: [...pitch().strokes, ...marks(target, 0.12)], names: [...pitch().names!, ...[near, far].map((m) => ({ at: [0.35, -m - 0.05] as const, text: `${m} M` }))] };
};
/** Two cones for a batter to hit between: `far` away, `wide` apart, `turn` degrees round from straight (right is plus). */
function gate(far: number, wide: number, turn: number): { target: At[]; cones: At[]; way: Stroke[] } {
  const t = (turn * Math.PI) / 180;
  const at = (across: number, out: number): At => [out * Math.sin(t) + across * Math.cos(t), out * Math.cos(t) - across * Math.sin(t)];
  const cones = [at(-wide / 2, far), at(wide / 2, far)];
  return { target: [at(-wide / 2, far - 0.6), at(wide / 2, far - 0.6), at(wide / 2, far + 0.6), at(-wide / 2, far + 0.6)], cones, way: cones.map((c) => seg("dash", [0, 0.6], c)) };
}

/** The same two cones closer together or further apart (`by`). */
function through(far: number, wide: number, turn: number, by = 1): Pick<Scene, "strokes" | "target"> {
  const { target, cones, way } = gate(far, wide * by, turn);
  return { target: [target], strokes: [...field([0, 0], 0).strokes, ...way, ...marks(cones, 0.6)] };
}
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
    lay: "Put two cones on the service line, one two racket lengths in from the singles sideline and one two racket lengths in from the middle line. That splits the box into thirds. A ball on a line is in.",
    play: `Serve on your own from a basket, always from the ${side} side, ${side === "deuce" ? "right" : "left"} of the middle. ${ball === "first" ? "Hit it as you would a first serve in a match." : "Hit the second serve you'd trust at 30-40."} If one clips the net and lands in, play it again. Count your own.`,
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
const BAT_BASICS = ["straight bat shots", "drive", "batting", "backlift", "batting stance", "batting grip"];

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
    id: "go-7-iron", sport: "golf", shot: "7-iron", target: "Finishes between the two markers you picked, about 25 yards apart", ask: "Between your two markers?",
    lay: "At the range, pick two flags, posts or trees about as far apart as a green is wide. Use the same two every time. A ball you top along the ground is out.",
    play: "Hit on your own from a basket, the same club every time, and count each one as it finishes. Only the line counts, not how far it went.",
    easier: { ...bigger("Pick two markers twice as far apart."), scene: range(46, 130, "50 YARDS") }, harder: { ...smaller("Pick two markers half as far apart."), scene: range(11.5, 130, "12 YARDS") },
    cards: ["iron", ...FULL_SWING], not: ["go-level-swing-drill-1"],
    scene: range(23, 130, "25 YARDS"),
  },
  {
    id: "go-driver", sport: "golf", shot: "driver", target: "Finishes between the two markers you picked, about 30 yards apart", ask: "Between your two markers?",
    lay: "At the range, pick two flags, posts or trees about as far apart as a fairway is wide. Use the same two every time. A ball you top along the ground is out.",
    play: "Hit on your own from a basket, and count each one as it finishes. Only the line counts, not how far it went.",
    easier: { ...bigger("Pick two markers a bit further apart, about 45 yards."), scene: range(41, 180, "45 YARDS") }, harder: { ...smaller("Pick two markers half as far apart."), scene: range(13.7, 180, "15 YARDS") },
    cards: ["driver", ...FULL_SWING], not: ["go-shoulder-tilt-1"],
    scene: range(27.4, 180, "30 YARDS"),
  },

  // ---- padel ----------------------------------------------------------------------------------------------------------
  {
    id: "pa-serve", sport: "padel", shot: "serve", target: "Bounces in the service box, in the half nearest the side wall", ask: "In the half by the wall?",
    lay: "Put a cone on the far service line, halfway between the middle line and the side wall. A ball on a line is in.",
    play: "Serve on your own from behind your service line, always from the right-hand side. Count your own.",
    easier: bigger("The whole service box counts.", box(-P.half, P.net, 0, P_LINE)), harder: smaller("It has to bounce in that half and then touch the side glass. The fence doesn't count."),
    cards: [],
    scene: { ...padel(), target: [box(-P.half, P.net, -P.half / 2, P_LINE)], word: "LAND", you: [2, P.net - P.service - 0.4] },
  },
  {
    id: "pa-lob", sport: "padel", shot: "lob", target: "Bounces past the service line, before it touches the back glass", ask: "Past the service line, before the glass?",
    lay: "The lines do the job. A ball on the service line is in. One that hits the glass before it bounces is out.",
    play: "Start behind your service line. Somebody feeds from the net, lets every lob go, and counts.",
    easier: bigger("Put two cones halfway up the far service boxes, and count anything that bounces past them.", box(-P.half, P_MID, P.half, P.long)), harder: smaller("Only the half across from you counts, still past the service line.", box(-P.half, P_LINE, 0, P.long)),
    cards: [],
    scene: { ...padel(), target: [box(-P.half, P_LINE, P.half, P.long)], word: "LAND", wordAt: [0, P_LINE + 0.75], you: [1.6, 1.6] },
  },
  {
    id: "pa-volley", sport: "padel", shot: "volley", target: "Bounces past the service line, before it touches a wall", ask: "Past the service line?",
    lay: "The lines do the job. A ball on the service line is in.",
    play: "Stand two or three steps back from the net. Somebody feeds from the other end, the same ball every time, and counts.",
    easier: bigger("Put two cones halfway up the far service boxes, and count anything that bounces past them.", box(-P.half, P_MID, P.half, P.long)), harder: smaller("Say left or right before you hit it. Only that half counts, still past the service line."),
    cards: [],
    scene: { ...padel(), target: [box(-P.half, P_LINE, P.half, P.long)], word: "LAND", wordAt: [0, P_LINE + 0.75], you: [1.6, P.net - 2.4] },
  },
  {
    id: "pa-bandeja", sport: "padel", shot: "bandeja", target: "Bounces in a back corner: past the service line, two metres or less from the side wall", ask: "In either back corner?",
    lay: "Put a cone two big steps in from each side wall, on the far service line. Either corner counts. A ball on the line is in.",
    play: "Start at the net. Somebody lobs you from the other end, about the same height every time, and counts.",
    easier: { ...bigger("Anywhere past the service line counts."), scene: { target: [box(-P.half, P_LINE, P.half, P.long)], word: "LAND" } }, harder: smaller("Say which corner before you hit it. Only that one counts."),
    cards: [],
    scene: { ...padel(), target: [box(-P.half, P_LINE, -P.half + 2, P.long), box(P.half - 2, P_LINE, P.half, P.long)], word: "EITHER", wordAt: [0, P_LINE + 0.75], you: [0.8, P.net - 3.4] },
  },
  {
    id: "pa-back-glass", sport: "padel", shot: "shot off the back glass", target: "Goes over the net and bounces past the far service line", ask: "Over, and past the service line?",
    lay: "The lines do the job. A ball on the service line is in. A feed that doesn't reach your glass doesn't count, so leave it out.",
    play: "Start behind your service line. Somebody feeds so the ball bounces and comes back off the glass behind you, and counts.",
    easier: bigger("Anywhere over the net and in counts.", box(-P.half, P.net, P.half, P.long)), harder: smaller("Only the half across from you counts, still past the service line.", box(-P.half, P_LINE, 0, P.long)),
    cards: [],
    scene: { ...padel(), target: [box(-P.half, P_LINE, P.half, P.long)], word: "LAND", wordAt: [0, P_LINE + 0.75], you: [1.6, 1.2] },
  },

  // ---- badminton ------------------------------------------------------------------------------------------------------
  {
    id: "ba-low-serve", sport: "badminton", shot: "low serve", target: "Lands in the service box, a racket's length or less past the short line", ask: "In, and close to the short line?",
    lay: "Lay a spare racket on the floor across the net, its handle on the short service line, to show how far that is. A shuttle on a line is in.",
    play: "Serve on your own from the right-hand box, ten at a time, then go round and count where they landed. Better still, somebody watches and counts.",
    easier: bigger("Two racket lengths past the short line counts.", box(-B.double, B_SHORT, 0, B_SHORT + 2 * B.racket)), harder: smaller("Only the half of that strip by the middle line counts.", box(-B.double / 2, B_SHORT, 0, B_SHORT + B.racket)),
    cards: ["backhand serve"],
    scene: { ...badminton(), target: [box(-B.double, B_SHORT, 0, B_SHORT + B.racket)], word: "LAND", you: [0.5, B.net - B.short - 0.35] },
  },
  {
    id: "ba-high-serve", sport: "badminton", shot: "high serve", target: "Lands in the box across from you, between the two lines at the back", ask: "Between the two back lines?",
    lay: "The lines do the job. In is inside the singles sideline. A shuttle on a line is in.",
    play: "Serve on your own from the right-hand box, ten at a time, then go round and count where they landed. Better still, somebody watches and counts.",
    easier: bigger("Two racket lengths or less from the back line counts.", box(-B.single, B.long - 2 * B.racket, 0, B.long)), harder: smaller("Only the half by the middle line counts, still between the two back lines.", box(-B.single / 2, B_BACK, 0, B.long)),
    cards: [],
    scene: { ...badminton(), target: [box(-B.single, B_BACK, 0, B.long)], word: "LAND", you: [0.5, B.net - B.short - 0.9] },
  },
  {
    id: "ba-clear", sport: "badminton", shot: "clear", target: "Lands two racket lengths or less from the back line", ask: "Close to the back line?",
    lay: "Stand a shuttle tube outside each sideline, two racket lengths in from the back. In is inside the singles lines. A shuttle on a line is in.",
    play: "Start near your back line. Somebody lifts to you from the other side, the same height every time, and counts.",
    easier: bigger("Three racket lengths or less from the back line counts.", box(-B.single, B.long - 3 * B.racket, B.single, B.long)), harder: smaller("Only between the two back lines counts.", box(-B.single, B_BACK, B.single, B.long)),
    cards: ["clear", "forehand clear", "punch clear", "overhead forehand", "any"],
    scene: { ...badminton(), target: [box(-B.single, B.long - 2 * B.racket, B.single, B.long)], word: "LAND", you: [0, 1.2] },
  },
  {
    id: "ba-drop", sport: "badminton", shot: "drop shot", target: "Goes over the net and lands in front of the short service line", ask: "In front of the short line?",
    lay: "The lines do the job. In is inside the singles lines. A shuttle on the short line is in.",
    play: "Start near your back line. Somebody lifts to you from the net, the same height every time, and counts.",
    easier: bigger("A racket's length past the short line counts too.", box(-B.single, B.net, B.single, B_SHORT + B.racket)), harder: smaller("Only two racket lengths or less from the net counts.", box(-B.single, B.net, B.single, B.net + 2 * B.racket)),
    cards: ["drop shot", "drop", "slice drop", "sliced drop", "overhead forehand", "any"],
    scene: { ...badminton(), target: [box(-B.single, B.net, B.single, B_SHORT)], word: "LAND", you: [0, 1.2] },
  },
  {
    id: "ba-smash", sport: "badminton", shot: "smash", target: "Lands two racket lengths or less from the sideline straight ahead of you", ask: "Straight, and close to the line?", sided: true,
    lay: "Stand two shuttle tubes two racket lengths in from the singles sideline, one by the short line and one at the back. A shuttle on a line is in.",
    play: "Start near your back line, on your forehand side. Somebody lifts to you, the same height every time, and counts.",
    easier: bigger("Anywhere in the half straight ahead of you counts.", box(0, B.net, B.single, B.long)), harder: smaller("Only one racket length or less from the sideline counts.", box(B.single - B.racket, B.net, B.single, B.long)),
    cards: ["smash", "jump smash", "overhead forehand", "any"],
    scene: { ...badminton(), target: [box(B.single - 2 * B.racket, B.net, B.single, B.long)], word: "LAND", you: [1.7, 1.2] },
  },
  {
    id: "ba-net-shot", sport: "badminton", shot: "net shot", target: "Lands a racket's length or less from the net", ask: "Close to the net?",
    lay: "Lay a spare racket on the floor across the net, its handle under the tape, to show how far that is. Level with its head is in.",
    play: "Start in the middle and step in. Somebody throws shuttles over the tape to you, and counts.",
    easier: bigger("Anywhere in front of the short service line counts.", box(-B.single, B.net, B.single, B_SHORT)), harder: smaller("Only the half straight ahead of you counts, still a racket's length or less from the net.", box(0, B.net, B.single, B.net + B.racket)),
    cards: ["net shot", "spinning net shot", "net drop", "net play", "any"],
    scene: { ...badminton(), target: [box(-B.single, B.net, B.single, B.net + B.racket)], word: "LAND", wordAt: [0, B.net + B.racket + 0.55], you: [0.8, B.net - 1.4] },
  },

  // ---- cricket --------------------------------------------------------------------------------------------------------
  {
    id: "cr-seam", sport: "cricket", shot: "seam bowling", target: "Pitches in the box: a good length, from leg stump to just outside off", ask: "Did it pitch in the box?",
    lay: "Mark a box with four cones or chalk, 6 to 8 metres in front of the stumps. It starts in line with leg stump and is one bat wide. On the edge is in. The drawing is for a right-handed batter.",
    play: "Bowl at the stumps with nobody batting, five overs with a rest after each one. Somebody stands where the umpire does and counts. Under 12, stop after four overs and finish another day.",
    easier: { ...bigger("Make the box a metre longer at each end."), scene: onLength(5, 9) }, harder: { ...smaller("Make the box half as long, 6.5 to 7.5 metres from the stumps."), scene: onLength(6.5, 7.5) },
    move: { name: "Change your pace", did: "at a different pace each time", how: "The same box. Take some pace off every other ball." },
    mix: { name: "Mix in a slower ball", did: "with a slower ball in between", how: "The same box. Bowl one at half pace in between every one, and only count the others." },
    cards: ["fast bowling", "seam bowling", "bowling"],
    // Fast bowlers under 19 are limited by the ECB to a set number of overs in a spell and in a day, practice at full
    // effort included (README.md). Thirty balls is five overs, and it's the fewest a verdict can be given on.
    numbers: { test: 30, practice: 18, warm: 6, like: 12 },
    scene: { ...pitch(), ...onLength(6, 8), word: "PITCH" },
  },
  {
    id: "cr-spin", sport: "cricket", shot: "spin bowling", target: "Pitches in the box: a full length, from leg stump to just outside off", ask: "Did it pitch in the box?",
    lay: "Mark a box with four cones or chalk, 4 to 6 metres in front of the stumps. It starts in line with leg stump and is one bat wide. On the edge is in. The drawing is for a right-handed batter.",
    play: "Bowl at the stumps with nobody batting. Somebody stands where the umpire does and counts.",
    easier: { ...bigger("Make the box a metre longer at each end."), scene: onLength(3, 7) }, harder: { ...smaller("Make the box half as long, 4.5 to 5.5 metres from the stumps."), scene: onLength(4.5, 5.5) },
    move: { name: "Change your pace", did: "at a different pace each time", how: "The same box. Bowl one slower and the next one quicker." },
    mix: { name: "Mix in another ball", did: "with another ball in between", how: "The same box. Bowl your other ball in between every one, and only count the stock ones." },
    cards: ["leg spin", "leg spin bowling", "off spin", "bowling"],
    scene: { ...pitch(), ...onLength(4, 6), word: "PITCH" },
  },
  {
    id: "cr-straight-drive", sport: "cricket", shot: "straight drive", target: "Goes along the ground between two cones, either side of the far stumps", ask: "Along the ground, between the cones?",
    lay: "Put a cone two big steps either side of the stumps at the bowler's end. A ball hit in the air is out, even between the cones.",
    play: "Somebody rolls or drops the ball in from the side, well out of the way of the shot, and counts. Off a tee works too.",
    easier: { ...bigger("Move the cones twice as far apart."), scene: through(20.12, 4, 0, 2) }, harder: { ...smaller("Move the cones half as far apart."), scene: through(20.12, 4, 0, 0.5) },
    cards: ["straight drive", "front foot drive", "straight bat shot", "front foot shots", ...BAT_BASICS], not: ["cr-stand-further-forward-1"],
    scene: { ...field([-4.6, 4.6], 22.6), ...through(20.12, 4, 0), word: "BETWEEN" },
  },
  {
    id: "cr-cover-drive", sport: "cricket", shot: "cover drive", target: "Goes along the ground between two cones in the covers", ask: "Along the ground, between the cones?", sided: true,
    lay: "Halfway between straight and square on your off side, take fifteen big steps from the bat. Put two cones there, five big steps apart. A ball hit in the air is out.",
    play: "Somebody throws or rolls it from in front, a little outside off stump, the same ball every time, and counts. Off a tee works too.",
    easier: { ...bigger("Move the cones twice as far apart."), scene: through(14, 5, 45, 2) }, harder: { ...smaller("Move the cones half as far apart."), scene: through(14, 5, 45, 0.5) },
    cards: ["cover drive", "off drive", "front foot drive", "front foot shots", ...BAT_BASICS], not: ["cr-stand-further-forward-1"],
    scene: { ...field([-3.4, 13], 21.6), ...through(14, 5, 45), word: "BETWEEN", wordAt: [12.6, 12.4] },
  },
  {
    id: "cr-pull", sport: "cricket", shot: "pull shot", target: "Hits the ground, then goes between two cones on the leg side", ask: "Down, and between the cones?", sided: true,
    lay: "Just in front of square on your leg side, take fifteen big steps from the bat. Put two cones there, eight big steps apart. A ball that clears them in the air is out.",
    play: "Somebody throws it from in front so it bounces up to your chest, the same ball every time, and counts. Use a soft ball, or wear a helmet.",
    easier: { ...bigger("Move the cones twice as far apart."), scene: { ...through(14, 7, -70, 2), frame: { x: [-21, 4], z: [-2, 21.6] }, wordAt: [-17.5, 9.5] } }, harder: { ...smaller("Move the cones half as far apart."), scene: through(14, 7, -70, 0.5) },
    cards: ["pull shot", "pull", "short arm pull"],
    scene: { ...field([-13.5, 4], 21.6), ...through(14, 7, -70), word: "BETWEEN", wordAt: [-16.4, 7.4] },
  },

  // ---- table tennis ---------------------------------------------------------------------------------------------------
  {
    id: "tt-short-serve", sport: "table tennis", shot: "short serve", target: "Bounces twice or more on the other side of the table", ask: "Two bounces on the far side?",
    lay: "Nothing to put down. Let every ball run. One that clips the net and still bounces twice doesn't count, so leave it out.",
    play: "Serve on your own from a box of balls, and count your own.",
    easier: { name: "Only the first bounce", did: "counting only the first bounce", how: "It only has to bounce first in the front half of the far side.", scene: { target: [box(-TABLE.half, TABLE.net, TABLE.half, TABLE.net * 1.5)], word: "FIRST", wordAt: undefined } }, harder: smaller("Say left or right before you serve. Both bounces have to be on that side of the middle line."),
    cards: [],
    scene: { ...table(), target: [box(-TABLE.half, TABLE.net, TABLE.half, TABLE.long)], word: "TWICE", wordAt: [0, 2.12], you: [0.3, -0.2] },
  },
  {
    id: "tt-long-serve", sport: "table tennis", shot: "long serve", target: "Lands a sheet of paper's length or less from the far end of the table", ask: "Close to the far end?",
    lay: "Lay a sheet of A4 paper longways by each side of the table, level with the far end. Level with the paper is in, and so is the edge.",
    play: "Serve on your own from a box of balls, and count your own.",
    easier: bigger("Two sheets of paper from the end counts.", box(-TABLE.half, TABLE.long - 2 * A4, TABLE.half, TABLE.long)), harder: smaller("Say left or right before you serve. Only that side of the middle line counts."),
    cards: [],
    scene: { ...table(), target: [box(-TABLE.half, TABLE.long - A4, TABLE.half, TABLE.long)], word: "LAND", wordAt: [0, 2.2], you: [0.3, -0.2] },
  },
  {
    id: "tt-forehand-cross", sport: "table tennis", shot: "forehand cross-court", target: "Lands in the back half of their side, in the box across from you", ask: "Deep, and across?", sided: true,
    lay: "Stick a bit of tape on the side edge of the table, halfway between the net and the far end. In is past the tape and over the middle line. The far edge is in too.",
    play: "Somebody feeds or blocks to your forehand, the same ball every time, and counts.",
    easier: bigger("Anywhere in the box across from you counts.", box(-TABLE.half, TABLE.net, 0, TABLE.long)), harder: smaller("Lay a sheet of paper in that far corner. Only a ball that lands on it counts.", box(-TABLE.half, TABLE.long - A4, 0.21 - TABLE.half, TABLE.long)),
    cards: [],
    scene: { ...table(), target: [box(-TABLE.half, TABLE.net + TABLE.net / 2, 0, TABLE.long)], word: "LAND", you: [0.42, -0.2] },
  },
  {
    id: "tt-backhand-cross", sport: "table tennis", shot: "backhand cross-court", target: "Lands in the back half of their side, in the box across from you", ask: "Deep, and across?", sided: true,
    lay: "Stick a bit of tape on the side edge of the table, halfway between the net and the far end. In is past the tape and over the middle line. The far edge is in too.",
    play: "Somebody feeds or blocks to your backhand, the same ball every time, and counts.",
    easier: bigger("Anywhere in the box across from you counts.", box(0, TABLE.net, TABLE.half, TABLE.long)), harder: smaller("Lay a sheet of paper in that far corner. Only a ball that lands on it counts.", box(TABLE.half - 0.21, TABLE.long - A4, TABLE.half, TABLE.long)),
    cards: [],
    scene: { ...table(), target: [box(0, TABLE.net + TABLE.net / 2, TABLE.half, TABLE.long)], word: "LAND", you: [-0.42, -0.2] },
  },

  // ---- pickleball -----------------------------------------------------------------------------------------------------
  {
    id: "pb-serve", sport: "pickleball", shot: "serve", target: "Lands in the back half of the service box across from you", ask: "In the back half of the box?",
    lay: "Put a cone on the far sideline, halfway between the kitchen line and the baseline. A ball on the sideline or the baseline is in.",
    play: "Serve on your own from behind the baseline, always from the right-hand side. Count your own.",
    easier: bigger("Anywhere in the service box counts. The kitchen line is out.", box(-K.half, K_LINE, 0, K.long)), harder: smaller("Only the back corner by the middle line counts.", box(-K.half / 2, (K_LINE + K.long) / 2, 0, K.long)),
    cards: [],
    scene: { ...pickleball(), target: [box(-K.half, (K_LINE + K.long) / 2, 0, K.long)], word: "LAND", you: [1.2, -0.3] },
  },
  {
    id: "pb-third-shot-drop", sport: "pickleball", shot: "third-shot drop", target: "Goes over the net and lands in the kitchen", ask: "In the kitchen?",
    lay: "The lines do the job. A ball on the kitchen line is in.",
    play: "Stand at your baseline. Somebody feeds deep from the other kitchen line, the same ball every time, and counts.",
    easier: nearer("The same target, from halfway between your baseline and your kitchen line.", { you: [1, (K.net - K.kitchen) / 2] }), harder: smaller("Only the half across from you counts, still in the kitchen.", box(-K.half, K.net, 0, K_LINE)),
    cards: [],
    scene: { ...pickleball(), target: [box(-K.half, K.net, K.half, K_LINE)], word: "LAND", you: [1, 0.3] },
  },
  {
    id: "pb-dink", sport: "pickleball", shot: "cross-court dink", target: "Lands in the kitchen, in the half across from you", ask: "In the kitchen, across from you?",
    lay: "The lines do the job. Follow the middle line up to the net with your eye. A ball on the kitchen line is in.",
    play: "Stand at your kitchen line, right of the middle. Somebody feeds soft from the other kitchen line, and counts.",
    easier: bigger("Anywhere in the kitchen counts.", box(-K.half, K.net, K.half, K_LINE)), harder: smaller("Only the outer half counts, by the sideline.", box(-K.half, K.net, -K.half / 2, K_LINE)),
    cards: [],
    scene: { ...pickleball(), target: [box(-K.half, K.net, 0, K_LINE)], word: "LAND", you: [1.5, K.net - K.kitchen - 0.3] },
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
