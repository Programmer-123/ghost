// What one phone can honestly say about a player's body at the moment they hit the ball. The body tracker (MediaPipe
// Pose, on the coach's own phone) gives 33 points a picture; this turns a run of pictures round each hit into a few
// numbers a coach already talks about, and says plainly which ones this camera angle can't see.
//
// Three rules keep it honest, and each was checked on real swings (README, "What was checked"):
//  1. A number is only read where both body parts it joins lie close to the picture's own flat plane. The tracker's
//     depth guess decides that. A leg pointing at the camera looks straight whatever the knee does, so it isn't read.
//  2. Every point it uses must be clearly seen, and the number must hold still across the pictures either side of the
//     hit. If the tracker jumps, the swing is left out rather than averaged in.
//  3. One swing proves little. A clip's number is the middle of all its readable swings, with their spread, and a
//     change between two clips is only called real when it is bigger than the player's own swing-to-swing spread
//     would give by chance (compare.ts) and bigger than what the tracker gets wrong on the same swing.
//
// What it never claims: the racket's face, the grip, the wrist's angle, how fast anything moved, or any number in
// centimetres. No React and no browser calls, so measure.test.ts can run it.

/** One tracked point: where it is in the picture (0 to 1 across and down), and how sure the tracker is it's there. */
export type Spot = { x: number; y: number; v: number };
/** The tracker's guess at the same point in 3D, metres from the middle of the hips, z towards the camera. */
export type Spot3 = [x: number, y: number, z: number];
/** One picture's body. `t` is ms on the clip's own clock. `w` may be missing where the tracker gave no 3D guess. */
export type Pose = { t: number; p: Spot[]; w?: Spot3[] };
export type Hand = "right" | "left";

/** MediaPipe's point numbers. */
export const LM = {
  nose: 0, lShoulder: 11, rShoulder: 12, lElbow: 13, rElbow: 14, lWrist: 15, rWrist: 16,
  lHip: 23, rHip: 24, lKnee: 25, rKnee: 26, lAnkle: 27, rAnkle: 28,
} as const;

/** Every number the code knows how to read. Only those in METRICS are read, shown or compared; LEFT_OUT says why not. */
export type MetricId = "knee" | "armAway" | "elbow" | "lean" | "ahead" | "ready";
export type Unit = "deg" | "leg" | "ms";

export type MetricInfo = {
  id: MetricId;
  /** As a coach would say it. */
  name: string;
  unit: Unit;
  /** What a bigger number means, in a few words. */
  more: string;
  less: string;
  /**
   * The least change that is ever called real, whatever the spread: the tracker's own error on the same swing,
   * measured on the swings in the README. A difference smaller than this is the camera, not the player.
   */
  floor: number;
  /**
   * Only on a number read against the picture's own upright, which moves one for one when the phone is tipped: the floor
   * once the tip between the two videos is known and taken off. `floor` is for when it isn't known. A number without
   * this is an angle between two parts of the body, which a tipped phone doesn't change.
   */
  level?: number;
};

export const METRICS: readonly MetricInfo[] = [
  { id: "knee", name: "Front knee bend", unit: "deg", more: "more bent", less: "straighter", floor: 10 },
  // Read against the picture's own upright, so a phone tipped 6° between the two videos moves it by 6° (seen on aryan's
  // clip). 10 covers a phone leant on a bag. 7 is 6 for the tracker (two of them read 9 swings in 10 within 3°) and 1
  // for the worst error level.ts made in telling the tip (0.83°).
  { id: "lean", name: "Lean into the shot", unit: "deg", more: "leaning in more", less: "more upright", floor: 10, level: 7 },
];
/**
 * Held back: the page never reads, shows or compares these, because nobody has yet shown what the tracker gets wrong on
 * them. Bodies kept before 22 Dec 2026 may still hold the first three; they open, and those numbers stay hidden. One
 * comes back only with a floor measured on aryan's own footage: two tracker sizes reading the same swings, as README
 * says. No floor here means no change could ever be called on one by mistake.
 *  - ahead: on none of aryan's 14 side-on swings could both trackers read it at the hit. At the 10 pictures of his
 *    forward swings where both could, 2 were 0.13 and 0.32 of a leg apart. The floor used was 0.08.
 *  - armAway: his racket arm is on the far side from that camera, so neither tracker saw its elbow at the hit.
 *  - ready: both trackers read it on only 4 of the 14 swings. They were within one picture, 33 ms, but 4 is too few, and
 *    the page looks back 1 s, which is where 3 of the 10 times the bigger tracker read were.
 *  - elbow, the hitting elbow's bend: read on 12 THETIS swings in 114, and one person's varied by 18 degrees.
 */
export const LEFT_OUT: readonly MetricInfo[] = [
  { id: "ahead", name: "Hitting hand ahead of the front foot", unit: "leg", more: "further in front", less: "further back", floor: Infinity },
  { id: "armAway", name: "Elbow away from the body", unit: "deg", more: "further from the body", less: "closer to the body", floor: Infinity },
  { id: "ready", name: "Racket hand up before the hit", unit: "ms", more: "up earlier", less: "up later", floor: Infinity },
  { id: "elbow", name: "Hitting elbow bend", unit: "deg", more: "more bent", less: "straighter", floor: Infinity },
];
export const metric = (id: MetricId) => (METRICS.find((m) => m.id === id) ?? LEFT_OUT.find((m) => m.id === id))!;

/** What one phone can't see at all, said on the page so nobody wonders. */
export const NEVER = ["the racket's face", "the grip", "the wrist's angle", "how fast anything moved"] as const;

/** Why a number wasn't read. */
export type Why = "plane" | "unseen" | "wobble" | "slow" | "view";
export const WHY: Record<Why, string> = {
  plane: "points towards or away from the camera from here, so one phone can't see the angle",
  unseen: "wasn't clearly in the picture at the hit",
  wobble: "the tracker jumped about at the hit",
  slow: "the hand was already up a second before the hit, as far back as this looks, or the clip is slowed down",
  view: "needs the camera side on to the swing",
};
const PART: Record<MetricId, string> = { knee: "front leg", elbow: "hitting arm", armAway: "hitting arm", lean: "body", ahead: "hand and front foot", ready: "racket hand" };
/** Why a number isn't shown, as the page says it after "Not shown:". */
export function whyNot(id: MetricId, why: Why): string {
  if (why === "slow") return WHY.slow;
  if (id === "ready" && why === "unseen") return "the racket hand wasn't clearly seen going up before the hit";
  return `the ${PART[id]} ${WHY[why]}`;
}

/**
 * The least a point's `v` may be to be used. A hand at full speed is a blur, so the tracker is less sure of it even
 * where it has it right: the arm gets a lower bar, as Ghost Rally's hand does, and the two trackers' agreement on the
 * same swing (README) is what shows it holds.
 */
export const SEEN = 0.5;
export const SEEN_ARM = 0.3;
const ARM = new Set<number>([LM.lElbow, LM.rElbow, LM.lWrist, LM.rWrist]);
const seenAt = (pose: Pose, i: number) => (pose.p[i]?.v ?? 0) >= (ARM.has(i) ? SEEN_ARM : SEEN);
/** The most a body part may lean out of the picture's plane: its depth share of its length (0.5 is 30 degrees). */
export const OUT_OF_PLANE = 0.5;
/**
 * How far the hit's picture may sit off the straight line between its two neighbours before it counts as the tracker
 * jumping. A body in a real swing moves smoothly, so it bends that line very little; a tracker's mistake doesn't.
 */
const STEADY: Record<Unit, number> = { deg: 12, leg: 0.12, ms: Infinity };
/**
 * When the hand went up is only known when it is seen down and then up, in pictures at most this far apart, ms. The
 * tracker reads one second before a hit. A hand up in all of it went up earlier than that, or the clip is slowed down.
 */
const ROSE_WITHIN_MS = 100;
/** A time this long is the look back running out, not a time: bodies kept before 22 Dec 2026 can hold one, ms. */
const LOOKED_BACK_MS = 980;
/**
 * The hand must be seen going at least this fast somewhere in the last 0.3 s or just after the hit, torso lengths a
 * second, or the clip may be slowed down and no time is given. Every one of aryan's real swings passes (5.6 the least,
 * 14 the middle one); played four times slower, 12 of the 14 don't, and eight times slower none does.
 */
const REAL_SPEED = 5;
/**
 * The pictures one hit's numbers may come from, ms before and after it. Always by time and never by place in the list:
 * the tracker reads a few pictures round each hit, so the next one in the list can be another swing, seconds away.
 */
const LOOK_MS = { before: 1050, after: 125 } as const;
/** The hit's own picture is at most this far from it (half a picture at 15 a second, and a little), ms. */
const HIT_MS = 40;
/** The pictures either side of the hit's own are at most this far from it (one picture at 15 a second), ms. */
const BESIDE_MS = 70;
/** The swing itself, ms before the hit: where the hand's speed and the leg are measured. On aryan's swings looking
 *  further back hardly ever found a longer leg. */
const SWING_MS = 300;

type V = { x: number; y: number };
const sub = (a: V, b: V): V => ({ x: a.x - b.x, y: a.y - b.y });
const len = (a: V) => Math.hypot(a.x, a.y);
const mid = (a: V, b: V): V => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const deg = (r: number) => (r * 180) / Math.PI;
/** The angle between two directions, 0 to 180 degrees. */
export function between(a: V, b: V): number {
  const c = (a.x * b.x + a.y * b.y) / (len(a) * len(b) || 1);
  return deg(Math.acos(Math.max(-1, Math.min(1, c))));
}

export function median(xs: readonly number[]): number {
  if (!xs.length) return NaN;
  const s = [...xs].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** The picture with both axes in frame heights and up as up, so angles come out true whatever the frame's shape. */
function flat(pose: Pose, aspect: number): V[] {
  return pose.p.map((s) => ({ x: s.x * aspect, y: -s.y }));
}

/** Which side's points are the playing arm and which leg is in front. */
export type Sides = { wrist: number; elbow: number; shoulder: number; hip: number; frontHip: number; frontKnee: number; frontAnkle: number; backAnkle: number };

/**
 * The pictures that belong to the hit at `t`: within LOOK_MS of it, none from before the last hit was over and none
 * from after the next one, when `hits` (every hit in the clip, ms) says where those are.
 */
export function around(poses: readonly Pose[], t: number, hits: readonly number[] = []): Pose[] {
  const from = Math.max(t - LOOK_MS.before, ...hits.filter((h) => h < t - HIT_MS).map((h) => h + LOOK_MS.after));
  const to = Math.min(t + LOOK_MS.after, ...hits.filter((h) => h > t + HIT_MS));
  return poses.filter((p) => p.t >= from && p.t <= to);
}

/** Index of the picture nearest a time. */
export function nearest(poses: readonly Pose[], t: number): number {
  let best = -1, gap = Infinity;
  poses.forEach((p, i) => {
    const g = Math.abs(p.t - t);
    if (g < gap) { gap = g; best = i; }
  });
  return best;
}

/**
 * Which way is forward in the picture: the way the playing hand is moving at the hit, +1 to the right or -1 to the
 * left, or 0 when it is hardly moving across (the camera is in front of or behind the swing).
 */
export function forwardOf(poses: readonly Pose[], at: number, wrist: number, aspect: number, torso: number): -1 | 0 | 1 {
  // Two pictures either side of the hit, or one where the second is missing or belongs to another moment.
  const beside = (way: -1 | 1) => [2, 1, 0].map((k) => poses[at + way * k]).find((p) => p && Math.abs(p.t - poses[at].t) <= LOOK_MS.after);
  const a = beside(-1), b = beside(1);
  if (!a || !b || b.t <= a.t) return 0;
  const dx = (b.p[wrist].x - a.p[wrist].x) * aspect, dy = b.p[wrist].y - a.p[wrist].y;
  // Across the picture faster than the hand moves up or down, and by a fair share of a torso a tenth of a second.
  const rate = (Math.abs(dx) / torso / (b.t - a.t)) * 100;
  if (Math.abs(dx) < Math.abs(dy) * 0.8 || rate < 0.25) return 0;
  return dx > 0 ? 1 : -1;
}

/** Shoulders to hips, in frame heights: the ruler everything else is measured against. */
export function torsoOf(pts: readonly V[]): number {
  return len(sub(mid(pts[LM.lShoulder], pts[LM.rShoulder]), mid(pts[LM.lHip], pts[LM.rHip])));
}

export function sidesOf(hand: Hand, pts: readonly V[], forward: -1 | 0 | 1): Sides {
  const r = hand === "right";
  const ankles = [LM.lAnkle, LM.rAnkle] as const;
  // The front foot is the one further forward. With no forward to go on, the opposite foot to the hand (a forehand):
  // a guess, so nothing that depends on it is read then.
  let front: number = r ? LM.lAnkle : LM.rAnkle;
  if (forward) front = (pts[LM.lAnkle].x - pts[LM.rAnkle].x) * forward > 0 ? LM.lAnkle : LM.rAnkle;
  const left = front === LM.lAnkle;
  return {
    wrist: r ? LM.rWrist : LM.lWrist, elbow: r ? LM.rElbow : LM.lElbow, shoulder: r ? LM.rShoulder : LM.lShoulder, hip: r ? LM.rHip : LM.lHip,
    frontHip: left ? LM.lHip : LM.rHip, frontKnee: left ? LM.lKnee : LM.rKnee, frontAnkle: front, backAnkle: ankles.find((a) => a !== front)!,
  };
}

/** How far a body part between two points leans out of the picture's plane, from the tracker's depth guess: 0 flat, 1 end on. */
export function outOfPlane(w: readonly Spot3[] | undefined, a: number, b: number): number | null {
  if (!w) return null;
  const d = [w[b][0] - w[a][0], w[b][1] - w[a][1], w[b][2] - w[a][2]], l = Math.hypot(d[0], d[1], d[2]);
  return l > 0 ? Math.abs(d[2]) / l : null;
}

/** The middle of some directions, degrees. Averaged as arrows, because 179 and -179 are next to each other. */
export function middleTurn(turns: readonly number[]): number {
  const add = (f: (x: number) => number) => turns.reduce((sum, d) => sum + f((d * Math.PI) / 180), 0);
  return deg(Math.atan2(add(Math.sin), add(Math.cos)));
}
/** How far apart two directions are, 0 to 180 degrees. */
export const apart = (a: number, b: number) => Math.abs(((((a - b) % 360) + 540) % 360) - 180);

/**
 * Where the camera stood round the player, from the tracker's 3D guess of the shoulders and hips: 0 behind their back, 90
 * on their left, 180 in front of them and -90 on their right. Good for telling whether two videos see the player from
 * the same side, not as an angle to show anyone: two trackers put the same swing about 20 degrees apart.
 */
function turnOf(poses: readonly (Pose | undefined)[]): number | undefined {
  const turns = poses.flatMap((q) => {
    if (!q?.w || ![LM.lShoulder, LM.rShoulder, LM.lHip, LM.rHip].every((i) => seenAt(q, i))) return [];
    const [ls, rs, lh, rh] = [LM.lShoulder, LM.rShoulder, LM.lHip, LM.rHip].map((i) => q.w![i]);
    return [deg(Math.atan2(rs[2] - ls[2] + rh[2] - lh[2], rs[0] - ls[0] + rh[0] - lh[0]))];
  });
  return turns.length ? middleTurn(turns) : undefined;
}

type Reading = { value: number } | { why: Why };

/** Hip to ankle, in frame heights: the longer leg just before and at the hit, because a leg bent towards the camera looks
 *  short. Only from legs clearly seen; 0 when none was. */
function legOf(poses: readonly Pose[], t: number, aspect: number): number {
  let longest = 0;
  for (const pose of poses) {
    if (pose.t < t - SWING_MS || pose.t > t + LOOK_MS.after) continue;
    const q = flat(pose, aspect);
    for (const [h, a] of [[LM.lHip, LM.lAnkle], [LM.rHip, LM.rAnkle]]) if (seenAt(pose, h) && seenAt(pose, a)) longest = Math.max(longest, len(sub(q[h], q[a])));
  }
  return longest;
}

/** One number from one picture. A `leg` number comes in frame heights here; readSwing divides it by the leg. */
function readOne(id: MetricId, pose: Pose, pts: readonly V[], s: Sides, forward: -1 | 0 | 1): Reading {
  const need = (...ix: number[]) => ix.every((i) => seenAt(pose, i));
  const flatEnough = (...pairs: [number, number][]) => pairs.every(([a, b]) => (outOfPlane(pose.w, a, b) ?? 0) <= OUT_OF_PLANE);
  const shoulderMid = mid(pts[LM.lShoulder], pts[LM.rShoulder]), hipMid = mid(pts[LM.lHip], pts[LM.rHip]);
  switch (id) {
    case "knee": {
      // Which leg is in front comes from the way the hit goes. Guessing it from the playing hand reads the back knee on
      // every backhand.
      if (!forward) return { why: "view" };
      if (!need(s.frontHip, s.frontKnee, s.frontAnkle)) return { why: "unseen" };
      if (!flatEnough([s.frontHip, s.frontKnee], [s.frontKnee, s.frontAnkle])) return { why: "plane" };
      return { value: between(sub(pts[s.frontHip], pts[s.frontKnee]), sub(pts[s.frontAnkle], pts[s.frontKnee])) * -1 + 180 };
    }
    case "elbow": {
      if (!need(s.shoulder, s.elbow, s.wrist)) return { why: "unseen" };
      if (!flatEnough([s.shoulder, s.elbow], [s.elbow, s.wrist])) return { why: "plane" };
      return { value: 180 - between(sub(pts[s.shoulder], pts[s.elbow]), sub(pts[s.wrist], pts[s.elbow])) };
    }
    case "armAway": {
      if (!need(s.shoulder, s.elbow, s.hip)) return { why: "unseen" };
      if (!flatEnough([s.shoulder, s.elbow], [s.shoulder, s.hip])) return { why: "plane" };
      return { value: between(sub(pts[s.elbow], pts[s.shoulder]), sub(pts[s.hip], pts[s.shoulder])) };
    }
    case "lean": {
      if (!forward) return { why: "view" };
      if (!need(LM.lShoulder, LM.rShoulder, LM.lHip, LM.rHip)) return { why: "unseen" };
      const up = sub(shoulderMid, hipMid);
      return { value: deg(Math.atan2(up.x * forward, up.y)) };
    }
    case "ahead": {
      if (!forward) return { why: "view" };
      if (!need(s.wrist, s.frontAnkle)) return { why: "unseen" };
      return { value: (pts[s.wrist].x - pts[s.frontAnkle].x) * forward };
    }
    case "ready":
      return { why: "view" }; // read across time, in readyOf
  }
}

/** The fastest the playing hand is seen to go round the hit, torso lengths a second: how far apart two pictures 30 to
 *  130 ms apart have it, over the time between them, so its real top speed is at least this. */
function handSpeed(poses: readonly Pose[], at: number, s: Sides, aspect: number): number {
  const t0 = poses[at].t, seen = poses.filter((p) => p.t >= t0 - SWING_MS && p.t <= t0 + BESIDE_MS && seenAt(p, s.wrist));
  const torso = torsoOf(flat(poses[at], aspect)), hand = seen.map((p) => flat(p, aspect)[s.wrist]);
  let top = 0;
  for (let i = 1; i < seen.length; i += 1) {
    for (let j = i - 1; j >= 0 && seen[i].t - seen[j].t <= 130; j -= 1) {
      const ms = seen[i].t - seen[j].t;
      if (ms >= 30) top = Math.max(top, (len(sub(hand[i], hand[j])) / torso / ms) * 1000);
    }
  }
  return top;
}

/**
 * How long before the hit the playing hand went up to shoulder height or above, ms; 0 when it never did. Only given when
 * the pictures show it going up, and moving at a real swing's speed: how far back the pictures go is never given as if
 * it were a time.
 */
export function readyOf(poses: readonly Pose[], at: number, s: Sides, aspect: number): Reading {
  const t0 = poses[at].t;
  // Going back from the hit: the earliest picture with the hand up, and the first before that with it seen down.
  let first: number | null = null, down: number | null = null, unseen = 0, looked = 0;
  for (let i = at; i >= 0 && poses[i].t >= t0 - LOOK_MS.before; i -= 1) {
    looked += 1;
    const pose = poses[i];
    if (!seenAt(pose, s.wrist) || !seenAt(pose, s.shoulder)) { unseen += 1; continue; }
    const pts = flat(pose, aspect), torso = torsoOf(pts);
    // Up = the wrist no more than a quarter of a torso below the shoulder, as Ghost Rally counts it.
    if (pts[s.wrist].y >= pts[s.shoulder].y - 0.25 * torso) { first = pose.t; down = null; continue; }
    down ??= pose.t;
    if (first !== null && t0 - first > 150) break; // the backswing's top was found; earlier than this is the last swing
  }
  if (looked < 5 || unseen > looked / 2) return { why: "unseen" };
  if (handSpeed(poses, at, s, aspect) < REAL_SPEED) return { why: "slow" };
  if (first === null) return { value: 0 };
  if (down === null) return { why: "slow" };
  return first - down > ROSE_WITHIN_MS ? { why: "unseen" } : { value: t0 - first };
}

/** One swing's numbers, and for each one that couldn't be read, why. */
export type SwingRead = {
  t: number;
  forward: -1 | 0 | 1;
  values: Partial<Record<MetricId, number>>;
  why: Partial<Record<MetricId, Why>>;
  /** Where the camera stood round the player at the hit, degrees (`turnOf`). Missing on swings kept before 22 Dec 2026. */
  turn?: number;
};

/**
 * Read one swing, given the clip's pictures (in time order), the moment of the hit (ms), the playing hand, the frame's
 * width over its height, and every hit in the clip, so that no picture of another swing is used. A picture's points are
 * only looked at when a number needs them. `which` is for trying the numbers in LEFT_OUT on new footage.
 */
export function readSwing(clip: readonly Pose[], t: number, hand: Hand, aspect: number, hits: readonly number[] = [], which: readonly MetricInfo[] = METRICS): SwingRead | null {
  const poses = around(clip, t, hits), at = nearest(poses, t);
  if (at < 0 || Math.abs(poses[at].t - t) > HIT_MS) return null;
  const pts = flat(poses[at], aspect), torso = torsoOf(pts);
  if (!(torso > 0.02)) return null;
  const wrist = hand === "right" ? LM.rWrist : LM.lWrist;
  const forward = forwardOf(poses, at, wrist, aspect, torso);
  const s = sidesOf(hand, pts, forward);
  const t0 = poses[at].t, beside = [poses[at - 1], poses[at + 1]];
  let leg: number | null = null;
  const values: SwingRead["values"] = {}, why: SwingRead["why"] = {};
  for (const m of which) {
    if (m.id === "ready") {
      const r = readyOf(poses, at, s, aspect);
      if ("value" in r) values.ready = r.value; else why.ready = r.why;
      continue;
    }
    // The hit's picture and its neighbours: all must read, and agree, or the swing is left out of this number.
    const got = [beside[0], poses[at], beside[1]].map((p): Reading => (p && Math.abs(p.t - t0) <= BESIDE_MS ? readOne(m.id, p, flat(p, aspect), s, forward) : { why: "unseen" }));
    const bad = got.find((g): g is { why: Why } => "why" in g);
    if (bad) { why[m.id] = bad.why; continue; }
    let vs = got.map((g) => (g as { value: number }).value);
    if (m.unit === "leg") {
      leg ??= legOf(poses, t0, aspect);
      if (!(leg > 0)) { why[m.id] = "unseen"; continue; }
      vs = vs.map((v) => v / leg!);
    }
    // Where the hit would sit on a straight line between its two neighbours, which needn't be evenly spaced.
    const line = vs[0] + ((vs[2] - vs[0]) * (t0 - beside[0].t)) / (beside[1].t - beside[0].t);
    if (Math.abs(vs[1] - line) > STEADY[m.unit]) { why[m.id] = "wobble"; continue; }
    // Half the hit's own picture, half its neighbours' line: steadier, and still centred on the hit.
    values[m.id] = (vs[1] + line) / 2;
  }
  const turn = turnOf([beside[0], poses[at], beside[1]].filter((p) => p && Math.abs(p.t - t0) <= BESIDE_MS));
  return { t: t0, forward, values, why, ...(turn !== undefined && { turn }) };
}

/** Where the hits are when the clip has no sound to go on: the playing hand's fastest moments, at least `apart` ms apart. */
export function hitsByHand(poses: readonly Pose[], hand: Hand, aspect: number, apart = 1200): number[] {
  const wrist = hand === "right" ? LM.rWrist : LM.lWrist;
  const speed: { t: number; s: number }[] = [];
  for (let i = 1; i < poses.length - 1; i += 1) {
    const a = poses[i - 1], b = poses[i + 1];
    if (!seenAt(a, wrist) || !seenAt(b, wrist) || b.t <= a.t) continue;
    const torso = torsoOf(flat(poses[i], aspect));
    if (!(torso > 0.02)) continue;
    const d = Math.hypot((b.p[wrist].x - a.p[wrist].x) * aspect, b.p[wrist].y - a.p[wrist].y);
    speed.push({ t: poses[i].t, s: d / torso / ((b.t - a.t) / 1000) });
  }
  if (!speed.length) return [];
  // A swing: the hand passing 6 torso lengths a second at its fastest, which a relaxed hand never does.
  const out: number[] = [];
  for (const x of [...speed].sort((a, b) => b.s - a.s)) {
    if (x.s < 6) break;
    if (out.every((t) => Math.abs(t - x.t) >= apart)) out.push(x.t);
  }
  return out.sort((a, b) => a - b);
}

/** A clip's number for one measure: the middle of its readable swings and how far they spread. */
export type Summary = {
  id: MetricId;
  /** Swings it could be read on, and swings looked at. */
  read: number;
  of: number;
  /** Null when too few swings could be read to say. */
  middle: number | null;
  /** Half the gap between the quarter and three-quarter swings: a typical swing's distance from the middle. */
  spread: number | null;
  /** The reason most swings couldn't be read, when it couldn't. */
  why: Why | null;
  values: number[];
};

/** Fewest readable swings for a clip's number, and the share of swings that must be readable. */
export const ENOUGH = { swings: 3, share: 0.5 } as const;

export function summarise(swings: readonly SwingRead[]): Summary[] {
  return METRICS.map(({ id }) => {
    const values = swings.flatMap((s) => (s.values[id] === undefined ? [] : [s.values[id]!]));
    const reasons = swings.flatMap((s) => (s.why[id] ? [s.why[id]!] : []));
    const enough = values.length >= ENOUGH.swings && values.length >= swings.length * ENOUGH.share;
    const counts = new Map<Why, number>();
    for (const r of reasons) counts.set(r, (counts.get(r) ?? 0) + 1);
    const why = enough ? null : ([...counts].sort((a, b) => b[1] - a[1])[0]?.[0] ?? "unseen");
    const s = [...values].sort((a, b) => a - b), q = (f: number) => s[Math.min(s.length - 1, Math.max(0, Math.round(f * (s.length - 1))))];
    return { id, read: values.length, of: swings.length, middle: enough ? median(values) : null, spread: enough ? (q(0.75) - q(0.25)) / 2 : null, why, values };
  });
}

/** A clip's number as it may be shown now. A body kept before 22 Dec 2026 can hold the look back's own length as the
 *  time the hand went up; that says only that it was up by then. */
export const asShown = (s: Summary): Summary => (s.id === "ready" && s.middle !== null && s.middle >= LOOKED_BACK_MS ? { ...s, middle: null, spread: null, why: "slow" } : s);
