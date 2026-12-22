// Which sound was the racket. A squash hit makes two sharp sounds, the strings and then the front wall a tenth of a
// second later, and from behind the court the wall is the louder one by 7 to 17 dB. Going by the loudest sound measured
// the body in the follow-through (README, "The moment of the hit"). A clap or a dropped ball is as sharp as a hit too.
// This settles which sound was the strings, or refuses the hit: a swing left out costs a coach nothing, a swing
// measured at the wrong moment costs their trust.
//
// The sound gives the time, because it is good to a few thousandths of a second and a picture isn't. The hand only says
// which sound. It can't give the time itself: at the hit the wrist is nearly still in the picture from behind, and it
// was fastest 50 to 130 ms before. What holds from every side filmed so far is that the hand's fast stretch ENDS at the
// hit. So a sound is the racket when the hand's burst ends beside it, the wall when the burst was over well before it,
// and nobody's hit when there was no burst at all (a bounce, a clap).
//
// Sounds are tried earliest first, one short run of pictures each, because reading a picture is the slow part on a
// phone. Nearly always the first one tried is the racket, and the first eight pictures of its run are enough to say so.
// What this gets wrong: a foot or a bounce as sharp as a hit, 50 to 130 ms before the strings, is taken for them.
//
// No browser calls, so contact.test.ts can run it.

import { LM, median, torsoOf, type Hand, type Pose } from "./measure";
import { spread } from "./pictures";

/** One sharp sound: `t` ms on the clip's clock, `loud` and `sharp` in dB as app/film/impacts.ts gives them. */
export type Sound = { t: number; loud: number; sharp: number };

/** How far either side of the sound that was picked the racket is looked for, ms. A drive reaches the wall in less. */
export const ROUND_MS = 400;
/**
 * Two sounds closer than this can't be the strings and then the front wall: 3 m at 60 m/s is 50 ms, and few drives are
 * hit from nearer or harder. So they are one hit with a noise beside it, and the clearer one is kept.
 */
export const ONE_HIT_MS = 50;

/**
 * The pictures looked at for one sound: 14 of them, from this long before it to this long after, ms. They are laid out
 * just as tracker.ts lays out the ones it reads round a hit (30 a second, up to 100 ms after), so none is read twice.
 */
export const LOOK = { before: 1000 / 3, after: 100, every: 1000 / 30 } as const;
/** The stretch before a moment that is weighed against the one after it to find where the hand's burst ends, ms. */
const STRETCH_MS = 160;
/** How much the hand's speed after counts against its speed before. Under 1, because a hand never quite stops. */
const AFTER_SHARE = 0.7;
/** Torso lengths a second. Anything faster is the tracker jumping (this is about 10 m/s for an adult), so it counts as this. */
const FASTEST = 20;
/**
 * Torso lengths a second, against the hips, that the hand must average in its burst for this to be a swing at all. Half
 * way between the slowest drive (7.4) and the quickest hand at any other sound (3.8) on the clips it was set on. A soft
 * drop shot may well be slower than this, and is then left out.
 */
export const SWINGING = 5.5;
/**
 * How long before a sound the burst may have ended for the sound to be the racket, ms. That is what tells the strings
 * from the wall. A sound with a louder one after it, as strings have a wall after them, has less to prove than one with
 * nothing after it, which may be the wall itself.
 */
export const EARLIEST = { wallAfter: 80, alone: 55 } as const;
/** The longest a drive takes to reach the wall and be heard, ms. */
const WALL_MS = 260;
/** Decibels the clip's walls must be louder than its strings before a lone sound as loud as a wall is taken for one. */
const APART_DB = 6;
/**
 * Pictures with a body in them that it takes to say anything, of the 14 looked at. A clip of 15 a second, the slowest the
 * page reads, has only 6 or 7 different ones there. Asking for 8 refused real hits in it as nobody in the picture.
 */
const LEAST = 6;

/**
 * Why a hit was refused. `still`: the player's hand wasn't swinging at it. `unheard`: the racket's own sound couldn't be
 * told from the wall's. `unseen`: the player wasn't in the picture. `twice`: a swing already measured. `mark`: the hand
 * comes through at some other moment than the one marked.
 */
export type NoContact = "still" | "unheard" | "unseen" | "twice" | "mark";
export type Refused = { /** The sound that was picked at first, ms. */ heard: number; why: NoContact };
/**
 * `t` is the racket's own sound, ms. `unsettled` when somebody else was in the pictures, so whose hand is swinging can't
 * be said, or when the browser showed the same picture every time, so a hand that didn't move says nothing. It's then
 * for alone.ts to leave the swing out and say why.
 */
export type Settled = { heard: number; t: number; unsettled?: true } | Refused;

/** The sounds that could be the racket for a hit picked at `heard`, earliest first. `all` in time order. */
export function soundsRound(all: readonly Sound[], heard: number): Sound[] {
  const out: Sound[] = [];
  for (const s of all) {
    if (Math.abs(s.t - heard) > ROUND_MS) continue;
    const last = out[out.length - 1];
    // Clearer means louder and sharper. Louder alone could be a side wall just after the strings.
    if (last && s.t - last.t < ONE_HIT_MS) {
      if (s.loud > last.loud && s.sharp > last.sharp) out[out.length - 1] = s;
    } else out.push(s);
  }
  return out;
}

/**
 * The ones of those looked at first, by their place: every other one, then all from 67 ms before the sound to 67 after,
 * most of which the numbers need anyway. The rest are only looked at when these don't make it plain.
 */
const FIRST: readonly number[] = [2, 4, 6, 8, 9, 10, 11, 12];
/**
 * What makes it plain that a sound was the racket: EARLIEST and SWINGING, but stricter. Set so that these pictures never
 * say what all of them don't (README). Nothing else is ever plain: a hand that these see as still, or a sound tried after
 * another was refused, can look different in all of them.
 */
const PLAIN = { wallAfter: 60, alone: 5, speed: 6.5 } as const;

/** The times looked at for one sound, ms, in order. */
export const lookAt = (t: number): number[] => Array.from({ length: Math.round((LOOK.before + LOOK.after) / LOOK.every) + 1 }, (_, i) => t - LOOK.before + i * LOOK.every);

/**
 * Where the hand's burst ends in a short run of pictures: the moment with the most movement before it and the least
 * after. Each point is first taken as the middle one of itself and its neighbours, across and
 * up, so one picture where the tracker jumped to something else doesn't count as movement.
 */
export function burstEnd(poses: readonly Pose[], hand: Hand, aspect: number): { t: number; speed: number } | null {
  if (poses.length < LEAST) return null;
  const wrist = hand === "right" ? LM.rWrist : LM.lWrist;
  const flat = poses.map(({ p }) => p.map((s) => ({ x: s.x * aspect, y: -s.y })));
  const torso = median(flat.map(torsoOf));
  if (!(torso > 0.02)) return null;
  /** How far the hand has gone by each picture, in torso lengths: across the picture, and against the hips. */
  const travelled = (hips: boolean) => {
    const raw = flat.map((p) => (hips ? { x: p[wrist].x - (p[LM.lHip].x + p[LM.rHip].x) / 2, y: p[wrist].y - (p[LM.lHip].y + p[LM.rHip].y) / 2 } : p[wrist]));
    const at = raw.map((q, i) => (i && i < raw.length - 1 ? { x: median([raw[i - 1].x, q.x, raw[i + 1].x]), y: median([raw[i - 1].y, q.y, raw[i + 1].y]) } : q));
    const sum = [0];
    for (let i = 1; i < at.length; i += 1) {
      const d = Math.hypot(at[i].x - at[i - 1].x, at[i].y - at[i - 1].y) / torso;
      sum.push(sum[i - 1] + Math.min(d, (FASTEST * (poses[i].t - poses[i - 1].t)) / 1000));
    }
    return (t: number) => {
      let i = 1;
      while (i < poses.length - 1 && poses[i].t < t) i += 1;
      const share = (t - poses[i - 1].t) / (poses[i].t - poses[i - 1].t);
      return sum[i - 1] + (sum[i] - sum[i - 1]) * Math.max(0, Math.min(1, share));
    };
  };
  const across = travelled(false), first = poses[0].t, last = poses[poses.length - 1].t;
  let best: number | null = null, most = -Infinity;
  for (let t = first + STRETCH_MS * 0.75; t <= last - 40; t += 5) {
    const back = Math.min(STRETCH_MS, t - first), on = Math.min(STRETCH_MS, last - t);
    const drop = (across(t) - across(t - back)) / back - (AFTER_SHARE * (across(t + on) - across(t))) / on;
    if (drop > most) [most, best] = [drop, t];
  }
  if (best === null) return null;
  const body = travelled(true), back = Math.min(STRETCH_MS, best - first);
  return { t: best, speed: ((body(best) - body(best - back)) / back) * 1000 };
}

/** Milliseconds sound takes to cross a metre, at 20 degrees. */
export const SOUND_MS_PER_M = 1000 / 343;
/** Metres from the phone to the player when nothing says otherwise: the middle of the 3 to 8 m a court leaves room for. */
const USUAL_METRES = 5;
/**
 * The moment to measure the body at, for a hit heard at `heard` ms. Two small things pull opposite ways. The sound is
 * late, because it had to cross the court. And the page takes a picture to sit in the middle of its time on screen,
 * when the camera took it at the start, which makes the picture it picks half a picture early. At 60 pictures a second
 * the two nearly cancel; at 240 the sound's lateness is what's left, and it is two or three pictures.
 */
export const seenAt = (heard: number, fps: number, metres = USUAL_METRES) => heard - metres * SOUND_MS_PER_M + 500 / fps;

/** The wall that followed a sound, if one did: louder than it, and as far behind it as a drive's wall can be. */
export const wallAfter = (s: Sound, all: readonly Sound[]) => all.find((x) => x.t - s.t >= ONE_HIT_MS && x.t - s.t <= WALL_MS && x.loud > s.loud) ?? null;

export type Said = "racket" | "after" | "still" | "unseen";
/** What the hand says about one sound. `after` is a sound from after the hit, a wall. `still` can be a bounce before it. */
export function handSays(poses: readonly Pose[], sound: number, hand: Hand, aspect: number, earliest: number = EARLIEST.alone): Said {
  const end = burstEnd(poses, hand, aspect);
  if (!end) return "unseen";
  if (end.speed < SWINGING) return "still";
  return end.t < sound - earliest ? "after" : "racket";
}

/** Whether the first few pictures are enough to say that a sound was the racket. */
function plainlyRacket(few: readonly Pose[], sound: number, hand: Hand, aspect: number, earliest: number): boolean {
  const end = burstEnd(few, hand, aspect);
  return !!end && end.speed >= PLAIN.speed && end.t >= sound - earliest;
}

/**
 * The body at a moment, ms, null when nobody is in the picture, or "others" when somebody else is too. `look` is the same
 * for pictures that looked exactly alike (tracker.ts). Keep what it reads: the same moments are asked for again.
 */
export type PoseAt = (ms: number) => Promise<Seen | null | "others">;
type Seen = Pose & { look?: number };
const allAlike = (seen: readonly Seen[]) => seen.length > 2 && seen.every((s) => s.look !== undefined && s.look === seen[0].look);

async function posesRound(t: number, poseAt: PoseAt, only?: readonly number[]): Promise<Seen[] | "others"> {
  const poses: Seen[] = [], all = lookAt(t);
  for (const ms of only ? only.map((i) => all[i]) : all) {
    const pose = await poseAt(ms);
    if (pose === "others") return pose;
    if (pose && pose.t > (poses[poses.length - 1]?.t ?? -Infinity)) poses.push(pose);
  }
  return poses;
}

/** The video being read: its playing hand, its width over its height, its pictures a second, and a way to look at it. */
export type Film = { hand: Hand; aspect: number; fps: number; poseAt: PoseAt };

/** The moment of one hit, or why it can't be said. `all` is every sound in the clip, in time order. */
export async function settle(all: readonly Sound[], heard: number, { hand, aspect, fps, poseAt }: Film): Promise<Settled> {
  const said = new Set<Said>();
  for (const s of soundsRound(all, heard)) {
    const kind = wallAfter(s, all) ? "wallAfter" : "alone";
    const at = seenAt(s.t, fps), few = await posesRound(at, poseAt, FIRST);
    if (few === "others" || allAlike(few)) return { heard, t: s.t, unsettled: true };
    if (!said.size && plainlyRacket(few, s.t, hand, aspect, PLAIN[kind])) return { heard, t: s.t };
    // With nobody in any of those there is no hit to measure, whoever walks in before or after.
    const poses = few.length ? await posesRound(at, poseAt) : few;
    if (poses === "others") return { heard, t: s.t, unsettled: true };
    const what = handSays(poses, s.t, hand, aspect, EARLIEST[kind]);
    if (what === "racket") return { heard, t: s.t };
    said.add(what);
  }
  return { heard, why: said.has("after") ? "unheard" : said.has("still") ? "still" : "unseen" };
}

/**
 * A hit the coach marked by hand, in a clip with no sound to go by. The mark is kept as it is: a person stepping
 * through the pictures sees the ball and this doesn't. It is only sent back when the hand clearly comes through at some
 * other moment. A hand that never moves fast isn't a reason, because a slowed-down video looks the same.
 */
export async function settleMark(mark: number, { hand, aspect, poseAt }: Film): Promise<Settled> {
  const at = async (t: number) => {
    const poses = await posesRound(t, poseAt);
    return poses === "others" ? poses : handSays(poses, t, hand, aspect, EARLIEST.wallAfter); // no wall to be fooled by
  };
  const what = await at(mark);
  if (what === "others") return { heard: mark, t: mark, unsettled: true };
  if (what === "racket") return { heard: mark, t: mark };
  if (what === "unseen") return { heard: mark, why: "unseen" };
  // Nothing fast at the mark: is there a swing just after it, or just before?
  const near = what === "still" ? [await at(mark + 200), await at(mark - 200)] : [what];
  return near.every((w) => w === "still" || w === "unseen") ? { heard: mark, t: mark } : { heard: mark, why: "mark" };
}

/**
 * The hits in a clip, at most `most` of them, spread through it. `heard` is what the sound alone picked (shotsIn), ms, or
 * the coach's own marks when there are no sounds to go by. `hits` are the moments to measure the body at. One that is
 * refused is made up for by the nearest one not tried yet. Both lists come back in time order. `onTry` is told how many
 * have been tried, and how many there are likely to be.
 */
export async function contacts(all: readonly Sound[], heard: readonly number[], film: Film, most = Infinity, onTry: (nth: number, of: number) => void = () => {}): Promise<{ hits: number[]; refused: Refused[] }> {
  const got: { i: number; t: number; unsettled?: true }[] = [], refused: Refused[] = [], left = new Set(heard.keys());
  let wanted = spread([...heard.keys()], Math.min(most, heard.length));
  while (wanted.length) {
    for (const [n, near] of wanted.entries()) {
      let found = false;
      while (!found && left.size) {
        const i = [...left].reduce((a, b) => (Math.abs(b - near) < Math.abs(a - near) ? b : a)), h = heard[i];
        left.delete(i);
        const nth = heard.length - left.size;
        onTry(nth, Math.min(heard.length, nth + wanted.length - n - 1));
        const s = await (all.length ? settle(all, h, film) : settleMark(h, film));
        if ("why" in s) refused.push(s);
        else if (got.some((x) => Math.abs(x.t - s.t) < ROUND_MS / 2)) refused.push({ heard: h, why: "twice" });
        else {
          got.push({ i, ...s });
          found = true;
        }
      }
    }
    const lone = wallsAlone(all, got.flatMap((x) => (x.unsettled ? [] : [x.t]))), walls = got.filter((x) => lone.includes(x.t));
    for (const x of walls) refused.push({ heard: got.splice(got.indexOf(x), 1)[0].t, why: "unheard" });
    wanted = walls.map((x) => x.i);
  }
  return {
    hits: got.map((x) => (all.length ? seenAt(x.t, film.fps) : x.t)).sort((a, b) => a - b),
    refused: refused.sort((a, b) => a.heard - b.heard),
  };
}

/** One line for the coach on the sounds left out, or null when there were none. A swing heard twice isn't one. */
export function refusedWords(refused: readonly Refused[]): string | null {
  const words = [
    ["still", "wasn't this player's hit", "weren't this player's hit"],
    ["unheard", "couldn't be told from the ball hitting the wall"],
    ["unseen", "came with the player out of the picture"],
  ] as const;
  const parts = words.flatMap(([why, single, several = single]) => {
    const n = refused.filter((r) => r.why === why).length;
    return n ? [{ n, says: n === 1 ? single : several }] : [];
  });
  const n = parts.reduce((sum, p) => sum + p.n, 0), sounds = n === 1 ? "1 sound" : `${n} sounds`;
  if (!n) return null;
  if (parts.length === 1) return `${sounds} ${parts[0].says} and ${n === 1 ? "was" : "were"} left out.`;
  return `${sounds} were left out: ${parts.map((p) => `${p.n} ${p.says}`).join(", ")}.`;
}

/**
 * Hits that are really a wall whose strings weren't heard at all. The follow-through sometimes has a second quick
 * stretch, so the hand alone can miss these. The clip's other hits show how loud its strings and its walls are: a sound
 * with no wall after it, and nearer to the walls' loudness, isn't trusted. Only where the two are well apart.
 */
export function wallsAlone(all: readonly Sound[], hits: readonly number[]): number[] {
  const at = hits.flatMap((t) => all.find((s) => s.t === t) ?? []);
  const pairs = at.flatMap((s) => { const wall = wallAfter(s, all); return wall ? [{ s: s.loud, wall: wall.loud }] : []; });
  if (pairs.length < 3) return [];
  const strings = median(pairs.map((p) => p.s)), walls = median(pairs.map((p) => p.wall));
  if (walls - strings < APART_DB) return [];
  return at.filter((s) => !wallAfter(s, all) && s.loud > (strings + walls) / 2).map((s) => s.t);
}
