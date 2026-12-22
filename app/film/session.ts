// One practice, as the player sees it: the clips they chose, which of them show the same balls, and every shot in
// order with In, Out or Not mine on it. No React, so session.test.ts can run it.
//
// In and Out are the player's own answers, COUNTED BY HAND. The watch's numbers are MEASURED by the watch, and In is
// only said to differ from Out when a rank test says a gap that size is rarely luck.

import type { Sport } from "../coach/words";
import { REACH, momentsOf, shotsIn, type Finding } from "./hits";
import { middle, type Heard } from "./impacts";
import { lineUpWatch, onClip, onTake, paired, sortTakes, type LineUp, type Placed, type Take } from "./line-up";
import { asHeard, type Watch } from "./watch";

/** Two shots are at least this far apart, s: a ball has to come back before it can be hit again. */
const APART: Record<Sport, number> = { squash: 1.1, tennis: 1.5, golf: 3, other: 1.1 };
/** In golf a sound also has to start and stop like a struck ball. Tennis was tried too and lost a hit, so it doesn't. */
export const findingFor = (sport: Sport, reach: number = REACH.usual): Finding => ({ apart: APART[sport], reach, struck: sport === "golf" });

export type Mark = "in" | "out" | "not";
/** Kept by clip and by that clip's own time, so finding more shots or adding a phone never moves an answer. */
export type Marked = { clip: number; t: number; mark: Mark };
export type Shot = {
  take: number;
  /** On the take's clock. */
  t: number;
  mark: Mark | null;
  byHand: boolean;
  /** Placed by a tap while the video played, so it's about when it was hit and no closer. */
  tapped: boolean;
  /** From the watch, when it was on for this one. */
  turn: number | null;
  pull: number | null;
};
const NEAR_S = 0.15;

const covers = (p: Placed, heard: Heard | null, seconds: number, t: number) => {
  const own = onClip(p, t);
  return own >= 0 && own <= (heard?.seconds ?? seconds);
};
export type Clip = { heard: Heard | null; seconds: number };
/** The clips that were filming at a moment. */
export const anglesAt = (take: Take, clips: readonly Clip[], t: number) => take.clips.filter((p) => covers(p, clips[p.clip].heard, clips[p.clip].seconds, t));

/** Clips put into takes. A clip with no sound is a take of its own. `byHand` = clips the player has lined up. */
export function takesOf(clips: readonly Clip[], byHand: readonly ByHand[] = []): Take[] {
  const loud = clips.flatMap((c, i) => (c.heard ? [i] : []));
  const takes = sortTakes(loud.map((i) => clips[i].heard!)).map((t) => ({ clips: t.clips.map((p) => ({ ...p, clip: loud[p.clip] })) }));
  const all: Take[] = [...takes, ...clips.flatMap((c, i) => (c.heard ? [] : [{ clips: [{ clip: i, shift: 0, rate: 1, by: null }] }]))];
  for (const hand of byHand) {
    const from = all.find((t) => t.clips.some((p) => p.clip === hand.clip));
    const to = all.find((t) => t.clips.some((p) => p.clip === hand.with));
    const [moved, beside] = [from?.clips.find((p) => p.clip === hand.clip), to?.clips.find((p) => p.clip === hand.with)];
    if (!from || !to || !moved || !beside) continue;
    from.clips = from.clips.filter((p) => p !== moved);
    to.clips.push({ clip: hand.clip, shift: hand.shift * beside.rate + beside.shift, rate: beside.rate, by: null });
  }
  return all.filter((t) => t.clips.length).sort((a, b) => a.clips[0].clip - b.clips[0].clip);
}

/** The best guess at where clip `b` sits on clip `a`, sure or not, as a pair of moments to start matching up from. */
export function guess(a: Clip, b: Clip): { a: number; b: number } {
  const l = a.heard && b.heard ? paired(a.heard, b.heard) : null;
  const loud = (c: Clip) => c.heard?.impacts.reduce<{ t: number; loud: number } | null>((x, y) => (x && x.loud >= y.loud ? x : y), null)?.t ?? 0;
  if (!l?.same) return { a: loud(a), b: loud(b) };
  // The loudest sound on B that A was running for.
  const both = b.heard!.impacts.filter((x) => x.t * l.rate + l.shift >= 0 && x.t * l.rate + l.shift <= a.seconds);
  const at = both.reduce((x, y) => (y.loud > x.loud ? y : x), both[0])?.t ?? loud(b);
  return { a: Math.min(a.seconds, Math.max(0, at * l.rate + l.shift)), b: at };
}

export type OnWrist = { watch: Watch; take: number; at: LineUp };
/** The take a watch recording was worn for, or null when its knocks match none of them. */
export function wornFor(watch: Watch, takes: readonly Take[], clips: readonly Clip[]): OnWrist[] {
  const felt = asHeard(watch);
  return takes.flatMap((take, i) => {
    // The clip that hears the most is the take's clock.
    const lead = take.clips.find((p) => p.shift === 0 && p.rate === 1);
    const heard = lead && clips[lead.clip].heard;
    const at = heard ? lineUpWatch(heard, felt) : null;
    return at?.sure ? [{ watch, take: i, at }] : [];
  });
}
/** A clap knocks the wrist too, but nothing pulls on it first. The claps on 11 December read 2.2 to 2.5 g, the softest hit 8.9. */
const SWUNG_G = 3.5;
/** A knock belongs to a shot when it is this close to it, s. */
const KNOCK_S = 0.06;
const knockAt = (worn: readonly OnWrist[], take: number, t: number) => {
  for (const { watch, take: i, at } of worn) {
    if (i !== take) continue;
    for (const k of watch.knocks) if (Math.abs(((k.at - watch.from) / 1000) * at.rate + at.shift - t) <= KNOCK_S) return k;
  }
  return null;
};

type Look = { takes: readonly Take[]; clips: readonly Clip[]; finding: Finding; marks: readonly Marked[]; added: readonly Added[]; worn: readonly OnWrist[]; tapped?: readonly Added[] };
/** Every shot, in order. With a watch on, the shots are the ones the wrist felt: whoever else is on court is left out.
 *  In a take the player marked while watching it, the shots are the ones they answered, and what was heard isn't asked about. */
export function shotsOf({ takes, clips, finding, marks, added, worn, tapped = [] }: Look): Shot[] {
  const heard = clips.map((c) => c.heard ?? { impacts: [], rise: new Float32Array(0), start: 0, seconds: c.seconds });
  return takes.flatMap((take, i) => {
    const place = (clip: number) => take.clips.find((p) => p.clip === clip);
    const onIt = (list: readonly { clip: number; t: number }[]) => list.flatMap((x) => { const p = place(x.clip); return p ? [onTake(p, x.t)] : []; });
    const moments = momentsOf(take, heard);
    const wrist = worn.filter((w) => w.take === i);
    const felt = wrist.flatMap(({ watch, at }) => watch.knocks.filter((k) => k.pull >= SWUNG_G).map((k) => ((k.at - watch.from) / 1000) * at.rate + at.shift));
    const found = wrist.length ? felt.flatMap((t) => { const near = moments.filter((m) => Math.abs(m.t - t) <= KNOCK_S).sort((a, b) => Math.abs(a.t - t) - Math.abs(b.t - t))[0]; return near ? [near.t] : []; }) : shotsIn(moments, finding).map((m) => m.t);
    const theirs = onIt(added).map((t) => ({ t, byHand: true, tapped: false }));
    const taps = onIt(tapped).map((t) => ({ t, byHand: true, tapped: true })).filter(({ t }) => theirs.every((o) => Math.abs(o.t - t) > NEAR_S));
    const byThem = [...theirs, ...taps];
    const answers = marks.flatMap((m) => { const p = place(m.clip); return p ? [{ t: onTake(p, m.t), mark: m.mark }] : []; });
    const asked = taps.length ? found.filter((t) => answers.some((a) => a.mark !== "not" && Math.abs(a.t - t) <= NEAR_S)) : found;
    const times = [...asked.filter((t) => byThem.every((o) => Math.abs(o.t - t) > NEAR_S)).map((t) => ({ t, byHand: false, tapped: false })), ...byThem].sort((a, b) => a.t - b.t);
    return times.map((one) => {
      const { t } = one;
      const knock = knockAt(worn, i, t);
      return { ...one, take: i, mark: answers.filter((a) => Math.abs(a.t - t) <= NEAR_S).at(-1)?.mark ?? null, turn: knock?.turn ?? null, pull: knock?.pull ?? null };
    });
  });
}

/** An answer to one shot, taking the place of any answer already given to it. */
export function answer(marks: readonly Marked[], takes: readonly Take[], shot: Pick<Shot, "take" | "t">, mark: Mark | null): Marked[] {
  const take = takes[shot.take];
  const rest = marks.filter((m) => { const p = take.clips.find((x) => x.clip === m.clip); return !p || Math.abs(onTake(p, m.t) - shot.t) > NEAR_S; });
  const p = take.clips[0];
  return mark ? [...rest, { clip: p.clip, t: onClip(p, shot.t), mark }] : rest;
}

export type ByHand = { clip: number; with: number; shift: number };
export type Added = { clip: number; t: number };
/** One more added by hand. Placed where there is one already, it takes that one's place, so a ball is never counted twice. */
export function addOne(added: readonly Added[], takes: readonly Take[], one: Added): Added[] {
  const at = (x: Added) => takes.flatMap((t, take) => t.clips.filter((p) => p.clip === x.clip).map((p) => ({ take, t: onTake(p, x.t) })))[0];
  const here = at(one);
  return [...added.filter((x) => { const there = at(x); return !there || !here || there.take !== here.take || Math.abs(there.t - here.t) > NEAR_S; }), one];
}
/** What the player has said about their clips. `tapped` = the balls they marked themselves while the video played. */
export type Said = { marks: Marked[]; added: Added[]; byHand: ByHand[]; tapped: Added[] };
export const NOTHING: Said = { marks: [], added: [], byHand: [], tapped: [] };

/** The clips a player has marked themselves while they played. */
export const ownOf = ({ tapped }: Pick<Said, "tapped">): number[] => [...new Set(tapped.map((x) => x.clip))];
export const isOwn = (take: Take, own: readonly number[]) => take.clips.some((p) => own.includes(p.clip));

/** Whoever marks a ball while watching taps once it has landed, so the hit is put this long before the tap, s: the ball's
 *  flight, and the thumb, which is later still in a video that is played faster. */
const FLIGHT_S = 1.1;
const THUMB_S = 0.4;
export const hitBeforeTap = (tap: number, speed: number) => Math.max(0, tap - FLIGHT_S - THUMB_S * speed);
/** Watched again, a ball is tapped at about the same place, s. How near depends on the thumb, so on the speed. */
export const nearly = (speed: number) => 0.5 + 0.5 * speed;
/** A ball marked at the stops has its own time, so a tap can come this long after the hit, s, and still be about it: a
 *  lob hangs, and a golf ball flies for longer than anything else. */
const FLIES_S: Record<Sport, number> = { squash: 2.6, tennis: 2.6, golf: 8, other: 2.6 };
/** Changing your mind is quick, and so is a thumb that bounces, s by the clock. */
const MIND_S = 0.7;
const BOUNCE_S = 0.35;
/** Where balls come one after another in a video played fast, the next one can land nearly as soon as that. So it has to
 *  be quick for this practice too: well inside the usual time between two. */
const mindFor = (taps: readonly Shot[], speed: number) => Math.min(MIND_S, 0.5 * betweenBalls(taps, speed));
/** The usual time between two balls as they're being watched, s by the clock. Endless until there are enough to say. */
const betweenBalls = (balls: readonly Shot[], speed: number) => (balls.length < 4 ? Infinity : middle(balls.slice(1).map((s, i) => s.t - balls[i].t)) / speed);
/** Balls so close together at this speed that a changed answer and the next ball can't be told apart. */
export const tooFast = (balls: readonly Shot[], speed: number) => betweenBalls(balls, speed) < 1.2;

/** A tap on In or Out while the video plays. */
export type Tap = {
  clip: number;
  /** Where the video was, on its own clock, and how fast it was playing. */
  at: number;
  speed: number;
  /** They've gone back over a part they had watched, or stopped on it. */
  over: boolean;
  /** The first tap on the ball before it: where the video was, and how long ago by the clock on the wall. */
  before: { at: number; ago: number; /** The ball it was about, on the take's clock. */ ball: number } | null;
};
const marked = (s: Shot) => s.mark === "in" || s.mark === "out";

/** The ball already marked that a tap is about, or undefined when it's the next one. */
export function aboutBall(shots: readonly Shot[], takes: readonly Take[], sport: Sport, { clip, at, speed, over, before }: Tap, mark: "in" | "out" | null = null): Shot | undefined {
  const i = takes.findIndex((x) => x.clips.some((p) => p.clip === clip));
  const place = takes[i].clips.find((p) => p.clip === clip)!;
  const done = shots.filter((s) => s.take === i && marked(s));
  const prev = before && done.find((s) => Math.abs(s.t - before.ball) <= NEAR_S);
  // In the same place, that is: dragged somewhere else, the next tap is about what's there.
  if (prev && Math.abs(at - before.at) < before.ago * speed + 0.5 && before.ago < (mark && prev.mark !== mark ? mindFor(done.filter((s) => s.tapped), speed) : BOUNCE_S)) return prev;
  const [tap, hit] = [onTake(place, at), onTake(place, hitBeforeTap(at, speed))];
  const nearest = (all: readonly Shot[]) => [...all].sort((a, b) => Math.abs(a.t - hit) - Math.abs(b.t - hit))[0] as Shot | undefined;
  const same = over ? nearest(done.filter((s) => s.tapped && Math.abs(s.t - hit) < nearly(speed))) : undefined;
  if (same) return same;
  const flown = nearest(done.filter((s) => s.t < tap - 0.2 && tap - s.t <= FLIES_S[sport] + THUMB_S * speed));
  // One that has had its tap already, and the video has moved on since: this is another ball, that nobody heard.
  return !flown || flown.tapped || (flown === prev && at > before!.at + nearly(speed)) ? undefined : flown;
}

/** A ball marked while the video plays. One that was marked already changes its answer, and isn't counted twice. */
export function markPlaying(said: Said, takes: readonly Take[], shots: readonly Shot[], sport: Sport, tap: Tap, mark: "in" | "out"): { said: Said; /** The ball it was about, on the take's clock. */ ball: number } {
  const take = takes.findIndex((x) => x.clips.some((p) => p.clip === tap.clip));
  const known = aboutBall(shots, takes, sport, tap, mark);
  if (known) return { said: { ...said, marks: answer(said.marks, takes, known, mark) }, ball: known.t };
  const one = { clip: tap.clip, t: hitBeforeTap(tap.at, tap.speed) };
  const t = onTake(takes[take].clips.find((p) => p.clip === tap.clip)!, one.t);
  return { said: { ...said, tapped: addOne(said.tapped, takes, one), marks: answer(said.marks, takes, { take, t }, mark) }, ball: t };
}
/** One taken back. With no tapped ones left, the clip goes back to the hits that were heard. */
export function takeBack(said: Said, takes: readonly Take[], shot: Shot): Said {
  const { clips } = takes[shot.take];
  const others = (list: readonly Added[]) => list.filter((a) => { const p = clips.find((x) => x.clip === a.clip); return !p || Math.abs(onTake(p, a.t) - shot.t) > NEAR_S; });
  return { ...said, tapped: others(said.tapped), added: others(said.added), marks: answer(said.marks, takes, shot, null) };
}

/** A clip taken away: answers kept on its clock move to another phone that saw the same ball, and the rest are renumbered. */
export function without({ marks, added, byHand, tapped }: Said, takes: readonly Take[], clip: number): Said {
  const take = takes.find((t) => t.clips.some((p) => p.clip === clip));
  const [gone, next] = [take?.clips.find((p) => p.clip === clip), take?.clips.find((p) => p.clip !== clip)];
  const down = (c: number) => (c > clip ? c - 1 : c);
  const moved = <T extends Added>(list: readonly T[]) =>
    list.flatMap((x) => (x.clip !== clip ? [{ ...x, clip: down(x.clip) }] : gone && next ? [{ ...x, clip: down(next.clip), t: onClip(next, onTake(gone, x.t)) }].filter((y) => y.t >= 0) : []));
  return { marks: moved(marks), added: moved(added), byHand: byHand.filter((h) => h.clip !== clip && h.with !== clip).map((h) => ({ ...h, clip: down(h.clip), with: down(h.with) })), tapped: moved(tapped) };
}

/** Answers remembered in this browser by the clip's size in bytes, so choosing the same clips again brings them back. */
export type Kept = { size: number; marks: [number, Mark][]; added: number[]; /** Marked while it played. */ taps?: number[] }[];
const KEPT_CLIPS = 24;
export function keep(kept: Kept, sizes: readonly number[], { marks, added, tapped }: Said): Kept {
  const cs = (t: number) => Math.round(t * 1000) / 1000;
  const on = (list: readonly Added[], i: number) => list.flatMap((a) => (a.clip === i ? [cs(a.t)] : []));
  const now = sizes.map((size, i) => ({ size, marks: marks.flatMap((m): [number, Mark][] => (m.clip === i ? [[cs(m.t), m.mark]] : [])), added: on(added, i), ...(on(tapped, i).length ? { taps: on(tapped, i) } : {}) }));
  return [...kept.filter((k) => !sizes.includes(k.size)), ...now.filter((k) => k.marks.length || k.added.length || k.taps)].slice(-KEPT_CLIPS);
}
/** What was said about a clip before, now that it is clip number `clip`. */
export function recall(kept: Kept, size: number, clip: number): Omit<Said, "byHand"> {
  const k = kept.find((x) => x.size === size);
  return { marks: (k?.marks ?? []).map(([t, mark]) => ({ clip, t, mark })), added: (k?.added ?? []).map((t) => ({ clip, t })), tapped: (k?.taps ?? []).map((t) => ({ clip, t })) };
}
export function parseKept(raw: string | null): Kept {
  try {
    const v: unknown = JSON.parse(raw ?? "[]");
    const t = (x: unknown) => typeof x === "number" && Number.isFinite(x);
    return (Array.isArray(v) ? v : []).flatMap((k) =>
      t(k?.size) && Array.isArray(k.marks) && Array.isArray(k.added)
        ? [{ size: k.size, marks: k.marks.filter((m: unknown) => Array.isArray(m) && t(m[0]) && ["in", "out", "not"].includes(m[1])), added: k.added.filter(t), ...(Array.isArray(k.taps) && k.taps.some(t) ? { taps: k.taps.filter(t) } : {}) }]
        : [],
    );
  } catch {
    return [];
  }
}

/** The count, as the counter writes one: a letter a ball, in the order they were hit, no more than `most`. */
export const lettersOf = (shots: readonly Shot[], most: number) => shots.flatMap((s) => (s.mark === "in" ? "i" : s.mark === "out" ? "o" : [])).slice(0, most).join("");

/** How likely a gap this big between two groups is by luck alone, two-sided (the Mann-Whitney rank test). */
export function luck(a: readonly number[], b: readonly number[]): number {
  const all = [...a.map((v) => ({ v, a: true })), ...b.map((v) => ({ v, a: false }))].sort((x, y) => x.v - y.v);
  const n = all.length;
  let [ranks, ties] = [0, 0];
  for (let i = 0; i < n; ) {
    let j = i;
    while (j < n && all[j].v === all[i].v) j += 1;
    for (let k = i; k < j; k += 1) if (all[k].a) ranks += (i + j + 1) / 2;
    ties += (j - i) ** 3 - (j - i);
    i = j;
  }
  const u = ranks - (a.length * (a.length + 1)) / 2;
  const spread = Math.sqrt(((a.length * b.length) / 12) * (n + 1 - ties / (n * (n - 1))));
  if (!spread) return 1;
  const z = Math.max(0, Math.abs(u - (a.length * b.length) / 2) - 0.5) / spread;
  // The normal curve's two tails (Abramowitz and Stegun 7.1.26).
  const k = 1 / (1 + (0.3275911 * z) / Math.SQRT2);
  return k * (0.254829592 + k * (-0.284496736 + k * (1.421413741 + k * (-1.453152027 + k * 1.061405429)))) * Math.exp((-z * z) / 2);
}
/** Each side needs this many before the two are compared at all. */
export const ENOUGH = 8;
export type Wrist = { unit: "turn" | "pull"; in: number; out: number; ins: number; outs: number; differs: boolean | null };
/** The wrist on the shots that went in, against the ones that didn't. Null when the watch wasn't on for enough. */
export function wristOf(shots: readonly Shot[]): Wrist | null {
  const unit = shots.some((s) => s.turn !== null) ? "turn" : "pull";
  const of = (mark: Mark) => shots.flatMap((s) => (s.mark === mark && s[unit] !== null ? [s[unit]] : []));
  const [ins, outs] = [of("in"), of("out")];
  if (!ins.length || !outs.length) return null;
  const enough = Math.min(ins.length, outs.length) >= ENOUGH;
  return { unit, in: middle(ins), out: middle(outs), ins: ins.length, outs: outs.length, differs: enough ? luck(ins, outs) < 0.05 : null };
}
