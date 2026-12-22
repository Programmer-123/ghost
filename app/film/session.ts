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

type Look = { takes: readonly Take[]; clips: readonly Clip[]; finding: Finding; marks: readonly Marked[]; added: readonly Added[]; worn: readonly OnWrist[]; own?: readonly number[] };
/** Every shot, in order. With a watch on, the shots are the ones the wrist felt: whoever else is on court is left out.
 *  In a take the player marked while watching it, the shots are the ones they answered, and what was heard isn't asked about. */
export function shotsOf({ takes, clips, finding, marks, added, worn, own = [] }: Look): Shot[] {
  const heard = clips.map((c) => c.heard ?? { impacts: [], rise: new Float32Array(0), start: 0, seconds: c.seconds });
  return takes.flatMap((take, i) => {
    const place = (clip: number) => take.clips.find((p) => p.clip === clip);
    const onIt = (list: readonly { clip: number; t: number }[]) => list.flatMap((x) => { const p = place(x.clip); return p ? [onTake(p, x.t)] : []; });
    const moments = momentsOf(take, heard);
    const wrist = worn.filter((w) => w.take === i);
    const felt = wrist.flatMap(({ watch, at }) => watch.knocks.filter((k) => k.pull >= SWUNG_G).map((k) => ((k.at - watch.from) / 1000) * at.rate + at.shift));
    const found = wrist.length ? felt.flatMap((t) => { const near = moments.filter((m) => Math.abs(m.t - t) <= KNOCK_S).sort((a, b) => Math.abs(a.t - t) - Math.abs(b.t - t))[0]; return near ? [near.t] : []; }) : shotsIn(moments, finding).map((m) => m.t);
    const byThem = onIt(added);
    const answers = marks.flatMap((m) => { const p = place(m.clip); return p ? [{ t: onTake(p, m.t), mark: m.mark }] : []; });
    const asked = isOwn(take, own) ? found.filter((t) => answers.some((a) => a.mark !== "not" && Math.abs(a.t - t) <= NEAR_S)) : found;
    const times = [...asked.filter((t) => byThem.every((o) => Math.abs(o - t) > NEAR_S)).map((t) => ({ t, byHand: false })), ...byThem.map((t) => ({ t, byHand: true }))].sort((a, b) => a.t - b.t);
    return times.map(({ t, byHand }) => {
      const knock = knockAt(worn, i, t);
      return { take: i, t, byHand, mark: answers.filter((a) => Math.abs(a.t - t) <= NEAR_S).at(-1)?.mark ?? null, turn: knock?.turn ?? null, pull: knock?.pull ?? null };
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
/** What the player has said about their clips. `own` = the clips they marked themselves while the video played. */
export type Said = { marks: Marked[]; added: Added[]; byHand: ByHand[]; own: number[] };
export const NOTHING: Said = { marks: [], added: [], byHand: [], own: [] };

export const isOwn = (take: Take, own: readonly number[]) => take.clips.some((p) => own.includes(p.clip));
/** Whoever marks a ball while watching taps once it has landed, so the hit is put this long before the tap, s: the ball's
 *  flight, and the thumb, which is later still in a video that is played faster. */
const FLIGHT_S = 1.1;
const THUMB_S = 0.4;
export const hitBeforeTap = (tap: number, speed: number) => Math.max(0, tap - FLIGHT_S - THUMB_S * speed);
/** A tap this close to a ball already marked is that ball watched again, s. No two shots of one player are this close. */
const AGAIN_S = 0.75;
/** The ball already marked that a tap now would be about. */
export const passing = (shots: readonly Shot[], take: number, t: number): Shot | undefined =>
  shots.filter((s) => s.take === take && (s.mark === "in" || s.mark === "out") && Math.abs(s.t - t) < AGAIN_S).sort((a, b) => Math.abs(a.t - t) - Math.abs(b.t - t))[0];

/** A ball marked while the video plays. Watched again, it changes its answer and isn't counted twice. */
export function markPlaying(said: Said, takes: readonly Take[], shots: readonly Shot[], { clip, t }: Added, mark: "in" | "out"): Said {
  const take = takes.findIndex((x) => x.clips.some((p) => p.clip === clip));
  const at = onTake(takes[take].clips.find((p) => p.clip === clip)!, t);
  const own = [...new Set([...said.own, ...takes[take].clips.map((p) => p.clip)])];
  const again = passing(shots, take, at);
  if (again) return { ...said, own, marks: answer(said.marks, takes, again, mark) };
  return { ...said, own, added: addOne(said.added, takes, { clip, t }), marks: answer(said.marks, takes, { take, t: at }, mark) };
}
/** One taken back. With none left, the clip goes back to the hits that were heard. */
export function takeBack(said: Said, takes: readonly Take[], shots: readonly Shot[], shot: Shot): Said {
  const { clips } = takes[shot.take];
  const added = said.added.filter((a) => { const p = clips.find((x) => x.clip === a.clip); return !p || Math.abs(onTake(p, a.t) - shot.t) > NEAR_S; });
  const last = !shots.some((s) => s.t !== shot.t && s.take === shot.take && (s.mark === "in" || s.mark === "out"));
  return { ...said, added, marks: answer(said.marks, takes, shot, null), own: last ? said.own.filter((c) => !clips.some((p) => p.clip === c)) : said.own };
}

/** A clip taken away: answers kept on its clock move to another phone that saw the same ball, and the rest are renumbered. */
export function without({ marks, added, byHand, own }: Said, takes: readonly Take[], clip: number): Said {
  const take = takes.find((t) => t.clips.some((p) => p.clip === clip));
  const [gone, next] = [take?.clips.find((p) => p.clip === clip), take?.clips.find((p) => p.clip !== clip)];
  const down = (c: number) => (c > clip ? c - 1 : c);
  const moved = <T extends Added>(list: readonly T[]) =>
    list.flatMap((x) => (x.clip !== clip ? [{ ...x, clip: down(x.clip) }] : gone && next ? [{ ...x, clip: down(next.clip), t: onClip(next, onTake(gone, x.t)) }].filter((y) => y.t >= 0) : []));
  return { marks: moved(marks), added: moved(added), byHand: byHand.filter((h) => h.clip !== clip && h.with !== clip).map((h) => ({ ...h, clip: down(h.clip), with: down(h.with) })), own: own.filter((c) => c !== clip).map(down) };
}

/** Answers remembered in this browser by the clip's size in bytes, so choosing the same clips again brings them back. */
export type Kept = { size: number; marks: [number, Mark][]; added: number[]; /** Marked while it played. */ own?: true }[];
const KEPT_CLIPS = 24;
export function keep(kept: Kept, sizes: readonly number[], { marks, added, own }: Said): Kept {
  const cs = (t: number) => Math.round(t * 1000) / 1000;
  const now = sizes.map((size, i) => ({ size, marks: marks.flatMap((m): [number, Mark][] => (m.clip === i ? [[cs(m.t), m.mark]] : [])), added: added.flatMap((a) => (a.clip === i ? [cs(a.t)] : [])), ...(own.includes(i) ? { own: true as const } : {}) }));
  return [...kept.filter((k) => !sizes.includes(k.size)), ...now.filter((k) => k.marks.length || k.added.length || k.own)].slice(-KEPT_CLIPS);
}
/** What was said about a clip before, now that it is clip number `clip`. */
export function recall(kept: Kept, size: number, clip: number): Omit<Said, "byHand"> {
  const k = kept.find((x) => x.size === size);
  return { marks: (k?.marks ?? []).map(([t, mark]) => ({ clip, t, mark })), added: (k?.added ?? []).map((t) => ({ clip, t })), own: k?.own ? [clip] : [] };
}
export function parseKept(raw: string | null): Kept {
  try {
    const v: unknown = JSON.parse(raw ?? "[]");
    const t = (x: unknown) => typeof x === "number" && Number.isFinite(x);
    return (Array.isArray(v) ? v : []).flatMap((k) =>
      t(k?.size) && Array.isArray(k.marks) && Array.isArray(k.added)
        ? [{ size: k.size, marks: k.marks.filter((m: unknown) => Array.isArray(m) && t(m[0]) && ["in", "out", "not"].includes(m[1])), added: k.added.filter(t), ...(k.own === true ? { own: true as const } : {}) }]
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
