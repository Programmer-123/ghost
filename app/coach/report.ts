// What goes in a lesson report, worked out from what the coach already has: the counts, the body check, the frames
// they kept, and the few words they add. It says what moved. A swing number is only called a change when the body
// check calls it real, and nothing here says the swing is why the count moved. No React and no browser calls, so
// report.test.ts can run it.

import { lineUp, shownOf, type Body } from "../swing/body";
import { compare, show, wordFor, type Change } from "../swing/compare";
import { LM, metric, sidesOf, type MetricId } from "../swing/measure";
import { LIMITS, clean, firstOf, lessonOn, practiceOf, stamp, type Lesson, type Plan, type Side } from "./plan";
import type { Still, Slot } from "./stills";
import { outcome, shotWords } from "./words";

/** The parts a coach can leave out. The words they write are always in it. */
export const PARTS = ["swing", "count", "changed", "drawing", "practise"] as const;
export type PartId = (typeof PARTS)[number];
export const PART_WORDS: Record<PartId, string> = { swing: "The swing, before and after", count: "The count", changed: "Their body at the hit, in numbers", drawing: "Your drawing on their video", practise: "What to practise" };

/** A measured swing, and the frame it was read from. A made-up player has no frame. */
export type Swing = { body: Body; frame: Blob | null };
export type Sources = { swings: Record<Side, Swing | null>; stills: Record<Slot, Still | null> };

/** Which parts there is something to show for. */
export function has(plan: Plan, { swings, stills }: Sources): Record<PartId, boolean> {
  const drawn = (s: Side) => Boolean(swings[s]?.body.shown);
  return {
    swing: (drawn("before") && drawn("after")) || Boolean(stills.before && stills.after),
    count: Boolean(firstOf(plan)),
    changed: Boolean(measured(swings)),
    drawing: Boolean(stills.reply?.marks.length),
    practise: true,
  };
}

export type Measured =
  /** Both videos read: what moved, the real changes first. */
  | { kind: "both"; real: Change[]; all: Change[]; of: [before: number, after: number] }
  /** Only one: where they are starting from. */
  | { kind: "one"; rows: { id: MetricId; middle: number; spread: number | null }[]; of: number };

export function measured(swings: Sources["swings"]): Measured | null {
  const [a, b] = [swings.before?.body, swings.after?.body];
  if (a && b) {
    const all = compare(a.summary, b.summary);
    return all.length ? { kind: "both", real: all.filter((c) => c.real), all, of: [a.swings.length, b.swings.length] } : null;
  }
  const one = a ?? b;
  const rows = one ? shownOf(one).map((s) => ({ id: s.id, middle: s.middle!, spread: s.read > 1 ? s.spread : null })) : [];
  return one && rows.length ? { kind: "one", rows, of: one.swings.length } : null;
}

const swingsSaid = (n: number) => `${n} ${n === 1 ? "swing" : "swings"}`;
/** What a change in the swing rests on, and what it doesn't say. Read by the player. */
export function basis(m: Measured, counted: boolean): string {
  if (m.kind === "one") return `The middle of ${swingsSaid(m.of)}, read from the video. Next time we film, we'll see what has moved.`;
  const from = `The middle of ${swingsSaid(m.of[0])} before and ${m.of[1]} after.`;
  if (!m.real.length) return from;
  return `${from} Only called a change because it's bigger than your swings normally vary.${counted ? " It doesn't prove that's why the count moved." : ""}`;
}
/** Under the numbers, wherever they go. */
export const SWING_TAGS = ["measured from video", "new · being tested"] as const;

export type Row = { id: MetricId; name: string; before: string; after: string; word: string };
/** The changes to show big: the real ones only, and never more than three. */
export const rows = (m: Measured): Row[] => (m.kind === "both" ? m.real.slice(0, 3).map((c) => ({ id: c.id, name: metric(c.id).name, before: show(c.id, c.before), after: show(c.id, c.after), word: wordFor(c) })) : []);

// ---- the coach's words --------------------------------------------------------------------------------------------

/** Today's lesson as it stands: what is already written, or a new one that starts from the player's drill. */
export const lessonFor = (p: Plan, now: number): Lesson => lessonOn(p, now) ?? { at: stamp(now), note: "", next: p.drill, when: "" };
/** What a coach typed, as it is kept. A new one says nothing until they have written something. */
export const tidy = (l: Lesson): Lesson => ({ at: l.at, note: clean(l.note, LIMITS.note), next: clean(l.next, LIMITS.drill), when: clean(l.when, LIMITS.when) });
/** Worth keeping: more than the drill that was already there. */
export const written = (p: Plan, l: Lesson) => Boolean(l.note || l.when || l.next !== p.drill);

/** Something to start the note from: only what was counted, for the coach to make their own. */
export function starter(p: Plan): string {
  const o = outcome(p);
  const first = firstOf(p);
  const name = p.player ? `${p.player}, ` : "";
  if (o) {
    const n = practiceOf(p).length;
    return `${name}${p.player ? "you" : "You"} started at ${o.before.hit} of ${o.before.of} on your ${shotWords(p)}. This time you got ${o.after.hit}${o.after.of === o.before.of ? "" : ` of ${o.after.of}`}.${n ? ` You sent me ${n === 1 ? "one practice count" : `${n} practice counts`} in between.` : ""}`;
  }
  return first ? `${name}${p.player ? "your" : "Your"} first count was ${first.hit} of ${first.of}. That's the number to move.` : "";
}

export const lessonDay = (at: number) => new Date(at).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
/** The file's name, which is the first thing the player sees of it in a chat. */
export const fileName = (p: Plan, at: number) => `${p.player ? `${p.player} - lesson` : "Lesson"} ${lessonDay(at)}`.replace(/[\\/:*?"<>|\s]+/g, " ");

// ---- the drawing --------------------------------------------------------------------------------------------------

export type Dot = { x: number; y: number; v: number };
/** Two bodies at the hit: hips together, the same size, both facing right. */
export const lined = (b: Body): Dot[] | null => (b.shown ? lineUp(b.shown.points, b.aspect, b.shown.forward) : null);
/** Less sure than this and a point isn't drawn, as on the body check. */
export const SEEN_ENOUGH = 0.3;

/** The angle a number is, as lines on a lined-up body: `at` the joint, from the dashed line `from` to the limb `to`. */
export type Angle = { at: Dot; from: Dot; to: Dot };
export function angleOf(id: MetricId, pts: readonly Dot[], hand: Plan["hand"]): Angle | null {
  const s = sidesOf(hand, pts, 1);
  const mid = (a: number, b: number): Dot => ({ x: (pts[a].x + pts[b].x) / 2, y: (pts[a].y + pts[b].y) / 2, v: Math.min(pts[a].v, pts[b].v) });
  const sure = (a: Angle) => ([a.at, a.from, a.to].every((d) => d.v >= SEEN_ENOUGH) ? a : null);
  if (id === "knee") {
    // How far the shin turns from the line of the thigh carried on.
    const [hip, knee] = [pts[s.frontHip], pts[s.frontKnee]];
    return sure({ at: knee, from: { x: 2 * knee.x - hip.x, y: 2 * knee.y - hip.y, v: hip.v }, to: pts[s.frontAnkle] });
  }
  if (id === "armAway") return sure({ at: pts[s.shoulder], from: pts[s.hip], to: pts[s.elbow] });
  if (id === "lean") {
    const hips = mid(LM.lHip, LM.rHip);
    return sure({ at: hips, from: { ...hips, y: hips.y + 1 }, to: mid(LM.lShoulder, LM.rShoulder) });
  }
  return null; // a distance or a time, not an angle
}
