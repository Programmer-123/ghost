// What goes in a lesson report, worked out from what the coach already has: the counts, the body check, the frames
// they kept, and the few words they add. It says what moved. A swing number is only called a change when the body
// check calls it real, and nothing here says the swing is why the count moved. No React and no browser calls, so
// report.test.ts can run it.

import { lineUp, type Body } from "../swing/body";
import { FEWEST, NOT_ALIKE, compare, notAlike, show, wordFor, type Change } from "../swing/compare";
import { LM, metric, sidesOf, type MetricId } from "../swing/measure";
import { practiceNow } from "./practice";
import { practiceLine, stepAim } from "./practice-words";
import { LIMITS, PRACTICE_BALLS, ballsFor, between, clean, cleanLines, daysBetween, firstOf, lessonOn, nextRetest, stamp, theirNext, type Lesson, type Plan, type Side } from "./plan";
import type { Still, Slot } from "./stills";
import { capital, coachName, outcome } from "./words";

/** The parts a coach can leave out. The words they write, and what to practise, are always in it. */
export const PARTS = ["swing", "count", "drawing"] as const;
export type PartId = (typeof PARTS)[number];

/** A measured swing, and the frame it was read from. A made-up player has no frame. */
export type Swing = { body: Body; frame: Blob | null };
/** `tilt` = how far the scene is turned in the after video against the before, degrees (`../swing/tilt`), or null when that can't be told. */
export type Sources = { swings: Record<Side, Swing | null>; stills: Record<Slot, Still | null>; tilt: number | null };

/** How their swing can be shown: both, as lines or only as the pictures the coach framed, or the one there is. */
export type Shape = { kind: "both"; lines: boolean } | { kind: "one"; side: Side };
export function shapeOf({ swings, stills }: Sources, photos: boolean): Shape | null {
  const drawn = (["before", "after"] as const).filter((s) => swings[s]?.body.shown);
  if (drawn.length === 2) return { kind: "both", lines: true };
  if (photos && stills.before && stills.after) return { kind: "both", lines: false };
  return drawn.length ? { kind: "one", side: drawn[0] } : null;
}

/** Which parts there is something to show for. `photos` = with pictures of them, not only the lines of their body. */
export const has = (plan: Plan, src: Sources, photos: boolean): Record<PartId, boolean> => ({
  swing: Boolean(shapeOf(src, photos)),
  count: Boolean(firstOf(plan)),
  drawing: Boolean(photos && src.stills.reply?.marks.length),
});
/** Whether there is a picture of them that could go in it, so whether to ask. */
export const pictured = ({ swings, stills }: Sources) => Boolean(swings.before?.frame || swings.after?.frame || (stills.before && stills.after) || stills.reply?.marks.length);

// ---- the swing ----------------------------------------------------------------------------------------------------

/** A number that really moved, and how many swings each half of it was read on. */
export type Moved = Change & { read: [before: number, after: number] };
/** What moved for certain between the two videos, the biggest first. One video alone has nothing to compare with. */
export function measured({ swings, tilt }: Pick<Sources, "swings" | "tilt">): Moved[] {
  const [a, b] = [swings.before?.body, swings.after?.body];
  if (!a || !b) return [];
  const read = (body: Body, id: MetricId) => body.summary.find((s) => s.id === id)?.read ?? 0;
  return compare(a, b, tilt).filter((c) => c.real).map((c) => ({ ...c, read: [read(a, c.id), read(b, c.id)] }));
}
/** Why no number can go under two videos, for the coach. */
export function whyNone({ swings, tilt }: Pick<Sources, "swings" | "tilt">): string {
  const [a, b] = [swings.before?.body, swings.after?.body];
  const unlike = a && b && notAlike(a, b);
  if (unlike === "old") return "One of these videos was read by an older version of the page. Open it again on the body check to compare them.";
  if (unlike) return NOT_ALIKE[unlike];
  const all = a && b ? compare(a, b, tilt) : [];
  if (!all.length) return "No number could be read in both videos.";
  if (all.every((c) => c.why === "few")) return `Too few swings to say what changed. It takes ${FEWEST} that can be read in each video.`;
  return "Nothing at the hit moved by enough to be sure of.";
}

/** A number in words anyone reads: 0.75 s and not 750 ms. */
export function plain(id: MetricId, v: number): { n: string; unit: string } {
  const { unit } = metric(id);
  if (unit === "ms") return { n: (v / 1000).toFixed(2), unit: "s" };
  if (unit === "leg") return { n: `${Math.round(Math.abs(v) * 100)}%`, unit: v < 0 ? "of a leg behind" : "of a leg ahead" };
  return { n: show(id, v), unit: "" };
}
export const plainly = (id: MetricId, v: number) => Object.values(plain(id, v)).filter(Boolean).join(" ");
/** What the change is, in a line. */
export const changeWords = (c: Change) => `${metric(c.id).name} at the hit. ${capital(wordFor(c))}.`;

const swingsSaid = (n: number) => `${n} ${n === 1 ? "swing" : "swings"}`;
/** Said when the phone's own tip was taken off a number, since it then isn't quite the angle in the picture. */
const tipped = (c: Change) => {
  const by = Math.round(Math.abs(c.tilt ?? 0));
  return by ? ` The phone was tipped ${by}° between the two videos, and that has been taken off.` : "";
};
/** What a change rests on, and what it doesn't say. Read by the player, and by a parent. */
export const basis = (c: Moved, beside: boolean) =>
  `Your typical swing, from ${swingsSaid(c.read[0])} before and ${c.read[1]} after. It's only called a change because it's bigger than the difference between one of your swings and the next.${tipped(c)}${beside ? " It doesn't prove this is why the count moved." : ""}`;
/** Under one swing. It has no numbers: one camera can't give a joint's true angle, only one to compare with the next
 *  video from the same spot. */
export const startBasis = (read: number) => `Your typical swing, from ${swingsSaid(read)}. We'll film from the same spot next time to see what has moved.`;
/** On every page that has lines or numbers from a video. */
export const SWING_TAGS = "measured from video · new, being tested";

// ---- the coach's words --------------------------------------------------------------------------------------------

/** Ways to start a line of the note, so a coach has less to type. */
export const LEADS = ["Went well", "Watch for", "Next time we'll"] as const;
/** The note as it is laid out: each line, with the start of it on its own where it is one of ours. */
export const noteLines = (note: string) =>
  note.split("\n").flatMap((l) => {
    const lead = LEADS.find((x) => l.toLowerCase().startsWith(`${x.toLowerCase()}:`));
    const text = capital((lead ? l.slice(lead.length + 1) : l).trim());
    return text ? [{ lead: lead ?? null, text }] : [];
  });

/** Today's lesson as it stands: what is already written, or a new one that starts from the player's drill. */
export const lessonFor = (p: Plan, now: number): Lesson => lessonOn(p, now) ?? { at: stamp(now), note: "", next: p.drill, when: "" };
/** What a coach typed, as it is kept. A line they started and left empty goes. */
export const tidy = (l: Lesson): Lesson => ({
  at: l.at,
  note: noteLines(cleanLines(l.note, LIMITS.note)).map((n) => (n.lead ? `${n.lead}: ${n.text}` : n.text)).join("\n").slice(0, LIMITS.note),
  next: clean(l.next, LIMITS.drill),
  when: clean(l.when, LIMITS.when),
});
/** Worth keeping: more than the drill that was already there. */
export const written = (drill: string, l: Lesson) => Boolean(l.note || l.when || (l.next && l.next !== drill));

/** The player's name, somewhere in what the coach typed: any word of it, however it is punctuated. */
export function names(plan: Plan, l: Lesson): boolean {
  const words = (s: string) => s.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "").split(/[^\p{L}\p{N}]+/u).filter((w) => w.length > 1);
  const said = new Set([l.note, l.next, l.when, plan.cue, ...(plan.aim.on === "words" ? [plan.aim.shot, plan.aim.target] : [])].flatMap(words));
  return words(plan.player).some((w) => said.has(w));
}

/** "Wednesday 6 January, 6 pm" from the date picker's answer. Anything else is shown as it was typed. */
export function whenWords(when: string): string {
  if (!/^\d{4}-\d\d-\d\dT\d\d:\d\d$/.test(when) || Number.isNaN(Date.parse(when))) return when;
  const d = new Date(when);
  const [h, m] = [d.getHours(), d.getMinutes()];
  return `${d.toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long" }).replace(",", "")}, ${h % 12 || 12}${m ? `.${String(m).padStart(2, "0")}` : ""} ${h < 12 ? "am" : "pm"}`;
}
/** The same time a number of days on, as the date picker writes it. */
export function pickerAt(at: number, days: number, hour?: number): string {
  const d = new Date(at);
  d.setDate(d.getDate() + days);
  if (hour !== undefined) d.setHours(hour, 0, 0, 0);
  const two = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}T${two(d.getHours())}:${two(d.getMinutes())}`;
}

/** The plan as it was on the day of the lesson, with the homework set in it: what the report and its link are about. */
export const asOf = (p: Plan, l: Lesson): Plan => ({ ...p, drill: l.next || p.drill, counts: p.counts.filter((c) => daysBetween(l.at, c.at) <= 0) });

/** What to count until next time, or null when there is nothing for them to count yet. */
export function askCount(p: Plan, l: Lesson): { button: string; line: string } | null {
  const next = theirNext(p, l.at);
  if (!next) return null;
  const n = ballsFor(next);
  const changing = next === "practice" ? practiceLine(p) : null;
  if (changing) return { button: `Count ${n} balls`, line: changing };
  const often = next === "practice" ? `${PRACTICE_BALLS} balls, twice a week,` : `${n} balls`;
  return { button: `Count ${n} balls`, line: `${l.next ? "Then count" : "Count"} ${often} and send ${coachName(p)} the number.` };
}
/** What they aim at until next time. Practice that changes with their counts can have an easier or a harder target. */
export function aimFor(p: Plan, l: Lesson): Plan["aim"] {
  const now = theirNext(p, l.at) === "practice" ? practiceNow(p) : null;
  return now ? stepAim(p, now.step) : p.aim;
}
/** "3 practice counts in between.", or nothing. */
export function betweenWords(p: Plan): string {
  const n = between(p).length;
  return n ? `${n === 1 ? "1 practice count" : `${n} practice counts`} in between.` : "";
}
/** When they count again: a day that is still to come, or now. */
export function dueWords(p: Plan, at: number): string | null {
  const due = nextRetest(p);
  if (due === null) return null;
  return daysBetween(at, due) <= 0 ? "Now" : `Around ${new Date(due).toLocaleDateString("en-GB", { day: "numeric", month: "long" })}`;
}
/** The count hasn't clearly gone up, so the player needs the coach's own word on it. */
export const flat = (p: Plan) => {
  const means = outcome(p)?.means;
  return means !== undefined && means !== "up";
};

export const lessonDay = (at: number) => new Date(at).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
/** The file's name, which is the first thing the player sees of it in a chat. */
export const fileName = (p: Plan, at: number) => `${p.player ? `${p.player} - lesson` : "Lesson"} ${lessonDay(at)}`.replace(/[\\/:*?"<>|\s]+/g, " ");

// ---- the drawing --------------------------------------------------------------------------------------------------

export type Dot = { x: number; y: number; v: number };
/** A body at the hit, facing the way it was filmed: hips in the middle, a torso to a unit, up as up. */
export type Figure = { pts: Dot[]; forward: -1 | 0 | 1 };
export function figureOf(b: Body, tilt = 0): Figure | null {
  // lineUp turns everyone to the right. With 1 it only moves and scales them, and takes off the phone's tip.
  return b.shown ? { pts: lineUp(b.shown.points, b.aspect, 1, tilt), forward: b.shown.forward } : null;
}
/** Less sure than this and a point isn't drawn, as on the body check. */
export const SEEN_ENOUGH = 0.3;

/** Whether the swing that is drawn is close enough to the number under it for the two to be shown together. */
export function typical(b: Body, id: MetricId): boolean {
  const middle = b.summary.find((s) => s.id === id)?.middle;
  const drawn = b.swings.find((s) => s.t === b.shown?.t)?.values[id];
  return middle != null && drawn !== undefined && Math.abs(drawn - middle) <= metric(id).floor / 2;
}

/** The angle a number is, as lines on a body: `at` the joint, from the dashed line `from` to the limb `to`. `tilt` = degrees
 *  clockwise the picture under the body is still turned, so that upright is upright in the hall and not in the picture. */
export type Angle = { at: Dot; from: Dot; to: Dot };
export function angleOf(id: MetricId, { pts, forward }: Figure, hand: Plan["hand"], tilt = 0): Angle | null {
  const s = sidesOf(hand, pts, forward);
  const mid = (a: number, b: number): Dot => ({ x: (pts[a].x + pts[b].x) / 2, y: (pts[a].y + pts[b].y) / 2, v: Math.min(pts[a].v, pts[b].v) });
  const sure = (a: Angle) => ([a.at, a.from, a.to].every((d) => d.v >= SEEN_ENOUGH) ? a : null);
  if (id === "knee") {
    // How far the shin turns from the line of the thigh carried on.
    const [hip, knee] = [pts[s.frontHip], pts[s.frontKnee]];
    return sure({ at: knee, from: { x: 2 * knee.x - hip.x, y: 2 * knee.y - hip.y, v: hip.v }, to: pts[s.frontAnkle] });
  }
  if (id === "armAway") return sure({ at: pts[s.shoulder], from: pts[s.hip], to: pts[s.elbow] });
  if (id === "bodyLean") {
    const hips = mid(LM.lHip, LM.rHip), turn = (tilt * Math.PI) / 180;
    return sure({ at: hips, from: { ...hips, x: hips.x + Math.sin(turn), y: hips.y + Math.cos(turn) }, to: mid(LM.lShoulder, LM.rShoulder) });
  }
  return null; // a distance or a time, not an angle
}
