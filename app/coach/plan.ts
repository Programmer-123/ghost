// A coach's plan for one player: one shot, one target, one fix, and every count tapped in so far. All the coach
// page's logic that isn't a picture: what state a player is in, whether the number moved, the links that carry a
// plan between two phones, and what this browser remembers. No React, so plan.test.ts can run it.
//
// There is no server. A plan lives in the coach's browser and inside the links they send, so a link is a full copy:
// opening the latest one on any phone brings the player back. The part after "#" is never sent to the web server.
// Every count is COUNTED BY HAND by whoever is tapping. Ghost measures nothing here.

import type { PageId } from "../front/pages";
import { fisher } from "../ghost/target/tally";
import { EMPTY, FLOOR, SHOT_IDS, onFloor, type Floor, type ShotId, type Target } from "../ghost/target/target";
import { withShot } from "../ghost/target/shots";
import { bookFrom, packed, phoneFrom, unpacked, type Details } from "./details";
import { FIX_IDS, fixOf, type FixId } from "./fixes";
import { STEPS, asksCoach, type Practice, type Step } from "./practice";

export const PLANS_KEY = "ghost.coach.plans.v1";
/** Where the film counter keeps the balls marked in a video, so a page that closes loses nothing. */
export const FILM_KEY = "ghost.film.kept.v1";
/** How hard the film counter listened to each of those videos. */
export const EARS_KEY = "ghost.film.ears.v1";
export const DAY_MS = 86_400_000;
/** Balls in the first count and the re-test, and in a practice count. */
export const TEST_BALLS = 40;
export const PRACTICE_BALLS = 20;
/** A player who hasn't sent a count for this many days has gone quiet (they were asked for two a week). */
export const QUIET_DAYS = 8;
/** Weeks from the first count to the re-test. The second check, to see whether it stuck, comes as long again after it. */
export const GAPS = [1, 2, 4] as const;
export type Gap = (typeof GAPS)[number];
export const START_GAP: Gap = 2;
/** The re-test, then the check that it stuck. */
export const RETESTS = 2;

export const LIMITS = { name: 24, coach: 32, team: 32, shot: 40, aim: 90, cue: 120, drill: 220, step: 160, counts: 80, players: 1000, teams: 40, note: 420, when: 60, lessons: 60, sets: 60, gone: 500, out: 40, line: 40, was: 8 } as const;

export type Kind = "first" | "practice" | "retest";
export const KINDS: readonly Kind[] = ["first", "practice", "retest"];
/**
 * One finished count: when its last ball was tapped (ms since 1970), how many went in, out of how many. `other` marks
 * a count of the shot that isn't being coached, which is only there to compare with. `step` is how a practice count was
 * made when it wasn't at the coach's own target with the same ball each time (practice.ts).
 */
export type Count = { at: number; kind: Kind; hit: number; of: number; other?: true; step?: Step };
/** Which count: one player can only finish one of a kind in a minute. */
export type CountId = Pick<Count, "at" | "kind" | "other">;
export type Stroke = "forehand" | "backhand";
export type Hand = "right" | "left";

/** The box sizes a coach can pick, as a share of the shot's standard box each way. */
export const SIZES = { small: 0.7, standard: 1, big: 1.4 } as const;
export type Size = keyof typeof SIZES;
export const SIZE_IDS = ["small", "standard", "big"] as const satisfies readonly Size[];
/** A squash shot, and the size of the box on the floor its first bounce has to land in. */
export type CourtAim = { on: "court"; stroke: Stroke; shot: ShotId; size: Size };
export type WordsAim = { on: "words"; shot: string; target: string };

export type Plan = {
  id: string;
  /** When the coach set it, ms since 1970. */
  made: number;
  coach: string;
  player: string;
  hand: Hand;
  /** What is aimed at: a box on the squash court's floor, or, for any other sport, the coach's own words. */
  aim: CourtAim | WordsAim;
  /** The fix picked from the list, or none when the coach only wrote their own words. */
  fix: FixId | null;
  /** The coach's own words to the player. "" until the coach has seen the video, when they chose to wait for it. */
  cue: string;
  drill: string;
  gap: Gap;
  /** A shot the coach isn't teaching, counted at the first count and the re-tests to compare with. "" = don't. */
  other: string;
  counts: Count[];
  /** They film and count on their own, first time and re-test, and the coach answers from the video. */
  remote?: boolean;
  /** Set up for a whole team, with one fix for everyone or only a count, so their coach isn't waiting for a video. */
  noVideo?: boolean;
  /** A player set it for themselves, so nobody is waiting for a count or a video. */
  solo?: boolean;
  /** The coach has moved on to another fix, so nothing more is due on this one. */
  ended?: boolean;
  /** Their practice changes with their counts. Missing = 20 balls the same way each time, as on every older link. */
  practice?: Practice;
  /** Made-up player, for showing people the page. */
  sample?: boolean;
  /** The team they joined it from. */
  team?: TeamName;
  /** What the coach wrote in each lesson report. It stays with the coach: a link leaves it out. */
  lessons?: Lesson[];
  /** Counts the coach took out, the last one last, so a link that still has one can't bring it back. */
  out?: CountId[];
  /** The coach took their name off the result. Kept here so it stays off next time, and never put in a link. */
  nameOff?: boolean;
  /** What the coach says about themselves. It is on a plan that came in a link, or is about to go in one. The coach's
   *  own phone keeps it once, in the store, and never on a plan (`signed`). */
  by?: Details;
};
/** One lesson, in the coach's words: what they said (a line for each thing), what to practise until the next one, and
 *  when that is, as the phone's own date picker gives it ("2027-01-06T18:00"). */
export type Lesson = { at: number; note: string; next: string; when: string };
export type TeamName = { id: string; name: string };
/** What a captain sends a whole team: a plan with nobody's name on it yet, whose id is the team's. */
export type Team = Plan & { team: TeamName };

// ---- the counts ---------------------------------------------------------------------------------------------------

export const rate = (c: Pick<Count, "hit" | "of">) => Math.round((100 * c.hit) / Math.max(1, c.of));
const byTime = (a: Count, b: Count) => a.at - b.at;
const main = (p: Plan, k: Kind) => p.counts.filter((c) => c.kind === k && !c.other).sort(byTime);
export const firstOf = (p: Plan): Count | undefined => main(p, "first")[0];
export const retestsOf = (p: Plan) => main(p, "retest");
/** Practice between the first count and the newest re-test. What came after says nothing about how they got there. */
export const between = (p: Plan) => practiceOf(p).filter((c) => c.at >= (firstOf(p)?.at ?? Infinity) && c.at <= (retestOf(p)?.at ?? -Infinity));
/** The newest re-test. */
export const retestOf = (p: Plan) => retestsOf(p).at(-1);
export const practiceOf = (p: Plan) => main(p, "practice");
export const lastOf = (p: Plan) => p.counts.filter((c) => !c.other).sort(byTime).at(-1);
/** The first and newest counts of the shot that isn't coached, when both are there. */
export function otherOf(p: Plan): { before: Count; after: Count } | null {
  const o = p.counts.filter((c) => c.other).sort(byTime);
  const before = o.find((c) => c.kind === "first");
  const after = o.filter((c) => c.kind === "retest").at(-1);
  return before && after ? { before, after } : null;
}
/** When the next re-test is due, or null before the first count and once both are done. */
export function nextRetest(p: Plan): number | null {
  const f = firstOf(p);
  const n = retestsOf(p).length;
  return f && n < RETESTS && !p.ended ? f.at + (n + 1) * p.gap * 7 * DAY_MS : null;
}

/** A count can be finished early, and stopping while it looks good makes luck look like progress: with no real change,
 *  stopping at the best moment after 10 balls gives a false "up" 6 times in 100, after 30 about 3, at 40 fewer than 2. */
export const FEWEST = 30;
export type Verdict = "up" | "down" | "level" | "short";
/** Did the rate move by more than luck usually gives? A two-sided 5% test (Fisher's exact test), as on the target page. */
export function verdict(before: Count, after: Count): Verdict {
  if (Math.min(before.of, after.of) < FEWEST) return "short";
  if (fisher(after.hit, after.of, before.hit, before.of) >= 0.05) return "level";
  return after.hit / after.of > before.hit / before.of ? "up" : "down";
}

/** A finished set as a count: `marks` has a letter a ball, "i" for in. */
export const countOf = (marks: string, kind: Kind, other = false, step?: Step): Count => ({ at: clock(), kind, hit: marks.split("i").length - 1, of: marks.length, ...(other ? { other: true as const } : {}), ...(kind === "practice" && step !== undefined ? { step } : {}) });

export const same = (a: CountId, b: CountId) => a.at === b.at && a.kind === b.kind && !a.other === !b.other;
const without = (counts: readonly Count[], out: readonly CountId[] = []) => counts.filter((c) => !out.some((o) => same(o, c)));
/** A count added, or put back when it is already there (same time). */
export function addCount(p: Plan, c: Count): Plan {
  return withOut({ ...p, counts: fit([...without(p.counts, [c]), c].sort(byTime)) }, p.out?.filter((o) => !same(o, c)));
}
/** A count taken out: made by mistake, or not a fair one. The plan remembers which it was. */
export const dropCount = (p: Plan, c: CountId): Plan =>
  withOut({ ...p, counts: without(p.counts, [c]) }, [...(p.out ?? []), { at: c.at, kind: c.kind, ...(c.other ? { other: true as const } : {}) }]);
function withOut(p: Plan, out: readonly CountId[] = []): Plan {
  const next: Plan = { ...p, out: out.filter((o, i) => out.findIndex((q) => same(q, o)) === i).slice(-LIMITS.out) };
  if (!out.length) delete next.out;
  return next;
}
/** No more counts than a plan holds. The oldest practice goes first: a first count or a re-test is what the rest is
 *  measured against, so nothing that comes in later can push one out. */
function fit(counts: Count[]): Count[] {
  let over = counts.length - LIMITS.counts;
  return over <= 0 ? counts : counts.filter((c) => c.kind !== "practice" || over-- <= 0).slice(0, LIMITS.counts);
}

/** The same player's plan from another phone: this phone's plan with the counts and the lessons of both. A count this
 *  phone already has stays as it is, whatever the other one says it was, and one taken out here stays out. */
export function merge(mine: Plan, theirs: Plan): Plan {
  const both = without(theirs.counts, [...mine.counts, ...(mine.out ?? [])]).reduce(addCount, mine);
  return [...(theirs.lessons ?? []), ...(mine.lessons ?? [])].reduce(putLesson, both);
}

/** A link from before the coach had answered: they had no coach then, or no cue yet. */
const unanswered = (link: Plan, kept: Plan) => (link.solo === kept.solo ? !link.cue && kept.cue !== "" : link.solo === true);

/** A player's own copy when a newer link is opened: the coach's latest words, with this phone's counts, less any the
 *  coach has taken out. The step the coach set last stays, and so do their answer and their details, so going back to
 *  an older link undoes none of them. The first link is the one a player is told to keep, and it was sent before there
 *  was a cue. */
export function refresh(kept: Plan, link: Plan): Plan {
  const older = kept.practice && link.practice && kept.practice.at > link.practice.at;
  const from = kept.by && !link.by ? { coach: kept.coach, by: kept.by } : {};
  const next = { ...(unanswered(link, kept) ? kept : link), ...from, ...(older ? { practice: kept.practice } : {}), counts: without(merge(kept, link).counts, link.out) };
  return withOut(next, [...(kept.out ?? []), ...(link.out ?? [])]);
}
/** The two say the same, whatever has been counted since. */
export const sameWords = (a: Plan, b: Plan) => encode({ ...a, counts: [] }) === encode({ ...b, counts: [] });

/** These say one thing between them, so they change together. */
const WORDS: readonly (keyof Plan)[] = ["fix", "cue", "drill"];
/** A plan saved from a form that was open for a while. `was` is what the form would have saved untouched, so only what was
 *  changed in it goes on top of the plan as it is by now, and words that came from another device meanwhile stay. */
export function applied<T extends Plan>(now: T, was: T, form: T): T {
  const changed = (k: keyof T) => JSON.stringify(form[k]) !== JSON.stringify(was[k]);
  const words = WORDS.some(changed);
  const next = { ...now };
  for (const k of new Set([...Object.keys(was), ...Object.keys(form)]) as Set<keyof T>) {
    if (!(WORDS as readonly (keyof T)[]).includes(k) ? !changed(k) : !words) continue;
    if (form[k] === undefined) delete next[k];
    else next[k] = form[k];
  }
  return next;
}

/** How many counts `next` has that `was` didn't. */
export const gained = (was: Plan, next: Plan) => without(next.counts, was.counts).length;

// ---- lessons ------------------------------------------------------------------------------------------------------

const sameDay = (at: number) => (l: Lesson) => daysBetween(l.at, at) === 0;
/** What was written for the lesson on this day, if anything was. */
export const lessonOn = (p: Plan, at: number) => p.lessons?.find(sameDay(at));
/** A lesson kept. A day has one, so the last thing written that day is what stands; one with nothing in it goes. */
export function putLesson(p: Plan, l: Lesson): Plan {
  const { lessons = [], ...rest } = p;
  if (lessons.some((o) => sameDay(l.at)(o) && o.at > l.at)) return p;
  const others = lessons.filter((o) => !sameDay(l.at)(o));
  const all = (l.note || l.next || l.when ? [...others, l] : others).sort((a, b) => a.at - b.at).slice(-LIMITS.lessons);
  return all.length ? { ...rest, lessons: all } : rest;
}

// ---- where a player is --------------------------------------------------------------------------------------------

/** What a player needs from the coach, most pressing first (the list is sorted in this order). */
export const STATES = ["fix", "retest", "look", "quiet", "start", "practising", "waiting", "done"] as const;
export type State = (typeof STATES)[number];

const midnight = (at: number) => new Date(at).setHours(0, 0, 0, 0);
/** Whole days from one time to another by the calendar, so last night is yesterday and a re-test is due from the
 *  morning of its day. Rounded, because the clocks changing makes one day 23 or 25 hours long. */
export const daysBetween = (from: number, to: number) => Math.round((midnight(to) - midnight(from)) / DAY_MS);

/** Their next re-test's day has come. */
const isDue = (p: Plan, now: number) => {
  const due = nextRetest(p);
  return due !== null && daysBetween(now, due) <= 0;
};

export function stateOf(p: Plan, now: number): State {
  if (p.ended) return "done";
  if (!firstOf(p)) return "start";
  if (!p.cue && !p.noVideo) return "fix"; // their count is in, and the coach still owes them the one thing to work on
  if (nextRetest(p) === null) return "done";
  if (isDue(p, now)) return "retest";
  if (asksCoach(p)) return "look";
  if (retestOf(p)) return "waiting";
  return !justCounts(p) && daysBetween(lastOf(p)?.at ?? p.made, now) >= QUIET_DAYS ? "quiet" : "practising";
}

export const needsYou = (s: State) => s === "fix" || s === "retest" || s === "look" || s === "quiet";

/** Nobody is waiting on a fix: they count now and again at the re-test, and practise in between if they like. */
export const justCounts = (p: Plan) => Boolean(p.noVideo && !p.cue);

/** They film for the coach as well as counting. */
export const filmsToo = (p: Plan) => Boolean(p.remote && !p.noVideo);

/** What the player counts next on their own phone, or null when there is nothing for them to count yet. */
export function theirNext(p: Plan, now: number): Kind | null {
  const s = stateOf(p, now);
  if (!p.remote) return "practice"; // the coach is there for the first count and the re-test
  if (s === "start") return "first";
  if (s === "fix") return isDue(p, now) ? "retest" : null; // a re-test on its day doesn't wait for the coach's answer
  return s === "retest" ? "retest" : "practice";
}

export function sortPlans(plans: readonly Plan[], now: number): Plan[] {
  const rank = (p: Plan) => STATES.indexOf(stateOf(p, now));
  return [...plans].sort((a, b) => rank(a) - rank(b) || (lastOf(b)?.at ?? b.made) - (lastOf(a)?.at ?? a.made));
}

// ---- the target ---------------------------------------------------------------------------------------------------

/**
 * Each shot's box at the standard size, in metres: how wide and how long, and whether it is on the far side. Every box
 * is against a side wall and starts where the court is already marked: a short one at the front wall, a deep one at the
 * back line of the service box, which is where coaches put a length target. ASSUMED: a place to start, not measured.
 */
const BOXES: Record<ShotId, { deep: boolean; far: boolean; wide: number; long: number }> = {
  "straight-drive": { deep: true, far: false, wide: 1, long: 1.5 },
  "cross-court-drive": { deep: true, far: true, wide: 1.6, long: 1.5 },
  drop: { deep: false, far: false, wide: 1, long: 1.5 },
  boast: { deep: false, far: true, wide: 1.6, long: 2.5 },
  lob: { deep: true, far: false, wide: 1.2, long: 1.5 },
  "volley-drive": { deep: true, far: false, wide: 1, long: 1.5 },
  "volley-drop": { deep: false, far: false, wide: 1, long: 1.5 },
};
export const boxOf = (shot: ShotId) => BOXES[shot];

/** The shot's box at this size, in metres from the shot's own side wall and from the front wall. A bigger one grows
 *  away from the wall and the line it starts at. */
export function floorFor({ shot, size }: Pick<CourtAim, "shot" | "size">): Floor {
  const { deep, far, wide, long } = BOXES[shot];
  const [w, l] = [(wide * SIZES[size]) / 2, (long * SIZES[size]) / 2];
  return onFloor({ x_m: far ? FLOOR.width_m - w : w, z_m: (deep ? FLOOR.box_end_m : 0) + l, half_width_m: w, half_length_m: l });
}

/** The target as the court picture draws it: only the floor box counts, the wall box is a guide. */
export function targetOf(a: CourtAim): Target {
  const t = withShot({ ...EMPTY.blocks[0], pace: "medium" }, a.shot);
  return { ...t, parts: ["floor"], floor: floorFor(a) };
}

/** Which way round the court is drawn: the shot's own side wall is on the right for a right-hander's forehand. */
export const courtSide = (hand: Hand, stroke: Stroke): Hand => ((hand === "right") === (stroke === "forehand") ? "right" : "left");

// ---- links --------------------------------------------------------------------------------------------------------

export const b64 = (s: string) => {
  let bin = "";
  for (const byte of new TextEncoder().encode(s)) bin += String.fromCharCode(byte);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
};
export const unb64 = (s: string) => {
  const bin = atob(s.replace(/-/g, "+").replace(/_/g, "/"));
  return new TextDecoder("utf-8", { fatal: true }).decode(Uint8Array.from(bin, (c) => c.charCodeAt(0)));
};

const KIND_CODE: Record<Kind, string> = { first: "f", practice: "p", retest: "r" };
const MINUTE = 60_000;
const min = (at: number) => Math.round(at / MINUTE); // minutes keep a link short
const VERSION = 1;

/**
 * A whole plan as text for a link, as short as it can be: the times are minutes from when the plan was made, and a cue
 * or drill straight from the fix list is left out, since the page that opens the link has the same list.
 */
export const encode = (p: Plan): string => b64(JSON.stringify(pack(p)));
/** The same before it's made into text, for a link that holds more than one. */
export function pack(p: Plan): unknown[] {
  const a = p.aim;
  const made = min(p.made);
  const fix = fixOf(p.fix);
  const how = p.practice;
  const by = packed(p.by);
  const own = (text: string, listed: string | undefined) => (text === listed ? 0 : text);
  const counts = p.counts.map((c) => [min(c.at) - made, KIND_CODE[c.kind], c.hit, c.of, ...(c.step !== undefined ? [0, c.step] : c.other ? [1] : [])]);
  const aim = a.on === "court" ? [a.stroke === "backhand" ? 1 : 0, a.shot, SIZE_IDS.indexOf(a.size)] : [a.shot, a.target];
  const flags = (p.hand === "left" ? 1 : 0) + (p.sample ? 2 : 0) + (p.ended ? 4 : 0) + (p.remote ? 8 : 0) + (p.noVideo ? 16 : 0) + (p.solo ? 32 : 0);
  return [VERSION, p.id, made, flags, p.coach, p.player, aim, p.fix ?? "", own(p.cue, fix?.cue), own(p.drill, fix?.drill), p.gap, p.other, counts, ...(p.team || p.out || how || by ? [p.team ? [p.team.id, p.team.name] : 0] : []), ...(p.out || how || by ? [(p.out ?? []).map((c) => [min(c.at) - made, KIND_CODE[c.kind], ...(c.other ? [1] : [])])] : []), ...(how || by ? [how ? [min(how.at) - made, how.step ?? -1, how.hold ? 1 : 0, how.own ?? ""] : 0] : []), ...(by ? [by] : [])];
}

/** A plan from a link, or null when it isn't one. Everything in it is checked: a link can come from anyone. */
export function decode(code: string): Plan | null {
  if (code.length > 12_000) return null;
  try {
    return unpack(JSON.parse(unb64(code)));
  } catch {
    return null;
  }
}
export function unpack(v: unknown): Plan | null {
  if (!Array.isArray(v) || v[0] !== VERSION) return null;
  const [, id, made, flags, coach, player, aim, fix, cue, drill, gap, other, counts, team, out, how, by] = v as unknown[];
  const a: unknown[] = Array.isArray(aim) ? aim : [];
  const listed = fixOf(FIX_IDS.find((x) => x === fix));
  const which = (at: unknown, k: unknown, o: unknown) => ({ at: (num(made) + num(at)) * MINUTE, kind: KINDS.find((x) => KIND_CODE[x] === k), other: o === 1 });
  const bit = (n: number) => typeof flags === "number" && (flags & n) !== 0;
  return readPlan({
    id, made: num(made) * MINUTE, coach, player, hand: bit(1) ? "left" : "right",
    aim: a.length === 2 ? { on: "words", shot: a[0], target: a[1] } : { on: "court", stroke: a[0] === 1 ? "backhand" : "forehand", shot: a[1], size: SIZE_IDS[num(a[2])] },
    fix, cue: cue === 0 ? listed?.cue : cue, drill: drill === 0 ? listed?.drill : drill, gap, other,
    counts: (Array.isArray(counts) ? counts : []).map((c: unknown) => {
      const [at, k, hit, of, o, step] = Array.isArray(c) ? (c as unknown[]) : [];
      return { ...which(at, k, o), hit, of, step };
    }),
    out: (Array.isArray(out) ? out : []).map((c: unknown) => (Array.isArray(c) ? which(c[0], c[1], c[2]) : null)),
    sample: bit(2), ended: bit(4), remote: bit(8), noVideo: bit(16), solo: bit(32), team: Array.isArray(team) ? { id: team[0], name: team[1] } : null,
    practice: Array.isArray(how) ? { at: (num(made) + num(how[0])) * MINUTE, step: how[1], hold: how[2] === 1, own: how[3] } : null,
    by: unpacked(by),
  });
}

/** Which half of the before and after a swing picture belongs to. */
export type Side = "before" | "after";

/** What is after "#" in the address: a screen of the coach's page, or a link somebody sent. */
export type Route =
  | { to: "home" }
  /** A page for someone new (app/front), whoever is on this phone. */
  | { to: "page"; page: PageId }
  | { to: "players" }
  /** What the coach says about themselves; `back` = the screen they were sending something from. */
  | { to: "details"; back?: string }
  /** Every re-test added up. */
  | { to: "record" }
  /** Counting a practice from video, with no coach. */
  | { to: "film" }
  /** Putting it on a Home Screen. `icon` = the plans a player takes with them (../install/carry). */
  | { to: "app"; icon?: string }
  /** A player setting their own shot and target, with no coach. */
  | { to: "my-shot" }
  /** A whole practice video sorted into forehands and backhands. */
  | { to: "shots" }
  /** Where the phone goes for a sport and shot. `about` is app/filming/spots.ts's. */
  | { to: "filming"; about: string }
  /** Setting a team up, or changing the one with this `id`. */
  | { to: "new-team"; id?: string }
  /** A captain's team; `from` = the player whose count has just come in from their link. */
  | { to: "team"; id: string; from?: string }
  /** Everyone in it counting together, now; `who` = whose court to show, or the player a count or a code is for. */
  | { to: "session"; id: string; on: "courts" | "at" | "count" | "code" | "end"; who?: string; kind?: Kind }
  /** A new plan; `from` = the player's last plan (the next fix), `edit` = the plan being reworded. */
  | { to: "new"; from?: string; edit?: string }
  /** `news` = how many counts have just come in from their link. */
  | { to: "player"; id: string; news: number }
  /** The before and after, with the buttons that send it; `pick` = choosing one of its two swing pictures. */
  | { to: "card"; id: string; pick?: Side }
  /** Drawing on a frame of their video. */
  | { to: "reply"; id: string }
  /** Writing the lesson report and sending it: today's, or one from before (`at`). */
  | { to: "report"; id: string; at?: number }
  | { to: "count"; id: string; kind: Kind; other: boolean }
  /** Two videos measured on this phone: a player's (`id`), or any two. */
  | { to: "swing"; id?: string }
  /** Saving the players to the coach's other devices (../keep). */
  | { to: "account" }
  /** A link that signs this device in: a spare key, or one made for another device a moment ago. */
  | { to: "key" | "add"; secret: string }
  /** Movement called out loud: setting a drill, or the one in a link (`code`; app/ghosting/drill.ts reads it). */
  | { to: "ghosting"; code?: string }
  /** Cues while they swing; `setup` = what a coach's link asks for (app/live/setup.ts reads it). */
  | { to: "live"; setup?: string }
  /** What a player sees once they have taken themselves off this phone. */
  | { to: "gone"; /** Only a shot of their own, and not themselves. */ shot: boolean }
  /** A captain's whole list in one link, from the reminder in their own calendar. */
  | { to: "plan" | "counts" | "result" | "join" | "list"; code: string };

export function parseRoute(hash: string): Route {
  const h = hash.replace(/^#/, "");
  // A chat can put a full stop on the end of a link, or write its "=" another way. What's left is still the link.
  const link = /^(plan|counts|result|list|team)(?:=|%3[dD])([\w-]*)/.exec(h);
  if (link) return { to: link[1] === "team" ? "join" : (link[1] as "plan" | "counts" | "result" | "list"), code: link[2] };
  const way = /^(key|add)=([\w-]*)/.exec(h);
  if (way) return { to: way[1] as "key" | "add", secret: way[2] };
  const icon = /^icon(?:=|%3[dD])([\w.-]*)/.exec(h);
  if (icon) return { to: "app", icon: icon[1] };
  const drill = /^drill(?:=|%3[dD])([\w-]*)/.exec(h);
  if (drill) return { to: "ghosting", code: drill[1] };
  const live = /^live(?:=|%3[dD])([\w-]*)/.exec(h);
  if (live) return { to: "live", setup: live[1] };
  const [a, b, c, d, e, f] = h.replace(/^\//, "").split("/");
  if (a === "about") return { to: "page", page: "front" };
  if (a === "coach" || a === "play" || (a === "team" && !b)) return { to: "page", page: a };
  if (a === "players") return { to: "players" };
  if (a === "details") return { to: "details", ...(b && (c === "report" || c === "result") ? { back: `/p/${b}/${c}` } : {}) };
  if (a === "record") return { to: "record" };
  if (a === "account") return { to: "account" };
  if (a === "film") return { to: "film" };
  if (a === "app") return { to: "app" };
  if (a === "my-shot") return { to: "my-shot" };
  if (a === "shots") return { to: "shots" };
  if (a === "ghosting") return { to: "ghosting" };
  if (a === "filming") return { to: "filming", about: [b, c, d, e].join("/") };
  if (a === "gone") return { to: "gone", shot: b === "shot" };
  if (a === "swing") return { to: "swing" };
  if (a === "live") return { to: "live" };
  if (a === "new-team") return { to: "new-team", ...(b ? { id: b } : {}) };
  if (a === "team" && b && c === "session") {
    const on = (["at", "count", "code", "end"] as const).find((x) => x === d) ?? "courts";
    return { to: "session", id: b, on, ...(e ? { who: e } : {}), ...(on === "count" ? { kind: KINDS.find((k) => k === f) } : {}) };
  }
  if (a === "team" && b) return { to: "team", id: b, ...(c === "new" && d ? { from: d } : {}) };
  if (a === "new") return { to: "new", ...(b ? { from: b } : {}) };
  if (a === "p" && b && c === "count") return { to: "count", id: b, kind: KINDS.find((k) => k === d) ?? "practice", other: e === "other" };
  if (a === "p" && b && c === "result") return { to: "card", id: b, ...(d === "before" || d === "after" ? { pick: d } : {}) };
  if (a === "p" && b && c === "reply") return { to: "reply", id: b };
  if (a === "p" && b && c === "report") return { to: "report", id: b, ...(/^\d{1,15}$/.test(d ?? "") ? { at: Number(d) } : {}) };
  if (a === "p" && b && c === "swing") return { to: "swing", id: b };
  if (a === "p" && b && c === "edit") return { to: "new", edit: b };
  if (a === "p" && b) return { to: "player", id: b, news: c === "new" ? Math.min(LIMITS.counts, Number.parseInt(d ?? "", 10) || 0) : 0 };
  return { to: "home" };
}

/**
 * The next fix on the same shot: a new plan whose first count is the last plan's newest re-test, so nobody counts the
 * same 40 balls twice. When the shot changes there is nothing to carry over.
 */
export function carryOver(last: Plan, aim: Plan["aim"]): Count[] {
  const c = retestOf(last);
  return c && sameAim(last.aim, aim) ? [{ ...c, kind: "first" }] : [];
}
/** The same shot at the same target, so two counts can be set side by side. */
export const sameAim = (a: Plan["aim"], b: Plan["aim"]) =>
  a.on === "court" ? b.on === "court" && a.stroke === b.stroke && a.shot === b.shot && a.size === b.size : b.on === "words" && a.shot === b.shot && a.target === b.target;

// ---- teams --------------------------------------------------------------------------------------------------------

export const isTeam = (p: Plan | null): p is Team => Boolean(p?.team && p.team.id === p.id && !p.player && p.counts.length === 0);

/** Somebody joining a team: the captain's plan with their own name and hand on it, filmed and counted on their own. */
export const joined = (t: Team, player: string, hand: Hand): Plan => ({ ...t, id: newId(), made: clock(), player, hand, remote: true, counts: [] });

/** A name as it is compared: two ways of typing it are one player. */
export const sameName = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();
const newestFirst = (plans: readonly Plan[]) => [...plans].sort((a, b) => b.made - a.made);

/** Everyone on this phone who came in by this team's link, on whatever shot it set then, the last to join first. A
 *  player whose coach has given them a next fix has a plan for each, and it is the newest they carry on with. */
export const onThisPhone = (s: Store, t: Team) => newestFirst(s.plans.filter((p) => p.team?.id === t.id)).filter(newest);
/** The ones among them who are on the shot the link sets now. */
export const joinedBefore = (s: Store, t: Team) => newestFirst(s.plans.filter((p) => p.team?.id === t.id && sameAim(p.aim, t.aim))).filter(newest);
const newest = (p: Plan, i: number, all: readonly Plan[]) => all.findIndex((o) => sameName(o.player, p.player)) === i;

/** What a player set for themselves, on the phone of a coach they sent it to: now the coach owes them the one fix. */
export const coached = (p: Plan, coach: string): Plan => (p.solo ? { ...p, coach, solo: undefined, noVideo: undefined } : p);

export const membersOf = (s: Store, id: string) => s.plans.filter((p) => p.team?.id === id);

/** Somebody else on the same shot has the same name, and both are still going: two people, until a captain says not. */
const alike = (a: Plan, b: Plan) => a.id !== b.id && !a.ended && !b.ended && sameName(a.player, b.player) && sameAim(a.aim, b.aim);
export const hasTwin = (members: readonly Plan[], p: Plan) => members.some((o) => alike(o, p));

/** How many people have counted. */
export const peopleIn = (members: readonly Plan[]) => peopleOf(members.filter((p) => p.counts.length > 0));

/** How many people these plans are for. Somebody on their next fix or a new shot has a plan for each, and is one person. */
export function peopleOf(plans: readonly Plan[]): number {
  const names = new Map<string, number>();
  for (const p of plans) {
    const name = `${p.team?.id ?? ""} ${p.player.trim().toLowerCase()}`;
    names.set(name, Math.max(names.get(name) ?? 1, 1 + plans.filter((o) => o.team?.id === p.team?.id && alike(o, p)).length));
  }
  return [...names.values()].reduce((n, m) => n + m, 0);
}

/** A team as its link sets it, made from one of its players. Their fix may be theirs alone, so it stays behind. */
export const teamFrom = (p: Plan & { team: TeamName }): Team => ({ ...p, id: p.team.id, player: "", counts: [], out: undefined, lessons: undefined, practice: undefined, fix: null, cue: "", drill: "", ended: undefined });

/** What the team is asked for now, on a player's plan that has no fix of its own. */
export const asTeam = (p: Plan, t: Team): Plan => (p.cue || p.ended || !sameAim(p.aim, t.aim) ? p : { ...p, fix: t.fix, cue: t.cue, drill: t.drill, noVideo: t.noVideo });

/** Does this name one of the coach's own, now or before? */
const goesBy = (s: Store, name: string) => [s.coach, ...(s.was ?? [])].some((n) => n !== "" && sameName(n, name));
/** Are this player's counts kept in this browser? A link with a count in it can be opened by anyone it was sent to. */
export const keepsFor = (s: Store, p: Plan) =>
  !wasRemoved(s, p) && Boolean(planOf(s, p.id) || (p.team && teamsOf(s).some((t) => t.id === p.team!.id)) || goesBy(s, p.coach));

/** The plan a player in a team moved on to when the shot changed, if they have: the next they started, on another shot. */
export const movedTo = (plans: readonly Plan[], p: Plan): Plan | undefined =>
  p.team && newestFirst(plans.filter((o) => o.team?.id === p.team!.id && o.made > p.made && sameName(o.player, p.player) && !sameAim(o.aim, p.aim))).at(-1);

/** One this phone hasn't seen, sent before its coach changed their name: it has the name they go by now. */
export const underName = (s: Store, p: Plan): Plan => (s.coach && !planOf(s, p.id) && goesBy(s, p.coach) ? { ...p, coach: s.coach } : p);

/** A player's plan with what has just come in. Once somebody has started on their team's new shot, nothing more is due
 *  on the one before it. A second shot their coach gave them alone ends nothing. */
export function takeIn(s: Store, from: Plan): Store {
  const p = underName(s, from);
  const set = s.teams?.find((t) => t.id === p.team?.id);
  const next = putPlan(s, set ? asTeam(p, set) : p);
  const team = p.team && teamsOf(s).find((t) => t.id === p.team!.id);
  if (!team || !sameAim(p.aim, team.aim)) return next;
  return { ...next, plans: next.plans.map((o) => (!o.ended && movedTo([p], o) ? { ...o, ended: true } : o)) };
}

/** Every team on this phone. One whose players came in without it, on a captain's second phone, is made from theirs. */
export function teamsOf(s: Store): Team[] {
  const teams = [...(s.teams ?? [])];
  for (const p of [...s.plans].sort((a, b) => b.made - a.made)) {
    if (p.team && !teams.some((t) => t.id === p.team!.id)) teams.push(teamFrom({ ...p, team: p.team }));
  }
  return teams;
}
/** A team saved, and what it now asks for given to everyone in it who has no fix of their own. */
export const putTeam = (s: Store, t: Team): Store => ({
  ...s, teams: [...(s.teams ?? []).filter((o) => o.id !== t.id), t].slice(-LIMITS.teams), plans: s.plans.map((p) => (p.team?.id === t.id ? asTeam(p, t) : p)),
});
/** A team gone, and everyone in it. */
export const dropTeam = (s: Store, id: string): Store =>
  membersOf(s, id).reduce<Store>((left, p) => dropPlan(left, p.id), { ...withGone(s, id), teams: (s.teams ?? []).filter((t) => t.id !== id) });

/** What a result page is allowed to say about who it is: a player's name only goes on it when the coach keeps it.
 *  Without it the team, the player's own code and the time of day come out of the link too, since any of them could be
 *  matched to somebody. The days stay right: every time becomes noon, a minute apart so no two counts are one. */
export function nameless(p: Plan): Plan {
  const noon = (at: number, i = 0) => new Date(at).setHours(12, i, 0, 0);
  return { ...p, id: "nameless", player: "", team: undefined, out: undefined, practice: undefined, made: noon(p.made), counts: p.counts.map((c, i) => ({ ...c, at: noon(c.at, i) })) };
}

// ---- reading anything untrusted -----------------------------------------------------------------------------------

const num = (v: unknown): number => (typeof v === "number" && Number.isFinite(v) ? v : NaN);
/** Half an emoji, left by a cut or put there on purpose, is taken out: no address can be made from text with one in. */
export const whole = (text: string) => text.replace(/\p{Cs}/gu, "");
/** One line of plain text: no control characters, no more than `max` long. The marks that hold an emoji or some
 *  scripts' letters together stay, but they are nothing on their own. */
export const clean = (v: unknown, max: number): string =>
  typeof v === "string"
    ? whole(v.replace(/(?![\u200C\u200D\u{E0020}-\u{E007F}])[\p{Cc}\p{Cf}\u2028\u2029]/gu, " ").replace(/\s+/g, " ").replace(/^[\s\u200C\u200D\u{E0020}-\u{E007F}]+|[\s\u200C\u200D]+$/gu, "").slice(0, max))
    : "";

/** The same for words that keep their lines: each one cleaned, the empty ones gone. */
export const cleanLines = (v: unknown, max: number): string =>
  typeof v === "string" ? whole(v.split(/\r?\n/).map((l) => clean(l, max)).filter(Boolean).join("\n").slice(0, max)).trim() : "";

const YEAR_2020 = 1_577_836_800_000;
const time = (v: unknown): number | null => {
  const t = num(v);
  return t >= YEAR_2020 && t < YEAR_2020 * 2.5 ? Math.round(t / MINUTE) * MINUTE : null;
};

function readCountId(v: unknown): CountId[] {
  const c = (v ?? {}) as Record<string, unknown>;
  const at = time(c.at);
  const kind = KINDS.find((k) => k === c.kind);
  return at === null || !kind ? [] : [{ at, kind, ...(c.other === true && kind !== "practice" ? { other: true as const } : {}) }];
}
function readCount(v: unknown): Count[] {
  const c = (v ?? {}) as Record<string, unknown>;
  const [hit, of] = [num(c.hit), num(c.of)];
  const step = STEPS.find((s) => s === c.step);
  if (!Number.isInteger(hit) || !Number.isInteger(of) || of < 1 || of > TEST_BALLS || hit < 0 || hit > of) return [];
  return readCountId(c).map((id) => ({ ...id, hit, of, ...(id.kind === "practice" && step !== undefined ? { step } : {}) }));
}

function readPractice(v: unknown): Practice | null {
  const o = (v ?? {}) as Record<string, unknown>;
  const at = time(o.at);
  if (at === null) return null;
  const step = STEPS.find((s) => s === o.step) ?? null;
  const own = step === null ? "" : clean(o.own, LIMITS.step);
  return { at, step, ...(o.hold === true && step !== null ? { hold: true as const } : {}), ...(own ? { own } : {}) };
}

function readAim(v: unknown): CourtAim | WordsAim | null {
  const a = (v ?? {}) as Record<string, unknown>;
  if (a.on === "words") {
    const [shot, target] = [clean(a.shot, LIMITS.shot), clean(a.target, LIMITS.aim)];
    return shot && target ? { on: "words", shot, target } : null;
  }
  const shot = SHOT_IDS.find((s) => s === a.shot);
  return shot ? { on: "court", stroke: a.stroke === "backhand" ? "backhand" : "forehand", shot, size: SIZE_IDS.find((z) => z === a.size) ?? "standard" } : null;
}

function readLesson(v: unknown): Lesson[] {
  const l = (v ?? {}) as Record<string, unknown>;
  const at = time(l.at);
  return at === null ? [] : [{ at, note: cleanLines(l.note, LIMITS.note), next: clean(l.next, LIMITS.drill), when: clean(l.when, LIMITS.when) }];
}

/** The coach's own details, or nothing when none of them can be used. */
function readDetails(v: unknown): Details | null {
  const o = (v ?? {}) as Record<string, unknown>;
  const [line, phone, book] = [clean(o.line, LIMITS.line), phoneFrom(o.phone), bookFrom(o.book)];
  return line || phone || book ? { ...(line ? { line } : {}), ...(phone ? { phone } : {}), ...(book ? { book } : {}) } : null;
}

const ID = /^[a-z0-9]{4,16}$/;
function readTeam(v: unknown): TeamName | null {
  const t = (v ?? {}) as Record<string, unknown>;
  const name = clean(t.name, LIMITS.team);
  return typeof t.id === "string" && ID.test(t.id) && name ? { id: t.id, name } : null;
}

/** A plan with every field checked, or null when it can't be one. */
export function readPlan(v: unknown): Plan | null {
  if (!v || typeof v !== "object") return null;
  const o = v as Record<string, unknown>;
  const made = time(o.made);
  const aim = readAim(o.aim);
  if (typeof o.id !== "string" || !ID.test(o.id) || made === null || !aim) return null;
  const counts = (Array.isArray(o.counts) ? o.counts.slice(0, LIMITS.counts * 2) : []).flatMap(readCount);
  const team = readTeam(o.team);
  const practice = readPractice(o.practice);
  const by = readDetails(o.by);
  const plan: Plan = {
    id: o.id,
    made,
    coach: clean(o.coach, LIMITS.coach),
    player: clean(o.player, LIMITS.name),
    hand: o.hand === "left" ? "left" : "right",
    aim,
    fix: FIX_IDS.find((x) => x === o.fix) ?? null,
    cue: clean(o.cue, LIMITS.cue),
    drill: clean(o.drill, LIMITS.drill),
    gap: GAPS.find((w) => w === o.gap) ?? START_GAP,
    other: clean(o.other, LIMITS.shot),
    counts: [],
    ...(o.remote === true ? { remote: true } : {}),
    ...(o.remote === true && o.noVideo === true ? { noVideo: true, ...(o.solo === true ? { solo: true } : {}) } : {}),
    ...(o.ended === true ? { ended: true } : {}),
    ...(o.sample === true ? { sample: true } : {}),
    ...(o.nameOff === true ? { nameOff: true } : {}),
    ...(team ? { team } : {}),
    ...(practice ? { practice } : {}),
    ...(by ? { by } : {}),
  };
  const out = (Array.isArray(o.out) ? o.out.slice(-LIMITS.out) : []).flatMap(readCountId);
  const lessons = (Array.isArray(o.lessons) ? o.lessons.slice(-LIMITS.lessons) : []).flatMap(readLesson);
  return lessons.reduce(putLesson, withOut(without(counts, out).reduce(addCount, plan), out));
}

export const newId = () => Array.from(crypto.getRandomValues(new Uint8Array(8)), (b) => (b % 36).toString(36)).join("");
/** Now, to the minute, as a count's or a plan's time is kept. */
export const stamp = (now: number) => Math.round(now / MINUTE) * MINUTE;
export const clock = () => stamp(Date.now());

// ---- what this browser remembers ----------------------------------------------------------------------------------

export type Store = { coach: string; plans: Plan[]; /** The set being tapped now, so a locked phone loses nothing. */ open: Open | null; /** Sets left half done before it: other players', or another count of the same one's. The last touched is first. */ held?: Open[]; /** The ids of plans and teams that were removed, the last one last, so an old link or another device can't quietly bring one back. */ gone?: string[]; /** When a copy was last saved. */ copied?: number; /** The teams a captain has set up. */ teams?: Team[]; /** What the coach says about themselves, for every link and report. Their photo is with the pictures (stills.ts). */ by?: Details; /** Names the coach went by before this one, the last one last. Links that say one of them are still theirs. */ was?: string[] };
export type Open = { id: string; kind: Kind; other?: true; marks: string };
export const EMPTY_STORE: Store = { coach: "", plans: [], open: null };

export function parseStore(raw: string | null): Store {
  let v: unknown;
  try {
    v = JSON.parse(raw ?? "null");
  } catch {
    return EMPTY_STORE;
  }
  if (!v || typeof v !== "object") return EMPTY_STORE;
  const o = v as Record<string, unknown>;
  const plans = (Array.isArray(o.plans) ? o.plans : []).slice(0, LIMITS.players).flatMap((p) => readPlan(p) ?? []);
  const teams = (Array.isArray(o.teams) ? o.teams : []).slice(0, LIMITS.teams).map(readPlan).filter(isTeam);
  const by = readDetails(o.by);
  const was = (Array.isArray(o.was) ? o.was : []).slice(-LIMITS.was).map((n) => clean(n, LIMITS.coach)).filter(Boolean);
  const store: Store = {
    coach: clean(o.coach, LIMITS.coach),
    plans: plans.filter((p, i) => plans.findIndex((q) => q.id === p.id) === i),
    open: null,
    ...(time(o.copied) === null ? {} : { copied: num(o.copied) }),
    ...(teams.length ? { teams: teams.filter((t, i) => teams.findIndex((o) => o.id === t.id) === i) } : {}),
    ...(by ? { by } : {}),
    ...(was.length ? { was } : {}),
  };
  const gone = (Array.isArray(o.gone) ? o.gone : []).filter((id): id is string => typeof id === "string" && ID.test(id));
  return withSets(markGone(store, [...new Set(gone)]), [o.open, ...(Array.isArray(o.held) ? o.held.slice(0, LIMITS.sets) : [])].flatMap(readOpen));
}
function readOpen(v: unknown): Open[] {
  const o = (v ?? {}) as Record<string, unknown>;
  const kind = KINDS.find((k) => k === o.kind);
  if (typeof o.id !== "string" || !kind || typeof o.marks !== "string" || !/^[io]{1,40}$/.test(o.marks)) return [];
  return [{ id: o.id, kind, marks: o.marks, ...(o.other === true ? { other: true as const } : {}) }];
}

export const planOf = (s: Store, id: string) => s.plans.find((p) => p.id === id);
/** A plan saved. The first real player clears the made-up ones away, and one who was removed is no longer gone. */
export function putPlan(s: Store, p: Plan): Store {
  const rest = p.sample ? s.plans : s.plans.filter((o) => !o.sample);
  return { ...putBack(s, [p.id, p.team?.id]), plans: rest.some((o) => o.id === p.id) ? rest.map((o) => (o.id === p.id ? p : o)) : [...rest, p].slice(-LIMITS.players) };
}
/** A plan taken off this phone, and remembered as gone. The made-up ones aren't worth remembering. */
export function dropPlan(s: Store, id: string): Store {
  const left = dropOpen({ ...s, plans: s.plans.filter((p) => p.id !== id) }, id);
  return planOf(s, id)?.sample ? left : withGone(left, id);
}
function markGone(s: Store, gone: string[]): Store {
  const next: Store = { ...s, gone: gone.slice(-LIMITS.gone) };
  if (!gone.length) delete next.gone;
  return next;
}
const withGone = (s: Store, ...ids: string[]): Store => markGone(s, [...(s.gone ?? []).filter((x) => !ids.includes(x)), ...ids]);
/** These are wanted again, so nothing says they were removed. */
export const putBack = (s: Store, ids: readonly (string | undefined)[]): Store => markGone(s, (s.gone ?? []).filter((id) => !ids.includes(id)));
/** Taken off this phone by its owner, or in a team that was. It only comes back when they say so. */
export const wasRemoved = (s: Store, p: Plan) => !planOf(s, p.id) && Boolean(s.gone?.some((id) => id === p.id || id === p.team?.id));
/** One player's plan with the finished ones that came before it on the same shot, so removing them leaves nothing. When
 *  two players share a name, nobody can say whose the finished ones were, and only this one goes. */
export const plansOf = (s: Store, p: Plan) =>
  s.plans.filter((o) => o.id === p.id || (o.ended && p.player && !hasTwin(s.plans, p) && sameName(o.player, p.player) && o.team?.id === p.team?.id && sameAim(o.aim, p.aim)));
/** By name, or by the number or the booking page when the coach has changed theirs between one plan and the next. */
const sameCoach = (a: Plan, b: Plan) => sameName(a.coach, b.coach) || Boolean((a.by?.phone && a.by.phone === b.by?.phone) || (a.by?.book && a.by.book === b.by?.book));
/** One person on this phone: every plan they have from this coach or in this team, on this shot and the ones before it.
 *  Without a name there is nothing to tell them by, so it is this plan alone. */
export const theirs = (s: Store, p: Plan) =>
  s.plans.filter((o) => o.id === p.id || (p.player !== "" && sameName(o.player, p.player) && (p.team ? o.team?.id === p.team.id : !o.team && sameCoach(o, p))));
export const dropPlayer = (s: Store, p: Plan): Store => theirs(s, p).reduce((next, o) => dropPlan(next, o.id), s);
export const ballsFor = (k: Kind) => (k === "practice" ? PRACTICE_BALLS : TEST_BALLS);

// ---- the coach's own details --------------------------------------------------------------------------------------

/** Is this plan from the coach whose phone it is? One with no name on it is, and so are all of them until they say what
 *  they're called. One in a name they've never used could be another coach's, so their number doesn't go on it. */
export const isYours = (s: Store, p: Plan) => !s.coach || !p.coach || p.sample === true || goesBy(s, p.coach);
/** A plan or a team with the coach's details on it, ready to send. Empty when they've given none, and missing when it's
 *  in somebody else's name. */
export const signed = <P extends Plan>(s: Store, p: P): P => ({ ...p, by: isYours(s, p) ? (s.by ?? {}) : undefined });
/** Everything as it is kept: with nobody's details on a plan, so there is one place to change them and nothing to miss. */
export function unsigned(s: Store): Store {
  const bare = <P extends Plan>(p: P): P => (p.by ? { ...p, by: undefined } : p);
  return { ...s, plans: s.plans.map(bare), ...(s.teams ? { teams: s.teams.map(bare) } : {}) };
}

/** What the coach is called. A phone that got its players from their links has only the name on them to go by. */
export const yourName = (s: Store): string => s.coach || [...s.plans.filter((p) => !p.sample), ...(s.teams ?? [])].find((p) => p.coach)?.coach || "";
/** Players here in a name this coach has never used, and the names they have. */
export function inOtherNames(s: Store): { players: number; names: string[] } {
  const others = s.plans.filter((p) => !isYours(s, p));
  return { players: peopleOf(others), names: others.map((p) => p.coach).filter((n, i, all) => all.findIndex((o) => sameName(o, n)) === i) };
}

/** Another name for the coach, with the ones before it remembered. */
export function called(s: Store, name: string, also: readonly string[] = []): Store {
  const names = [...(s.was ?? []), s.coach, ...also];
  const was = names.filter((n, i) => n && !sameName(n, name) && names.findIndex((o) => sameName(o, n)) === i).slice(-LIMITS.was);
  const next: Store = { ...s, coach: name, was };
  if (!was.length) delete next.was;
  return next;
}
/** The name on a player's or a team's form, saved. One the coach has typed over what was there (`shown`) is what they go
 *  by from then on. One they left alone changes nothing: the player may be in another coach's name. */
export const nameFrom = (s: Store, name: string, shown: string): Store => (name && (name !== shown || !s.coach) ? called(s, name) : s);

/**
 * The coach's name and details, changed. The new name goes on every plan and team that had the last one, so each
 * player gets it with their next link. The last one is remembered, because the links players already have still say it.
 * `all` = the players here in another name are theirs as well.
 */
export function putDetails(s: Store, name: string, by: Details, all = false): Store {
  const named = <P extends Plan>(p: P): P => (p.coach !== name && (all || isYours(s, p)) ? { ...p, coach: name } : p);
  const read = readDetails(by);
  const next: Store = { ...called(s, name, all ? inOtherNames(s).names : []), plans: s.plans.map(named), ...(s.teams ? { teams: s.teams.map(named) } : {}), ...(read ? { by: read } : {}) };
  if (!read) delete next.by;
  return next;
}

// ---- sets left half done ------------------------------------------------------------------------------------------

/** Which set: whose, which count, and whether it's the shot that isn't coached. */
type Which = Omit<Open, "marks">;
const isSet = (a: Which, b: Which) => a.id === b.id && a.kind === b.kind && !a.other === !b.other;
export const setsOf = (s: Store): Open[] => [...(s.open ? [s.open] : []), ...(s.held ?? [])];
export function withSets(s: Store, sets: Open[]): Store {
  const [open = null, ...held] = sets.filter((o, i) => sets.findIndex((q) => isSet(o, q)) === i).slice(0, LIMITS.sets);
  const next: Store = { ...s, open, held };
  if (!held.length) delete next.held;
  return next;
}

/** The balls tapped so far in this set, a letter for each, or "" when there are none. */
export const marksIn = (s: Store, w: Which) => setsOf(s).find((o) => isSet(o, w))?.marks ?? "";
/** A set as it stands after a tap. Everybody else's stay as they were left. One with no balls in it is over. */
export const keepOpen = (s: Store, o: Open): Store => withSets(s, [...(o.marks ? [o] : []), ...setsOf(s).filter((q) => !isSet(o, q))]);
/** One player's half-done sets gone. */
export const dropOpen = (s: Store, id: string): Store => withSets(s, setsOf(s).filter((o) => o.id !== id));
/** Balls already tapped in this set, when it was left half done. */
export const tapped = (s: Store, id: string, kind: Kind) => marksIn(s, { id, kind }).length;
