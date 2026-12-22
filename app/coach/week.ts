// The coach's week: who needs something from them, why, and what to send. It is worked out afresh from the counts on
// this phone each time, so all it ever says is what has come in and what hasn't. It can't know who practised.
//
// One player is one line, about the most pressing thing. Once they've been messaged about it they step aside for a
// week, so nobody is nudged twice. Days are the calendar's (`daysBetween`), and "this week" is the last seven of them,
// because on a Monday morning the week so far is empty. No React, so week.test.ts can run it.

import { QUIET_DAYS, daysBetween, justCounts, lastOf, needsYou, nextRetest, peopleOf, practiceOf, rate, retestOf, retestsOf, stateOf, teamsOf, theirs, type Ask, type Count, type Plan, type SayId, type Store, type Team, type Told } from "./plan";
import { FEWEST_BALLS, asSet, practiceNow } from "./practice";
import { coachWhy, countedHow } from "./practice-words";
import { ago, againMessage, lineFor, nudge, outcome, praiseMessage, quietMessage, resultNote, retestName, shotWords, whatNext, type Own } from "./words";

export const WEEK = 7;
/** Days a player can take over their first count before it's worth a word. */
export const START_DAYS = 3;
/** Days after a finished fix that asking what's next still makes sense. */
export const NEXT_DAYS = 28;

/** Why a player needs the coach, most pressing first. The first two are the coach's own to do, and the rest a message. */
export const WHYS = ["fix", "look", "retest", "result", "soon", "quiet", "start", "next"] as const;
export type Why = (typeof WHYS)[number];
/** What a message about each is about. */
const ASK: Record<Why, Ask | null> = { fix: null, look: null, retest: "retest", result: "result", soon: "retest", quiet: "quiet", start: "start", next: "next" };
export const askOf = (why: Why) => ASK[why];

const within = (at: number, now: number, days: number) => Math.abs(daysBetween(at, now)) < days;

/** The most pressing thing about a player, or null when there is nothing. Where they are is `stateOf`'s to say. */
export function whyOf(p: Plan, now: number, all: Store): Why | null {
  if (p.ended) return null;
  const s = stateOf(p, now);
  if (s === "fix" || s === "look" || s === "retest") return s;
  const again = retestOf(p);
  const due = nextRetest(p);
  // A lesson written up since the re-test has told them already.
  if (again && within(again.at, now, WEEK) && !p.lessons?.some((l) => daysBetween(again.at, l.at) >= 0)) return "result";
  // They count this one together, so it wants a time before its day comes.
  if (!p.remote && due !== null && due > now && within(due, now, WEEK)) return "soon";
  if (s === "quiet") return "quiet";
  if (s === "start") return daysBetween(p.made, now) >= START_DAYS ? "start" : null;
  const last = lastOf(p);
  const on = theirs(all, p).some((o) => o.id !== p.id && !o.ended && o.made > p.made); // they have something to be getting on with
  return s === "done" && last && !on && within(last.at, now, NEXT_DAYS) ? "next" : null;
}

/** Has the coach messaged them about this already? A message holds for a week, and covers anything less pressing until
 *  they answer it with a count. How a re-test went is only told once. */
export function messaged(p: Plan, why: Why, now: number): boolean {
  const t = p.told;
  if (!t || ASK[why] === null) return false;
  if (why === "result") return t.about === "result" && t.at >= (retestOf(p)?.at ?? Infinity);
  if (!within(t.at, now, WEEK)) return false;
  if (t.about === ASK[why]) return true;
  const about = WHYS.findIndex((w) => ASK[w] === t.about); // a word of praise isn't about any of them
  return about >= 0 && about < WHYS.indexOf(why) && t.at >= (lastOf(p)?.at ?? 0);
}

const note = (s: Store, id: string, told?: Told): Store => {
  const put = <P extends Plan>(p: P): P => (p.id === id ? { ...p, told } : p);
  return { ...s, plans: s.plans.map(put), ...(s.teams ? { teams: s.teams.map(put) } : {}) };
};
/** This player, or this team, has been messaged. And back as it was, for a message that never went. */
export const tell = (s: Store, id: string, about: Ask, at: number): Store => note(s, id, { at, about });
export const untell = (s: Store, id: string): Store => note(s, id);

// ---- one message for a team -------------------------------------------------------------------------------------------

/** What a team's own link asks everyone for. A coach with two or more in a team to ask does it once, in its chat. */
const forAll = (why: Why | null) => why === "retest" || why === "start";

/** Everyone the coach still has to get back to, of those the players list says need them. The number in the header. */
export function waitingOn(s: Store, now: number): Plan[] {
  const teams = teamsOf(s);
  return s.plans.filter((p) => {
    const at = stateOf(p, now);
    if (!needsYou(at)) return false;
    const why = whyOf(p, now, s);
    const team = p.team && teams.find((t) => t.id === p.team!.id);
    return !why || !(messaged(p, why, now) || (forAll(why) && team && messaged(team, why, now)));
  });
}

// ---- what went well -----------------------------------------------------------------------------------------------------

/** Something true and good about a player's last week. `line` is for the coach's list and `did` goes in their message. */
export type News = { at: number; best: boolean; line: string; did: string };

export function newsOf(p: Plan, now: number): News | null {
  const lately = practiceOf(p).filter((c) => within(c.at, now, WEEK));
  const last = lately.at(-1);
  if (!last || p.ended) return null;
  const shot = shotWords(p);
  const said = (c: Count) => { const how = countedHow(p, c); return `${c.hit} of ${c.of} on your ${shot}${how ? `, ${how}` : ""}`; };
  // Only counts at the coach's own target can be set side by side, and a few balls can come out at anything.
  const fair = p.counts.filter((c) => !c.other && asSet(c) && c.of >= FEWEST_BALLS);
  const best = lately.filter((c) => fair.includes(c) && fair.length > 1 && fair.every((o) => o === c || o.hit * c.of < c.hit * o.of))[0];
  if (best) return { at: last.at, best: true, line: `Best count yet. ${best.hit}\u00a0of\u00a0${best.of}, ${ago(best.at, now)}`, did: `${said(best)} is your best yet, ${rate(best)}% in` };
  if (lately.length > 1) return { at: last.at, best: false, line: `${lately.length} counts in the last week`, did: `that's ${lately.length} counts in the last week, the last one ${said(last)}` };
  return { at: last.at, best: false, line: `${last.hit}\u00a0of\u00a0${last.of}, ${ago(last.at, now)}`, did: `your count is in, ${said(last)}` };
}
/** They've been told about it, and nothing has come in since. */
const praised = (p: Plan, news: News) => p.told?.about === "praise" && p.told.at >= news.at;

// ---- the whole week -------------------------------------------------------------------------------------------------------

/** One line of the list: a player, or a team with several to ask at once. */
export type Row = { plan: Plan; why: Why; told: Told | null; team?: { team: Team; due: number; start: number } };
export type Fine = { plan: Plan; news: News | null; /** The coach has told them. */ praised: boolean };
export type Week = {
  /** Players with something going on, and how many of those have a count from the last seven days on this phone. */
  of: number;
  counted: number;
  /** How many are in the two lists that matter most, messaged or not. */
  quiet: number;
  due: number;
  left: Row[];
  /** Messaged already, the last one first. */
  told: Row[];
  fine: Fine[];
};

/** The list's headings, in the order it's worked through, and the wording most of each gets. */
export const GROUPS: readonly { title: string; whys: readonly Why[]; say?: SayId }[] = [
  { title: "Yours to do", whys: ["fix", "look"] },
  { title: "Re-test due", whys: ["retest", "soon"], say: "retest" },
  { title: "Just re-tested", whys: ["result"] },
  { title: "Gone quiet", whys: ["quiet"], say: "quiet" },
  { title: "No first count yet", whys: ["start"] },
  { title: "Ready for what's next", whys: ["next"] },
];
const groupOf = (why: Why) => GROUPS.findIndex((g) => g.whys.includes(why));

/** Within one reason, whoever has waited longest. A re-test that has just come in is news, so there it's the newest. */
const since = ({ plan: p, why }: Row): number => (why === "retest" || why === "soon" ? (nextRetest(p) ?? 0) : why === "start" ? p.made : why === "result" ? -(retestOf(p)?.at ?? 0) : (lastOf(p)?.at ?? p.made));

export function weekOf(s: Store, now: number): Week {
  const live = s.plans.filter((p) => !p.ended);
  const why = new Map(live.map((p) => [p, whyOf(p, now, s)]));
  const rows: Row[] = [];
  const inTeam = new Set<Plan>();
  for (const team of teamsOf(s)) {
    const them = live.filter((p) => p.team?.id === team.id && forAll(why.get(p) ?? null));
    if (them.length < 2) continue;
    them.forEach((p) => inTeam.add(p));
    const due = them.filter((p) => why.get(p) === "retest").length;
    const about = due ? "retest" : "start";
    rows.push({ plan: team, why: about, told: messaged(team, about, now) ? (team.told ?? null) : null, team: { team, due, start: them.length - due } });
  }
  const fine: Fine[] = [];
  for (const p of live) {
    const w = why.get(p);
    if (w && !inTeam.has(p)) rows.push({ plan: p, why: w, told: messaged(p, w, now) ? (p.told ?? null) : null });
    if (w) continue;
    const news = newsOf(p, now);
    fine.push({ plan: p, news, praised: Boolean(news && praised(p, news)) });
  }
  const lately = (p: Plan) => p.counts.some((c) => within(c.at, now, WEEK));
  const people = (whys: readonly Why[]) => rows.reduce((n, r) => n + (r.team ? (whys.includes("retest") ? r.team.due : 0) : whys.includes(r.why) ? 1 : 0), 0);
  return {
    of: peopleOf(live.filter((p) => stateOf(p, now) !== "done" || lately(p))),
    counted: peopleOf(live.filter(lately)),
    quiet: people(["quiet"]),
    due: people(["retest", "soon"]),
    left: rows.filter((r) => !r.told).sort((a, b) => groupOf(a.why) - groupOf(b.why) || since(a) - since(b)),
    told: rows.filter((r) => r.told).sort((a, b) => b.told!.at - a.told!.at),
    fine: fine.sort((a, b) => Number(b.news?.best ?? false) - Number(a.news?.best ?? false) || (b.news?.at ?? 0) - (a.news?.at ?? 0) || (lastOf(b.plan)?.at ?? b.plan.made) - (lastOf(a.plan)?.at ?? a.plan.made)),
  };
}

// ---- words ---------------------------------------------------------------------------------------------------------------

const weekday = (at: number) => new Date(at).toLocaleDateString("en-GB", { weekday: "long" });
const MEANS = { up: "Up by more than luck usually gives", level: "Too close to call", down: "Clearly lower", short: "Too few balls to compare" } as const;

/** Why a player is on the list, for the coach: only what has come in, or hasn't. */
export function whyLine(p: Plan, why: Why, now: number): string {
  const last = lastOf(p);
  const silent = last ? daysBetween(last.at, now) : 0;
  const none = silent >= QUIET_DAYS && !justCounts(p) ? `. No count for ${silent} days` : "";
  const due = nextRetest(p) ?? now;
  const o = outcome(p);
  const at = practiceNow(p);
  if (why === "quiet") return none.slice(2);
  if (why === "retest") return `${lineFor(p, now)}${none}`;
  if (why === "soon") return `${retestName(p)} due ${daysBetween(now, due) <= 1 ? "tomorrow" : `on ${weekday(due)}`}${none}`;
  if (why === "start") return `No first count yet. Set up ${ago(p.made, now)}`;
  if (why === "next") return `Both checks done ${ago(last?.at ?? p.made, now)}. Nothing set since`;
  if (why === "result" && o) return `${retestName(p, retestsOf(p).length - 1)} in ${ago(o.after.at, now)}. ${MEANS[o.means]}`;
  return why === "look" && at ? coachWhy(p, at).replace(/\.$/, "") : lineFor(p, now);
}
/** Their first count and their last at the coach's own target, as shares, for the end of a line. */
export function numbersOf(p: Plan): { first: number; last: number | null } | null {
  const counts = p.counts.filter((c) => !c.other && asSet(c));
  const [first, last] = [counts.find((c) => c.kind === "first"), lastOf({ ...p, counts })];
  return first ? { first: rate(first), last: last && last !== first ? rate(last) : null } : null;
}
/** The same for a team with several to ask. */
export function teamLine({ due, start }: { due: number; start: number }): string {
  return [due && `${due} ${due === 1 ? "re-test" : "re-tests"} due`, start && `${start} with no first count`].filter(Boolean).join(", ");
}

/** The message for one line, or null when it isn't a message they need. */
export function messageFor(p: Plan, why: Why, now: number, url: string, own: Own = {}): string | null {
  if (why === "fix" || why === "look") return null;
  if (why === "result") return resultNote(p, now, url, own);
  if (why === "next") return whatNext(p, own);
  if (why === "quiet") return quietMessage(p, url, own);
  return why === "start" ? nudge(p, now, url, own) : againMessage(p, url, own);
}
export const praiseFor = (p: Plan, news: News, own: Own = {}) => praiseMessage(p, news.did, own);

/** "today", "yesterday" or "3 days ago", for when a player was last messaged. */
export const toldWords = (t: Told, now: number) => `Messaged ${ago(t.at, now)}`;

/** The week in a line, for the players list: "3 re-tests due, 4 gone quiet". */
export function weekLine(w: Week): string {
  const parts = [w.due && `${w.due} ${w.due === 1 ? "re-test" : "re-tests"} due`, w.quiet && `${w.quiet} gone quiet`, w.counted && `${w.counted} counted`].filter(Boolean);
  return parts.length ? `${parts.join(", ")}.` : "Nothing has come in yet.";
}
