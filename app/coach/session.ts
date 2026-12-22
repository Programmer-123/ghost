// A team counting together, now: who is here, which court each of them is on, whose turn it is there, and what it all
// came to. On a court one player hits while the next one taps, then they move along, so everyone hits once and taps
// once. A court moves on by itself when that player's count is in, however it came: tapped on the captain's phone,
// typed in, or opened from the player's own link. Nothing here knows how long anything takes, because nobody has timed
// it. No React, so session.test.ts can run it.

import { LONG_MS, MOST_COURTS, typed, type Book, type Session, type Setup } from "./book";
import { LIMITS, TEST_BALLS, clean, clock, daysBetween, joined, nextRetest, planOf, putPlan, rate, sameAim, sameName, stateOf, type Count, type Kind, type Open, type Plan, type Store, type Team } from "./plan";
import { ENOUGH, headline, totalOf, type Total } from "./record";
import { day, sportOf } from "./words";

/** What a place to hit from is called. */
export function placeWords(t: Pick<Plan, "aim">): { one: string; many: string } {
  const sport = sportOf(t);
  return sport === "golf" ? { one: "bay", many: "bays" } : sport === "other" ? { one: "station", many: "stations" } : { one: "court", many: "courts" };
}

// ---- who is here --------------------------------------------------------------------------------------------------

/** Names out of whatever was typed or pasted: commas or new lines between them, a numbered list, or lines copied out of
 *  a chat, where the name is whoever sent it. No blanks and no name twice. */
export function namesIn(text: string): string[] {
  const out: string[] = [];
  for (const line of text.split(/[\n\r\u2028\u2029]+/)) {
    const said = /^\s*\[[^\]]{5,40}\]\s*~?\s*([^:]{1,60}):/.exec(line); // "[22/12/2026, 18:01] Sam: I'm in"
    for (const part of said ? [said[1]] : line.split(/[,;\t]+/)) {
      const name = clean(clean(part, 200).replace(/^(?:\d{1,3}\s*[.):]\s*|[-*•–·]+\s*)/u, ""), LIMITS.name).replace(/[\ud800-\udbff]$/, "").trim();
      if (/[\p{L}\p{N}]/u.test(name) && !out.some((o) => sameName(o, name))) out.push(name);
    }
  }
  return out;
}

/** Somebody who could be here: a player on the shot this team counts now, one who was on an earlier shot, or a name
 *  typed in just now. `key` is how the setup knows them. */
export type Person = { key: string; name: string; plan?: Plan; /** Their plan on the shot before, which has their hand on it. */ last?: Plan };

export function peopleOf(s: Store, t: Team, names: readonly string[] = []): Person[] {
  const all = s.plans.filter((p) => p.team?.id === t.id);
  const on = all.filter((p) => !p.ended && sameAim(p.aim, t.aim));
  const known = (name: string) => on.some((p) => sameName(p.player, name));
  const before = [...all].sort((a, b) => b.made - a.made).filter((p, i, list) => p.player && !known(p.player) && list.findIndex((o) => sameName(o.player, p.player)) === i);
  const people: Person[] = [...on.map((p) => ({ key: p.id, name: p.player, plan: p })), ...before.map((p) => ({ key: p.id, name: p.player, last: p }))];
  people.sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: "base", numeric: true }));
  return [...people, ...names.filter((n) => !people.some((p) => sameName(p.name, n))).map((name) => ({ key: typed(name), name }))];
}

export const sessionOf = (b: Book, team: string) => b.sessions.find((s) => s.team === team);
export const isLive = (s: Session | undefined, now: number): s is Session => Boolean(s && now - s.at < LONG_MS && s.at - now < LONG_MS);

/** The setup as it was left, or a new one: everyone ticked, on as many courts as last time. */
export function setupOf(b: Book, s: Store, t: Team): Setup {
  const last = sessionOf(b, t.id)?.lanes.length;
  const kept = b.setups.find((x) => x.team === t.id);
  return kept ?? { team: t.id, courts: last ?? (peopleOf(s, t).length > 3 ? 2 : 1), off: [], names: [] };
}

/** Names put on the list. One that is there already is ticked instead. */
export function addNames(s: Store, t: Team, setup: Setup, text: string): { setup: Setup; added: string[]; had: string[] } {
  const here = peopleOf(s, t, setup.names);
  const [added, had] = [[] as string[], [] as string[]];
  const keys = new Set<string>();
  for (const name of namesIn(text)) {
    const them = here.filter((p) => sameName(p.name, name));
    if (them.length === 0) added.push(name);
    else had.push(them[0].name);
    for (const p of them) keys.add(p.key);
  }
  return { setup: { ...setup, names: [...setup.names, ...added], off: setup.off.filter((k) => !keys.has(k) && !added.some((n) => typed(n) === k)) }, added, had };
}

export const tickedOf = (s: Store, t: Team, setup: Setup) => peopleOf(s, t, setup.names).filter((p) => !setup.off.includes(p.key));

// ---- the courts ---------------------------------------------------------------------------------------------------

/** Dealt out one at a time, so no court has more than one player over another. */
export function deal<T>(all: readonly T[], courts: number): T[][] {
  const lanes = Array.from({ length: Math.min(MOST_COURTS, Math.max(1, courts)) }, () => [] as T[]);
  all.forEach((x, i) => lanes[i % lanes.length].push(x));
  return lanes;
}

/** Somebody's plan on this team's shot: the one they have, with the fix that has since been set for the whole team, or
 *  a new one. */
function planFor(t: Team, { plan, last, name }: Person): Plan {
  if (plan) return plan.cue ? plan : { ...plan, fix: t.fix, cue: t.cue, drill: t.drill, ...(t.noVideo && plan.remote ? { noVideo: true } : {}) };
  return joined(t, name, last?.hand ?? "right");
}

/** The people ticked become players and are put on courts. */
export function begin(s: Store, t: Team, setup: Setup): { store: Store; session: Session } | null {
  const plans = tickedOf(s, t, setup).map((p) => planFor(t, p));
  if (plans.length === 0) return null;
  return { store: plans.reduce(putPlan, s), session: { team: t.id, at: clock(), lanes: deal(plans.map((p) => p.id), setup.courts), later: [] } };
}

/** This player's count from this session. A first count or a re-test they made earlier the same day is it too: whoever
 *  counted while the captain was still typing names has done theirs. */
export function countIn(p: Plan, { at }: Session): Count | undefined {
  const own = p.counts.filter((c) => !c.other && c.at < at + LONG_MS && (c.at >= at || (c.kind !== "practice" && daysBetween(c.at, at) === 0)));
  return own.filter((c) => c.kind !== "practice").at(-1) ?? own.at(-1);
}

/** What somebody standing here counts now, by the rules every screen goes by (stateOf). One whose fix is still to come
 *  counts what they would with it: they're on court now. */
export function kindNow(p: Plan, now: number): Kind {
  const s = stateOf(p.cue ? p : { ...p, cue: "To come." }, now);
  return s === "start" ? "first" : s === "retest" ? "retest" : "practice";
}

/** One player hitting and who taps for them, or null when they're on their own. */
export type Turn = { hits: Plan; taps: Plan | null };
export type Court = { n: number; all: Plan[]; /** Those with no count yet, in the order they'll hit. */ turns: Turn[]; /** Counted, the latest last. */ done: { plan: Plan; count: Count }[] };

export function courtsOf(s: Store, session: Session): Court[] {
  return session.lanes.map((lane, i): Court => {
    const all = lane.flatMap((id) => planOf(s, id) ?? []);
    const done = all.flatMap((plan) => {
      const count = countIn(plan, session);
      return count ? [{ plan, count }] : [];
    }).sort((a, b) => a.count.at - b.count.at);
    const left = all.filter((p) => !done.some((d) => d.plan.id === p.id));
    const late = (p: Plan) => session.later.indexOf(p.id); // -1 for everyone who hasn't asked to wait
    const turns = left.sort((a, b) => late(a) - late(b)).map((hits): Turn => ({ hits, taps: all.length > 1 ? all[(all.indexOf(hits) + 1) % all.length] : null }));
    return { n: i + 1, all, turns, done };
  }).filter((c) => c.all.length > 0);
}

/** Whose turn it is once this player is done: on their court, or on the next one with somebody still to go, so one
 *  phone passed round gets to everyone. */
export function nextUp(courts: readonly Court[], id: string): { court: Court; turn: Turn } | null {
  const at = Math.max(0, courts.findIndex((c) => c.all.some((p) => p.id === id)));
  for (const court of [...courts.slice(at), ...courts.slice(0, at)]) {
    const turn = court.turns.find((t) => t.hits.id !== id);
    if (turn) return { court, turn };
  }
  return null;
}

export const isHere = (s: Session, id: string) => s.lanes.some((l) => l.includes(id));
/** Goes after everyone else on their court. */
export const goLater = (s: Session, id: string): Session => ({ ...s, later: [...s.later.filter((x) => x !== id), id] });
export const leave = (s: Session, id: string): Session => ({ ...s, lanes: s.lanes.map((l) => l.filter((x) => x !== id)), later: s.later.filter((x) => x !== id) });

/** Somebody who has just turned up, on the court with the fewest still to hit. */
export function turnUp(st: Store, s: Session, id: string): Session {
  if (isHere(s, id)) return s;
  const left = s.lanes.map((l) => l.filter((x) => { const p = planOf(st, x); return p && !countIn(p, s); }).length);
  const to = left.indexOf(Math.min(...left));
  return { ...s, lanes: s.lanes.map((l, i) => (i === to ? [...l, id] : l)) };
}

/** The same people on more courts or fewer. Whoever is hitting now is dealt first, so they stay where they are. */
export function redeal(st: Store, s: Session, courts: number): Session {
  const now = courtsOf(st, s);
  const deepest = Math.max(0, ...now.map((c) => c.turns.length));
  const left = Array.from({ length: deepest }, (_, i) => now.flatMap((c) => c.turns[i]?.hits.id ?? [])).flat();
  const [done, todo] = [deal(now.flatMap((c) => c.done.map((d) => d.plan.id)), courts), deal(left, courts)];
  return { ...s, lanes: todo.map((l, i) => [...done[i], ...l]) };
}

// ---- sets half done -----------------------------------------------------------------------------------------------

/** How many balls are tapped in and not finished for this player's next count. */
export const ballsIn = (s: Store, b: Book, id: string, kind: Kind) => [...(s.open ? [s.open] : []), ...b.parked].find((o) => o.id === id && o.kind === kind && !(o as Open).other)?.marks.length ?? 0;

/** Ready to tap for this player: whatever was half done for another is put down, and theirs picked up. */
export function pickUp(s: Store, b: Book, id: string): { store: Store; book: Book } {
  if (s.open?.id === id) return { store: s, book: b };
  const parked = b.parked.filter((o) => o.id !== id && o.id !== s.open?.id);
  return { store: { ...s, open: b.parked.find((o) => o.id === id) ?? null }, book: { ...b, parked: s.open && !s.open.other ? [...parked, s.open] : parked } };
}
/** Their count came another way, so the half-done one is over. */
export const putDown = (s: Store, b: Book, id: string): { store: Store; book: Book } => ({ store: s.open?.id === id ? { ...s, open: null } : s, book: b.parked.some((o) => o.id === id) ? { ...b, parked: b.parked.filter((o) => o.id !== id) } : b });

/** Two numbers typed in, or what is wrong with them. */
export function typedCount(hit: string, of: string): { hit: number; of: number } | { wrong: string; field: "hit" | "of" } {
  const whole = (v: string) => (/^\d{1,3}$/.test(v.trim()) ? Number(v) : NaN);
  const [h, n] = [whole(hit), whole(of)];
  if (!(n >= 1 && n <= TEST_BALLS)) return { wrong: `Balls hit: a whole number, 1 to ${TEST_BALLS}.`, field: "of" };
  if (!(h >= 0)) return { wrong: "Balls in: a whole number.", field: "hit" };
  if (h > n) return { wrong: `More went in than the ${n} that were hit.`, field: "hit" };
  return { hit: h, of: n };
}

// ---- what it came to ----------------------------------------------------------------------------------------------

export type Tally = {
  here: number;
  /** Everyone with a count from this session. */
  done: { plan: Plan; count: Count }[];
  /** Everyone without one. */
  left: Plan[];
  /** Every ball of theirs together. */
  hit: number;
  of: number;
  /** Some of them were counting again. */
  again: boolean;
};

export function tallyOf(s: Store, session: Session): Tally {
  const courts = courtsOf(s, session);
  const done = courts.flatMap((c) => c.done);
  const sum = (k: "hit" | "of") => done.reduce((n, d) => n + d.count[k], 0);
  return { here: courts.reduce((n, c) => n + c.all.length, 0), done, left: courts.flatMap((c) => c.turns.map((t) => t.hits)), hit: sum("hit"), of: sum("of"), again: done.some((d) => d.count.kind === "retest") };
}

/** Everyone in the team on the shot it counts now, first counts beside re-tests, whether or not they were here. */
export const movedOf = (s: Store, t: Team, now: number): Total => totalOf(s.plans.filter((p) => p.team?.id === t.id && sameAim(p.aim, t.aim)), now);

/** The first day everyone who has counted is due again, or null when nobody is due after today. */
export function dueDay(plans: readonly Plan[], now: number): number | null {
  const all = plans.flatMap((p) => nextRetest(p) ?? []).filter((at) => daysBetween(now, at) > 0);
  return all.length ? Math.max(...all) : null;
}

const and = (all: readonly string[]) => (all.length < 2 ? all.join("") : `${all.slice(0, -1).join(", ")} and ${all.at(-1)}`);
/** First names, for a chat. Two people with one first name keep the rest of it. */
export function firstNames(plans: readonly Plan[]): string {
  const short = (p: Plan) => p.player.split(" ")[0];
  return and(plans.map((p) => (plans.some((o) => o !== p && sameName(short(o), short(p))) ? p.player : short(p))));
}

/** For the team's chat: how many counted and what they got together. No player's own count is ever in it, and with fewer
 *  than three the total is left out, since it would say whose it was. */
export function sessionMessage(t: Team, session: Session, tally: Tally, moved: Total, now: number, url: string, naming: boolean): string {
  const n = tally.done.length;
  const when = daysBetween(session.at, now) === 0 ? "today" : `on ${day(session.at)}`;
  const total = n < ENOUGH ? "." : `. ${tally.hit} of ${tally.of} in, ${rate(tally)}%.`;
  const change = tally.again && moved.rows.length >= ENOUGH ? ` ${headline(moved)} ${moved.before}% in at the first count, ${moved.after}% at the re-test.` : "";
  const left = tally.left.length === 0 ? "" : naming ? ` Still to count: ${firstNames(tally.left)}.` : ` ${tally.left.length} still to count.`;
  return `${t.team.name}: ${n === tally.here && n > 2 ? `all ${n}` : `${n} of ${tally.here}`} counted ${when}${total}${change}${left} Haven't done yours? ${url}`;
}
