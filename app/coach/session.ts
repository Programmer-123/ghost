// A team counting together, now: who is here, which court each of them is on, whose turn it is there, and what it all
// came to. On a court one player hits while the next one taps, then they move along, so everyone hits once and taps
// once. A court moves on by itself when that player's count is in, however it came: tapped on the captain's phone,
// typed in, or opened from the player's own link. Nothing here knows how long anything takes, because nobody has timed
// it. No React, so session.test.ts can run it.

import { LONG_MS, MOST_COURTS, typed, type Book, type Pair, type Session, type Setup } from "./book";
import { KINDS, LIMITS, TEST_BALLS, asTeam, ballsFor, clean, clock, daysBetween, firstOf, joined, nextRetest, planOf, putPlan, rate, retestOf, sameAim, sameName, stateOf, tapped, type Count, type CountId, type Hand, type Kind, type Plan, type Store, type Team } from "./plan";
import { AS_SET, practiceNow } from "./practice";
import { stepWords } from "./practice-words";
import { ENOUGH, headline, totalOf, type Total } from "./record";
import { KIND_WORDS, capital, day, retestName, sportOf } from "./words";

/** What a place to hit from is called. */
export function placeWords(t: Pick<Plan, "aim">): { one: string; many: string } {
  const sport = sportOf(t);
  return sport === "golf" ? { one: "bay", many: "bays" } : sport === "other" ? { one: "station", many: "stations" } : { one: "court", many: "courts" };
}

// ---- who is here --------------------------------------------------------------------------------------------------

/** Names out of whatever was typed or pasted: commas, "and" or new lines between them, a numbered list, or lines copied
 *  out of a chat, where the name is whoever sent it. No blanks and no name twice. */
export function namesIn(text: string): string[] {
  const out: string[] = [];
  for (const line of text.split(/[\n\r\u2028\u2029]+/)) {
    const said = /^\s*\[[^\]]{5,40}\]\s*~?\s*([^:]{1,60}):/.exec(line); // "[22/12/2026, 18:01] Sam: I'm in"
    // "and" only as a word of its own, so Andy and Ferdinand keep theirs. No look-behind: an older iPhone can't read one.
    for (const part of said ? [said[1]] : line.replace(/(^|[\s,;&])and(?=[\s,;&]|$)/gi, "$1,").split(/[,;&\t]+/)) {
      const name = clean(clean(part, 200).replace(/^(?:\d{1,3}\s*[.):]\s*|[-*•–·]+\s*)/u, ""), LIMITS.name).trim();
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
export const isLive = (s: Session | undefined, now: number): s is Session => Boolean(s && !s.over && now - s.at < LONG_MS && s.at - now < LONG_MS);

/** The setup as it was left, or a new one: everyone ticked, on as many courts as last time. */
export function setupOf(b: Book, s: Store, t: Team): Setup {
  const last = sessionOf(b, t.id)?.lanes.length;
  const kept = b.setups.find((x) => x.team === t.id);
  return kept ?? { team: t.id, courts: last ?? (peopleOf(s, t).length > 3 ? 2 : 1), off: [], names: [], left: [] };
}

/** Names put on the list, and out of the box. One that is there already is ticked instead. */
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
  const next: Setup = { ...setup, names: [...setup.names, ...added], off: setup.off.filter((k) => !keys.has(k) && !added.some((n) => typed(n) === k)) };
  delete next.text;
  return { setup: next, added, had };
}

export const tickedOf = (s: Store, t: Team, setup: Setup) => peopleOf(s, t, setup.names).filter((p) => !setup.off.includes(p.key));

// ---- the courts ---------------------------------------------------------------------------------------------------

/** Dealt out one at a time, so no court has more than one player over another. */
export function deal<T>(all: readonly T[], courts: number): T[][] {
  const lanes = Array.from({ length: Math.min(MOST_COURTS, Math.max(1, courts)) }, () => [] as T[]);
  all.forEach((x, i) => lanes[i % lanes.length].push(x));
  return lanes;
}

/** Somebody's plan on this team's shot: the one they have, with what the team is asked for now, or a new one. */
const planFor = (t: Team, { plan, last, name }: Person, hand: Hand = "right"): Plan => (plan ? asTeam(plan, t) : joined(t, name, last?.hand ?? hand));

/** The people ticked become players and are put on courts. `early` = the captain says a re-test due soon is today's. */
export function begin(s: Store, t: Team, setup: Setup, early = false): { store: Store; session: Session } | null {
  const plans = tickedOf(s, t, setup).map((p) => planFor(t, p, setup.left.includes(p.name) ? "left" : "right"));
  if (plans.length === 0) return null;
  return { store: plans.reduce(putPlan, s), session: { team: t.id, at: clock(), lanes: deal(plans.map((p) => p.id), setup.courts), later: [], ...(early ? { early: true as const } : {}) } };
}

/** This player's count from this session. A first count or a re-test they made earlier the same day is it too: whoever
 *  counted while the captain was still typing names has done theirs. Practice is no stand-in for a first count, so a
 *  player whose first one was taken out still has it to do. */
export function countIn(p: Plan, { at }: Session): Count | undefined {
  const own = p.counts.filter((c) => !c.other && c.at < at + LONG_MS && (c.at >= at || (c.kind !== "practice" && daysBetween(c.at, at) === 0)));
  return own.filter((c) => c.kind !== "practice").at(-1) ?? (firstOf(p) ? own.at(-1) : undefined);
}

/** How many days before it's due a re-test can be counted, when the captain says so. */
export const EARLY_DAYS = 3;
/** Their re-test isn't due yet, but it's close enough for the captain to have it today. */
export function soon(p: Plan, now: number): boolean {
  const [due, last] = [nextRetest(p), retestOf(p) ?? firstOf(p)];
  if (due === null || !last) return false;
  const days = daysBetween(now, due);
  return days > 0 && days <= EARLY_DAYS && daysBetween(last.at, now) > EARLY_DAYS;
}

/** What somebody standing here counts now, by the rules every screen goes by (stateOf). One whose fix is still to come
 *  counts what they would with it: they're on court now. A re-test that is due soon is counted now only when the
 *  captain has said so for this session (`early`). */
export function kindNow(p: Plan, now: number, early = false): Kind {
  const s = stateOf(p.cue ? p : { ...p, cue: "To come." }, now);
  return s === "start" ? "first" : s === "retest" || (early && soon(p, now)) ? "retest" : "practice";
}

/** "Re-test, 40 balls": which count it is and how long, so nobody finds out after they've hit it. */
export const kindLine = (p: Plan, kind: Kind) => `${kind === "retest" ? retestName(p) : KIND_WORDS[kind]}, ${ballsFor(kind)} balls`;

/** The same, with what else it takes to hit it: how this practice is set up, and which day their re-test is. */
export function whatNow(p: Plan, kind: Kind): string {
  const [now, due] = kind === "practice" ? [practiceNow(p), nextRetest(p)] : [null, null];
  return `${kindLine(p, kind)}.${now && now.step !== AS_SET ? ` ${stepWords(p, now.step).name}.` : ""}${due === null ? "" : ` ${retestName(p)} due ${day(due)}.`}`;
}

/** "Deb's re-test is due on 21 Jan.", for the captain to say whether today is it. */
export function soonWords(plans: readonly Plan[]): string {
  const due = plans.flatMap((p) => nextRetest(p) ?? []);
  const last = day(Math.max(...due));
  if (plans.length === 1) return `${plans[0].player || "One player"}'s re-test is due on ${last}.`;
  return `${plans.length} re-tests are due ${day(Math.min(...due)) === last ? "on" : "by"} ${last}.`;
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

/** Players who weren't in the session, by the keys peopleOf gives them or as names typed in. */
export function bringIn(st: Store, t: Team, s: Session, { key, text = "", hand }: { key?: string; text?: string; hand?: Hand }): { store: Store; session: Session; who: Plan[] } {
  const names = namesIn(text);
  const them = peopleOf(st, t, names).filter((p) => (key ? p.key === key : names.some((n) => sameName(n, p.name))));
  let [store, session] = [st, s];
  const who = them.map((p) => planFor(t, p, hand)).filter((p) => !isHere(s, p.id));
  for (const p of who) {
    store = putPlan(store, p);
    session = turnUp(store, session, p.id);
  }
  return { store, session, who };
}

/** The session with this player in it, when the count that has just come in is part of it. One on the shot the team had
 *  before, or on a plan that has ended, isn't: it goes on their own list and nowhere near tonight's total. */
export function seat(st: Store, t: Team | undefined, s: Session | undefined, p: Plan, now: number): Session | null {
  if (!t || !isLive(s, now) || p.ended || !sameAim(p.aim, t.aim)) return null;
  return countIn(p, s) || isHere(s, p.id) ? turnUp(st, s, p.id) : null;
}

/** Every plan that has stood for the same person as this one since the session started. */
function kinOf(moved: readonly Pair[], id: string): string[] {
  const ids = [id];
  for (let i = 0; i < ids.length; i += 1) ids.push(...moved.filter((m) => m.includes(ids[i])).flat().filter((x, j, all) => !ids.includes(x) && all.indexOf(x) === j));
  return ids.slice(1);
}

/**
 * The captain has changed the shot while people are on court. Everyone still here counts the new one, from the start:
 * on the plan they have for it, or a new one. What they had counted or half counted tonight stays where it was made,
 * on the shot it was made at (beforeOf), and changing back finds it again. When everybody had finished, that session is
 * over and its result stays as it is.
 */
export function onShot(st: Store, t: Team, s: Session): { store: Store; session: Session } {
  const here = s.lanes.flat().flatMap((id) => planOf(st, id) ?? []);
  if (here.every((p) => sameAim(p.aim, t.aim))) return { store: st, session: s };
  if (tallyOf(st, s).left.length === 0) return { store: st, session: { ...s, over: true } };
  let [store, moved] = [st, s.moved ?? []];
  const now = new Map<string, string>();
  for (const p of here.filter((o) => !sameAim(o.aim, t.aim))) {
    const kin = kinOf(moved, p.id).flatMap((id) => planOf(st, id) ?? []).filter((o) => sameAim(o.aim, t.aim));
    const named = st.plans.filter((o) => p.player && o.team?.id === t.id && !o.ended && sameName(o.player, p.player));
    const theirs = named.filter((o) => sameAim(o.aim, t.aim));
    // A name is enough to know them by only while one person has it. Anyone else starts a plan of their own.
    const known = kin.find((o) => !o.ended) ?? (theirs.length === 1 && named.filter((o) => sameAim(o.aim, p.aim)).length < 2 ? theirs[0] : kin[0]);
    // A name typed in tonight that nobody has counted for just changes shot. Nothing is left behind on the wrong one.
    const spare = p.counts.length === 0 && !p.out && KINDS.every((k) => !tapped(st, p.id, k));
    const next = known ? asTeam(known.ended ? { ...known, ended: undefined } : known, t) : { ...joined(t, p.player, p.hand), ...(spare ? { id: p.id } : {}) };
    if (known && spare) store = { ...store, plans: store.plans.filter((o) => o.id !== p.id) };
    store = putPlan(store, next);
    now.set(p.id, next.id);
    if (!spare) moved = [...moved, [p.id, next.id]];
  }
  const to = (all: string[]) => all.map((id) => now.get(id) ?? id);
  const seen = new Set<string>();
  const session: Session = { ...s, lanes: s.lanes.map((l) => to(l).filter((id) => !seen.has(id) && seen.add(id))), later: to(s.later), ...(moved.length ? { moved } : {}) };
  delete session.early; // the captain said "re-test today" about the shot before
  return { store, session };
}

/** What was done tonight on a shot the captain has since changed: counts that are in, and sets left half done. */
export function beforeOf(s: Store, t: Team, session: Session): { done: { plan: Plan; count: Count }[]; open: { plan: Plan; kind: Kind; n: number }[] } {
  const plans = [...new Set((session.moved ?? []).flat())].flatMap((id) => planOf(s, id) ?? []).filter((p) => !isHere(session, p.id) && !sameAim(p.aim, t.aim));
  return {
    done: plans.flatMap((plan) => {
      const count = countIn(plan, session);
      return count ? [{ plan, count }] : [];
    }),
    open: plans.filter((p) => !countIn(p, session)).flatMap((plan) => KINDS.flatMap((kind) => {
      const n = tapped(s, plan.id, kind);
      return n ? [{ plan, kind, n }] : [];
    })),
  };
}

/** A session put away with people still to count, on the day it was started. A tap on the wrong button can be taken back. */
export const canCarryOn = (st: Store, s: Session | undefined, now: number): s is Session => Boolean(s?.over && isLive({ ...s, over: undefined }, now) && tallyOf(st, s).left.length > 0);
/** Back to it, on whatever shot the team counts now. */
export function carryOn(st: Store, t: Team, s: Session): { store: Store; session: Session } {
  const back: Session = { ...s };
  delete back.over;
  return onShot(st, t, back);
}

/** The same people on more courts or fewer. Whoever is hitting now is dealt first, so they stay where they are. */
export function redeal(st: Store, s: Session, courts: number): Session {
  const now = courtsOf(st, s);
  const deepest = Math.max(0, ...now.map((c) => c.turns.length));
  const left = Array.from({ length: deepest }, (_, i) => now.flatMap((c) => c.turns[i]?.hits.id ?? [])).flat();
  const [done, todo] = [deal(now.flatMap((c) => c.done.map((d) => d.plan.id)), courts), deal(left, courts)];
  return { ...s, lanes: todo.map((l, i) => [...done[i], ...l]) };
}

// ---- typed in ------------------------------------------------------------------------------------------------------

/** Two numbers typed in, or what is wrong with them. */
export function typedCount(hit: string, of: string): { hit: number; of: number } | { wrong: string; field: "hit" | "of" } {
  const whole = (v: string) => (/^\d{1,3}$/.test(v.trim()) ? Number(v) : NaN);
  const [h, n] = [whole(hit), whole(of)];
  if (!(n >= 1 && n <= TEST_BALLS)) return { wrong: `Balls hit: a whole number, 1 to ${TEST_BALLS}.`, field: "of" };
  if (!(h >= 0)) return { wrong: "Balls in: a whole number.", field: "hit" };
  if (h > n) return { wrong: `More went in than the ${n} that were hit.`, field: "hit" };
  return { hit: h, of: n };
}

/** Those two numbers as a count of the kind the row said it was. A practice count keeps the step it was made on, as one
 *  that was tapped does. */
export function typedIn(p: Plan, kind: Kind, hit: number, of: number): Count {
  const step = kind === "practice" ? practiceNow(p)?.step : undefined;
  return { at: clock(), kind, hit, of, ...(step === undefined ? {} : { step }) };
}

/** Nobody hits two sets on two phones in this time. */
const SAME_SET_MS = 10 * 60_000;
/** What another phone has sent that isn't here. A count the captain took out stays out. And a practice count typed in
 *  here, then sent by the player as well, is one set: the same score a few minutes apart, where each phone has one that
 *  the other hasn't. Two counts made on one phone are always two. */
export function unseen(p: Plan, sent: readonly Count[]): Count[] {
  const at = (a: CountId, b: CountId) => a.at === b.at && !a.other === !b.other;
  const news = sent.filter((c) => !p.out?.some((o) => at(o, c)));
  for (const mine of p.counts.filter((c) => c.kind === "practice" && !sent.some((o) => at(o, c)))) {
    const twins = news.filter((c) => c.kind === "practice" && c.hit === mine.hit && c.of === mine.of && Math.abs(c.at - mine.at) <= SAME_SET_MS && !p.counts.some((o) => at(o, c)));
    if (twins.length) news.splice(news.indexOf(twins.reduce((a, b) => (Math.abs(b.at - mine.at) < Math.abs(a.at - mine.at) ? b : a))), 1);
  }
  return news;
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

const NAMES: Record<Kind, [one: string, many: string]> = { first: ["first count", "first counts"], retest: ["re-test", "re-tests"], practice: ["practice count", "practice counts"] };
/** What a total is made of: "Re-tests.", or "5 re-tests and 1 practice count." */
export function kindsIn(done: Tally["done"]): string {
  const some = (["first", "retest", "practice"] as const).map((k) => ({ k, n: done.filter((d) => d.count.kind === k).length })).filter((x) => x.n > 0);
  const named = ({ k, n }: { k: Kind; n: number }) => NAMES[k][n === 1 ? 0 : 1];
  return `${some.length === 1 ? capital(named(some[0])) : and(some.map((x) => `${x.n} ${named(x)}`))}.`;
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
  return `${t.team.name}: ${n === tally.here && n > 2 ? `all ${n}` : `${n} of ${tally.here}`} counted ${when}${total}${change}${left} ${tally.left.length ? "Haven't done yours?" : "Weren't there? Count yours:"} ${url}`;
}
