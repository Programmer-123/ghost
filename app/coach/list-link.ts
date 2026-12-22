// A captain's whole list in one link. An iPhone clears a page nobody has tapped for a week, and a team counts again
// after two, so the reminder a captain puts in their own calendar holds the list as well: tapping it on the day brings
// everybody back with their counts. It has every player's name and counts in it, so it's only ever put there, never in
// a message to the team. No React, so list-link.test.ts can run it.

import { nowOf, type Book, type Pair } from "./book";
import { LIMITS, b64, dropPlan, isTeam, membersOf, pack, planOf, putTeam, sameAim, teamsOf, unb64, unpack, type CountId, type Plan, type Store, type Team } from "./plan";
import { arrive, gather } from "./twins";

export type List = { /** When it was made: a count since then isn't in it. */ at: number; team: Team; plans: Plan[] };

/** The longest one that is made: about 150 players with a count each. */
const MOST = 12_000;
const MOST_PLAYERS = 200;
/** Where a packed plan keeps what is a player's own: their id, when they joined, the hand and the rest of the flags,
 *  their name and their counts. Everything else is nearly always the team's, so it's left out when it is. */
const OWN = [1, 2, 3, 5, 12] as const;
const isOwn = (i: number) => (OWN as readonly number[]).includes(i);
const MINUTE = 60_000;
const YEAR_2020 = 1_577_836_800_000;
const isTime = (v: unknown): v is number => typeof v === "number" && v >= YEAR_2020 && v < YEAR_2020 * 2.5;

/** Who goes in one: everyone on the shot the team counts now. */
const listed = (team: Team, all: readonly Plan[]) => all.filter((p) => p.team?.id === team.id && !p.ended && !p.sample && sameAim(p.aim, team.aim));

/** Null when nobody has counted, or there are too many for one link. */
export function encodeList(team: Team, all: readonly Plan[], at: number): string | null {
  const shared = pack({ ...team, by: undefined }); // a captain has their own details, and nobody else gets this link
  const plans = listed(team, all);
  if (!plans.some((p) => p.counts.length)) return null;
  const rows = plans.map((p) => {
    const v = pack({ ...p, by: undefined });
    const plain = v.length === shared.length && v.every((x, i) => isOwn(i) || JSON.stringify(x) === JSON.stringify(shared[i]));
    return plain ? OWN.map((i) => v[i]) : v;
  });
  const code = b64(JSON.stringify([Math.round(at / MINUTE), shared, ...rows]));
  return code.length <= MOST ? code : null;
}

/** The list in a link, or null when it isn't one. Checked as every link is, player by player. */
export function decodeList(code: string): List | null {
  if (code.length > MOST) return null;
  let v: unknown;
  try {
    v = JSON.parse(unb64(code));
  } catch {
    return null;
  }
  if (!Array.isArray(v) || !Array.isArray(v[1])) return null;
  const [made, shared, ...rows] = v as [unknown, unknown[], ...unknown[]];
  const at = typeof made === "number" ? Math.round(made) * MINUTE : 0;
  const team = unpack(shared);
  if (!isTime(at) || !isTeam(team)) return null;
  const plans = rows.slice(0, MOST_PLAYERS).flatMap((row) => {
    if (!Array.isArray(row)) return [];
    const p = unpack(row.length === OWN.length ? shared.map((x, i) => (isOwn(i) ? row[(OWN as readonly number[]).indexOf(i)] : x)) : row);
    return p?.team?.id === team.id && !p.sample ? [p] : [];
  });
  return plans.length ? { at, team: { ...team, player: "", counts: [] }, plans: plans.filter((p, i) => plans.findIndex((o) => o.id === p.id) === i) } : null;
}

/** What the link has for one player that this phone doesn't: all of them, or some counts. */
export type Offer = { /** As the link has them. With `late`, only the counts that are missing here. */ plan: Plan; /** How many counts, for somebody who is here. 0 = they aren't. */ late: number; /** The captain took them off this phone, so they only come back if the captain says so. */ removed: boolean };

/** A count can have become another kind here, when two entries were joined (twins.ts), so it goes by its time. */
const sameTime = (a: CountId, b: CountId) => a.at === b.at && !a.other === !b.other;

/** Everyone in it with something this phone doesn't have. It may have cleared itself since, and then had some of them
 *  back from their own links or an old copy, so whoever is here can still be short of a count. */
export function offers(s: Store, b: Book, { team, plans }: List): Offer[] {
  const gone = s.gone ?? [];
  // With the whole team gone the page says that once, for everyone who went with it. They were noted just after it.
  const whole = teamsOf(s).some((t) => t.id === team.id) ? -1 : gone.indexOf(team.id);
  return plans.flatMap((p): Offer[] => {
    const here = planOf(s, p.id) ?? planOf(s, nowOf(b, p.id));
    if (!here) {
      const off = gone.findIndex((id) => id === p.id || id === nowOf(b, p.id));
      return [{ plan: p, late: 0, removed: off >= 0 && (whole < 0 || off < whole) }];
    }
    const counts = p.counts.filter((c) => !here.out?.some((o) => sameTime(o, c)) && gather(here, [c]).counts.length > here.counts.length);
    return counts.length ? [{ plan: { ...p, player: here.player, counts }, late: counts.length, removed: false }] : [];
  });
}
/** The captain took this team off this phone, so it isn't the phone that forgot it. */
export const teamRemoved = (s: Store, { team }: List) => Boolean(s.gone?.includes(team.id));

/** The ones that were picked, each added the way a link from that player is. Whoever wasn't has been taken off, so the
 *  next time they aren't ticked. A team this phone still has keeps its own words. `joined` = plans with no counts that
 *  gave up their place to somebody who came back. */
export function bringList(s: Store, b: Book, list: List, picked: readonly Offer[]): { store: Store; book: Book; joined: Pair[] } {
  const { team } = list;
  const real = { ...s, plans: s.plans.filter((p) => !p.sample) };
  let [store, book] = [s.teams?.some((t) => t.id === team.id) ? real : putTeam(real, team), b];
  const joined: Pair[] = [];
  // Counts first: of two Sams in the link, the one who hasn't counted yet would give up their place to the other.
  for (const { plan } of [...picked].sort((x, y) => Number(!x.plan.counts.length) - Number(!y.plan.counts.length))) {
    const got = arrive(store, book, plan);
    [store, book] = [got.store, got.book];
    joined.push(...got.gone.map((id): Pair => [id, got.plan.id]));
  }
  const left = offers(s, b, list).filter((o) => !o.late && !picked.some((x) => x.plan.id === o.plan.id));
  return { store: left.reduce((next, o) => dropPlan(next, o.plan.id), store), book, joined };
}

// ---- what the last reminder had in it -----------------------------------------------------------------------------

export const REMINDERS_KEY = "ghost.coach.reminders.v1";
/** The last reminder made for a team. No names: a player's id and the times of their counts are enough to tell what has
 *  come in since. */
export type Reminded = { team: string; /** When it was made. */ at: number; /** The day it's for. */ on: number; /** Null for one with no names or counts in it. */ held: [id: string, ...at: number[]][] | null };

export const remindedOf = (team: Team, all: readonly Plan[], at: number, on: number, names: boolean): Reminded => ({ team: team.id, at, on, held: names ? listed(team, all).map((p) => [p.id, ...p.counts.map((c) => c.at)]) : null });
export const dropReminded = (all: readonly Reminded[], team: string) => all.filter((r) => r.team !== team);
export const putReminded = (all: readonly Reminded[], r: Reminded) => [...dropReminded(all, r.team), r].slice(-LIMITS.teams);

/** What is stored, checked as everything read back is. */
export function parseReminders(raw: string | null): Reminded[] {
  let v: unknown;
  try {
    v = JSON.parse(raw ?? "[]");
  } catch {
    return [];
  }
  return (Array.isArray(v) ? v : []).slice(-LIMITS.teams).flatMap((o: unknown): Reminded[] => {
    const { team, at, on, held } = (o ?? {}) as Record<string, unknown>;
    if (typeof team !== "string" || !isTime(at) || !isTime(on)) return [];
    const rows = Array.isArray(held) ? held.slice(0, LIMITS.players).flatMap((r: unknown): [string, ...number[]][] => (Array.isArray(r) && typeof r[0] === "string" ? [[r[0], ...r.slice(1, 1 + LIMITS.counts).filter(isTime)]] : [])) : null;
    return [{ team, at, on, held: rows }];
  });
}

/** What the team has now that the reminder doesn't, in a line, and whether it still has somebody who was taken off.
 *  "" when there's nothing to say, as with one that never had the list in it. */
export function sinceWords(r: Reminded, s: Store, b: Book, team: Team): string {
  if (!r.held) return "";
  const had = new Map<string, number[]>();
  for (const [id, ...at] of r.held) had.set(nowOf(b, id), [...(had.get(nowOf(b, id)) ?? []), ...at]);
  const on = listed(team, membersOf(s, team.id));
  const counts = on.reduce((n, p) => n + p.counts.filter((c) => !had.get(p.id)?.includes(c.at)).length, 0);
  const players = on.filter((p) => !had.has(p.id) && p.counts.length === 0).length; // with a count, that says it
  const off = [...had.keys()].filter((id) => !planOf(s, id)).length;
  const news = [counts ? `${counts} ${counts === 1 ? "count" : "counts"}` : "", players ? `${players} new ${players === 1 ? "player" : "players"}` : ""].filter(Boolean).join(" and ");
  return [news && `${news} since your reminder.`, off ? `${off} ${off === 1 ? "player you removed is" : "players you removed are"} still in your reminder.` : ""].filter(Boolean).join(" ");
}
