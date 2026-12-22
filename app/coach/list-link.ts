// A captain's whole list in one link. An iPhone clears a page nobody has tapped for a week, and a team counts again
// after two, so the reminder a captain puts in their own calendar holds the list as well: tapping it on the day brings
// everybody back with their counts. It has every player's name and counts in it, so it's only ever put there, never in
// a message to the team. No React, so list-link.test.ts can run it.

import { nowOf, type Book } from "./book";
import { b64, isTeam, pack, planOf, putPlan, putTeam, sameAim, teamsOf, unb64, unpack, type Plan, type Store, type Team } from "./plan";
import { takenOff } from "./twins";

export type List = { team: Team; plans: Plan[] };

/** The longest one that is made: about 150 players with a count each. */
const MOST = 12_000;
const MOST_PLAYERS = 200;
/** Where a packed plan keeps what is a player's own: their id, when they joined, the hand and the rest of the flags,
 *  their name and their counts. Everything else is nearly always the team's, so it's left out when it is. */
const OWN = [1, 2, 3, 5, 12] as const;
const isOwn = (i: number) => (OWN as readonly number[]).includes(i);

/** Everyone on the shot the team counts now. Null when there is nobody, or too many for one link. */
export function encodeList(team: Team, all: readonly Plan[]): string | null {
  const shared = pack(team);
  const plans = all.filter((p) => p.team?.id === team.id && !p.ended && !p.sample && sameAim(p.aim, team.aim));
  if (!plans.some((p) => p.counts.length)) return null;
  const rows = plans.map((p) => {
    const v = pack(p);
    const plain = v.length === shared.length && v.every((x, i) => isOwn(i) || JSON.stringify(x) === JSON.stringify(shared[i]));
    return plain ? OWN.map((i) => v[i]) : v;
  });
  const code = b64(JSON.stringify([shared, ...rows]));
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
  if (!Array.isArray(v) || !Array.isArray(v[0])) return null;
  const [shared, ...rows] = v as [unknown[], ...unknown[]];
  const team = unpack(shared);
  if (!isTeam(team)) return null;
  const plans = rows.slice(0, MOST_PLAYERS).flatMap((row) => {
    if (!Array.isArray(row)) return [];
    const p = unpack(row.length === OWN.length ? shared.map((x, i) => (isOwn(i) ? row[(OWN as readonly number[]).indexOf(i)] : x)) : row);
    return p?.team?.id === team.id && !p.sample ? [p] : [];
  });
  return plans.length ? { team: { ...team, player: "", counts: [] }, plans: plans.filter((p, i) => plans.findIndex((o) => o.id === p.id) === i) } : null;
}

/** Who in it this phone doesn't have. Somebody it has is left as they are: what is here is as new as the link or newer.
 *  One the captain removed stays removed, unless the whole team is gone and they're being asked about all of it. */
export function missing(s: Store, b: Book, { team, plans }: List): Plan[] {
  const here = teamsOf(s).some((t) => t.id === team.id);
  return plans.filter((p) => !planOf(s, p.id) && !planOf(s, nowOf(b, p.id)) && !(here && takenOff(s, b, p)));
}
/** The captain took this team off this phone, so it isn't the phone that forgot it. */
export const teamRemoved = (s: Store, { team }: List) => Boolean(s.gone?.includes(team.id));

/** The team and whoever was missing, put back. A team this phone still has keeps its own words. */
export function bringList(s: Store, b: Book, list: List): Store {
  const real = { ...s, plans: s.plans.filter((p) => !p.sample) };
  return missing(s, b, list).reduce(putPlan, s.teams?.some((t) => t.id === list.team.id) ? real : putTeam(real, list.team));
}
