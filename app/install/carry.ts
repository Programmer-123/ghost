// What a player takes with them to an iPhone's Home Screen. The version there can't see what Safari saved, but its icon
// opens the address it was made from. So the screen that shows how to add it holds their plans and counts in its own
// address, after "#", where they stay on the phone. The links people send each other come in here too, by paste.

import { KEEPING } from "../keep/on";
import { decode, encode, gained, merge, parseRoute, planOf, putPlan, refresh, wasRemoved, type Plan, type Store } from "../coach/plan";

const MOST = 3; // as many as the front page lists, and the address stays short enough to open

/** The plans they're still on, newest first, and `first` ahead of the rest. */
export const liveOf = (mine: Store, first?: Plan): Plan[] => {
  const live = mine.plans.filter((p) => !p.ended && !p.sample && p.id !== first?.id).reverse();
  return first ? [first, ...live] : live;
};

/** Those plans, with every count on this phone, for the address. */
export const iconCode = (mine: Store, first?: Plan) => liveOf(mine, first).slice(0, MOST).map(encode).join(".");
export const readIcon = (code: string): Plan[] => code.split(".").map(decode).filter((p) => p !== null);

/**
 * What the icon brought, put with what is already here. The icon opens the same address every time, so this happens each
 * time too: anybody taken off since stays off, a plan the coach has since reworded keeps its new words, and a count
 * that's already in isn't added twice.
 */
export const fromIcon = (mine: Store, brought: readonly Plan[]): Store =>
  brought.reduce((s, p) => {
    if (wasRemoved(s, p)) return s;
    const known = planOf(s, p.id);
    const next = known ? merge(known, p) : p;
    return known && gained(known, next) === 0 ? s : putPlan(s, next);
  }, mine);

/** A coach signs in with a link too, a spare key or one from their other phone (../keep), and only pasting gets it here. */
const OURS = KEEPING ? /#((?:(?:plan|counts|result|team)(?:=|%3[dD])|(?:key|add)=)[\w-]+)/g : /#((?:plan|counts|result|team)(?:=|%3[dD])[\w-]+)/g;
/** The last link of ours in a pasted message, as the address after "#", or null when there isn't one. */
export const pasted = (text: string): string | null => [...text.matchAll(OURS)].at(-1)?.[1] ?? null;

/** A pasted plan put with theirs, as `#plan=` shows it: the coach's latest words, with this phone's counts. Anything
 *  else pasted leaves the store as it was, because its own screen asks first. */
export function keepPasted(mine: Store, to: string): Store {
  const route = parseRoute(`#${to}`);
  const plan = route.to === "plan" ? decode(route.code) : null;
  if (!plan) return mine;
  const known = planOf(mine, plan.id);
  return putPlan(mine, known ? refresh(known, plan) : plan);
}
