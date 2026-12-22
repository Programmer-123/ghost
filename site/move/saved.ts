// What a browser has saved for the coach page, and how two browsers' worth of it are put together. The old address
// uses it to see if there is anything to bring, and the new one to add what comes. No page and no React, so
// saved.test.ts can run it.

import { bring } from "@/app/coach/copy";
import { PLANS_KEY, merge, parseStore, planOf, putPlan, type Store } from "@/app/coach/plan";

/** A player's own copy of their plans. The same name as in app/coach/use-page.ts; saved.test.ts checks they agree. */
export const MINE_KEY = "ghost.coach.mine.v1";
/** Set at the old address once everything saved there has reached the new one. */
export const MOVED_KEY = "ghost.coach.moved.v1";

export type Saved = { /** A coach's players, without the made-up ones. */ store: Store; /** The plans a player was sent. */ mine: Store };
/** What the old address sends: a coach's copy, as "Keep a copy" writes it, a player's plans, and the link they opened. */
export type HandOver = { ghost: "hand-over"; copy: string; mine: string; hash: string };
/** What the new address answers. */
export type Answer = { ghost: "ready" } | { ghost: "brought"; ok: boolean };

type Get = (key: string) => string | null;

export function readSaved(get: Get): Saved {
  const store = parseStore(get(PLANS_KEY));
  return { store: { ...store, plans: store.plans.filter((p) => !p.sample) }, mine: parseStore(get(MINE_KEY)) };
}
const teams = (s: Store) => s.teams ?? [];
export const anySaved = ({ store, mine }: Saved) => store.plans.length + teams(store).length + mine.plans.length > 0;

/** A coach's players here, with the ones that came added, exactly as "Bring back a copy" does it. */
export const addPlayers = (here: Store, came: Store): Store => (came.plans.length + teams(came).length ? bring(here, came) : here);

/** A player's plans here, with the ones that came added. A plan in both keeps every count from both. */
export const addMine = (here: Store, came: Store): Store =>
  came.plans.reduce((s, p) => {
    const kept = planOf(s, p.id);
    return putPlan(s, kept ? merge(kept, p) : p);
  }, here);

/** Is every plan, every count and every team in `came` also in `now`? Asked after saving, by reading back what was saved. */
export const allHere = (now: Store, came: Store) =>
  teams(came).every((t) => teams(now).some((o) => o.id === t.id)) &&
  came.plans.every((p) => {
    const kept = planOf(now, p.id);
    return kept && merge(kept, p).counts.length === kept.counts.length;
  });

/** Only ever a part of our own page: "#" and what follows. Anything else opens the front screen. */
export const ownHash = (v: unknown) => (typeof v === "string" && v.startsWith("#") ? v : "");
