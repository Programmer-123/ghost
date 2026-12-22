// What this phone remembers: the drill last set here, and the sessions done on it.

import { isSport, type Sport } from "./courts";
import { readDrill, type Drill } from "./drill";
import type { Reached, SetLog } from "./run";

export const KEPT_KEY = "ghost.ghosting.v1";
export const FELT = ["Easy", "OK", "Hard", "Very hard", "All out"] as const;
export type Done = { at: number; name: string; sport: Sport; sets: number; log: SetLog[]; stopped: boolean; /** A place in FELT. */ felt: number | null };
export type Kept = { drill: Drill | null; done: Done[] };
const MOST_DONE = 30;

const REACHED: readonly Reached[] = ["all", "most", "few"];
const whole = (v: unknown, most: number) => (typeof v === "number" && Number.isFinite(v) ? Math.min(most, Math.max(0, v)) : 0);

export function parseKept(raw: string | null): Kept {
  try {
    const v = JSON.parse(raw ?? "null") as { drill?: unknown; done?: unknown } | null;
    const done = (Array.isArray(v?.done) ? v.done : []).flatMap((x: unknown): Done[] => {
      const d = x as Partial<Record<keyof Done, unknown>> | null;
      if (!d || typeof d !== "object" || !isSport(d.sport) || !Number.isFinite(d.at) || !Array.isArray(d.log)) return [];
      const log = d.log.slice(0, 10).flatMap((l: unknown): SetLog[] => {
        const s = l as Partial<SetLog> | null;
        return s && typeof s === "object" ? [{ calls: whole(s.calls, 99), of: whole(s.of, 99), pace: whole(s.pace, 99), reached: REACHED.find((r) => r === s.reached) ?? null }] : [];
      });
      const felt = typeof d.felt === "number" && FELT[d.felt] ? d.felt : null;
      return [{ at: d.at as number, name: typeof d.name === "string" ? d.name.slice(0, 40) : "", sport: d.sport, sets: whole(d.sets, 10), log, stopped: d.stopped === true, felt }];
    });
    return { drill: readDrill(v?.drill), done: done.slice(-MOST_DONE) };
  } catch {
    return { drill: null, done: [] };
  }
}
export const addDone = (k: Kept, d: Done): Kept => ({ ...k, done: [...k.done.filter((o) => o.at !== d.at), d].slice(-MOST_DONE) });
