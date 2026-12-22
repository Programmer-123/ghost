// The fields of a plan that this page knows. A browser that saves to the coach's other devices writes them down each time
// it stores the players (../coach/touched.ts), so a page that is older than a field can't lose it for everybody.

import type { Plan } from "../coach/plan";

/** A new field added to Plan has to be added here, which TypeScript insists on. */
const ALL: Record<keyof Plan, true> = { id: true, made: true, coach: true, player: true, hand: true, aim: true, fix: true, cue: true, drill: true, gap: true, other: true, counts: true, out: true, nameOff: true, remote: true, noVideo: true, solo: true, ended: true, practice: true, lessons: true, sample: true, team: true, by: true, post: true, news: true };
export const FIELDS: readonly string[] = /* @__PURE__ */ Object.keys(ALL);
