// Drills to start from. They are ours, put together from what squash coaches publish (README.md), and every number in
// them is the coach's to change.

import type { SpotId, Sport } from "./courts";
import type { Drill } from "./drill";

type Preset = Pick<Drill, "name" | "spots" | "order" | "pace" | "calls" | "sets" | "rest" | "cue"> & { id: string; about: string };
const spots = (s: string) => s.split(" ") as SpotId[];

export const PRESETS: Record<Sport, readonly Preset[]> = {
  squash: [
    { id: "four", name: "Four corners", about: "A first one, or a warm-up", spots: spots("fl fr bl br"), order: "called", pace: 7, calls: 5, sets: 4, rest: 45, cue: "Stay balanced all the way." },
    { id: "six", name: "Six corners in order", about: "Learn the paths first", spots: spots("fr fl mr ml br bl"), order: "set", pace: 6, calls: 6, sets: 6, rest: 40, cue: "Back through the T every time." },
    { id: "called", name: "Six corners, called", about: "They don't know what's next", spots: spots("fl fr ml mr bl br"), order: "called", pace: 5, calls: 9, sets: 6, rest: 45, cue: "Split on the tick, then go." },
    { id: "hard", name: "Match pace", about: "Fit players only", spots: spots("fl fr ml mr bl br"), order: "called", pace: 4, calls: 11, sets: 6, rest: 45, cue: "Quick, and still balanced." },
  ],
  tennis: [
    { id: "sides", name: "Side to side", about: "A first one, or a warm-up", spots: spots("wl wr"), order: "called", pace: 6, calls: 5, sets: 4, rest: 45, cue: "Stay balanced all the way." },
    { id: "order", name: "Six spots in order", about: "Learn the paths first", spots: spots("wr wl sr sl dr dl"), order: "set", pace: 7, calls: 6, sets: 5, rest: 45, cue: "Split on the tick, then go." },
    { id: "called", name: "Six spots, called", about: "They don't know what's next", spots: spots("sl sr wl wr dl dr"), order: "called", pace: 6, calls: 7, sets: 6, rest: 45, cue: "Split on the tick, then go." },
  ],
};

export const drillFrom = (sport: Sport, p: Preset, keep?: Drill): Drill => ({
  sport, name: p.name, spots: [...p.spots], order: p.order, pace: p.pace, calls: p.calls, sets: p.sets, rest: p.rest, cue: p.cue,
  say: keep?.say ?? "sides", hand: keep?.hand ?? "right", from: keep?.from ?? "", shots: {},
});
export const START: Drill = drillFrom("squash", PRESETS.squash[2]);
