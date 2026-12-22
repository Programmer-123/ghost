// Drills to start from. They are ours, put together from what squash coaches publish (README.md), and every number in
// them is the coach's to change.

import type { SpotId, Sport } from "./courts";
import type { Drill } from "./drill";

type Preset = Pick<Drill, "name" | "spots" | "order" | "pace" | "calls" | "sets" | "rest" | "cue"> & { id: string; about: string };
const spots = (s: string) => s.split(" ") as SpotId[];

export const PRESETS: Record<Sport, readonly Preset[]> = {
  squash: [
    { id: "learn", name: "Learn the six", about: "A first one. Walk it through", spots: spots("fr mr br bl ml fl"), order: "set", pace: 8, calls: 6, sets: 3, rest: 45, cue: "Hold the lunge for a second, then push back." },
    { id: "sides", name: "Side to side", about: "Short steps, for everyone", spots: spots("mr ml"), order: "set", pace: 5, calls: 10, sets: 4, rest: 50, cue: "One side step, then lunge." },
    { id: "back", name: "Back corners", about: "Turn, and leave room to swing", spots: spots("br bl"), order: "set", pace: 5.5, calls: 8, sets: 4, rest: 50, cue: "Turn your hips to the corner first." },
    { id: "called", name: "Six corners, called", about: "They don't know what's next", spots: spots("fl fr ml mr bl br"), order: "called", pace: 6, calls: 8, sets: 5, rest: 50, cue: "Hop on the tick, go as you land." },
    { id: "rally", name: "Like a rally", about: "Mostly the back, short rests", spots: spots("fl fr ml mr bl br"), order: "rally", pace: 5.5, calls: 6, sets: 8, rest: 25, cue: "Be still at the T before every tick." },
  ],
  tennis: [
    { id: "sides", name: "Side to side", about: "A first one, or a warm-up", spots: spots("wl wr"), order: "called", pace: 6, calls: 5, sets: 4, rest: 45, cue: "Stay balanced all the way." },
    { id: "order", name: "Six spots in order", about: "Learn the paths first", spots: spots("wr wl sr sl dr dl"), order: "set", pace: 7, calls: 6, sets: 5, rest: 45, cue: "Hop on the tick, go as you land." },
    { id: "called", name: "Six spots, called", about: "They don't know what's next", spots: spots("sl sr wl wr dl dr"), order: "called", pace: 6, calls: 7, sets: 6, rest: 45, cue: "Hop on the tick, go as you land." },
  ],
};

export const drillFrom = (sport: Sport, p: Preset, keep?: Drill): Drill => ({
  sport, name: p.name, spots: [...p.spots], order: p.order, pace: p.pace, calls: p.calls, sets: p.sets, rest: p.rest, cue: p.cue,
  say: keep?.say ?? "sides", hand: keep?.hand ?? "right", from: keep?.from ?? "", shots: {},
});
export const START: Drill = drillFrom("squash", PRESETS.squash.find((p) => p.id === "called")!);
