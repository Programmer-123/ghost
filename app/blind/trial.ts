// The blind check's sums: which swing is put beside which, what the picks add up to, and what may be said about it.
// Old and new are paired and shuffled by the phone's own random numbers, and nothing that says which is which reaches
// the screen until every pick is in. No browser calls beyond those random numbers, so trial.test.ts can run it.

export type Age = "old" | "new";
/** Two swings side by side: which of each video's, and which one stands first. */
export type Pair = { old: number; new: number; first: Age };
/** What was picked for each pair. null = they couldn't tell the two apart. */
export type Pick = Age | null;

/** The most pairs asked for: enough to be sure of a clear change, few enough to do in a few minutes. */
export const MOST_PAIRS = 12;
/** With fewer picks than this, not even all of them the same way is more than luck gives. */
export const FEWEST_PICKS = 6;

/** A fair whole number from 0 up to `n`, without it. */
export function fair(n: number): number {
  const top = Math.floor(2 ** 32 / n) * n, one = new Uint32Array(1);
  do crypto.getRandomValues(one); while (one[0] >= top);
  return one[0] % n;
}
function shuffled(n: number, any: (n: number) => number): number[] {
  const all = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i -= 1) {
    const j = any(i + 1);
    [all[i], all[j]] = [all[j], all[i]];
  }
  return all;
}
/** Every swing is used once at most. Which stands first is a coin toss for each pair, so always picking the first proves nothing. */
export function deal(old: number, now: number, any = fair): Pair[] {
  const [a, b] = [shuffled(old, any), shuffled(now, any)];
  return Array.from({ length: Math.min(old, now, MOST_PAIRS) }, (_, i) => ({ old: a[i], new: b[i], first: any(2) ? "old" : "new" }));
}

/** What about a video could show through in its shapes, that has nothing to do with the swings in it. */
export type Filmed = {
  /** Which way they swing across the picture: 1 right, -1 left, 0 when it's neither. */
  way: -1 | 0 | 1;
  /** The share of pictures in which part of the player runs off the edge. */
  cut: number;
  fps: number;
};
/** The ways two videos were filmed that would give one away: "side" makes it hopeless, the others are worth a warning. */
export type Tell = "side" | "cut" | "speed";
export function tells(a: Filmed, b: Filmed): Tell[] {
  const all: Tell[] = [];
  if (a.way * b.way < 0) all.push("side");
  if (Math.abs(a.cut - b.cut) > 0.25) all.push("cut");
  if (Math.max(a.fps, b.fps) > 1.5 * Math.min(a.fps, b.fps)) all.push("speed"); // a fast racket is a smear at 30 a second and sharp at 240
  return all;
}

/** How often guessing gets this far from half and half or further, either way: the exact sign test. */
export function luck(picked: number, of: number): number {
  const far = Math.max(picked, of - picked);
  let ways = 1, sum = 0;
  for (let k = of; k >= 0; k -= 1) {
    if (k >= far) sum += ways;
    ways = (ways * k) / (of - k + 1);
  }
  return Math.min(1, (2 * sum) / 2 ** of);
}

export type Score = { new: number; of: number; skipped: number; means: "new" | "old" | "luck" | "few" };
export function scoreOf(picks: readonly Pick[]): Score {
  const made = picks.filter((p) => p !== null), n = made.filter((p) => p === "new").length, of = made.length;
  const means = of < FEWEST_PICKS ? "few" : luck(n, of) > 0.05 ? "luck" : n > of / 2 ? "new" : "old";
  return { new: n, of, skipped: picks.length - of, means };
}

/** A blind check that has been done, as it's kept. */
export type Done = {
  at: number;
  /** What the picker was asked to look for. */
  cue: string;
  picks: Pick[];
  /** They said they could tell which swings were new, so it wasn't blind. */
  told: boolean;
  /** The two videos, old first, by a mark that only knows them again. */
  videos: [string, string];
};

const CUE_MOST = 200;
/** One read back from a file, which can come from anyone, or null when it can't be one. */
export function readDone(v: unknown): Done | null {
  const o = (v && typeof v === "object" ? v : {}) as Record<string, unknown>;
  const picks = Array.isArray(o.picks) ? o.picks.slice(0, MOST_PAIRS) : [];
  const [old, now] = Array.isArray(o.videos) ? o.videos.map((m) => (typeof m === "string" ? m.slice(0, 40) : "")) : [];
  if (typeof o.at !== "number" || !(o.at >= 0 && o.at <= 1e14) || !picks.length || !picks.every((p): p is Pick => p === "old" || p === "new" || p === null)) return null;
  return { at: o.at, cue: typeof o.cue === "string" ? o.cue.slice(0, CUE_MOST) : "", picks, told: o.told !== false, videos: [old ?? "", now ?? ""] };
}
