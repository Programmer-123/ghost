// What a talk clip decides without a browser: which kind of file is safe to make, how the working screen shares out a
// phone, where a finger on the bar takes the video, which lines show at a moment, and what is said when something goes
// wrong. No React and no browser calls, so clip.test.ts can run it.

import type { Mark, Point } from "../coach/frame";

// ---- the file -----------------------------------------------------------------------------------------------------

/** The longest a clip can be, ms. Coaches say 30 to 60 seconds does it, and that a recap runs 2 to 3 minutes. */
export const MOST_MS = 180_000;
/** Anything shorter was two taps by mistake. */
export const LEAST_MS = 900;
/** The last stretch counts down, so nobody is cut off in the middle of a word. */
export const LAST_S = 10;

const H264 = "video/mp4;codecs=avc1.42E01E";
/**
 * The kind of file to ask for: H.264 pictures and AAC sound in an MP4, which WhatsApp and every phone play. Null when
 * this browser can't make one. Chrome answers yes to a bare "video/mp4" too, and then writes VP9 and Opus into it
 * (seen in Chromium 158), so that is only asked of a browser that knows no VP9 in MP4: an older Safari.
 */
export function pickType(can: (type: string) => boolean, voice: boolean): string | null {
  const best = voice ? `${H264},mp4a.40.2` : H264;
  if (can(best)) return best;
  return can("video/mp4") && !can("video/mp4;codecs=vp9") ? "video/mp4" : null;
}

/** How sharp the picture is, on its short side in pixels, and how much of the file it may fill, bits a second. */
export type Grade = { short: number; bits: number };
export const SOUND_BITS = 64_000;
/** At most 11 MB for a minute and 33 MB for three. A phone that can't keep up gets the smaller one: a rougher picture
 *  is better than a jerky one. */
export const GRADES = { full: { short: 720, bits: 1_400_000 }, light: { short: 540, bits: 1_000_000 } } as const satisfies Record<string, Grade>;
/** What a second of clip can take up, MB. */
export const mbFor = (ms: number, bits: number) => ((bits + SOUND_BITS) * ms) / 8e9;

/** The picture's size in the clip: `short` on its short side, both even, which H.264 needs. Never bigger than it was. */
export function sizeFor(w: number, h: number, short: number): { w: number; h: number } {
  const k = Math.min(1, short / Math.min(w, h));
  const even = (n: number) => Math.max(16, Math.round((n * k) / 2) * 2);
  return { w: even(w), h: even(h) };
}

/** Gaps between the pictures drawn, ms, the usual one first. A phone that is late with them draws fewer, evenly, so the
 *  voice always has the time it needs. */
export const GAPS = [33, 50, 66] as const;
/** The gap to use next, from how long the last few really took. It only ever grows while a clip is being made. */
export const nextGap = (gap: number, took: number): number => (took > gap * 1.35 ? (GAPS.find((g) => g > gap) ?? gap) : gap);

/** "regroove-clip-22-dec.mp4". No player's name in it: a file goes further than a chat. */
export const fileName = (brand: string, day: string) => `${brand}-clip-${day.toLowerCase().replace(/[^a-z0-9]+/g, "-")}.mp4`;

/** "0:34", and "3:00". */
export const clock = (ms: number) => `${Math.floor(ms / 60_000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, "0")}`;
/** What the timer reads: the time so far, then the seconds left. */
export const timer = (ms: number) => (MOST_MS - ms > LAST_S * 1000 ? clock(ms) : `${Math.max(0, Math.ceil((MOST_MS - ms) / 1000))} left`);
/** "0:34 · 6 MB": how big it is before it's sent, because a video too big to send is no use. */
export const sizeWords = (ms: number, bytes: number) => `${clock(ms)} · ${bytes < 950_000 ? "under 1" : Math.round(bytes / 1e6)} MB`;

// ---- the working screen -------------------------------------------------------------------------------------------

/**
 * Where the controls go round the picture: down its `sides` when it is tall on a tall phone, in `rows` under it when it
 * is wide or there is height to spare, and `beside` it on a phone on its side or a laptop.
 */
export type Fit = { as: "sides" | "rows" | "beside"; w: number; h: number };
/** What the controls take, px. The same numbers are in the grid in studio.tsx. */
export const ROOM = { side: 56, top: 48, tools: 56, bar: 48, deck: 96, gap: 8 } as const;
export const panelOf = (W: number) => Math.round(Math.min(320, Math.max(228, W * 0.27)));

/** The way round that leaves the biggest picture in a screen `W` by `H`. `shape` is the picture's width over its height. */
export function fit(W: number, H: number, shape: number): Fit {
  const inside = (as: Fit["as"], w: number, h: number): Fit => {
    const wide = Math.max(0, Math.min(w, h * shape));
    return { as, w: Math.floor(wide), h: Math.floor(wide / shape) };
  };
  const { side, top, tools, bar, deck, gap } = ROOM;
  if (W > H * 1.15) return inside("beside", W - panelOf(W) - 3 * gap, H - bar - 2 * gap);
  const [sides, rows] = [inside("sides", W - 2 * side, H - bar - deck - 2 * gap), inside("rows", W, H - top - tools - bar - deck - 2 * gap)];
  return sides.w > rows.w ? sides : rows;
}

// ---- finding a moment ---------------------------------------------------------------------------------------------

/** A finger slower than this, px a second, is looking for one frame. */
const SLOW = 40, FAST = 260;
/**
 * Where a drag along the bar takes the video. A quick finger covers the clip as far as it goes along the bar; a slow one
 * goes a fifth as far, so one frame can be found with a thumb in a clip of any length.
 */
export function dragTo(at: number, dx: number, dt: number, wide: number, long: number): number {
  const speed = (Math.abs(dx) / Math.max(1, dt)) * 1000;
  const reach = 0.2 + 0.8 * Math.min(1, Math.max(0, (speed - SLOW) / (FAST - SLOW)));
  return hold(at + (dx / Math.max(1, wide)) * long * reach, long);
}
const hold = (t: number, long: number) => Math.min(Math.max(0, t), Math.max(0, long));

/** A tap on the bar near a moment that was drawn on goes to exactly that moment. `reach` is in seconds. */
export function snapTo(t: number, moments: readonly number[], reach: number): number {
  const near = [...moments].sort((a, b) => Math.abs(a - t) - Math.abs(b - t))[0];
  return near !== undefined && Math.abs(near - t) <= reach ? near : t;
}

// ---- what is drawn ------------------------------------------------------------------------------------------------

/** A line, and the moment of the video it belongs to. Null = it stays on whatever the video does. */
export type Stroke = Mark & { when: number | null };

/** The lines on the picture at a moment: the ones drawn on this very frame, while it's stopped, and the ones that stay. */
export const showing = (strokes: readonly Stroke[], at: number, still: boolean, step: number): Stroke[] =>
  strokes.filter((s) => s.when === null || (still && Math.abs(s.when - at) < step * 0.55));

/** The moments with something drawn on them, for the bar. */
export const moments = (strokes: readonly Stroke[]): number[] => [...new Set(strokes.flatMap((s) => (s.when === null ? [] : [s.when])))].sort((a, b) => a - b);

/** The lines in `on` stay on, or belong to this moment again. */
export const keepOn = (strokes: readonly Stroke[], on: readonly Stroke[], keep: boolean, at: number): Stroke[] =>
  strokes.map((s) => (on.includes(s) ? { ...s, when: keep ? null : at } : s));

/** How far a path may stray from the line between its ends, as a share of that line, and still have been meant as one. */
const STRAIGHT = 0.045;
/**
 * What a finger meant. A path that hardly bends was a straight line, and is drawn as one; anything else stays as it was
 * drawn. So nobody has to choose a tool with a ball machine running. `shape` is the picture's width over its height.
 */
export function tidied(path: readonly Point[], shape: number): Pick<Mark, "tool" | "at"> {
  const at = [...path];
  const [a, b] = [at[0], at[at.length - 1]];
  const [dx, dy] = [(b[0] - a[0]) * shape, b[1] - a[1]];
  const long = Math.hypot(dx, dy);
  const strays = long > 0 && at.some(([x, y]) => Math.abs((x - a[0]) * shape * dy - (y - a[1]) * dx) / long > long * STRAIGHT);
  // Out and back along one line never strays from it, and wasn't one.
  const far = at.reduce((n, p, i) => (i ? n + Math.hypot((p[0] - at[i - 1][0]) * shape, p[1] - at[i - 1][1]) : 0), 0);
  return long > 0 && !strays && far < long * 1.25 ? { tool: "line", at: [a, b] } : { tool: "pen", at };
}

// ---- close up -----------------------------------------------------------------------------------------------------

/** What of the picture shows: how far in, and the point of it in the middle. The window has the picture's own shape. */
export type Look = { zoom: number; x: number; y: number };
export const ALL: Look = { zoom: 1, x: 0.5, y: 0.5 };
export const CLOSEST = 5;
const within = ({ zoom, x, y }: Look): Look => {
  const z = Math.min(CLOSEST, Math.max(1, zoom));
  const room = 0.5 / z;
  const keep = (n: number) => Math.min(1 - room, Math.max(room, n));
  return { zoom: z, x: keep(x), y: keep(y) };
};
/** The point of the picture under (px, py) of the window, all 0 to 1. */
export const under = (l: Look, px: number, py: number): Point => [l.x + (px - 0.5) / l.zoom, l.y + (py - 0.5) / l.zoom];
/** Closer by `by`, with what was under (px, py) now under (qx, qy): two fingers can pinch and drag at once. */
export function pinch(l: Look, by: number, px: number, py: number, qx = px, qy = py): Look {
  const zoom = Math.min(CLOSEST, Math.max(1, l.zoom * by));
  const [x, y] = under(l, px, py);
  return within({ zoom, x: x - (qx - 0.5) / zoom, y: y - (qy - 0.5) / zoom });
}
/** A double tap: in on what was tapped, or back out to all of it. */
export const tapped = (l: Look, px: number, py: number): Look => (l.zoom > 1.05 ? ALL : pinch(l, 2.2, px, py, 0.5, 0.5));

// ---- what is said -------------------------------------------------------------------------------------------------

/** Why a recording ended, when nobody tapped stop. */
export type Ended = "stop" | "full" | "away" | "mic" | "broke";
/** Whether there is a voice on it: there is, there was a microphone but it picked nothing up, or it was made without. */
export type Voice = "yes" | "silent" | "none";

/** Said over the clip when it isn't what the coach meant to make. */
export function endedWords(why: Ended, voice: Voice, cut: boolean): string | null {
  if (cut) return "This phone lost the end of it. Watch it through before you send it, or do it again.";
  if (why === "away") return "The recording stopped when you left the page. This is everything up to then.";
  if (why === "mic") return "Something else took the microphone, so the recording stopped. This is everything up to then.";
  if (why === "broke") return "The recording stopped early. This is everything up to then.";
  if (voice === "silent") return "The microphone didn't pick anything up. Check nothing is covering it, then do it again.";
  if (why === "full") return "That's three minutes, the longest a clip can be.";
  return null;
}

/** Why there's no microphone, from the name of the error the browser gives. */
export type NoMic = "refused" | "missing" | "busy" | "never";
export const noMicFrom = (error: string): NoMic => (error === "NotAllowedError" || error === "SecurityError" ? "refused" : error === "NotFoundError" || error === "OverconstrainedError" ? "missing" : "busy");

/** What happened, and the one thing to do about it on this phone. */
export function noMicWords(why: NoMic, agent: string): { what: string; how: string } {
  if (why === "missing") return { what: "There's no microphone here.", how: "Plug one in and try again, or make the clip on your phone." };
  if (why === "busy") return { what: "The microphone is busy.", how: "End any call or recording on this phone, then try again." };
  if (why === "never") return { what: "This browser can't record your voice.", how: "Open this page in Safari on an iPhone, or in Chrome." };
  const how = /iPhone|iPad|iPod/.test(agent)
    ? "To allow it, tap the button beside the address, then Website Settings, then Microphone."
    : /Android/.test(agent)
      ? "To allow it, tap the button beside the address, then Permissions, then Microphone."
      : "To allow it, click the button beside the address and switch the microphone on.";
  return { what: "The microphone is off for this page.", how };
}
