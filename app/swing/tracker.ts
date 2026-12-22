// Reads a player's video on the coach's own phone: finds each hit by its sound, then runs the body tracker on the
// pictures round each one. Nothing leaves the phone. The tracker's files come from this site (the build copies them
// beside the page) and the page's security policy lets it fetch nothing from anywhere else, which also stops the
// tracker's own usage report to Google.
//
// The tracker is Google's MediaPipe Pose Landmarker, "heavy": Apache 2.0, code and model. Heavy is the slowest of its
// three sizes and the one whose numbers agreed best with themselves on aryan's swings (README), so it's the one used.
// Every picture is read on its own (IMAGE mode), with nothing carried over from the picture before. Carrying over is
// smoother, but the same video then gave different numbers depending on what had been read just before it, and it
// kept drawing a blurred arm the tracker couldn't see. Read alone, the same video always gives the same numbers.
//
// It runs on the page itself, not in a Web Worker. A worker isn't covered by the page's security policy, so Google's
// usage report would get out, and the page already gets a turn between one picture and the next (README).

import type { PoseLandmarker, PoseLandmarkerResult } from "@mediapipe/tasks-vision";
import { REACH, momentsOf, shotsIn } from "../film/hits";
import { listen } from "../film/listen";
import { heldBack, leftOut, twoPeople, type LeftOut } from "./alone";
import { contacts, type Film, type Refused, type Sound } from "./contact";
import { LOADER, trackerFiles } from "./files";
import type { Hand, Pose } from "./measure";
import { AFTER_MS, BEFORE_MS, planFor, spread, type Look } from "./pictures";
import { ClipError, Stopped, orStop } from "./trouble";
import { inSight, openFilm, wait } from "./video";

export { ClipError, Stopped } from "./trouble";

/**
 * The most hits read from one clip. Only half to two thirds of hits give a front knee, so twelve often left too few to
 * call a change on. Twenty now cost under half the pictures twelve did when every picture was read (README).
 */
export const MOST_HITS = 20;
/** The long side of the picture the tracker is given, and of the one kept to show. */
const LONGEST = 1280, KEPT_LONGEST = 960;
/**
 * A video whose sound can't be read a stretch at a time (not a phone's own MP4 or MOV) has to be loaded whole to hear
 * the hits. Past this size that could take the page down with it, so it isn't tried.
 */
const WHOLE_MAX = 100_000_000;
/** The tracker holds about 250 MB, so it's let go this long after the last clip, or at once when the page is hidden. */
const IDLE_MS = 60_000;
/** Times the phone may take its graphics away in one clip before it's given up on. */
const LOSSES = 2;

export type Step =
  | { stage: "wait" }
  | { stage: "listen"; share: number }
  /** Bytes come and to come. Only when something has to be downloaded. */
  | { stage: "load"; got: number; of: number }
  | { stage: "start" }
  /** Finding out which sounds were the player's racket (contact.ts). */
  | { stage: "check"; sound: number; of: number }
  | { stage: "read"; hit: number; of: number }
  | { stage: "draw" };
/**
 * One picture that was read. `t` is ms on the clip's clock, `hit` its place in the clip's `hits` (0 is the first), or -1
 * for one read only to find out that a sound wasn't the player's hit.
 */
export type Picture = {
  t: number;
  hit: number;
  /** Whether the tracker found a body in it. */
  body: boolean;
  /** How many people it found: 0, 1, or 2 for two or more (alone.ts). It often misses the second one, so 1 is not proof. */
  people: 0 | 1 | 2;
  /** The same number for two pictures read one after the other that looked exactly alike: the video hadn't moved on. */
  look: number;
};
export type Clip = {
  aspect: number;
  fps: number;
  seconds: number;
  /**
   * The hits read, ms, and how many were heard in all before that was cut to `most`. With `hand`, each is the moment
   * the racket met the ball, settled by contact.ts, and not whichever sound was picked.
   */
  hits: number[];
  heard: number;
  /**
   * The sounds that weren't a hit to measure, and why (contact.ts). Nothing to do with `leftOut`, which is about hits.
   * Missing without `hand`, when the sounds weren't checked.
   */
  refused?: Refused[];
  byHand: boolean;
  /** The pictures the numbers come from, in time order: only as many as the numbers need (pictures.ts). */
  poses: Pose[];
  /**
   * `poses`, and every other picture round the swing `draw` picked, about 30 a second from 1 s before the hit to 0.1 s
   * after: for drawing that swing and playing it back, never for a number. The same as `poses` without `draw`.
   */
  played: Pose[];
  /** Every picture read, in the order read. */
  pictures: Picture[];
  /** The hits left out, and why (alone.ts): mostly because the tracker may have followed somebody else. No pose here is theirs. */
  leftOut: LeftOut[];
  /** True when that is so many of them that nothing in this clip should be used. With `hand`, reading stops as soon as it is. */
  heldBack: boolean;
  /** The picture at the moment `draw` picked, as a JPEG. */
  frame: Blob | null;
};
/**
 * Given each picture as it is read, for anything else worth measuring in it (light, sharpness) without decoding the
 * video twice. The canvas is the one the tracker reads, long side 1280 at most, and it is used again for the next
 * picture: read what you need before returning, and don't keep it, draw on it or wait on anything first. `hit` is -1
 * while the sounds are still being checked, because which hits there are isn't known until they have been.
 */
export type OnPicture = (canvas: HTMLCanvasElement, t: number, hit: number) => void;
export type ReadOptions = {
  /** The playing hand. With it, only the pictures its numbers need are read; without it, all of them. */
  hand?: Hand;
  /** Stops the reading at the next picture. readClip then throws Stopped. */
  stop?: AbortSignal;
  /** The most hits to read, spread through the clip. MOST_HITS without it. With `hand` a refused sound isn't one of them. */
  most?: number;
  /** A moment the coach chose, ms, used when the clip has no sound to find hits by: then that one swing is all there is. */
  picked?: number;
  /** Which swing will be shown, once the numbers are in: its moment, ms. Asked again if that swing has to be left out. */
  draw?: (clip: Clip) => number | null | undefined;
  onPicture?: OnPicture;
};

// ---- the tracker ----------------------------------------------------------------------------------------------------

type Tracker = { landmarker: PoseLandmarker; canvas: HTMLCanvasElement; /** Its graphics were taken away: nothing it says counts. */ lost: () => boolean };
let tracker: Promise<Tracker> | null = null;
let idle: ReturnType<typeof setTimeout> | undefined;

/** The canvas's graphics, given back now rather than when the browser gets round to it. */
const letGo = (canvas: HTMLCanvasElement) => canvas.getContext("webgl2")?.getExtension("WEBGL_lose_context")?.loseContext();

function graphicsWork(): boolean {
  const canvas = document.createElement("canvas");
  const works = !!canvas.getContext("webgl2");
  if (works) letGo(canvas);
  return works;
}

async function start(onStep: (s: Step) => void, stop?: AbortSignal): Promise<Tracker> {
  const code = import("@mediapipe/tasks-vision").catch((e: unknown) => { throw new ClipError("offline", e); });
  code.catch(() => {}); // heard below; this stops it being reported twice when the files fail first
  // Stopping ends a download at once. After it, starting is let finish: the next clip will want the tracker anyway.
  const { wasm, model } = await trackerFiles((got, of) => onStep({ stage: "load", got, of }), stop);
  const { PoseLandmarker } = await code;
  onStep({ stage: "start" });
  await wait(50); // starting holds the page up for a moment, so let those words be drawn first
  // Handed over as files, not as bytes: given bytes, the tracker makes several copies of the 30 MB model inside itself
  // and holds on to that room until it is closed (README, "Memory").
  const urls = [wasm, model].map((b) => URL.createObjectURL(b));
  const make = async (delegate: "GPU" | "CPU"): Promise<Tracker> => {
    const canvas = document.createElement("canvas");
    let gone = false;
    canvas.addEventListener("webglcontextlost", () => { gone = true; });
    const landmarker = await PoseLandmarker.createFromOptions(
      { wasmLoaderPath: LOADER.url, wasmBinaryPath: urls[0] },
      { baseOptions: { modelAssetPath: urls[1], delegate }, canvas, runningMode: "IMAGE", numPoses: 2, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5 },
    );
    // Some phones' graphics start the tracker and then can't run it, which only a picture shows. So it's given a small
    // empty one. That costs next to nothing: the first picture is when it gets ready to work, whatever is in it.
    const trial = document.createElement("canvas");
    trial.width = trial.height = 64;
    trial.getContext("2d")!.fillRect(0, 0, 64, 64);
    try {
      landmarker.detect(trial);
    } catch (e) {
      landmarker.close();
      letGo(canvas);
      throw e;
    } finally {
      empty(trial);
    }
    return { landmarker, canvas, lost: () => gone || !!canvas.getContext("webgl2")?.isContextLost() };
  };
  try {
    return await make("GPU").catch(() => make("CPU"));
  } catch (e) {
    // The tracker's small loader script is the one file it fetches for itself, and says only that it failed.
    throw new ClipError(e instanceof Event ? "offline" : "tracker", e);
  } finally {
    urls.forEach((u) => URL.revokeObjectURL(u));
  }
}

/** The tracker, started if it isn't running. Safe to call again after a failure. */
async function loadTracker(onStep: (s: Step) => void, stop?: AbortSignal): Promise<Tracker> {
  if (stop?.aborted) throw new Stopped();
  if (!tracker) {
    const mine = start(onStep, stop);
    tracker = mine;
    mine.catch(() => { if (tracker === mine) tracker = null; });
  }
  return tracker;
}

/** Lets the tracker go, with its memory. The next clip starts it again from the files kept on the phone. */
export function closeTracker(): void {
  clearTimeout(idle);
  const was = tracker;
  tracker = null;
  void was?.then(({ landmarker, canvas }) => { landmarker.close(); letGo(canvas); }).catch(() => {});
}
const closeWhenHidden = () => { if (document.hidden) closeTracker(); };
function rest() {
  clearTimeout(idle);
  idle = setTimeout(closeTracker, IDLE_MS);
  document.addEventListener("visibilitychange", closeWhenHidden);
}
/** How many are using it. */
let using = 0;
function take() {
  using += 1;
  clearTimeout(idle);
  document.removeEventListener("visibilitychange", closeWhenHidden);
}
function giveBack() {
  using -= 1;
  if (!using) rest();
}

/**
 * The body to measure in one picture, and how many people were found. Every choice of body is made here. Two are asked
 * for only to know when somebody else is there: the first is the same one that asking for one gives, and nothing says
 * which of two is the player, so a swing with two is left out (alone.ts).
 */
function bodyIn(found: PoseLandmarkerResult, aspect: number): { look: Look; people: Picture["people"] } {
  const [p, other] = found.landmarks, w = found.worldLandmarks[0], people = !p ? 0 : other && twoPeople(p, other, aspect) ? 2 : 1;
  return { people, look: p ? { p: p.map((q) => ({ x: q.x, y: q.y, v: q.visibility ?? 0 })), w: w?.map((q): [number, number, number] => [q.x, q.y, q.z]) } : null };
}

// ---- one clip -------------------------------------------------------------------------------------------------------

/** The hits by sound, ms on the clip's clock, and why when there are none. */
async function hitsBySound(file: Blob, onShare: (n: number) => void): Promise<{ hits: number[]; sounds: Sound[]; fps: number | null; why: ClipError["why"] }> {
  const { heard, movie, why } = await listen(file, onShare, WHOLE_MAX);
  const fps = movie?.video?.fps ?? null;
  if (!heard) return { hits: [], sounds: [], fps, why: why === "silent" ? "silent" : !movie?.sound && file.size > WHOLE_MAX ? "too-big" : "sound" };
  const moments = momentsOf({ clips: [{ clip: 0, shift: 0, rate: 1, by: null }] }, [heard]);
  const sounds = moments.map(({ t, loud, sharp }) => ({ t: t * 1000, loud, sharp }));
  return { hits: shotsIn(moments, { apart: 1.5, reach: REACH.usual }).map((m) => m.t * 1000), sounds, fps, why: "no-hits" };
}

const sized = (video: HTMLVideoElement, longest: number) => {
  const scale = Math.min(1, longest / Math.max(video.videoWidth, video.videoHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  return canvas;
};
/** An iPhone counts every canvas against the page until it is cleared away; an empty one costs nothing. */
const empty = (canvas: HTMLCanvasElement) => { canvas.width = canvas.height = 0; };

/**
 * True when a copied picture is nothing but black: the browser didn't hand the video over. No court is that dark.
 * Looked at through a small copy, because reading a canvas back can move it off the graphics chip.
 */
function isBlack(canvas: HTMLCanvasElement): boolean {
  const small = document.createElement("canvas");
  small.width = small.height = 16;
  const ctx = small.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(canvas, 0, 0, 16, 16);
  const all = ctx.getImageData(0, 0, 16, 16).data.every((v, i) => i % 4 === 3 || v <= 2);
  empty(small);
  return all;
}
/** This many black pictures in a row at the start, and the coach is told, rather than blamed for the filming. */
const BLACK = 6;

/** The hit whose pictures (planFor) one at `t` is among: its place in `hits`, the nearest when there are two, or -1. */
function hitOf(t: number, hits: readonly number[], frame: number): number {
  const mine = hits.map((h, i) => ({ i, off: t - h })).filter(({ off }) => off >= -BEFORE_MS - frame && off <= AFTER_MS + frame);
  return mine.sort((a, b) => Math.abs(a.off) - Math.abs(b.off))[0]?.i ?? -1;
}

type Reader = (canvas: HTMLCanvasElement) => Promise<PoseLandmarkerResult>;
/** Finds bodies in one picture after another. When the phone takes the graphics away, starts the tracker again and reads the same picture. */
function reader(onStep: (s: Step) => void, stop?: AbortSignal): Reader {
  let losses = 0;
  return async (canvas) => {
    for (;;) {
      const now = await orStop(loadTracker(onStep, stop), stop);
      let got: PoseLandmarkerResult | null = null, error: unknown;
      try {
        got = now.landmarker.detect(canvas);
      } catch (e) {
        error = e;
      }
      // The page gets a turn here: to draw the progress, to hear Stop, and to be told the graphics have gone.
      await orStop(wait(0), stop);
      if (got && !now.lost()) return got;
      closeTracker();
      losses += 1;
      if (losses > LOSSES) throw new ClipError(got || now.lost() ? "graphics-lost" : "stopped", error);
      await inSight(stop);
      await orStop(wait(500), stop);
    }
  };
}

/** The tracker for pictures from somewhere else. It is kept until `done`, and then let go as it is after a clip. */
export type Held = { detect: Reader; done: () => void };
export async function holdTracker(onStep: (s: Step) => void = () => {}, stop?: AbortSignal): Promise<Held> {
  if (!graphicsWork()) throw new ClipError("graphics-off");
  let mine = true;
  const done = () => { if (mine) giveBack(); mine = false; };
  take();
  try {
    await orStop(loadTracker(onStep, stop), stop);
  } catch (e) {
    done();
    throw e;
  }
  return { detect: (canvas) => reader(onStep, stop)(canvas), done };
}

/** One clip at a time: two at once would need two of everything, and a phone has room for one. */
let last: Promise<unknown> = Promise.resolve();
let reading = 0;

/** Every hit in the clip, read. */
export async function readClip(file: Blob, onStep: (s: Step) => void, options: ReadOptions = {}): Promise<Clip> {
  const before = last;
  let done = () => {};
  last = new Promise<void>((ok) => { done = ok; });
  if (reading) onStep({ stage: "wait" });
  reading += 1;
  take();
  try {
    await orStop(before, options.stop);
    return await read(file, onStep, options);
  } finally {
    // After a stop while waiting, the clip before is still being read: the next one waits for that too.
    reading -= 1;
    giveBack();
    void before.then(done);
  }
}

async function read(file: Blob, onStep: (s: Step) => void, { hand, stop, most = MOST_HITS, picked, draw, onPicture }: ReadOptions): Promise<Clip> {
  if (!graphicsWork()) throw new ClipError("graphics-off");
  onStep({ stage: "listen", share: 0 });
  const film = await openFilm(file, stop);
  const { video } = film;
  const canvas = sized(video, LONGEST);
  try {
    // The clip is checked before the tracker is fetched: one that can't be measured shouldn't cost a 35 MB download.
    const found = await orStop(hitsBySound(file, (share) => onStep({ stage: "listen", share })), stop);
    const byHand = found.hits.length === 0;
    let hits = byHand ? (picked === undefined ? [] : [picked]) : hand ? found.hits : spread(found.hits, most);
    if (!hits.length) throw new ClipError(found.why);
    const fps = found.fps && found.fps > 5 ? found.fps : 30;
    const clip: Clip = { aspect: video.videoWidth / video.videoHeight, fps, seconds: video.duration, hits, heard: found.hits.length, byHand, poses: [], played: [], pictures: [], leftOut: [], heldBack: false, frame: null };
    let plan = planFor({ ...clip, hand });
    // Each picture is copied to a canvas first and the tracker reads that: every browser can copy a video's picture,
    // and a long side of 1280 is all the tracker uses anyway.
    const ctx = canvas.getContext("2d")!;
    const detect = reader(onStep, stop);
    let black = 0, showing = 0;
    const copy = async (t: number) => {
      await inSight(stop);
      showing = await orStop(film.goTo(t, 1000 / fps), stop);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    };
    /** Black, and still black when asked again: a phone can need a moment, at the start or after it has been locked. */
    const staysBlack = async (t: number) => {
      if (!isBlack(canvas)) return false;
      await orStop(wait(300), stop);
      await copy(t);
      return isBlack(canvas);
    };
    /** What was found in each picture read so far, by its number, so none is read twice. */
    const seen = new Map<number, ReturnType<typeof bodyIn> & { showing: number }>();
    const see = async (k: number, hit: number) => {
      const had = seen.get(k);
      if (had) return had;
      const t = plan.timeOf(k), started = black < seen.size;
      await copy(t);
      let got: ReturnType<typeof bodyIn> = { look: null, people: 0 };
      // Every picture is checked until there's been a real one. After that, only the ones with nobody in them.
      if (!started && (await staysBlack(t))) {
        black += 1;
        if (black >= BLACK) throw new ClipError("black");
      } else {
        got = bodyIn(await detect(canvas), clip.aspect);
        if (!got.look && started && isBlack(canvas) && !(await staysBlack(t))) got = bodyIn(await detect(canvas), clip.aspect);
        onPicture?.(canvas, t, hit);
      }
      const read = { ...got, showing };
      seen.set(k, read);
      return read;
    };
    const pictureOf = (k: number, hit: number) => ({ t: plan.timeOf(k), hit, body: !!seen.get(k)!.look, people: seen.get(k)!.people, look: seen.get(k)!.showing });
    const look = async (k: number, hit: number) => {
      plan.saw(k, (await see(k, hit)).look);
      clip.pictures.push(pictureOf(k, hit));
    };
    /** Everything read so far, without the swings that have to be left out. */
    const sift = () => {
      const all = plan.poses();
      clip.leftOut = leftOut({ ...clip, pictures: clip.pictures.filter((p) => p.hit >= 0), played: all });
      clip.heldBack = heldBack(clip.leftOut, hits.length);
      const gone = new Set(clip.leftOut.map((o) => o.hit)), theirs = new Set(clip.pictures.filter((p) => gone.has(p.hit)).map((p) => p.t));
      return all.filter((p) => !theirs.has(p.t));
    };
    await orStop(loadTracker(onStep, stop), stop);
    if (hand) {
      // Which sound was the racket comes first, because which pictures the numbers need depends on it. What is read for
      // that is most of what is read near the hit anyway, and is handed on.
      const player: Film = {
        hand, aspect: clip.aspect, fps,
        poseAt: async (ms) => {
          const k = Math.floor((ms * fps) / 1000), t = plan.timeOf(k);
          if (k < 0 || (k * 1000) / fps >= clip.seconds * 1000) return null;
          const { look, people, showing } = await see(k, -1);
          return people > 1 ? "others" : look && { t, ...look, look: showing };
        },
      };
      const settled = await contacts(found.sounds, hits, player, most, (sound, of) => onStep({ stage: "check", sound, of }));
      if (black === seen.size) throw new ClipError("black");
      clip.refused = settled.refused;
      clip.hits = hits = settled.hits;
      if (!hits.length) throw new ClipError(byHand ? "mark" : clip.refused.every((r) => r.why === "still") ? "slow" : "unsure");
      plan = planFor({ ...clip, hand });
      clip.pictures = [...seen.keys()].map((k) => pictureOf(k, hitOf(plan.timeOf(k), hits, 1000 / fps)));
      for (const i of hits.keys()) for (const k of plan.round(i)) if (seen.has(k)) plan.saw(k, seen.get(k)!.look);
    }
    // Twice through, because reading a hit can show that the one before it needed another picture. It almost never does.
    reading: for (const again of [false, true]) {
      for (let i = 0; i < hits.length; i += 1) {
        // Two people in one picture leave the swing out whatever the rest show, so the rest aren't read. Without a hand
        // the pictures are wanted for themselves, not for numbers, so then every one of them is read.
        for (let k = plan.next(i); k !== null && !(hand && clip.pictures.some((p) => p.hit === i && p.people > 1)); k = plan.next(i)) {
          onStep({ stage: "read", hit: again ? hits.length : i + 1, of: hits.length });
          await look(k, i);
        }
        if (!again) sift();
        if (hand && clip.heldBack) break reading;
      }
    }
    if (black === seen.size) throw new ClipError("black");
    clip.poses = clip.played = sift();
    if (clip.leftOut.length === hits.length && clip.leftOut.every((o) => o.why === "same")) throw new ClipError("stuck", "the same picture every time");

    for (let shown = draw?.(clip); shown !== null && shown !== undefined; shown = draw?.(clip)) {
      onStep({ stage: "draw" });
      const at = shown, i = hits.reduce((best, h, j) => (Math.abs(h - at) < Math.abs(hits[best] - at) ? j : best), 0), was = clip.leftOut.length;
      for (const k of plan.round(i)) if (!plan.has(k)) await look(k, i);
      clip.played = sift();
      if (clip.leftOut.length > was) {
        // The pictures between showed somebody else after all, so this swing goes too and another is picked.
        const left = new Set(clip.played.map((p) => p.t));
        clip.poses = clip.poses.filter((p) => left.has(p.t));
        continue;
      }
      await copy(shown);
      await staysBlack(shown);
      const kept = sized(video, KEPT_LONGEST);
      kept.getContext("2d")!.drawImage(video, 0, 0, kept.width, kept.height);
      clip.frame = await new Promise<Blob | null>((ok) => kept.toBlob(ok, "image/jpeg", 0.85));
      empty(kept);
      if (!clip.frame) throw new ClipError("graphics-lost", "no picture to keep");
      break;
    }
    return clip;
  } finally {
    empty(canvas);
    film.close();
  }
}
