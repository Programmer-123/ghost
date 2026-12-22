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

import type { PoseLandmarker } from "@mediapipe/tasks-vision";
import { momentsOf, shotsIn } from "../film/hits";
import { listen } from "../film/listen";
import { REACH } from "../film/hits";
import type { Pose } from "./measure";

/** Where the build puts the tracker's files, beside the page, and their sizes for an honest progress bar. */
export const TRACKER = {
  loader: "tracker/vision_wasm_internal.js",
  wasm: "tracker/vision_wasm_internal.wasm",
  /** The model, in two halves because the host serves no file over 25 MiB. */
  parts: ["tracker/pose-heavy-64437af8.0.bin", "tracker/pose-heavy-64437af8.1.bin"],
} as const;

/** The most hits read from one clip: enough for a spread, few enough to finish while the coach waits. */
export const MOST_HITS = 12;
/** What is read round each hit, ms: back far enough to see the hand go up, and a little past it. */
const BEFORE_MS = 1000, AFTER_MS = 100;
/** Pictures a second read across that window. The hit and its two neighbours are always read, at the clip's own rate. */
const READ_RATE = 30;

export type Step = { stage: "load"; share: number } | { stage: "listen"; share: number } | { stage: "read"; hit: number; of: number };
export type Clip = { aspect: number; fps: number; seconds: number; hits: number[]; byHand: boolean; poses: Pose[] };
export class ClipError extends Error {
  constructor(readonly why: "tracker" | "video" | "black" | "stopped" | "no-hits", detail = "") {
    super(detail || why);
  }
}

let tracker: Promise<PoseLandmarker> | null = null;

async function fetchWithProgress(url: string, onShare: (n: number) => void): Promise<Uint8Array<ArrayBuffer>> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !total) {
    const all = new Uint8Array(await res.arrayBuffer());
    onShare(1);
    return all;
  }
  const parts: Uint8Array[] = [], reader = res.body.getReader();
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    n += value.length;
    onShare(Math.min(1, n / total));
  }
  const all = new Uint8Array(n);
  let at = 0;
  for (const p of parts) {
    all.set(p, at);
    at += p.length;
  }
  return all;
}

/** The tracker, fetched once. Safe to call again after a failure. */
export function loadTracker(onShare: (share: number) => void = () => {}): Promise<PoseLandmarker> {
  tracker ??= (async () => {
    const shares = [0, 0];
    const [{ PoseLandmarker }, ...halves] = await Promise.all([
      import("@mediapipe/tasks-vision"),
      ...TRACKER.parts.map((url, i) => fetchWithProgress(url, (n) => { shares[i] = n; onShare((shares[0] + shares[1]) / 2); })),
    ]);
    const model = new Uint8Array(halves[0].length + halves[1].length);
    model.set(halves[0]);
    model.set(halves[1], halves[0].length);
    const make = (delegate: "GPU" | "CPU") =>
      PoseLandmarker.createFromOptions(
        { wasmLoaderPath: TRACKER.loader, wasmBinaryPath: TRACKER.wasm },
        { baseOptions: { modelAssetBuffer: model.slice(), delegate }, runningMode: "IMAGE", numPoses: 1, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5 },
      );
    return make("GPU").catch(() => make("CPU"));
  })().catch((e: unknown) => {
    tracker = null;
    throw new ClipError("tracker", String(e));
  });
  return tracker;
}

/** After the tracker has failed on a picture, so the next go starts a fresh one. */
export function dropTracker() {
  tracker = null;
}

/** A video element playing this file, ready to seek. */
export async function openVideo(file: Blob): Promise<{ video: HTMLVideoElement; done: () => void }> {
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = url;
  // Safari's engine copies only black from a video that isn't on the page, so it sits there while it is read, a dot
  // nobody can see or reach. `display: none` would bring the black back.
  video.tabIndex = -1;
  video.setAttribute("aria-hidden", "true");
  Object.assign(video.style, { position: "fixed", left: "0", top: "0", width: "2px", height: "2px", opacity: "0.01", pointerEvents: "none" });
  document.body.append(video);
  const done = () => { video.remove(); video.removeAttribute("src"); video.load(); URL.revokeObjectURL(url); };
  let late: ReturnType<typeof setTimeout> | undefined;
  const limit = new Promise<never>((_, fail) => { late = setTimeout(() => fail(new ClipError("stopped")), SEEK_MS); });
  const ready = new Promise<void>((ok, fail) => {
    video.onloadeddata = () => ok();
    video.onerror = () => fail(new ClipError("video"));
  });
  // An iPhone draws nothing from a video, and copies nothing, until it has been played once, and may not load its
  // pictures before that either. So it's asked to play at once, and neither wait is for ever.
  const played = video.play().catch(() => {});
  await Promise.race([ready.then(() => played), limit]).catch((e: unknown) => { done(); throw e; }).finally(() => clearTimeout(late));
  video.pause();
  return { video, done };
}

/** True when a copied picture is nothing but black: the browser didn't hand the video over. No court is that dark. */
export function isBlack(from: HTMLCanvasElement): boolean {
  const c = document.createElement("canvas");
  c.width = c.height = 16;
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(from, 0, 0, 16, 16);
  const d = ctx.getImageData(0, 0, 16, 16).data;
  return d.every((v, i) => i % 4 === 3 || v <= 2);
}
/** This many black pictures in a row at the start, and the coach is told, rather than blamed for the filming. */
const BLACK = 6;

/** Longer than opening a video or any jump in it takes on a slow phone. */
const SEEK_MS = 20_000;

export function seek(video: HTMLVideoElement, s: number): Promise<void> {
  return new Promise((ok, fail) => {
    const end = () => {
      clearTimeout(late);
      video.removeEventListener("seeked", there);
      video.removeEventListener("error", stuck);
    };
    const there = () => { end(); ok(); };
    const stuck = () => { end(); fail(new ClipError("stopped")); };
    // A browser can give up on a video part way through a jump without a word, and the page would wait for ever.
    const late = setTimeout(stuck, SEEK_MS);
    video.addEventListener("seeked", there);
    video.addEventListener("error", stuck);
    video.currentTime = s;
  });
}

/** The hits by sound, ms on the clip's clock, at most MOST_HITS spread through the clip. Empty when it has no sound. */
async function hitsBySound(file: Blob, onShare: (n: number) => void): Promise<{ hits: number[]; fps: number | null }> {
  const { heard, movie } = await listen(file, onShare);
  const fps = movie?.video?.fps ?? null;
  if (!heard) return { hits: [], fps };
  const moments = momentsOf({ clips: [{ clip: 0, shift: 0, rate: 1, by: null }] }, [heard]);
  const all = shotsIn(moments, { apart: 1.5, reach: REACH.usual }).map((m) => m.t * 1000);
  if (all.length <= MOST_HITS) return { hits: all, fps };
  return { hits: Array.from({ length: MOST_HITS }, (_, i) => all[Math.round((i * (all.length - 1)) / (MOST_HITS - 1))]), fps };
}

/**
 * Every hit in the clip, read. `picked` is a moment the coach chose (ms), used when the clip has no sound to find hits
 * by: then that one swing is all there is.
 */
export async function readClip(file: Blob, onStep: (s: Step) => void, picked?: number): Promise<Clip> {
  const landmarker = await loadTracker((share) => onStep({ stage: "load", share }));
  onStep({ stage: "listen", share: 0 });
  const found = await hitsBySound(file, (share) => onStep({ stage: "listen", share })).catch(() => ({ hits: [] as number[], fps: null }));
  const byHand = found.hits.length === 0;
  const hits = byHand ? (picked === undefined ? [] : [picked]) : found.hits;
  if (!hits.length) throw new ClipError("no-hits");
  const { video, done } = await openVideo(file);
  try {
    const fps = found.fps && found.fps > 5 ? found.fps : 30;
    const aspect = video.videoWidth / video.videoHeight || 16 / 9;
    const frame = 1000 / fps, step = Math.max(frame, 1000 / READ_RATE);
    const want = new Set<number>();
    for (const h of hits) {
      const k = Math.floor(h / frame); // the picture showing when the ball was hit
      for (const d of [-1, 0, 1]) want.add(k + d);
      for (let t = h - BEFORE_MS; t <= h + AFTER_MS; t += step) want.add(Math.floor(t / frame));
    }
    const frames = [...want].filter((k) => k >= 0 && k * frame < video.duration * 1000).sort((a, b) => a - b);
    const poses: Pose[] = [];
    // Each picture is copied to a canvas first and the tracker reads that: every browser can copy a video's picture,
    // and a long side of 1280 is all the tracker uses anyway.
    const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    const ctx = canvas.getContext("2d")!;
    let hit = 0, black = 0;
    for (const k of frames) {
      while (hit < hits.length - 1 && k * frame > hits[hit] + AFTER_MS) hit += 1;
      onStep({ stage: "read", hit: hit + 1, of: hits.length });
      const t = (k + 0.5) * frame; // the middle of the picture's time on screen, so the seek lands on it
      await seek(video, t / 1000);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      if (black >= 0) {
        black = isBlack(canvas) ? black + 1 : -1; // one real picture and it isn't looked at again
        if (black >= Math.min(BLACK, frames.length)) throw new ClipError("black");
        if (black > 0) continue;
      }
      const got = (() => {
        try {
          return landmarker.detect(canvas);
        } catch (e) {
          dropTracker();
          throw new ClipError("stopped", String(e));
        }
      })();
      const p = got.landmarks[0], w = got.worldLandmarks[0];
      if (p) poses.push({ t, p: p.map((q) => ({ x: q.x, y: q.y, v: q.visibility ?? 0 })), w: w?.map((q) => [q.x, q.y, q.z] as [number, number, number]) });
    }
    return { aspect, fps, seconds: video.duration, hits, byHand, poses };
  } finally {
    done();
  }
}

/** The picture at a moment, as a JPEG, to show the swing the numbers came from. */
export async function frameAt(file: Blob, ms: number, longest = 960): Promise<Blob> {
  const { video, done } = await openVideo(file);
  try {
    await seek(video, ms / 1000);
    const scale = Math.min(1, longest / Math.max(video.videoWidth, video.videoHeight));
    const c = document.createElement("canvas");
    c.width = Math.round(video.videoWidth * scale);
    c.height = Math.round(video.videoHeight * scale);
    c.getContext("2d")!.drawImage(video, 0, 0, c.width, c.height);
    if (isBlack(c)) throw new ClipError("black");
    return await new Promise<Blob>((ok, fail) => c.toBlob((b) => (b ? ok(b) : fail(new ClipError("video"))), "image/jpeg", 0.85));
  } finally {
    done();
  }
}
