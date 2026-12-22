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
import { LOADER, trackerFiles } from "./files";
import type { Pose } from "./measure";

/** The most hits read from one clip: enough for a spread, few enough to finish while the coach waits. */
export const MOST_HITS = 12;
/** What is read round each hit, ms: back far enough to see the hand go up, and a little past it. */
const BEFORE_MS = 1000, AFTER_MS = 100;
/** Pictures a second read across that window. The hit and its two neighbours are always read, at the clip's own rate. */
const READ_RATE = 30;

export type Step = { stage: "load"; share: number } | { stage: "listen"; share: number } | { stage: "read"; hit: number; of: number };
/** One picture that was read. `t` is ms on the clip's clock, `hit` its place in the clip's `hits` (0 is the first). */
export type Picture = { t: number; hit: number; /** Whether the tracker found a body in it. */ body: boolean };
export type Clip = { aspect: number; fps: number; seconds: number; hits: number[]; byHand: boolean; poses: Pose[]; /** Every picture read, in the order read. */ pictures: Picture[] };
/**
 * Given each picture as it is read, for anything else worth measuring in it (light, sharpness) without decoding the
 * video twice. The canvas is the one the tracker reads, long side 1280 at most, and it is used again for the next
 * picture: read what you need before returning, and don't keep it, draw on it or wait on anything first.
 */
export type OnPicture = (canvas: HTMLCanvasElement, t: number, hit: number) => void;
export type ReadOptions = {
  /** A moment the coach chose, ms, used when the clip has no sound to find hits by: then that one swing is all there is. */
  picked?: number;
  onPicture?: OnPicture;
};
export class ClipError extends Error {
  constructor(readonly why: "tracker" | "video" | "no-hits", detail = "") {
    super(detail || why);
  }
}

let tracker: Promise<PoseLandmarker> | null = null;

/** The tracker, fetched once. Safe to call again after a failure. */
export function loadTracker(onShare: (share: number) => void = () => {}): Promise<PoseLandmarker> {
  tracker ??= (async () => {
    const [{ PoseLandmarker }, { wasm, model }] = await Promise.all([import("@mediapipe/tasks-vision"), trackerFiles((got, of) => onShare(got / of))]);
    onShare(1);
    // Handed over as files, not as bytes: given bytes, the tracker makes several copies of the 30 MB model inside
    // itself and holds on to that room until it is closed.
    const urls = [wasm, model].map((b) => URL.createObjectURL(b));
    const make = (delegate: "GPU" | "CPU") =>
      PoseLandmarker.createFromOptions(
        { wasmLoaderPath: LOADER.url, wasmBinaryPath: urls[0] },
        { baseOptions: { modelAssetPath: urls[1], delegate }, runningMode: "IMAGE", numPoses: 1, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5 },
      );
    return make("GPU").catch(() => make("CPU")).finally(() => urls.forEach((u) => URL.revokeObjectURL(u)));
  })().catch((e: unknown) => {
    tracker = null;
    throw new ClipError("tracker", String(e));
  });
  return tracker;
}

/** A video element playing this file, ready to seek. */
async function openVideo(file: Blob): Promise<{ video: HTMLVideoElement; done: () => void }> {
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.preload = "auto";
  video.src = url;
  await new Promise<void>((ok, fail) => {
    video.onloadeddata = () => ok();
    video.onerror = () => fail(new ClipError("video"));
  });
  // An iPhone draws nothing from a video, and copies nothing, until it has been played once.
  await video.play().catch(() => {});
  video.pause();
  return { video, done: () => { video.removeAttribute("src"); video.load(); URL.revokeObjectURL(url); } };
}

function seek(video: HTMLVideoElement, s: number): Promise<void> {
  return new Promise((ok) => {
    const done = () => { video.removeEventListener("seeked", done); ok(); };
    video.addEventListener("seeked", done);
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

/** Every hit in the clip, read. */
export async function readClip(file: Blob, onStep: (s: Step) => void, { picked, onPicture }: ReadOptions = {}): Promise<Clip> {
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
    const poses: Pose[] = [], pictures: Picture[] = [];
    // Each picture is copied to a canvas first and the tracker reads that: every browser can copy a video's picture,
    // and a long side of 1280 is all the tracker uses anyway.
    const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    const ctx = canvas.getContext("2d")!;
    let hit = 0;
    for (const k of frames) {
      while (hit < hits.length - 1 && k * frame > hits[hit] + AFTER_MS) hit += 1;
      onStep({ stage: "read", hit: hit + 1, of: hits.length });
      const t = (k + 0.5) * frame; // the middle of the picture's time on screen, so the seek lands on it
      await seek(video, t / 1000);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      onPicture?.(canvas, t, hit);
      const got = landmarker.detect(canvas);
      const p = got.landmarks[0], w = got.worldLandmarks[0];
      pictures.push({ t, hit, body: !!p });
      if (p) poses.push({ t, p: p.map((q) => ({ x: q.x, y: q.y, v: q.visibility ?? 0 })), w: w?.map((q) => [q.x, q.y, q.z] as [number, number, number]) });
    }
    return { aspect, fps, seconds: video.duration, hits, byHand, poses, pictures };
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
    return await new Promise<Blob>((ok, fail) => c.toBlob((b) => (b ? ok(b) : fail(new ClipError("video"))), "image/jpeg", 0.85));
  } finally {
    done();
  }
}
