// The live camera. Two trackers share it, both Google's MediaPipe Pose Landmarker (Apache 2.0, code and model), both
// run on this phone with files from this site:
//
//   lite   follows the player through every picture, only to notice that a swing has happened (finder.ts);
//   heavy  then reads the pictures round the hit, each on its own, exactly as the body check does with a video.
//
// So a number heard about here is read the same way as one on the body check. Pictures are held for under a second, in
// memory, and written over. Nothing is recorded or sent, and the microphone is never asked for.

import type { NormalizedLandmark, PoseLandmarker } from "@mediapipe/tasks-vision";
import { LM, readSwing, type Hand, type MetricId, type Pose, type Spot } from "../swing/measure";
import { LOADER, WASM } from "../swing/files";
import { holdTracker, type Held } from "../swing/tracker";
import { SwingFinder, type Found } from "./finder";
import type { Reading } from "./session";
import { SMALL, grey, moved, type Box, type Small } from "./still";

/** The small tracker's file, beside the big one's. The build puts it there (scripts/build-coach-site.mjs). */
export const LITE = "tracker/pose-lite-59929e1d.bin";
const LONG = 640;
/** Pictures held, and the least time between two of them, ms: a little under a second's worth. */
const HELD = 28, EVERY_MS = 28;
/** Read round the hit: the nearest picture and this many either side. */
const EACH_SIDE = 2;
/** Below this many pictures a second a swing falls between them. */
export const SLOWEST_FPS = 12;

export type Trouble = "denied" | "none" | "busy" | "blocked" | "tracker";
export class EyesError extends Error {
  constructor(readonly why: Trouble, detail = "") {
    super(detail || why);
  }
}

export type Sight = { points: Spot[] | null; aspect: number; fps: number };
/** `took`: how long the big tracker needed, ms, so a real phone's speed can be written down. */
export type Swing = { way: Found["way"]; got: Reading; moved: boolean; took: number };

type Frame = { t: number; canvas: HTMLCanvasElement; points: Spot[] | null };
type FrameVideo = HTMLVideoElement & { requestVideoFrameCallback?: (cb: (now: number, meta: { captureTime?: number }) => void) => number };

const spots = (ps: NormalizedLandmark[]): Spot[] => ps.map((q) => ({ x: q.x, y: q.y, v: q.visibility ?? 0 }));
const boxOf = (p: readonly Spot[]): Box => {
  const xs = p.map((q) => q.x), ys = p.map((q) => q.y);
  return { x0: Math.min(...xs) - 0.05, x1: Math.max(...xs) + 0.05, y0: Math.min(...ys) - 0.08, y1: Math.max(...ys) + 0.05 };
};
const hipsOf = (p: readonly Spot[], aspect: number) => ({ x: ((p[LM.lHip].x + p[LM.rHip].x) / 2) * aspect, y: (p[LM.lHip].y + p[LM.rHip].y) / 2 });
const torsoOf = (p: readonly Spot[], aspect: number) => {
  const h = hipsOf(p, aspect);
  return Math.hypot(((p[LM.lShoulder].x + p[LM.rShoulder].x) / 2) * aspect - h.x, (p[LM.lShoulder].y + p[LM.rShoulder].y) / 2 - h.y);
};

async function loadLite(): Promise<PoseLandmarker> {
  const [{ PoseLandmarker }, model] = await Promise.all([
    import("@mediapipe/tasks-vision"),
    fetch(LITE).then(async (r) => {
      if (!r.ok) throw new Error(`${LITE}: ${r.status}`);
      return new Uint8Array(await r.arrayBuffer());
    }),
  ]);
  const make = (delegate: "GPU" | "CPU") =>
    PoseLandmarker.createFromOptions(
      { wasmLoaderPath: LOADER.url, wasmBinaryPath: WASM.url },
      { baseOptions: { modelAssetBuffer: model.slice(), delegate }, runningMode: "VIDEO", numPoses: 1, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5 },
    );
  return make("GPU").catch(() => make("CPU"));
}
let lite: Promise<PoseLandmarker> | null = null;

/** Both trackers. The big one is the body check's own, kept until `heavy.done()`. Safe to call again after a failure. */
export type Trackers = { lite: PoseLandmarker; heavy: Held };
export async function loadEyes(onShare: (share: number) => void = () => {}): Promise<Trackers> {
  lite ??= loadLite().catch((e: unknown) => {
    lite = null;
    throw new EyesError("tracker", String(e));
  });
  const big = holdTracker((s) => { if (s.stage === "load") onShare(s.got / s.of); }).catch((e: unknown) => { throw new EyesError("tracker", String(e)); });
  try {
    const [small, heavy] = await Promise.all([lite, big]);
    return { lite: small, heavy };
  } catch (e) {
    void big.then((heavy) => heavy.done(), () => {});
    throw e;
  }
}

/** Ask for the camera, picture only. */
export async function openCamera(facing: "user" | "environment"): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) throw new EyesError("blocked");
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60, min: 15 } } });
  } catch (e) {
    const name = (e as DOMException).name;
    throw new EyesError(name === "NotAllowedError" || name === "SecurityError" ? "denied" : name === "NotFoundError" || name === "OverconstrainedError" ? "none" : "busy", String(e));
  }
}

type Watch = { hand: Hand; what: MetricId; onSight: (s: Sight) => void; onSwing: (s: Swing) => void; onFail: () => void };

/** Watches a playing video until stopped. */
export class Eyes {
  private running = true;
  private frames: Frame[] = [];
  private spare: HTMLCanvasElement[] = [];
  private finder: SwingFinder;
  private stamp = 0;
  private last = -Infinity;
  private fps = 0;
  private failed = 0;
  private reading = false;
  private first: { small: Small; box: Box } | null = null;
  private readonly tiny = document.createElement("canvas");

  constructor(private readonly video: HTMLVideoElement, private readonly models: Trackers, private readonly watch: Watch) {
    this.finder = new SwingFinder(watch.hand);
    this.tiny.width = SMALL.w;
    this.tiny.height = SMALL.h;
    this.next();
  }

  stop() {
    this.running = false;
    this.models.heavy.done();
    this.frames = [];
    this.spare = [];
  }

  /** Forget where the phone was, because it has been put somewhere new. */
  forget() {
    this.first = null;
    this.finder = new SwingFinder(this.watch.hand);
  }

  private get aspect() {
    return this.video.videoWidth / this.video.videoHeight || 16 / 9;
  }

  private next() {
    if (!this.running) return;
    const video = this.video as FrameVideo;
    if (video.requestVideoFrameCallback) video.requestVideoFrameCallback((now, meta) => this.look(now, meta.captureTime));
    else requestAnimationFrame((now) => this.look(now));
  }

  private look(now: number, taken?: number) {
    if (!this.running) return;
    const t = taken && now - taken > 0 && now - taken < 400 ? taken : now;
    // While a hit is being read, following the player waits its turn: nobody swings again that soon.
    if (this.video.videoWidth && !this.reading && t - this.last >= EVERY_MS) this.take(t);
    this.next();
  }

  private take(t: number) {
    const v = this.video, scale = Math.min(1, LONG / Math.max(v.videoWidth, v.videoHeight));
    const w = Math.round(v.videoWidth * scale), h = Math.round(v.videoHeight * scale);
    const canvas = this.spare.pop() ?? document.createElement("canvas");
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    let points: Spot[] | null = null;
    try {
      canvas.getContext("2d")!.drawImage(v, 0, 0, w, h);
      this.stamp = Math.max(this.stamp + 1, Math.round(performance.now()));
      const got = this.models.lite.detectForVideo(canvas, this.stamp).landmarks[0];
      points = got ? spots(got) : null;
      this.failed = 0;
    } catch {
      this.failed += 1;
      if (this.failed === 10) this.watch.onFail();
    }
    if (this.last > 0 && t - this.last < 1000) this.fps += (1000 / (t - this.last) - this.fps) * (this.fps ? 0.08 : 1);
    this.last = t;
    this.frames.push({ t, canvas, points });
    while (this.frames.length > HELD) this.spare.push(this.frames.shift()!.canvas);
    this.watch.onSight({ points, aspect: this.aspect, fps: this.fps });
    const found = this.finder.push(t, points, this.aspect);
    if (found) void this.read(found);
  }

  /** The pictures round the hit, each read on its own by the big tracker. */
  private async read(found: Found) {
    this.reading = true;
    const began = performance.now();
    try {
      const { aspect } = this, near = this.frames.reduce((b, f, i) => (Math.abs(f.t - found.t) < Math.abs(this.frames[b].t - found.t) ? i : b), 0);
      const round = this.frames.slice(Math.max(0, near - EACH_SIDE), near + EACH_SIDE + 1), poses: Pose[] = [];
      let got: Reading = { why: "unseen" };
      for (const f of round) {
        const r = await this.models.heavy.detect(f.canvas), p = r.landmarks[0]; // the screen gets a turn after each one
        if (p) poses.push({ t: f.t, p: spots(p), w: r.worldLandmarks[0]?.map((q) => [q.x, q.y, q.z] as [number, number, number]) });
        if (!this.running) return;
      }
      if (sameBody(poses, round, aspect)) {
        const s = readSwing(poses, found.t, this.watch.hand, aspect), v = s?.values[this.watch.what];
        // The body check's lean is minus to the left of the picture. Here plus is towards where the ball goes, so that
        // "lean over more" is never answered by leaning back.
        got = v !== undefined ? { value: this.watch.what === "bodyLean" ? v * found.way : v } : { why: s?.why[this.watch.what] ?? "unseen" };
      } else if (poses.length) got = { why: "lost" };
      this.watch.onSwing({ way: found.way, got, moved: this.knocked(this.frames[near]), took: performance.now() - began });
    } catch {
      this.watch.onSwing({ way: found.way, got: { why: "lost" }, moved: false, took: performance.now() - began });
    } finally {
      this.reading = false;
    }
  }

  private knocked(f: Frame): boolean {
    if (!f.points) return false;
    const ctx = this.tiny.getContext("2d", { willReadFrequently: true })!;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(f.canvas, 0, 0, SMALL.w, SMALL.h);
    const small = grey(ctx.getImageData(0, 0, SMALL.w, SMALL.h).data), box = boxOf(f.points);
    if (!this.first) {
      this.first = { small, box };
      return false;
    }
    return moved(this.first.small, small, [this.first.box, box]);
  }
}

/** One body all the way through: the hips hardly move in a tenth of a second, and both trackers put them in the same place. */
export function sameBody(poses: readonly Pose[], round: readonly Pick<Frame, "t" | "points">[], aspect: number): boolean {
  if (poses.length < 3) return false;
  const torso = Math.max(...poses.map((q) => torsoOf(q.p, aspect)));
  return poses.every((q, i) => {
    const h = hipsOf(q.p, aspect), before = i ? hipsOf(poses[i - 1].p, aspect) : h, small = round.find((f) => f.t === q.t)?.points;
    if (Math.hypot(h.x - before.x, h.y - before.y) > 0.35 * torso) return false;
    if (!small) return true;
    const s = hipsOf(small, aspect);
    return Math.hypot(h.x - s.x, h.y - s.y) < 0.6 * torso;
  });
}
