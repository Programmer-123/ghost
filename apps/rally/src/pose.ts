/**
 * The camera and the body tracker. Every frame is read here, in this tab, and thrown away: nothing is recorded or sent.
 * The page's own security policy (scripts/build-rally.mjs) blocks requests to anywhere else, so this holds even for the
 * tracker's own usage report, which would otherwise go to Google.
 */
import { PoseLandmarker } from "@mediapipe/tasks-vision";
import type { Point } from "./swing";

/** Set by the build: where the tracker's files are and how big they are, for an honest progress bar. */
declare const RALLY_FILES: { loader: string; wasm: string; model: string; wasmBytes: number; modelBytes: number };

export type Trouble = "denied" | "none" | "busy" | "blocked" | "load";
export class CameraError extends Error { constructor(readonly trouble: Trouble, detail = "") { super(detail || trouble); } }

/** Used when the browser doesn't say when a frame was taken: a usual camera delay. The warm-up measures the rest. */
const USUAL_DELAY_MS = 70;

type Meta = { captureTime?: number };
type FrameVideo = HTMLVideoElement & { requestVideoFrameCallback?: (cb: (now: number, meta: Meta) => void) => number };

async function bytes(url: string, onBytes: (n: number) => void): Promise<Uint8Array<ArrayBuffer>> {
  const res = await fetch(url); if (!res.ok) throw new Error(`${url}: ${res.status}`);
  if (!res.body) { const all = new Uint8Array(await res.arrayBuffer()); onBytes(all.length); return all; }
  const parts: Uint8Array[] = [], reader = res.body.getReader(); let n = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); n += value.length; onBytes(n); }
  const all = new Uint8Array(n); let at = 0; for (const p of parts) { all.set(p, at); at += p.length; }
  return all;
}

export class Eyes {
  /** Pictures a second reaching the game, and how long each takes to read (ms). */
  fps = 0; cost = 0;
  /** 0 to 1. */
  progress = 0;
  onProgress: (share: number) => void = () => {};
  private tracker: PoseLandmarker | null = null;
  private loading: Promise<void> | null = null;
  private files: { wasm: string; model: Uint8Array } | null = null;
  private stream: MediaStream | null = null;
  private running = 0;
  private stamp = 0;
  private slow = false;

  constructor(readonly video: HTMLVideoElement, private cpuOnly = false) {}

  get aspect() { return this.video.videoWidth && this.video.videoHeight ? this.video.videoWidth / this.video.videoHeight : 4 / 3; }
  get live() { return !!this.stream?.active; }

  /** Fetch and start the tracker. Safe to call early and often; it happens once, and again after a failure. */
  load(): Promise<void> {
    this.loading ??= this.fetchAndStart().catch((e: unknown) => { this.loading = null; throw new CameraError("load", String(e)); });
    return this.loading;
  }
  private async fetchAndStart() {
    const F = RALLY_FILES, total = F.wasmBytes + F.modelBytes, got = [0, 0];
    const tell = (i: number) => (n: number) => { got[i] = n; this.progress = Math.min(0.97, (0.97 * (got[0] + got[1])) / total); this.onProgress(this.progress); };
    if (!this.files) {
      const [wasm, model] = await Promise.all([bytes(F.wasm, tell(0)), bytes(F.model, tell(1))]);
      this.files = { wasm: URL.createObjectURL(new Blob([wasm], { type: "application/wasm" })), model };
    }
    const best = this.cpuOnly ? "CPU" : "GPU", go = () => this.start(best).catch(() => this.start("CPU"));
    // Some hosts don't let a page read back what it has just downloaded; then the tracker fetches its own copy.
    await go().catch(() => { this.files!.wasm = F.wasm; return go(); });
    this.progress = 1; this.onProgress(1);
  }
  private async start(delegate: "GPU" | "CPU") {
    const { wasm, model } = this.files!;
    // The tracker keeps the buffer it is given, so hand it a copy.
    const tracker = await PoseLandmarker.createFromOptions({ wasmLoaderPath: RALLY_FILES.loader, wasmBinaryPath: wasm }, {
      baseOptions: { modelAssetBuffer: model.slice(), delegate }, runningMode: "VIDEO", numPoses: 1, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    // The first picture is slow while the graphics chip gets ready, so spend that on a blank one.
    const blank = document.createElement("canvas"); blank.width = 320; blank.height = 240; blank.getContext("2d")!.fillRect(0, 0, 320, 240);
    tracker.detectForVideo(blank, this.next());
    this.tracker?.close(); this.tracker = tracker;
  }
  private next() { this.stamp = Math.max(this.stamp + 1, Math.round(performance.now())); return this.stamp; }

  async open(): Promise<void> {
    if (this.live) return;
    if (!navigator.mediaDevices?.getUserMedia) throw new CameraError("blocked");
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 60 } } });
    } catch (e) {
      const name = (e as DOMException).name;
      throw new CameraError(name === "NotAllowedError" || name === "SecurityError" ? "denied" : name === "NotFoundError" || name === "OverconstrainedError" ? "none" : "busy", String(e));
    }
    this.video.srcObject = this.stream;
    await this.video.play().catch(() => {});
  }

  /** Call back with every camera picture read: when it was taken (ms, page clock) and the body in it, if any. */
  watch(cb: (t: number, points: Point[] | null) => void) {
    const run = ++this.running, video = this.video as FrameVideo; let last = 0, seen = -1, failed = 0;
    const read = (now: number, meta?: Meta) => {
      if (run !== this.running) return;
      const taken = meta?.captureTime, t = taken && now - taken > 0 && now - taken < 400 ? taken : now - USUAL_DELAY_MS;
      // Where a picture takes a while to read, thirty a second is plenty; the rest of the time belongs to the drawing.
      const enough = this.cost > 8 && t - last < 28;
      if (this.tracker && video.videoWidth && t > last && !enough) {
        const before = performance.now(); let points: Point[] | null = null;
        try { points = this.tracker.detectForVideo(video, this.next()).landmarks[0] ?? null; failed = 0; }
        catch { if (++failed === 5 && !this.slow) { this.slow = true; void this.start("CPU").catch(() => {}); } }
        this.cost += (performance.now() - before - this.cost) * 0.1;
        if (last) this.fps += (1000 / Math.max(5, t - last) - this.fps) * 0.08;
        last = t; cb(t, points);
      }
      ask();
    };
    const ask = () => {
      if (run !== this.running) return;
      if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(read);
      else requestAnimationFrame((now) => { if (video.currentTime !== seen) { seen = video.currentTime; read(now); } else ask(); });
    };
    ask();
  }

  close() { this.running++; this.stream?.getTracks().forEach((t) => t.stop()); this.stream = null; this.video.srcObject = null; }
}
