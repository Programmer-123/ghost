/**
 * The camera and the body tracker. Every frame is read here, in this tab, and thrown away: nothing is recorded or sent.
 * The page's own security policy (scripts/build-rally.mjs) blocks requests to anywhere else, so this holds even for the
 * tracker's own usage report, which would otherwise go to Google.
 */
import { PoseLandmarker } from "@mediapipe/tasks-vision";
import type { Point } from "./swing";

/** Set by the build: where the tracker's files are and how big they are, for an honest progress bar. */
declare const RALLY_FILES: { loader: string; wasm: string; model: string; wasmBytes: number; modelBytes: number };

export type Trouble = "denied" | "none" | "busy" | "blocked" | "load" | "lost";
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
  /** The camera has gone: unplugged, or a phone standing in for it was picked up. */
  onLost: () => void = () => {};
  private tracker: PoseLandmarker | null = null;
  private loading: Promise<void> | null = null;
  private files: { wasm: string; model: Uint8Array } | null = null;
  private stream: MediaStream | null = null;
  private running = 0;
  private stamp = 0;
  private slow = false;
  /** One more tracker for two people at once. Each only ever sees one half of the picture, with one person in it. */
  private second: PoseLandmarker | null = null;
  private half: HTMLCanvasElement | null = null;
  private chip: "GPU" | "CPU" = "GPU";
  /** Which camera, when there are several (an iPhone can stand in for a Mac's). */
  lens: string | null = null;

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
    const tracker = await this.make(delegate); this.tracker?.close(); this.tracker = tracker; this.chip = delegate;
    if (this.second) { const other = this.second; this.second = null; other.close(); this.second = await this.make(delegate); }
  }
  /** The second tracker, wanted only when two people play at once. */
  async loadPair(): Promise<void> {
    await this.load(); try { this.second ??= await this.make(this.chip).catch(async () => { await this.start("CPU"); return this.make("CPU"); }); } catch (e) { throw new CameraError("load", String(e)); }
  }
  get paired() { return !!this.tracker && !!this.second; }
  private async make(delegate: "GPU" | "CPU") {
    const { wasm, model } = this.files!;
    // The tracker keeps the buffer it is given, so hand it a copy.
    const tracker = await PoseLandmarker.createFromOptions({ wasmLoaderPath: RALLY_FILES.loader, wasmBinaryPath: wasm }, {
      baseOptions: { modelAssetBuffer: model.slice(), delegate }, runningMode: "VIDEO", numPoses: 1, minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    });
    // The first picture is slow while the graphics chip gets ready, so spend that on a blank one.
    const blank = document.createElement("canvas"); blank.width = 320; blank.height = 240; blank.getContext("2d")!.fillRect(0, 0, 320, 240);
    tracker.detectForVideo(blank, this.next()); return tracker;
  }
  private next() { this.stamp = Math.max(this.stamp + 1, Math.round(performance.now())); return this.stamp; }

  /** Turn the camera on. `wide` asks for the whole width of the sensor, which two people need. */
  async open(wide = false): Promise<void> {
    if (this.live) return;
    if (!navigator.mediaDevices?.getUserMedia) throw new CameraError("blocked");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { ...(this.lens ? { deviceId: { exact: this.lens } } : { facingMode: "user" }), width: { ideal: wide ? 1280 : 640 }, height: { ideal: wide ? 720 : 480 }, frameRate: { ideal: 60 } } });
      // Two asks at once (somebody changed their mind while the browser was asking): keep the first.
      if (this.live) { stream.getTracks().forEach((t) => t.stop()); return; }
      this.stream = stream; stream.getVideoTracks()[0]?.addEventListener("ended", () => { if (this.stream === stream) this.onLost(); });
    } catch (e) {
      const name = (e as DOMException).name;
      // The camera they picked has gone, so take whichever there is.
      if (this.lens && (name === "NotFoundError" || name === "OverconstrainedError")) { this.lens = null; return this.open(wide); }
      throw new CameraError(name === "NotAllowedError" || name === "SecurityError" ? "denied" : name === "NotFoundError" || name === "OverconstrainedError" ? "none" : "busy", String(e));
    }
    this.video.srcObject = this.stream;
    await this.video.play().catch(() => {});
  }

  /** The cameras to choose from, once the browser has said yes to one. */
  async lenses(): Promise<string[]> {
    try { return (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput" && d.deviceId).map((d) => d.deviceId); } catch { return []; }
  }
  /** Change to the next camera. */
  async nextLens(wide: boolean) {
    const all = await this.lenses(), now = this.stream?.getVideoTracks()[0]?.getSettings().deviceId ?? this.lens; if (all.length < 2) return;
    this.lens = all[(all.indexOf(now ?? "") + 1) % all.length]; this.stream?.getTracks().forEach((t) => t.stop()); this.stream = null; await this.open(wide);
  }

  /** Call back with every camera picture read: when it was taken (ms, page clock) and the body in it, if any. */
  watch(cb: (t: number, points: Point[] | null) => void) {
    this.each((t) => cb(t, this.look(this.tracker!, this.video)), () => !!this.tracker);
  }
  /**
   * The same for two people side by side, left of the screen (0) and right (1). Points come back in the half's own picture, 0 to 1 across it.
   * When reading both would take too long, whoever `turn` says is about to hit is read every time and the other every third.
   */
  watchPair(cb: (who: 0 | 1, t: number, points: Point[] | null) => void, turn: () => 0 | 1 | null) {
    let n = 0;
    this.each((t) => {
      n++; const lead = turn() ?? ((n % 2) as 0 | 1), both = this.cost < 15 || turn() === null || n % 3 === 0;
      cb(lead, t, this.look(lead ? this.second! : this.tracker!, this.crop(lead))); if (both) { const rest = lead ? 0 : 1; cb(rest, t, this.look(rest ? this.second! : this.tracker!, this.crop(rest))); }
    }, () => this.paired);
  }
  /** Half of the picture. The screen is a mirror, so the left of the screen is the right of the camera's picture. */
  private crop(who: 0 | 1) {
    const v = this.video, c = (this.half ??= document.createElement("canvas")), w = v.videoWidth / 2, h = v.videoHeight, k = Math.min(1, 480 / h);
    if (c.width !== Math.round(w * k)) { c.width = Math.round(w * k); c.height = Math.round(h * k); } c.getContext("2d")!.drawImage(v, who ? 0 : w, 0, w, h, 0, 0, c.width, c.height); return c;
  }
  private failed = [0, 0];
  private look(tracker: PoseLandmarker, from: HTMLVideoElement | HTMLCanvasElement): Point[] | null {
    const before = performance.now(), which = Number(tracker === this.second); let points: Point[] | null = null;
    try { points = tracker.detectForVideo(from, this.next()).landmarks[0] ?? null; this.failed[which] = 0; }
    catch { if (++this.failed[which] === 5 && !this.slow) { this.slow = true; void this.start("CPU").catch(() => {}); } }
    this.cost += (performance.now() - before - this.cost) * 0.1; return points;
  }
  private each(cb: (t: number) => void, ready: () => boolean) {
    const run = ++this.running, video = this.video as FrameVideo; let last = 0, seen = -1; this.failed = [0, 0];
    const read = (now: number, meta?: Meta) => {
      if (run !== this.running) return;
      const taken = meta?.captureTime, t = taken && now - taken > 0 && now - taken < 400 ? taken : now - USUAL_DELAY_MS;
      // Where a picture takes a while to read, thirty a second is plenty; the rest of the time belongs to the drawing.
      const enough = this.cost > 8 && t - last < 28;
      if (ready() && video.videoWidth && t > last && !enough) {
        if (last) this.fps += (1000 / Math.max(5, t - last) - this.fps) * 0.08;
        last = t; cb(t);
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
