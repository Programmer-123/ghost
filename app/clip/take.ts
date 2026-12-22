// Making the clip: one canvas and one microphone, recorded together by the phone itself. Written round what goes wrong
// on a phone. The take is handed over once a second, so a call, a locked screen or a fault in the recorder keeps
// everything up to that second. Asking for it each second is also what stops Safari 26 from freezing the picture part
// way (WebKit bug 315091). The microphone is let go of the moment a recording ends, however it ends.

import type { Size } from "../coach/frame";
import { SOUND_BITS, noMicFrom, pickType, type Ended, type NoMic, type Voice } from "./clip";
import { whole } from "./whole";

const can = (type: string) => MediaRecorder.isTypeSupported(type);
/** Whether this browser can make a clip with a voice on it that will play on any phone. */
export const canMake = () => typeof MediaRecorder !== "undefined" && "captureStream" in HTMLCanvasElement.prototype && pickType(can, true) !== null;

/** The microphone, cleaned up for a noisy court, or why there isn't one. */
export async function openMic(): Promise<MediaStreamTrack | NoMic> {
  if (!navigator.mediaDevices?.getUserMedia) return "never";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    return stream.getAudioTracks()[0];
  } catch (e) {
    return noMicFrom(e instanceof Error ? e.name : "");
  }
}

/** How loud the microphone is now, 0 to 1. A browser that won't say is taken to hear something. */
export type Ear = { loud: () => number; heard: () => boolean; close: () => void };
export function listenTo(mic: MediaStreamTrack): Ear {
  try {
    const sound = new AudioContext();
    void sound.resume().catch(() => {});
    const at = sound.createAnalyser();
    at.fftSize = 1024;
    sound.createMediaStreamSource(new MediaStream([mic])).connect(at);
    const wave = new Float32Array(at.fftSize);
    let most = 0;
    const loud = () => {
      at.getFloatTimeDomainData(wave);
      const now = wave.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
      most = Math.max(most, now);
      return Math.min(1, now * 2.5);
    };
    return { loud, heard: () => sound.state !== "running" || most > 0.004, close: () => void sound.close().catch(() => {}) };
  } catch {
    return { loud: () => 0, heard: () => true, close: () => {} };
  }
}

/** What came out of the recorder. */
export type Made = { blob: Blob; ms: number; why: Ended; /** The phone lost the end of it. */ cut: boolean };
export type Take = Made & {
  voice: Voice;
  /** A picture from it, shown until it's played: an iPhone shows black otherwise. */
  poster: Blob | null;
  size: Size;
};
export type Recording = { /** When it began, by performance.now(). */ from: number; end: (why: Ended) => void };

/** The last words are still on their way through the phone when stop is tapped. */
const TAIL_MS = 350;
/** Some iPhones never say a recording has ended (iOS 15 did it often). What they handed over is still good. */
const ANSWER_MS = 4000;
/** The microphone goes quiet for a moment by itself. Longer than this and a call has it. */
const TAKEN_MS = 1500;

type Options = {
  canvas: HTMLCanvasElement;
  sound: MediaStreamTrack | null;
  bits: number;
  onEnd: (made: Made | null) => void;
};

/** Records the canvas, with the sound given, until `end`, or until the phone takes something away. */
export function record({ canvas, sound, bits, onEnd }: Options): Recording {
  const mimeType = pickType(can, Boolean(sound));
  const stream = canvas.captureStream(30);
  if (sound) stream.addTrack(sound);
  const recorder = new MediaRecorder(stream, { ...(mimeType ? { mimeType } : {}), videoBitsPerSecond: bits, ...(sound ? { audioBitsPerSecond: SOUND_BITS } : {}) });
  const parts: Blob[] = [];
  let ending = false, taken = 0;
  const from = performance.now();

  const end = (why: Ended) => {
    if (ending) return;
    ending = true;
    document.removeEventListener("visibilitychange", away);
    window.clearTimeout(taken);
    const ms = performance.now() - from;
    let done = false;
    const finish = async () => {
      if (done) return;
      done = true;
      stream.getTracks().forEach((t) => t.stop()); // the microphone's own light goes out here
      const { file, picture, sound: heard } = await whole(new Blob(parts, { type: "video/mp4" }));
      if (!parts.some((p) => p.size > 0)) return onEnd(null);
      // Both should last as long as the recording did. A second or two short of a long one is a phone that was busy.
      const short = Math.min(picture ?? ms, sound ? (heard ?? ms) : ms);
      onEnd({ blob: file, ms: Math.round(picture ?? ms), why, cut: short < ms - Math.max(2000, ms * 0.08) });
    };
    recorder.onstop = () => void finish();
    const stop = () => {
      if (recorder.state !== "inactive") recorder.stop();
      else void finish();
      window.setTimeout(() => void finish(), ANSWER_MS);
    };
    if (why === "stop" || why === "full") window.setTimeout(stop, TAIL_MS);
    else stop(); // now: a page that's being hidden may never get another turn
  };
  const away = () => document.hidden && end("away");
  recorder.ondataavailable = (e) => void (e.data.size > 0 && parts.push(e.data));
  recorder.onerror = () => end("broke");
  recorder.onstop = () => end("broke"); // nobody asked it to
  document.addEventListener("visibilitychange", away);
  sound?.addEventListener("ended", () => end("mic"));
  sound?.addEventListener("mute", () => (taken = window.setTimeout(() => end("mic"), TAKEN_MS)));
  sound?.addEventListener("unmute", () => window.clearTimeout(taken));
  recorder.start(1000);
  return { from, end };
}

/** A picture of what's on a canvas now. */
export const posterOf = (canvas: HTMLCanvasElement) => new Promise<Blob | null>((done) => canvas.toBlob(done, "image/jpeg", 0.85));
