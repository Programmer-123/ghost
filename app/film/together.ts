"use client";

// Several videos playing as one, round one moment. The first video is the clock. The others are sped up or slowed a
// touch until they sit where the sound says they should, because phones start a video a few hundredths of a second late.
// Everything is muted and plays inline, which is what an iPhone needs before it will start a video by itself.

import { useCallback, useEffect, useRef, useState } from "react";

/** A video, and the moment on its own clock that has to land together with the others'. */
export type Angle = { key: string; at: number };

/** The stretch shown round a hit, s: the backswing, and a ball's flight to its first bounce. */
export const BEFORE_S = 0.9;
export const AFTER_S = 1.9;
/** How long to wait on a video that hasn't answered before carrying on without it. */
const SLOW_MS = 1500;
const HOLD_MS = 250;

const wait = (ms: number) => new Promise<void>((done) => window.setTimeout(done, ms));
/** Resolves when the event comes, or after a while without it. */
export const told = (v: HTMLVideoElement, what: string, ms = SLOW_MS) =>
  new Promise<void>((done) => {
    const end = () => {
      window.clearTimeout(timer);
      v.removeEventListener(what, end);
      done();
    };
    const timer = window.setTimeout(end, ms);
    v.addEventListener(what, end);
  });
export async function seekTo(v: HTMLVideoElement, to: number) {
  if (Math.abs(v.currentTime - to) < 0.001 && !v.seeking) return;
  const there = told(v, "seeked");
  v.currentTime = to;
  await there;
}

/**
 * An iPhone shows nothing, and copies nothing, until a video has been played once. True when it played, false when the
 * phone wants a tap first (Low Power Mode does this).
 */
export async function wake(v: HTMLVideoElement): Promise<boolean> {
  try {
    await Promise.race([v.play(), wait(SLOW_MS)]);
    return true;
  } catch (e) {
    return !(e instanceof DOMException && e.name === "NotAllowedError");
  } finally {
    v.pause();
  }
}

export type Together = {
  /** Hand these to each <video>. */
  bind: (key: string) => { ref: (v: HTMLVideoElement | null) => void; onLoadedMetadata: () => void; onError: () => void };
  playing: boolean;
  toggle: () => void;
  /** Seconds from the hit. */
  off: number;
  scrub: (off: number) => void;
  speed: number;
  setSpeed: (s: number) => void;
  /** The phone won't start a video until it is tapped. */
  blocked: boolean;
  unblock: () => void;
  failed: ReadonlySet<string>;
};

/** `pace0` is how fast it plays until somebody picks another speed. */
export function useTogether(angles: readonly Angle[], pace0 = 1): Together {
  const videos = useRef(new Map<string, HTMLVideoElement>());
  const [ready, setReady] = useState<ReadonlyMap<string, HTMLVideoElement>>(new Map());
  const [failed, setFailed] = useState<ReadonlySet<string>>(new Set());
  const [blocked, setBlocked] = useState(false);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(pace0);
  const [off, setOff] = useState(-BEFORE_S);
  const pace = useRef(speed);
  const wanted = useRef<number | null>(null);
  const at = useRef(off);

  useEffect(() => {
    pace.current = speed;
    at.current = off;
  }, [speed, off]);

  const fail = (key: string) => setFailed((f) => (f.has(key) ? f : new Set([...f, key])));
  const bind = (key: string) => ({
    ref: (v: HTMLVideoElement | null) => {
      if (v) videos.current.set(key, v);
      else videos.current.delete(key);
    },
    onLoadedMetadata: async () => {
      const v = videos.current.get(key);
      if (!v) return;
      if (!v.videoWidth) return fail(key); // sound only: a format this browser doesn't know
      if (!(await wake(v))) setBlocked(true);
      if (videos.current.get(key) === v) setReady((r) => new Map(r).set(key, v));
    },
    onError: () => fail(key),
  });

  const plan = JSON.stringify(angles); // as text, so only a new shot starts the loop again
  useEffect(() => {
    const list = (JSON.parse(plan) as Angle[]).flatMap((a) => {
      const v = videos.current.get(a.key);
      return v && ready.get(a.key) === v && !failed.has(a.key) ? [{ ...a, v }] : [];
    });
    if (!list.length || blocked) return;
    let [stopped, frame] = [false, 0];
    const [first, ...rest] = list;
    const until = (a: { at: number; v: HTMLVideoElement }, o: number) => Math.min(Math.max(0, a.at + o), Math.max(0, (a.v.duration || Infinity) - 0.03));
    const all = (o: number) => Promise.all(list.map((a) => seekTo(a.v, until(a, o))));
    const halt = () => list.forEach((a) => a.v.pause());

    // Standing still, wherever the slider puts it. Only the newest place asked for is gone to.
    const still = async () => {
      halt();
      while (!stopped) {
        const to = wanted.current;
        if (to === null) await wait(30);
        else {
          wanted.current = null;
          await all(to);
        }
      }
    };
    const loop = async () => {
      while (!stopped) {
        halt();
        const from = Math.max(-BEFORE_S, -first.at);
        await all(from);
        if (stopped) return;
        setOff(from);
        await wait(HOLD_MS);
        if (stopped) return;
        first.v.playbackRate = pace.current;
        try {
          await first.v.play();
        } catch (e) {
          if (stopped) return;
          if (e instanceof DOMException && e.name === "NotAllowedError") return setBlocked(true);
          await wait(HOLD_MS);
          continue;
        }
        await new Promise<void>((done) => {
          const tick = () => {
            const o = first.v.currentTime - first.at;
            if (stopped || first.v.ended || first.v.paused || o >= AFTER_S) return done();
            first.v.playbackRate = pace.current;
            setOff(o);
            for (const a of rest) {
              const want = a.at + o;
              if (want < 0 || want > (a.v.duration || Infinity) - 0.03) {
                if (!a.v.paused) a.v.pause();
                continue;
              }
              if (a.v.paused) a.v.play().catch(() => {});
              const late = want - a.v.currentTime;
              if (Math.abs(late) > 0.4) {
                if (!a.v.seeking) a.v.currentTime = want;
              } else a.v.playbackRate = pace.current * (Math.abs(late) < 0.012 ? 1 : 1 + Math.max(-0.5, Math.min(0.5, late * 4)));
            }
            frame = window.requestAnimationFrame(tick);
          };
          tick();
        });
      }
    };
    wanted.current = playing ? null : (wanted.current ?? at.current);
    void (playing ? loop() : still());
    return () => {
      stopped = true;
      window.cancelAnimationFrame(frame);
      halt();
    };
  }, [plan, ready, failed, playing, blocked]);

  const scrub = useCallback((to: number) => {
    wanted.current = to;
    setOff(to);
    setPlaying(false);
  }, []);
  // A tap is what lets a phone in Low Power Mode play: every video is started inside it.
  const unblock = () => {
    void Promise.all([...videos.current.values()].map(wake)).then(() => setBlocked(false));
  };
  return { bind, playing, toggle: () => setPlaying((p) => !p), off, scrub, speed, setSpeed, blocked, unblock, failed };
}
