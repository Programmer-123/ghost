"use client";

// Frames for the click-to-fix page, fetched once and kept as blob URLs, so stepping back and forth and the
// next hit's frames (fetched ahead) show at once. The proxy sends every answer with no-store, so the
// browser's own cache can't do this. The oldest frames are released past KEEP.

import { useEffect, useState } from "react";

const KEEP = 160;
const frames = new Map<string, Promise<string>>();

function evict(): void {
  while (frames.size > KEEP) {
    const oldest = frames.keys().next().value;
    if (oldest === undefined) return;
    const url = frames.get(oldest);
    frames.delete(oldest);
    void url?.then((u) => URL.revokeObjectURL(u), () => undefined);
  }
}

async function fetchFrame(url: string): Promise<string> {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) {
    let detail = `The service answered ${res.status}.`;
    try {
      const body: unknown = await res.json();
      if (typeof body === "object" && body !== null) {
        const d = (body as { detail?: unknown; error?: unknown }).detail ?? (body as { error?: unknown }).error;
        if (typeof d === "string") detail = d;
      }
    } catch {
      // keep the status line
    }
    throw new Error(res.status === 502 ? "The local service isn't running." : detail);
  }
  return URL.createObjectURL(await res.blob());
}

/** The frame as a blob URL; a failed fetch is forgotten, so asking again retries. */
export function loadFrame(url: string): Promise<string> {
  const known = frames.get(url);
  if (known) {
    frames.delete(url); // most recently used goes to the end
    frames.set(url, known);
    return known;
  }
  const p = fetchFrame(url);
  frames.set(url, p);
  p.catch(() => {
    if (frames.get(url) === p) frames.delete(url);
  });
  evict();
  return p;
}

/** Fetch frames ahead of time; errors are left for when the frame is shown. */
export function prefetchFrames(urls: string[]): void {
  for (const u of urls) void loadFrame(u).catch(() => undefined);
}

/**
 * The frame for `url`. While a new frame loads, `src` stays on the last frame that loaded (so stepping
 * never blanks the picture) and `fresh` is false; `error` is set when this frame couldn't be fetched.
 * Change `attempt` to fetch a failed frame again.
 */
export type FrameState = { src: string | null; fresh: boolean; error: string | null };

export function useFrame(url: string | null, attempt = 0): FrameState {
  const [shown, setShown] = useState<{ url: string; src: string } | null>(null);
  const [failed, setFailed] = useState<{ url: string; attempt: number; message: string } | null>(null);
  useEffect(() => {
    if (!url) return;
    let live = true;
    loadFrame(url).then(
      (src) => {
        if (live) setShown({ url, src });
      },
      (error: unknown) => {
        if (live) setFailed({ url, attempt, message: error instanceof Error ? error.message : String(error) });
      },
    );
    return () => {
      live = false;
    };
  }, [url, attempt]);
  const error = failed && failed.url === url && failed.attempt === attempt ? failed.message : null;
  return { src: shown?.src ?? null, fresh: shown !== null && shown.url === url, error };
}
