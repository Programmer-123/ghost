"use client";

// The body tracker's download, so it can be done at home on Wi-Fi before a court with no signal: how big it is, how far
// it has got, a way to stop and carry on, and whether this phone has it. The fetching is files.ts.

import { useEffect, useState, useSyncExternalStore } from "react";
import { Check, Download, Pause } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { useWakeLock } from "../ghost/target/on-court";
import { DOWNLOAD_MB, KEPT_IN, LOADER, MODEL, WASM, getReady } from "./files";
import { ClipError, Stopped } from "./trouble";

const PIECES = [LOADER, WASM, ...MODEL];
const ALL = PIECES.reduce((n, p) => n + p.sent, 0);

/** How much of it is kept already, counted as it's sent, so a download that stopped can say how much is left. */
async function keptSoFar(): Promise<number> {
  try {
    if (!(await caches.has(KEPT_IN))) return 0; // opening it would make it
    const kept = await caches.open(KEPT_IN);
    const here = await Promise.all(PIECES.map((p) => kept.match(new URL(p.url, document.baseURI).href)));
    return PIECES.reduce((n, p, i) => n + (here[i] ? p.sent : 0), 0);
  } catch {
    return 0; // this browser keeps nothing for a page
  }
}

const onSignal = (tell: () => void) => {
  for (const on of ["online", "offline"]) window.addEventListener(on, tell);
  return () => {
    for (const on of ["online", "offline"]) window.removeEventListener(on, tell);
  };
};

type End = "no-room" | "not-allowed" | "offline" | "outdated";
const ENDED: Record<End, string> = {
  "no-room": "This phone has no room to keep it. Free about 50 MB, then carry on. Until then, each body check downloads it again.",
  "not-allowed": "This browser isn't keeping it, so each body check downloads it again. A private window does that: use an ordinary one.",
  offline: "The signal dropped. Carry on when it's back: the parts that finished are kept.",
  outdated: "This page is out of date. Reload it, then try again.",
};

/** `reads` is how many videos have been read on this visit: each one fetches whatever was missing. */
export function GetTracker({ reads }: { reads: number }) {
  const [have, setHave] = useState<number | null>(null);
  const [got, setGot] = useState(0);
  /** The download on now, which this stops. */
  const [run, setRun] = useState<AbortController | null>(null);
  const [end, setEnd] = useState<End | null>(null);
  const online = useSyncExternalStore(onSignal, () => navigator.onLine, () => true);
  useEffect(() => {
    let live = true;
    void keptSoFar().then((n) => live && setHave(n));
    return () => {
      live = false;
    };
  }, [reads]);
  useEffect(() => () => run?.abort(), [run]); // leaving the page pauses it
  useWakeLock(run !== null); // a locked phone stops the download

  const go = async () => {
    const mine = new AbortController();
    setRun(mine);
    setGot(0);
    setEnd(null);
    try {
      const kept = await getReady((n) => setGot(Math.round(n / 1e5) * 1e5), mine.signal);
      if (kept !== "kept") setEnd(kept);
    } catch (e) {
      if (!(e instanceof Stopped)) setEnd(e instanceof ClipError && e.why === "outdated" ? "outdated" : "offline");
    }
    setHave(await keptSoFar());
    setRun((now) => (now === mine ? null : now));
  };

  if (have === null) return null;
  if (have === ALL && !run) {
    return (
      <p role="status" className="flex items-center gap-2 text-[14px] leading-relaxed text-(--soft)">
        <Check aria-hidden className="size-4 shrink-0" /> The body tracker is on this phone, so a body check needs no signal.
      </p>
    );
  }
  const here = run ? Math.max(got, have) : have, mb = Math.round(here / 1e6);
  // A video has been read and the tracker still isn't here: a private window, or a phone with no room.
  const refused = end ?? (reads ? "not-allowed" : null);
  return (
    <section aria-label="The body tracker" aria-busy={run !== null} className="flex flex-col gap-4 border p-5 sm:p-6">
      <div className="flex items-baseline justify-between gap-4">
        <h2 className="text-[17px] leading-snug">{run ? "Downloading the body tracker" : "Get the body tracker before court"}</h2>
        {(run || have > 0) && (
          <span className={cn(mono.value, "shrink-0 text-[15px]")}>
            {mb} of {DOWNLOAD_MB} MB
          </span>
        )}
      </div>
      {(run || have > 0) && (
        <div role="progressbar" aria-label="Body tracker download" aria-valuemin={0} aria-valuemax={DOWNLOAD_MB} aria-valuenow={mb} aria-valuetext={`${mb} of ${DOWNLOAD_MB} MB`} className="h-1 bg-(--line)">
          <div className="h-full bg-foreground" style={{ width: `${(100 * here) / ALL}%` }} />
        </div>
      )}
      {run ? (
        <p className="text-[15px] leading-relaxed text-(--soft)">Keep this page open. If it stops, it carries on from the last part that finished.</p>
      ) : refused ? (
        <p role="alert" className="text-[15px] leading-relaxed">
          {ENDED[refused]}
        </p>
      ) : !online ? (
        <p className="text-[15px] leading-relaxed text-(--soft)">No signal, so it can&apos;t download here. Counting works without it.</p>
      ) : (
        <p className="text-[15px] leading-relaxed text-(--soft)">
          {have > 0 ? "It carries on from here. Use Wi-Fi if you can." : `A body check needs it once, about ${DOWNLOAD_MB} MB. Download it on Wi-Fi now and a body check works on court with no signal.`}
        </p>
      )}
      {run ? (
        <Button variant="outline" onClick={() => run.abort()} className="h-12 max-sm:w-full sm:self-start sm:px-7!">
          <Pause aria-hidden /> Pause
        </Button>
      ) : (
        online && end !== "outdated" && (
          <Button variant="outline" onClick={() => void go()} className="h-12 max-sm:w-full sm:self-start sm:px-7!">
            <Download aria-hidden /> {have > 0 ? "Carry on" : "Download it now"}
          </Button>
        )
      )}
    </section>
  );
}
