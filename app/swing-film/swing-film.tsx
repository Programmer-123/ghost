"use client";

// "Make the film", under a player's two swings: both side by side and slowed, stopped at the hit, then again with the
// body's lines, as a video to send. It shows two real swings and says nothing about them: no number is on it.

import { useEffect, useId, useRef, useState } from "react";
import { Film, Send, X } from "lucide-react";
import { Button, Input } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { Label } from "../coach/bits";
import { sendFile } from "../coach/picture";
import { day } from "../coach/words";
import { useWakeLock } from "../ghost/target/on-court";
import { filmedOn, whyNot, type NoFilm } from "./layout";
import { canFilm, makeFilm, type Pair, type Words } from "./make";
import { getMoments } from "./moments";

const WHY_NOT: Record<NoFilm, string> = {
  hand: "One video was read as right-handed and the other as left-handed, so they can't go side by side.",
  side: "In one video the swing goes to the left and in the other to the right, so side by side they wouldn't compare. Film from the same spot both times.",
  short: "One of the videos starts too close to the hit to show the swing. Start filming a few seconds before.",
};

type Props = {
  id: string;
  /** When each body check was made: a new video means a new film. */
  made: { before: number; after: number };
  words: Words;
};

/** A day from a date field, as the film says it. */
const said = (iso: string) => (iso ? day(new Date(`${iso}T12:00`).getTime()) : "");

export function SwingFilm({ id, made, words }: Props) {
  const [pair, setPair] = useState<Pair | null | "none">(null);
  const [able, setAble] = useState(true);
  const [share, setShare] = useState<number | null>(null);
  const [film, setFilm] = useState<{ file: File; url: string } | null>(null);
  const [failed, setFailed] = useState(false);
  const [on, setOn] = useState({ before: "", after: "" });
  const run = useRef<AbortController | null>(null);
  const field = useId();
  const { before, after } = made;
  useEffect(() => {
    let live = true;
    void canFilm().then((can) => live && setAble(can));
    void Promise.all([getMoments(id, "before", before), getMoments(id, "after", after)]).then(([a, b]) => {
      if (!live) return;
      setPair(a && b ? { before: a, after: b } : "none");
      if (a && b) setOn(filmedOn(a, b));
    });
    return () => {
      live = false;
      run.current?.abort();
    };
  }, [id, before, after]);
  useEffect(() => () => { if (film) URL.revokeObjectURL(film.url); }, [film]);
  useWakeLock(share !== null);
  if (!pair) return null;

  const why = pair === "none" ? "These were opened before this page could make a film, or this browser didn't keep their pictures. Open both videos again to make one." : (whyNot(pair.before, pair.after) && WHY_NOT[whyNot(pair.before, pair.after)!]) || (able ? null : "This browser can't make a film. On an iPhone it takes iOS 16.4 or newer.");
  const make = async () => {
    if (pair === "none") return;
    const mine = new AbortController();
    run.current = mine;
    setFailed(false);
    setFilm(null);
    setShare(0);
    try {
      const name = `${words.title} before and after`.replace(/[^\p{L}\p{N}]+/gu, "-").toLowerCase();
      const file = await makeFilm(pair, words, { before: said(on.before), after: said(on.after) }, name, (s) => { if (!mine.signal.aborted) setShare(s); }, mine.signal);
      if (mine.signal.aborted) return;
      if (file) setFilm({ file, url: URL.createObjectURL(file) });
      else setAble(false);
    } catch {
      if (!mine.signal.aborted) setFailed(true);
    } finally {
      if (run.current === mine) setShare(null);
    }
  };
  return (
    <section className="flex flex-col gap-5 border-t pt-8" aria-labelledby="film-h">
      <div className="flex max-w-[60ch] flex-col gap-2">
        <h2 id="film-h" className="text-[21px] leading-tight">A film to send</h2>
        <p className="text-[15px] leading-relaxed text-(--soft)">Both swings side by side in slow motion, lined up at the hit, then again with the lines on. About ten seconds, made on this phone.</p>
      </div>
      {why ? (
        <p className="max-w-[60ch] text-[15px] leading-relaxed text-pretty">{why}</p>
      ) : share !== null ? (
        <div className="flex max-w-md flex-col gap-4">
          <div role="progressbar" aria-label="Making the film" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(share * 100)} className="h-0.5 w-full bg-(--line)">
            <div className="h-full bg-foreground" style={{ width: `${share * 100}%` }} />
          </div>
          <p className={cn(mono.label, "text-muted-foreground")}>Making the film · {Math.round(share * 100)}%</p>
          <Button type="button" variant="outline" onClick={() => { run.current?.abort(); setShare(null); }} className="h-14 max-sm:w-full sm:self-start sm:px-7!">
            <X aria-hidden /> Stop
          </Button>
        </div>
      ) : film ? (
        <div className="flex max-w-md flex-col gap-4">
          <video src={`${film.url}#t=0.001`} controls playsInline muted preload="auto" className="w-full border" aria-label="Both swings side by side, slowed, stopping at the hit" />
          <Button type="button" onClick={() => void sendFile(film.file)} className="h-14">
            <Send aria-hidden /> Send the film
          </Button>
        </div>
      ) : (
        <>
          <div className="grid max-w-md grid-cols-2 gap-4">
            {(["before", "after"] as const).map((side) => (
              <div key={side} className="flex min-w-0 flex-col gap-2">
                <label htmlFor={`${field}-${side}`}>
                  <Label>{side === "before" ? "Before, filmed on" : "After, filmed on"}</Label>
                </label>
                <Input id={`${field}-${side}`} type="date" value={on[side]} onChange={(e) => setOn({ ...on, [side]: e.target.value })} className="h-12! px-3! text-[16px]!" />
              </div>
            ))}
          </div>
          <Button type="button" onClick={() => void make()} className="h-14 max-sm:w-full sm:self-start sm:px-7!">
            <Film aria-hidden /> Make the film
          </Button>
        </>
      )}
      {failed && <p role="alert" className="text-[15px] leading-relaxed text-destructive">The film stopped part-way. Keep this page open while it&apos;s made, and try again.</p>}
    </section>
  );
}
