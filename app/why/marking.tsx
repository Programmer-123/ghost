"use client";

// The balls one at a time, looped at half speed, with one question under them. Whoever watches answers it: the coach, the
// player or a parent. What the page is reading meanwhile is one quiet line, and nothing here ever waits for it.

import { useEffect, useMemo, useState, type ReactNode } from "react";
import { ChevronLeft, ChevronRight, Plus, Undo2 } from "lucide-react";
import { Summary } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { BRAND } from "../coach/brand";
import { urlOf } from "../coach/stage";
import { Controls, TapToPlay } from "../film/angles";
import { REACH } from "../film/hits";
import type { More } from "../film/missed";
import { FindMoment } from "../film/moment";
import { addOne, answer, type Mark, type Said, type Shot } from "../film/session";
import type { Take } from "../film/line-up";
import { useTogether } from "../film/together";
import { GHOST_COLOUR, YOU_COLOUR } from "../ghost/colours";

type Props = {
  file: File;
  seconds: number;
  takes: readonly Take[];
  shots: readonly Shot[];
  said: Said;
  onSay: (s: Said) => void;
  reach: number;
  /** Listens for quieter hits, and says what it found. */
  onHarder: () => More | null;
  /** What is being read meanwhile, in a few words. */
  reading: ReactNode;
  /** After the last ball, or when they stop before it. */
  onEnd: () => void;
};

export function Marking({ file, seconds, takes, shots, said, onSay, reach, onHarder, reading, onEnd }: Props) {
  // Kept as a moment, not a number, so finding more balls doesn't jump to another one.
  const [where, setWhere] = useState<number | null>(null);
  const [before, setBefore] = useState<readonly { said: Said; at: number }[]>([]);
  const [adding, setAdding] = useState<number | null>(null);
  const [news, setNews] = useState<string | null>(null);
  const first = Math.max(0, shots.findIndex((s) => !s.mark));
  const n = where === null ? first : shots.reduce((best, s, i) => (Math.abs(s.t - where) < Math.abs(shots[best].t - where) ? i : best), 0);
  const shot: Shot | undefined = shots[n];
  const ins = shots.filter((s) => s.mark === "in").length, outs = shots.filter((s) => s.mark === "out").length;

  const mark = (m: Mark) => {
    if (!shot) return;
    setNews(null);
    setBefore((b) => [...b.slice(-60), { said, at: shot.t }]);
    onSay({ ...said, marks: answer(said.marks, takes, shot, m) });
    const next = [...shots.keys()].filter((i) => i !== n && !shots[i].mark), on = next.find((i) => i > n) ?? next[0];
    if (on === undefined) onEnd();
    else setWhere(shots[on].t);
  };
  const undo = () => {
    const last = before.at(-1);
    if (!last) return;
    setBefore(before.slice(0, -1));
    onSay(last.said);
    setWhere(last.at);
  };
  const to = (i: number) => shots[i] && setWhere(shots[i].t);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (adding !== null || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.target instanceof HTMLInputElement && e.key.startsWith("Arrow")) return;
      if (e.key === "i") mark("in");
      else if (e.key === "o") mark("out");
      else if (e.key === "n") mark("not");
      else if (e.key === "u") undo();
      else if (e.key === "ArrowRight") to(n + 1);
      else if (e.key === "ArrowLeft") to(n - 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  if (adding !== null || !shots.length) {
    const at = adding ?? 0;
    return (
      <div className="flex max-w-[860px] flex-col gap-5">
        <h1 className="text-[21px] leading-tight">{shots.length ? `Find the hit ${BRAND} missed.` : "No hits heard."}</h1>
        {!shots.length && <p className="max-w-[60ch] text-[15px] leading-relaxed text-(--soft)">{BRAND} finds each ball by its sound and didn&apos;t hear any in this video. You can pick each one out yourself.</p>}
        <FindMoment file={file} name="Your video" seconds={seconds} at={at} onAt={setAdding} />
        <Button
          type="button"
          onClick={() => {
            onSay({ ...said, added: addOne(said.added, takes, { clip: 0, t: at }) });
            setWhere(at);
            setAdding(null);
          }}
          className="h-14 w-full sm:max-w-sm"
        >
          The hit is here
        </Button>
        {shots.length > 0 && (
          <Button type="button" variant="ghost" onClick={() => setAdding(null)} className="self-start px-0!">
            Back to the balls
          </Button>
        )}
      </div>
    );
  }
  return (
    <div className="flex flex-1 flex-col gap-4 lg:grid lg:flex-none lg:grid-cols-[minmax(0,1fr)_320px] lg:items-start lg:gap-x-10">
      <h1 className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 text-[21px] leading-tight lg:col-span-2">
        <span>
          Ball {n + 1} <span className="text-(--soft)">of {shots.length}</span>
        </span>
        {ins + outs > 0 && (
          <span className={cn(mono.value, "text-[14px]")}>
            <span style={{ color: GHOST_COLOUR }}>{ins} in</span> <span className="text-muted-foreground">·</span> <span style={{ color: YOU_COLOUR }}>{outs} out</span>
          </span>
        )}
      </h1>
      <OneBall file={file} at={shot.t} />
      <div className="mt-auto flex flex-col gap-3 [touch-action:manipulation] lg:mt-0">
        {news && (
          <p role="status" className="text-[14px] text-(--soft)">
            {news}
          </p>
        )}
        <p className="text-[15px]">Did it go in?</p>
        <div className="grid grid-cols-2 gap-2.5">
          {(["in", "out"] as const).map((m) => (
            <Button key={m} type="button" variant={m === "in" ? "default" : "outline"} aria-pressed={shot.mark === m} onClick={() => mark(m)} className={cn("h-[clamp(64px,10svh,96px)] text-[21px]!", shot.mark && shot.mark !== m && "opacity-45", shot.mark === m && "outline-2 outline-offset-2 outline-(--you)")}>
              {m === "in" ? "In" : "Out"}
            </Button>
          ))}
        </div>
        <div className="flex items-center gap-2.5">
          <Button type="button" variant="outline" aria-label="The ball before" disabled={n === 0} onClick={() => to(n - 1)} className="size-11 shrink-0 p-0!">
            <ChevronLeft aria-hidden />
          </Button>
          <Button type="button" variant="outline" aria-pressed={shot.mark === "not"} onClick={() => mark("not")} className={cn("h-11 min-w-0 flex-1 px-2!", shot.mark === "not" && "outline-2 outline-offset-2 outline-(--you)")}>
            Not one of theirs
          </Button>
          <Button type="button" variant="outline" aria-label="The ball after" disabled={n === shots.length - 1} onClick={() => to(n + 1)} className="size-11 shrink-0 p-0!">
            <ChevronRight aria-hidden />
          </Button>
        </div>
        <div className="flex flex-wrap items-center justify-between gap-x-4">
          <Button type="button" variant="ghost" disabled={!before.length} onClick={undo} className="px-0!">
            <Undo2 aria-hidden /> Undo
          </Button>
          {ins + outs > 0 && (
            <Button type="button" variant="ghost" onClick={onEnd} className="px-0!">
              Stop here
            </Button>
          )}
        </div>
        <div role="status" className="min-h-5 border-t pt-3 text-[13px] leading-snug text-muted-foreground">{reading}</div>
        <details className="border-t">
          <Summary>Hits missing?</Summary>
          <div className="flex flex-col gap-3 pb-3">
            <p className="text-[14px] leading-relaxed text-(--soft)">{BRAND} stops at loud, sharp sounds. It can listen harder for the softer ones, and then it stops at more that aren&apos;t theirs.</p>
            <div className="flex flex-wrap gap-2">
              <Button
                type="button"
                variant="outline"
                disabled={reach >= REACH.most}
                onClick={() => {
                  setWhere(shot.t);
                  const more = onHarder();
                  setNews(more ? `${more.more} more ${more.more === 1 ? "hit" : "hits"} heard.` : "No more hits heard.");
                }}
              >
                Listen harder
              </Button>
              <Button type="button" variant="outline" onClick={() => setAdding(shot.t)}>
                <Plus aria-hidden /> Add one myself
              </Button>
            </div>
          </div>
        </details>
      </div>
    </div>
  );
}

/** One ball, from the backswing to its first bounce, over and over. */
export function OneBall({ file, at }: { file: File; at: number }) {
  const film = useTogether(useMemo(() => [{ key: "video", at }], [at]), 0.5), { ref, onLoadedMetadata, onError } = film.bind("video");
  return (
    <div className="flex min-w-0 flex-col gap-3">
      {film.failed.has("video") ? (
        <p role="alert" className="grid aspect-video place-items-center border p-6 text-center text-[15px] text-(--soft)">This browser can&apos;t show that video. Try it on the phone that filmed it.</p>
      ) : (
        <video ref={ref} src={urlOf(file)} muted playsInline preload="auto" disablePictureInPicture aria-label="This ball" onLoadedMetadata={onLoadedMetadata} onError={onError} className="block max-h-[46svh] w-full border bg-black object-contain lg:max-h-[max(240px,calc(100svh-260px))]" />
      )}
      <TapToPlay film={film} />
      <Controls film={film} />
    </div>
  );
}
