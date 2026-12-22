"use client";

// Every point of a match in plain words, under the game it was in, and putting one right: the same three questions as
// beside the court, asked again about that one point.

import { useState } from "react";
import { ArrowLeft, Trash2 } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { DISPLAY, Label } from "../coach/bits";
import { capital } from "../coach/words";
import { other, play, type Match, type Point } from "./match";
import { BESIDE, Bar, Close, Full, Pad, Question, Small } from "./match-pad";
import { moreFor, type Ask, type More } from "./match-tap";
import { call, gamesTold, matchName, namesIn, pointWords, question } from "./match-words";

/** `newest` puts the last one first, for somebody who has just seen a wrong one. Without `onPick` it is only to read. */
export function EveryPoint({ m, onPick, newest = false }: { m: Match; onPick?: (i: number) => void; newest?: boolean }) {
  const games = gamesTold(m);
  const inOrder = <T,>(list: T[]) => (newest ? [...list].reverse() : list);
  return (
    <ol className="flex flex-col gap-6">
      {inOrder(games).map((g) => (
        <li key={g.points[0].i} className="flex flex-col gap-1.5">
          <h3 className="flex flex-wrap items-baseline justify-between gap-x-4">
            <Label className="wrap-anywhere">{g.title}</Label>
            {g.to && <span className="text-[14px] tracking-normal wrap-anywhere text-(--soft)">Game to {g.to}</span>}
          </h3>
          <ol className="ghost-rows flex flex-col">
            {inOrder(g.points).map((p) => {
              const line = (
                <>
                  <span className={cn(mono.value, "w-[84px] shrink-0 text-[13px] leading-snug text-(--soft)")}><span className="line-clamp-2 whitespace-normal">{p.call}</span>{p.call && <span className="sr-only">. </span>}</span>
                  <span className="min-w-0 flex-1 text-[15px] leading-snug wrap-anywhere">
                    {p.words} {p.second && <span className="text-(--soft)">Second serve.</span>}
                  </span>
                </>
              );
              return (
                <li key={p.i}>
                  {onPick ? (
                    <button type="button" onClick={() => onPick(p.i)} className="flex min-h-12 w-full items-baseline gap-3 py-3 text-left transition-colors hover:bg-(--accent)">
                      {line}
                    </button>
                  ) : (
                    <span className="flex items-baseline gap-3 py-2.5">{line}</span>
                  )}
                </li>
              );
            })}
          </ol>
        </li>
      ))}
    </ol>
  );
}

/** Every point over the court screen, to find the wrong one without leaving the match. */
export function PointsOver({ m, onPick, onLeave }: { m: Match; onPick: (i: number) => void; onLeave: () => void }) {
  return (
    <Full label="Every point" onLeave={onLeave} className="gap-6">
      <div className="flex items-start justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-2 pt-1.5">
          <h1 className={cn(DISPLAY, "text-[clamp(30px,8.4vw,42px)] leading-none")}>Which one was wrong?</h1>
          <p className="text-[15px] text-(--soft)">The last point is first. Tap one to put it right.</p>
        </div>
        <Close onClick={onLeave} label="Close. Back to the match." />
      </div>
      <EveryPoint m={m} onPick={onPick} newest />
    </Full>
  );
}

/** One point told again. Nothing changes until its ending has been tapped, and Close leaves it as it was. */
export function PutRight({ m, i, onSave, onTakeOut, onLeave }: { m: Match; i: number; onSave: (p: Omit<Point, "secs">) => void; onTakeOut: () => void; onLeave: () => void }) {
  const was = play(m).points[i], names = namesIn(m);
  const [by, setBy] = useState(was.by);
  const [second, setSecond] = useState(false);
  const [told, setTold] = useState<Omit<Point, "secs"> | null>(null); // the new ending, while one more tap could add to it
  const [step, setStep] = useState<Exclude<Ask, "over"> | "who">("serve");
  const [sure, setSure] = useState(false);
  const end = (p: Omit<Point, "secs">) => {
    const more = moreFor(p);
    if (!more) return onSave(p);
    setTold(p);
    setStep(more);
  };
  const more = (extra: More) => told && onSave({ ...told, ...extra });
  const score = call(was.at, m.format, names);
  return (
    <Full label={`${matchName(m)}: put a point right`} onLeave={onLeave} className={BESIDE}>
      <div className="flex min-w-0 flex-1 flex-col gap-4">
        <div className="flex min-h-11 items-center justify-between gap-4">
          {m.sample ? <Tag tone="mock">MOCK</Tag> : <Tag>TAPPED BY HAND</Tag>}
          <Close onClick={onLeave} label="Close. The point stays as it was." />
        </div>
        <div className="flex min-h-0 flex-1 flex-col gap-3">
          <Label>{was.at.over ? "After the match" : `At ${score}`}</Label>
          <h1 className={cn(DISPLAY, "text-[clamp(28px,7.6vw,42px)] leading-[1.08] text-balance wrap-anywhere")}>{pointWords(was, names)}</h1>
          <p className="text-[15px] leading-snug text-(--soft)">What really happened?</p>
        </div>
        <Question at={`${step}/${by}`}>{step === "serve" ? `${capital(names[by])} was serving` : question(step, names, by)}</Question>
      </div>
      <div className="mt-2 shrink-0 landscape:mt-0 landscape:w-[54%] landscape:self-end">
        <Pad
          ask={step}
          at={`${step}/${by}`}
          by={by}
          names={names}
          onServe={(s) => {
            setSecond(s);
            setStep("end");
          }}
          onDouble={() => end({ by, won: by === "them", end: "double" })}
          onEnd={(won, how) => end({ by, won, end: how, ...(second ? { second } : {}) })}
          onMore={more}
          onWho={(won) => end({ by, won, end: "unseen", ...(second ? { second } : {}) })}
        />
        <Bar>
          <Small disabled={step === "serve"} onClick={() => setStep(step === "end" ? "serve" : "end")}>
            <ArrowLeft aria-hidden /> Back
          </Small>
          {step === "serve" ? (
            <Small onClick={() => setBy(other(by))}>
              <span className="line-clamp-2 min-w-0">No, {names[other(by)]} was</span>
            </Small>
          ) : step === "end" ? (
            <Small onClick={() => setStep("who")}>Only who won it</Small>
          ) : step === "who" ? (
            <span />
          ) : (
            <Small onClick={() => more({})}>Skip</Small>
          )}
          <Small onBlur={() => setSure(false)} onClick={() => (sure ? onTakeOut() : setSure(true))}>
            <Trash2 aria-hidden /> {sure ? "Tap again" : "Take it out"}
          </Small>
        </Bar>
      </div>
    </Full>
  );
}
