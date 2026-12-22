"use client";

// The screen somebody holds beside the court. They look up far more than down, so it asks one thing at a time, at the
// moments they would look down anyway: the serve is in, the point is over, and which shot it was if they saw.

import { useState } from "react";
import { MoreHorizontal, Undo2 } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { useNotKept } from "../coach/use-page";
import { capital } from "../coach/words";
import { useWakeLock } from "../ghost/target/on-court";
import { MOST_POINTS, other, scoreOf } from "./match";
import { BESIDE, Bar, Board, Close, Full, Key, Keys, Pad, Question, Small } from "./match-pad";
import { askOf, back, canGoBack, doubleFault, endPoint, otherServes, sayMore, serveIn, unseen, type Tapping } from "./match-tap";
import { finalScore, matchName, namesIn, news, pointWords, question, scoreLine, standsAt } from "./match-words";

type Props = {
  now: Tapping;
  /** Every tap, kept as it is made. */
  onTap: (t: Tapping) => void;
  onFinish: () => void;
  onLeave: () => void;
  /** Every point, to put one right. */
  onPoints: () => void;
};

export function Court({ now, onTap, onFinish, onLeave, onPoints }: Props) {
  const { m } = now;
  const wake = useWakeLock(true);
  const losing = useNotKept() !== ""; // a private tab, or a full phone
  const [aside, setAside] = useState<"more" | "who" | null>(null); // what the buttons are lent to for a moment
  const names = namesIn(m), score = scoreOf(m), asks = askOf(now), n = m.points.length;
  const ask = aside === "who" ? "who" : asks;
  const full = n >= MOST_POINTS && !score.over;
  const at = `${n}/${aside ?? asks}/${m.turn ?? m.first}`;
  const tap = (t: Tapping) => {
    setAside(null);
    onTap(t);
  };
  const last = m.points.at(-1), told = last && pointWords(last, names), word = news(m);
  const server = capital(names[score.server]), receiver = capital(names[other(score.server)]);

  return (
    <Full label={`${matchName(m)}, point by point`} onLeave={onLeave} className={BESIDE}>
      <div className="flex min-w-0 flex-1 flex-col gap-3">
        <div className="flex min-h-11 items-center justify-between gap-4">
          <span className="flex flex-wrap gap-x-3">
            {m.sample && <Tag tone="mock">MOCK</Tag>}
            {losing ? <span role="alert" className="text-[13px] leading-snug text-destructive">This browser isn&apos;t saving. Send the match before you close it.</span> : <Tag tone="muted">{wake === "on" ? "SCREEN STAYS ON" : "SCREEN MAY SLEEP"}</Tag>}
          </span>
          <Close onClick={onLeave} label={losing ? "Close. This browser isn't saving." : "Close. Every point so far is kept."} />
        </div>
        <h1 className="sr-only">{matchName(m)}</h1>
        <Board m={m} />
        {/* Here from the start and read out whole, or a screen reader misses the first point and then says bare numbers. */}
        <p aria-live="polite" aria-atomic="true" className="sr-only">
          {[told, word && `${word}.`, scoreLine(m)].filter(Boolean).join(" ")}
        </p>
        <div className="flex min-h-0 flex-1 flex-col gap-1.5">
          <p aria-hidden className={cn(mono.label, "min-h-4 text-foreground")}>{word}</p>
          {n === 0 ? (
            <p className="text-[15px] leading-snug text-pretty text-(--soft) [@media(max-height:600px)]:portrait:hidden">{asks === "end" ? "Look up. Tap again when the point is over." : "Tap when a serve goes in. A first serve that misses needs no tap."}</p>
          ) : (
            <p className="line-clamp-2 text-[15px] leading-snug text-pretty wrap-anywhere text-(--soft) [@media(max-height:600px)]:portrait:hidden">{n < 3 && asks !== "serve" && asks !== "end" && asks !== "over" ? "That point is counted. This only adds to it." : `Last point: ${told}`}</p>
          )}
        </div>
        <Question at={at} who={ask === "serve" && !aside ? server : undefined} more={ask === "serve" && !aside ? standsAt(score, m.format) : undefined}>
          {ask === "serve" && !aside ? "serves" : aside === "more" ? "What do you need?" : full && ask === "over" ? "That's as many as it holds" : question(ask, names, score.server)}{ask === "over" && !aside && `, ${finalScore(m)}`}
        </Question>
      </div>

      <div className="mt-2 shrink-0 landscape:mt-0 landscape:w-[54%] landscape:self-end">
        {aside === "more" ? (
          <Keys at={at} columns={2}>
            <Key onClick={() => tap(otherServes(now))} disabled={asks === "over"} who={receiver}>is serving</Key>
            <Key onClick={() => setAside("who")} disabled={asks === "over"}>I missed a point</Key>
            <Key onClick={onPoints} disabled={!n}>Put a point right</Key>
            <Key onClick={onFinish} disabled={!n}>Finish here</Key>
            <Key onClick={onLeave} note={losing ? undefined : "Every point is kept"}>Leave it for now</Key>
            <Key main onClick={() => setAside(null)}>Back to the match</Key>
          </Keys>
        ) : ask === "over" ? (
          <Keys at={at} columns={1}>
            <Key main onClick={onFinish}>Finish</Key>
            <Key onClick={onPoints}>Something&apos;s wrong. Show every point</Key>
          </Keys>
        ) : (
          <Pad
            ask={ask}
            at={at}
            by={score.server}
            names={names}
            onServe={(second) => tap(serveIn(now, second, Date.now()))}
            onDouble={() => tap(doubleFault(now))}
            onEnd={(won, end) => tap(endPoint(now, won, end, Date.now()))}
            onMore={(more) => tap(sayMore(now, more))}
            onWho={(won) => tap(unseen(now, won))}
          />
        )}
        <Bar>
          <Small disabled={!aside && !canGoBack(now)} onClick={() => (aside ? setAside(null) : tap(back(now)))}>
            <Undo2 aria-hidden /> {aside ? "Back" : "Undo"}
          </Small>
          {!aside && asks === "end" ? (
            <Small onClick={() => setAside("who")}>Didn&apos;t see</Small>
          ) : !aside && asks !== "serve" && asks !== "over" ? (
            <Small onClick={() => tap(sayMore(now))}>Skip</Small>
          ) : !aside && asks === "serve" && (n === 0 || !m.format.games) ? (
            <Small onClick={() => tap(otherServes(now))} aria-label={`Change server: ${receiver} serves, not ${server}`}>Change server</Small>
          ) : (
            <span />
          )}
          {aside ? <span /> : (
            <Small onClick={() => setAside("more")}>
              <MoreHorizontal aria-hidden /> More
            </Small>
          )}
        </Bar>
      </div>
    </Full>
  );
}
