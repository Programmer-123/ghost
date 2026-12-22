"use client";

// What fills the screen while somebody taps a match in: the frame, the scoreboard, and the buttons. The buttons are three
// rows at the foot of the screen that never change size, whatever is asked, so a thumb learns where they are. White is
// always the left one, for a point the player won.

import { useEffect, useLayoutEffect, useRef, type ComponentProps, type ReactNode } from "react";
import { X } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { DISPLAY, Label } from "../coach/bits";
import { capital } from "../coach/words";
import { STROKES, WHERES, called, scoreOf, type End, type Match, type Side } from "./match";
import type { Ask, More } from "./match-tap";
import { STROKE_WORDS, WHERE_WORDS, answers, endings, namesIn, type Names } from "./match-words";

/** The whole screen, with nothing behind it in reach. On its side the score goes beside the buttons. */
export function Full({ label, onLeave, children, className }: { label: string; onLeave: () => void; children: ReactNode; className?: string }) {
  useEffect(() => {
    const header = document.querySelector("header");
    header?.setAttribute("inert", "");
    return () => {
      header?.removeAttribute("inert");
      document.querySelector("main")?.focus({ preventScroll: true });
    };
  }, []);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onLeave();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onLeave]);
  return (
    <div role="dialog" aria-modal="true" aria-label={label} className="fixed inset-0 z-50 overflow-auto overscroll-contain bg-black">
      <div className={cn("mx-auto flex min-h-full w-full max-w-[640px] flex-col p-[max(12px,env(safe-area-inset-top))_max(16px,env(safe-area-inset-right))_max(12px,env(safe-area-inset-bottom))_max(16px,env(safe-area-inset-left))]", className)}>{children}</div>
    </div>
  );
}
/** Beside each other when the phone is on its side, and one over the other when it's upright. */
export const BESIDE = "landscape:max-w-[1100px] landscape:flex-row landscape:gap-8";

export const Close = ({ onClick, label }: { onClick: () => void; label: string }) => (
  <Button variant="outline" onClick={onClick} aria-label={label} className="size-11 shrink-0 p-0!">
    <X aria-hidden />
  </Button>
);

/** What is asked, over the buttons. It takes the keyboard and a screen reader with it as it changes. */
export function Question({ at, who, children, more }: { /** Changes each time something new is asked. */ at: string; /** A name to begin with, cut short when it's too long for one line: the scoreboard has all of it. */ who?: string; children: ReactNode; more?: string }) {
  const el = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    el.current?.focus({ preventScroll: true });
  }, [at]);
  return (
    <h2 ref={el} tabIndex={-1} className="flex items-baseline gap-x-[.3em] text-[clamp(22px,6.2vw,30px)] leading-[1.2] wrap-anywhere outline-none landscape:text-[clamp(22px,2.6vw,32px)]">
      {who && <span className="min-w-0 truncate">{who}</span>} <span className={cn(who && "shrink-0")}>{children}</span> {more && <span className="shrink-0 text-[15px] tracking-normal text-(--soft)">{more}</span>}
    </h2>
  );
}

// ---- the scoreboard -----------------------------------------------------------------------------------------------

/** As on a court: a row each, the sets, then the game. Read out in words beside it, so it is hidden from a screen reader. */
export function Board({ m }: { m: Match }) {
  const s = scoreOf(m), names = namesIn(m), points = called(s, m.format);
  const sets = [...s.sets, ...(m.format.games && !s.over ? [s.games] : [])];
  return (
    <div aria-hidden className="grid shrink-0 items-center border-b" style={{ gridTemplateColumns: `minmax(0,1fr) repeat(${sets.length + (s.over ? 0 : 1)}, auto)` }}>
      {(["us", "them"] as const).map((side, i) => (
        <Row key={side} side={side} name={capital(names[side])} serving={!s.over && s.server === side} sets={sets.map((set) => ({ n: set[i], won: set[i] > set[1 - i] }))} now={s.over ? null : s.sets.length} points={s.over ? null : points[i]} />
      ))}
    </div>
  );
}
function Row({ side, name, serving, sets, now, points }: { side: Side; name: string; serving: boolean; sets: { n: number; won: boolean }[]; /** Which of the sets is being played. */ now: number | null; points: string | null }) {
  const cell = "flex h-[clamp(56px,9.5svh,88px)] items-center border-t landscape:h-[clamp(52px,16svh,104px)]";
  return (
    <>
      <span className={cn(cell, "min-w-0 flex-col items-start! justify-center gap-1")} data-side={side}>
        <span className={cn("line-clamp-2 max-w-full leading-[1.12] wrap-anywhere [@media(max-height:500px)]:line-clamp-1", name.length > 14 ? "text-[15.5px]" : "text-[19px]")}>{name}</span>
        {serving && <Label className="flex items-center gap-1.5 text-[11.5px]! text-foreground!"><span className="size-1.5 rounded-full bg-current" />Serving</Label>}
      </span>
      {sets.map((set, i) => (
        <span key={i} className={cn(cell, "justify-end pl-4 text-[24px] font-extralight tabular-nums", i !== now && !set.won && "text-muted-foreground")}>
          {set.n}
        </span>
      ))}
      {points !== null && <span className={cn(cell, DISPLAY, "min-w-[1.6em] justify-end pl-4 text-[clamp(46px,8.4svh,76px)] leading-none tabular-nums landscape:text-[clamp(44px,14svh,92px)]")}>{points}</span>}
    </>
  );
}

// ---- the buttons --------------------------------------------------------------------------------------------------

/** The height of a row of buttons: the same at every step. */
const ROW = "h-(--row)! [--row:clamp(64px,11.5svh,112px)] landscape:[--row:clamp(64px,19svh,116px)]";

export function Key({ who, note, main = false, className, children, ...props }: { who?: string; note?: string; /** The white one. */ main?: boolean } & ComponentProps<"button">) {
  return (
    <Button {...props} variant={main ? "default" : "outline"} className={cn(ROW, "w-full min-w-0 flex-col gap-0.5! px-2! py-1! text-center whitespace-normal!", !main && "text-foreground!", className)}>
      {who && <span className="max-w-full shrink-0 truncate text-[11.5px] tracking-[.06em]">{who} </span>}
      <span className="font-sans text-[clamp(16px,min(2.9svh,4.7vw),22px)] leading-[1.1] font-normal tracking-normal text-balance normal-case">{children}</span>
      {note && <span className="font-sans text-[12px] leading-tight tracking-normal normal-case"> {note}</span>}
    </Button>
  );
}

/** A tap that lands twice must not answer the next question as well, so for a moment after each one nothing listens. */
const SETTLE_MS = 300;
/** The three rows, with a line over them that says what a column is. `at` changes each time something new is asked. */
export function Keys({ at, heads, columns, children }: { at: string; heads?: ReactNode[]; columns: 1 | 2 | 3; children: ReactNode }) {
  const el = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const box = el.current;
    if (!box) return;
    box.inert = true;
    const timer = window.setTimeout(() => (box.inert = false), SETTLE_MS);
    return () => window.clearTimeout(timer);
  }, [at]);
  const grid = cn("grid gap-2", { 1: "grid-cols-[minmax(0,1fr)]", 2: "grid-cols-2", 3: "grid-cols-3" }[columns]);
  return (
    <div className="flex flex-col gap-2 [touch-action:manipulation]">
      <div aria-hidden className={cn(grid, "min-h-4 items-end")}>
        {heads?.map((h, i) => <Label key={i} className={cn("flex min-w-0 justify-center gap-[.6em] text-center text-[11.5px]! leading-tight tracking-[.06em]!", columns === 2 && "px-1.5")}>{h}</Label>)}
      </div>
      <div ref={el} className={grid}>{children}</div>
    </div>
  );
}
/** A gap in the grid, where a point can't end that way. */
const None = () => <span aria-hidden className={ROW} />;

type PadProps = {
  ask: Exclude<Ask, "over"> | "who";
  at: string;
  by: Side;
  names: Names;
  onServe: (second: boolean) => void;
  onDouble: () => void;
  onEnd: (won: boolean, end: Extract<End, "serve" | "winner" | "miss">) => void;
  onMore: (more: More) => void;
  /** Only who won it. */
  onWho: (won: boolean) => void;
};

/** The buttons for one step of a point, while it's being played or when it's being put right. */
export function Pad({ ask, at, by, names, onServe, onDouble, onEnd, onMore, onWho }: PadProps) {
  const us = capital(names.us), them = capital(names.them);
  if (ask === "serve") {
    return (
      <Keys at={at} columns={1}>
        <Key main onClick={() => onServe(false)}>First serve in</Key>
        <Key onClick={() => onServe(true)}>Second serve in</Key>
        <Key onClick={onDouble}>Double fault</Key>
      </Keys>
    );
  }
  if (ask === "end") {
    const head = (words: string) => <><span className="truncate">{us}</span><span className="shrink-0">{words}</span></>;
    return (
      <Keys at={at} columns={2} heads={[head("won it"), head("lost it")]}>
        {endings(names, by).flat().map((e, i) => (e ? <Key key={i} main={e.won} who={e.who} note={e.note} onClick={() => onEnd(e.won, e.end)}>{e.did}</Key> : <None key={i} />))}
      </Keys>
    );
  }
  if (ask === "miss") {
    return (
      <Keys at={at} columns={3} heads={STROKES.map((s) => (s === "net" ? "Volley, smash" : STROKE_WORDS[s]))}>
        {WHERES.flatMap((where) => STROKES.map((stroke) => <Key key={stroke + where} aria-label={`${STROKE_WORDS[stroke]}, ${WHERE_WORDS[where].toLowerCase()}`} onClick={() => onMore({ stroke, where })}>{WHERE_WORDS[where]}</Key>))}
      </Keys>
    );
  }
  if (ask === "who") {
    return (
      <Keys at={at} columns={2}>
        <None /><None />
        <Key main who={us} onClick={() => onWho(true)}>won it</Key>
        <Key who={them} onClick={() => onWho(false)}>won it</Key>
        <None /><None />
      </Keys>
    );
  }
  return (
    <Keys at={at} columns={1}>
      {answers(ask, names).map(({ says, more }) => <Key key={says} onClick={() => onMore(more)}>{says}</Key>)}
    </Keys>
  );
}

/** The small ones under them, always in the same three places. */
export const Bar = ({ children }: { children: ReactNode }) => <div className="mt-2 grid shrink-0 grid-cols-3 gap-2 [touch-action:manipulation]">{children}</div>;
export const Small = ({ className, ...props }: ComponentProps<"button">) => <Button {...props} variant="ghost" className={cn("h-auto! min-h-12 min-w-0 gap-2! px-1! text-center text-[12px]! leading-tight! whitespace-normal! text-foreground!", className)} />;
