"use client";

// A match nobody tapped in: read from one phone behind the court. It opens on where the points went, asks about the few
// it wasn't sure of, and plays any point back on a drawn court.

import { useMemo, useState, type ReactNode } from "react";
import { ArrowLeft, ArrowRight } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { DISPLAY, Label } from "../coach/bits";
import { day } from "../coach/words";
import { ByTap, WherePointsGo } from "../game/cost-view";
import { HowTheyWin } from "../game/game-page";
import { finalScore, finalWords, matchName, namesIn, pointWords } from "../game/match-words";
import { endOf, matchOf, pointOf, scoreAt, unsure, type Film, type Near, type Said, type Say } from "./film";
import { LandMap } from "./land-map";
import { Replay } from "./replay";

const clock = (s: number) => `${Math.floor(s / 60)}:${`${Math.floor(s % 60)}`.padStart(2, "0")}`;

type Props = {
  film: Film;
  /** Which end the player whose match it is began at. */
  us: Near;
  player: string;
  against: string;
  at: number;
  said: Said;
  onSay: (said: Said) => void;
  /** Said under the title, when there is something to know about where this came from. */
  note?: ReactNode;
  /** Under the button that starts the check. */
  aside?: ReactNode;
  /** Said while a point is being checked. */
  tip?: ReactNode;
  children?: ReactNode;
};
export function FilmPage({ film, us, player, against, at, said, onSay, note, aside, tip, children }: Props) {
  const m = useMemo(() => matchOf(film, { player, against, us, at }, said), [film, player, against, us, at, said]);
  const [asking, setAsking] = useState<number[] | null>(null);
  const names = namesIn(m), left = unsure(film, said);

  if (asking) return <Check film={film} us={us} names={names} tip={tip} ask={asking} said={said} onSay={onSay} onDone={() => { setAsking(null); window.scrollTo(0, 0); }} />;
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-14 px-(--ghost-gutter) pt-6 pb-20">
      <div className="grid grid-cols-[minmax(0,1fr)] content-start gap-8 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-4">
          <span className="flex flex-wrap items-baseline gap-x-3 gap-y-1"><Label>{day(at)}</Label><ByTap matches={[m]} /></span>
          <h1 className={cn(DISPLAY, "text-[clamp(40px,11.4vw,68px)] leading-[1] text-balance wrap-anywhere")}>{matchName(m)}.</h1>
          {note}
          <div className="flex flex-col gap-2 border-y py-5">
            <span className={cn(DISPLAY, "text-[clamp(46px,14vw,88px)] leading-none tabular-nums")}>{finalScore(m)}</span>
            <span className="text-[16px] leading-snug wrap-anywhere text-(--soft)">{finalWords(m)}</span>
          </div>
        </div>
        <section className="flex min-w-0 flex-col gap-4 lg:justify-end">
          {left.length > 0 ? (
            <>
              <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance">{left.length} of {film.points.length} points need a look.</h2>
              <p className="max-w-[36em] text-[16px] leading-relaxed text-pretty text-(--soft)">The camera wasn&apos;t sure who won {left.length === 1 ? "it" : "them"}. It plays each one back and you tap who won.</p>
              <Button onClick={() => { setAsking(left); window.scrollTo(0, 0); }} className="h-14 sm:max-w-sm">Check {left.length === 1 ? "it" : `the ${left.length}`}</Button>
            </>
          ) : (
            <>
              <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance">Every point it wasn&apos;t sure of is checked.</h2>
              <p className="max-w-[36em] text-[16px] leading-relaxed text-pretty text-(--soft)">{said.size} {said.size === 1 ? "answer" : "answers"} put in by hand, {film.points.length - said.size} read from the video.</p>
            </>
          )}
          {aside}
        </section>
      </div>
      <WherePointsGo matches={[m]} />
      <Points film={film} us={us} names={names} said={said} onFix={(i) => { setAsking([i]); window.scrollTo(0, 0); }} />
      <LandMap film={film} us={us} names={{ us: player, them: against }} said={said} />
      <HowTheyWin matches={[m]} name={player} />
      {children}
    </div>
  );
}

type Names = { us: string; them: string };
/** Every point as a square to tap, and the one that's picked played back. */
function Points({ film, us, names, said, onFix }: { film: Film; us: Near; names: Names; said: Said; onFix: (i: number) => void }) {
  const [i, setI] = useState(() => film.points.reduce((best, p, k) => (p.flights.length > film.points[best].flights.length ? k : best), 0));
  const p = film.points[i], n = film.points.length, score = scoreAt(film, i, us, said);
  // Null for one somebody said wasn't a point.
  const all = film.points.map((q, k) => { const s = said.get(k); return s === "none" ? null : pointOf(q, us, s); });
  const words = (k: number) => { const q = all[k]; return q ? pointWords(q, names) : "Not a point. It isn't counted."; };
  const step = (d: number) => setI((k) => Math.min(n - 1, Math.max(0, k + d)));
  return (
    <section className="flex flex-col gap-5">
      <div className="flex flex-col gap-2">
        <h2 className="text-[21px] leading-tight">Every point, played back</h2>
        <p className="max-w-[60ch] text-[16px] leading-relaxed text-pretty text-(--soft)">The ball&apos;s real path, measured from the video. {names.us}&apos;s shots are orange. A gap is where the camera lost the ball.</p>
      </div>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)] lg:gap-x-14">
        <Replay key={i} point={p} us={endOf(p, us)} label={`Point ${i + 1}: ${words(i)}`} />
        <div className="flex min-w-0 flex-col gap-5">
          <div className="flex items-center justify-between gap-3 border-b pb-3">
            <Label>Point {i + 1} of {n} · {clock(p.from)}{score && ` · ${score}`}</Label>
            <span className="flex">
              <Button variant="ghost" aria-label="The point before" disabled={i === 0} onClick={() => step(-1)} className="size-11 p-0!"><ArrowLeft aria-hidden /></Button>
              <Button variant="ghost" aria-label="The next point" disabled={i === n - 1} onClick={() => step(1)} className="size-11 p-0!"><ArrowRight aria-hidden /></Button>
            </span>
          </div>
          <div aria-live="polite" className="flex min-h-24 flex-col gap-2">
            <p className="text-[clamp(20px,5.4vw,25px)] leading-snug text-balance">{words(i)}</p>
            <p className="text-[15px] leading-relaxed text-(--soft)">
              {p.by === endOf(p, us) ? names.us : names.them} served{p.second ? ", second serve" : ""}. {p.shots} {p.shots === 1 ? "shot" : "shots"}. {said.has(i) ? "Checked by hand." : unsure({ points: [p] }).length ? "Not sure who won it." : ""}
            </p>
            <Button variant="ghost" onClick={() => onFix(i)} className="self-start px-0!">Put this one right</Button>
          </div>
          <ol className="grid grid-cols-[repeat(auto-fill,minmax(28px,1fr))] gap-1" aria-label="Every point">
            {film.points.map((q, k) => (
              <li key={k}>
                <button type="button" aria-current={k === i} aria-label={`Point ${k + 1}, ${!all[k] ? "not counted" : `${all[k].won ? names.us : names.them} won it`}`} onClick={() => setI(k)}
                  className={cn("relative block h-9 w-full border border-(--line-strong) transition-colors hover:border-foreground aria-[current=true]:outline aria-[current=true]:outline-2 aria-[current=true]:outline-offset-1 aria-[current=true]:outline-foreground", all[k]?.won && "bg-(--soft)", !all[k] && "opacity-35")}>
                  {!said.has(k) && unsure({ points: [q] }).length > 0 && <span aria-hidden className={cn("absolute inset-x-0 bottom-1 mx-auto size-1.5", all[k]?.won ? "bg-black" : "bg-foreground")} />}
                </button>
              </li>
            ))}
          </ol>
          <Label>Filled: {names.us} won it. A dot: not sure.</Label>
        </div>
      </div>
    </section>
  );
}

/** One point at a time: watch it, tap who won, or that it wasn't one. */
function Check({ film, us, names, tip, ask, said, onSay, onDone }: { film: Film; us: Near; names: Names; tip?: ReactNode; ask: number[]; said: Said; onSay: (s: Said) => void; onDone: () => void }) {
  const [k, setK] = useState(0);
  const i = ask[k], p = film.points[i], ours = endOf(p, us), theirs: Near = ours === "near" ? "far" : "near", score = scoreAt(film, i, us, said);
  const next = () => (k + 1 < ask.length ? setK(k + 1) : onDone());
  const say = (who: Say) => { onSay(new Map(said).set(i, who)); next(); };
  return (
    <div className="mx-auto flex w-full max-w-[680px] flex-1 flex-col gap-5 px-(--ghost-gutter) pt-4 pb-10">
      <div className="flex items-center justify-between gap-3">
        <Label>{ask.length > 1 ? `${k + 1} of ${ask.length}` : `Point ${i + 1}`} · {clock(p.from)}{score && ` · ${score}`}</Label>
        <Button variant="ghost" onClick={onDone} className="px-0!">Stop here</Button>
      </div>
      <Replay key={i} point={p} us={ours} label={`Point ${i + 1}, played back`} />
      <div aria-live="polite" className="flex flex-col gap-2.5">
        <h1 className={cn(DISPLAY, "text-[clamp(38px,10.4vw,56px)] leading-none")}>Who won it?</h1>
        <p className="text-[16px] leading-snug text-pretty text-(--soft)">Its best guess: {pointWords(pointOf(p, us), names)}</p>
      </div>
      <div className="grid grid-cols-2 gap-2.5">
        <Button variant="outline" onClick={() => say(ours)} className="h-auto! min-h-16 py-2! leading-snug whitespace-normal! wrap-anywhere"><span aria-hidden className="mr-1 inline-block size-2.5 bg-[#FF8A3D]" /> {names.us}</Button>
        <Button variant="outline" onClick={() => say(theirs)} className="h-auto! min-h-16 py-2! leading-snug whitespace-normal! wrap-anywhere"><span aria-hidden className="mr-1 inline-block size-2.5 bg-foreground" /> {names.them}</Button>
      </div>
      <div className="flex flex-wrap items-baseline justify-between gap-x-6">
        <Button variant="ghost" onClick={() => say("none")} className="px-0!">Not a point</Button>
        <Button variant="ghost" onClick={next} className="px-0!">Can&apos;t tell, leave it</Button>
        {k > 0 && <Button variant="ghost" onClick={() => setK(k - 1)} className="px-0!">Back one</Button>}
      </div>
      <Tag tone="muted">{names.us} IS AT THE {ours === "near" ? "NEAR" : "FAR"} END</Tag>
      {tip}
    </div>
  );
}
