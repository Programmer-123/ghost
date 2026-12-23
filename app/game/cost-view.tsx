"use client";

// Where the points a player lost went, for one match or several: the part of the game that cost the most, big, then every
// part as a bar to tap, and where the missed balls went on a drawing of the court. Orange is what the player did.
// Everything here was tapped in by somebody watching, and says so.

import { useState, type ReactNode } from "react";
import { MockNote, Tag } from "@/components/ghost/blocks";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { DISPLAY, Label } from "../coach/bits";
import { YOU_COLOUR } from "../ghost/colours";
import { PART_WORDS, lostWords, mostWords, points, rankWords, sureWords } from "./cost-words";
import { lead, spend, type Cost, type Part, type Spend } from "./costs";
import type { Match, Where } from "./match";

/** What stands beside every number about a match: how it was got, or that it's made up. */
export const ByTap = ({ matches }: { matches: readonly Match[] }) => {
  if (matches.some((m) => m.sample)) return <Tag tone="mock">MOCK</Tag>;
  const filmed = matches.filter((m) => m.filmed).length;
  return <Tag>{filmed === 0 ? "TAPPED BY HAND" : filmed === matches.length ? "READ FROM THE VIDEO" : "TAPPED BY HAND AND READ FROM VIDEO"}</Tag>;
};
export const MadeUpMatches = ({ className }: { className?: string }) => <MockNote className={className}>Made-up player and made-up matches, to show you the page.</MockNote>;

type Props = {
  matches: readonly Match[];
  name?: string;
  /** Which part is open, when the page around it follows along. */
  part?: Part;
  onPart?: (p: Part) => void;
  /** Under the sentence about the part that's open. */
  children?: ReactNode;
};
export function WherePointsGo({ matches, name = matches[0]?.player || "this player", part, onPart, children }: Props) {
  const [own, setOwn] = useState<Part | undefined>();
  const s = spend(matches), l = lead(s);
  if (!l) return <NothingToSay s={s} name={name} />;
  const open = s.parts.find((c) => c.part === (part ?? own)) ?? l.top;
  const told = s.parts.reduce((n, c) => n + c.lost, 0);
  const most = mostWords(open);
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-2 lg:gap-x-20">
      <section aria-live="polite" className="flex min-w-0 flex-col gap-5">
        <div className="flex flex-col gap-2">
          <Label>{rankWords(l, open, name)}</Label>
          <h2 className={cn(DISPLAY, "text-[clamp(46px,14vw,88px)] leading-[0.95] text-balance")}>{PART_WORDS[open.part]}.</h2>
        </div>
        <p className="max-w-[46ch] text-[18px] leading-relaxed text-pretty">
          {lostWords(open, s, name)} {most && <span className="text-(--soft)">{most}</span>}
        </p>
        {open.part === l.top.part && <p className="max-w-[52ch] text-[15px] leading-relaxed text-pretty text-(--soft)">{sureWords(l, told)}</p>}
        {children}
        <WentMap cost={open} />
      </section>
      <section aria-label={`Every part of ${name}'s game`} className="min-w-0">
        <Bars s={s} open={open.part} onOpen={onPart ?? setOwn} filmed={matches.every((m) => m.filmed)} />
      </section>
    </div>
  );
}

function NothingToSay({ s, name }: { s: Spend; name: string }) {
  return (
    <section className="flex flex-col gap-3">
      <h2 className={cn(DISPLAY, "text-[clamp(36px,10vw,60px)] leading-none text-balance")}>{s.lost === 0 ? "Not a point lost." : "Nothing to go on yet."}</h2>
      <p className="max-w-[52ch] text-[16px] leading-relaxed text-pretty text-(--soft)">
        {s.lost === 0 ? `${points(s.won)} played, and ${name} won ${s.won === 1 ? "it" : "them all"}.` : `${name} lost ${points(s.lost)}, and nobody said how to any of them that ${name} could do something about.`}
      </p>
    </section>
  );
}

// ---- every part, as a bar -----------------------------------------------------------------------------------------

function Bars({ s, open, onOpen, filmed }: { s: Spend; open: Part; onOpen: (p: Part) => void; filmed: boolean }) {
  const most = s.parts[0].lost;
  const rest: [string, number][] = [["Too good for anybody", s.good], [filmed ? "Their winners, and unclear" : "Nobody said how", s.untold]];
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-baseline justify-between gap-3 pb-1.5">
        <Label>Points lost</Label>
        <Label>{`${s.lost} of ${s.played} played`}</Label>
      </div>
      <ul className="flex flex-col">
        {s.parts.map((c) => (
          <li key={c.part}>
            <button
              type="button"
              aria-pressed={c.part === open}
              onClick={() => onOpen(c.part)}
              className="group grid min-h-12 w-full grid-cols-[minmax(0,9.5rem)_minmax(0,1fr)_2.25rem] items-center gap-3 border-t text-left text-[15px] text-(--soft) transition-colors hover:text-foreground aria-pressed:text-foreground sm:grid-cols-[11rem_minmax(0,1fr)_2.5rem]"
            >
              <span className="truncate">{PART_WORDS[c.part]}</span>
              <span aria-hidden className="block h-2.5 transition-opacity" style={{ width: `${(100 * c.lost) / most}%`, background: YOU_COLOUR, opacity: c.part === open ? 1 : 0.38 }} />
              <span className={cn(mono.value, "text-right")}>{c.lost}</span>
            </button>
          </li>
        ))}
        {rest.filter(([, n]) => n > 0).map(([words, n]) => (
          <li key={words} className="grid min-h-10 grid-cols-[minmax(0,9.5rem)_minmax(0,1fr)_2.25rem] items-center gap-3 border-t text-[14px] text-muted-foreground sm:grid-cols-[11rem_minmax(0,1fr)_2.5rem]">
            <span className="col-span-2 grid grid-cols-subgrid items-center">
              <span className="leading-tight">{words}</span>
              <span aria-hidden className="block h-2.5 border border-(--line-strong)" style={{ width: `${Math.min(100, (100 * n) / most)}%` }} />
            </span>
            <span className={cn(mono.value, "text-right")}>{n}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

// ---- where the missed ones went -----------------------------------------------------------------------------------

/** Fewer placed than this and a drawing would make too much of them. */
const FEWEST_DRAWN = 4;
/** Half a singles court and what's round it, seen from above, the net on the left. In units of 5 cm. */
const HALF = { net: 8, long: 238, top: 34, wide: 165, service: 128, run: 62, side: 30 };

/** Which way the missed ones went: into the net, past the baseline or past a sideline. Only that was tapped, so each is
 *  a stretch of the drawing with how many in it, never a mark where a ball landed. */
function WentMap({ cost }: { cost: Cost }) {
  const of = cost.where.net + cost.where.long + cost.where.wide;
  if (of < FEWEST_DRAWN) return null;
  const { net, long, top, wide, service, run, side } = HALF;
  const [w, h] = [net + long + run + 1, top * 2 + wide];
  const base = net + long, foot = top + wide, mid = top + wide / 2;
  const shade = (k: Where) => 0.1 + 0.62 * (cost.where[k] / of);
  const big = { fontFamily: "var(--sans)", fontWeight: 200, fontSize: 30, letterSpacing: "-0.03em", fill: "var(--foreground)" };
  const small = { fontFamily: "var(--mono)", fontSize: 10, letterSpacing: "0.1em", fill: "var(--soft)" };
  const line = { fill: "none", stroke: "var(--line-strong)", strokeWidth: 1 };
  return (
    <figure className="flex flex-col gap-2">
      <figcaption>
        <Label>Which way the missed ones went</Label>
      </figcaption>
      <svg viewBox={`0 0 ${w} ${h}`} className="block h-auto w-full max-w-[520px]" role="img" aria-label={`Of ${of} missed: ${cost.where.net} in the net, ${cost.where.long} long, ${cost.where.wide} wide.`}>
        {cost.where.long > 0 && <rect x={base} y={top - side} width={run} height={wide + side * 2} fill={YOU_COLOUR} opacity={shade("long")} />}
        {cost.where.wide > 0 && [top - side, foot].map((y) => <rect key={y} x={net + 7} y={y} width={long - 7} height={side} fill={YOU_COLOUR} opacity={shade("wide")} />)}
        {cost.where.net > 0 && <rect x={net - 7} y={top - side} width={14} height={wide + side * 2} fill={YOU_COLOUR} opacity={shade("net")} />}
        <path d={`M${net} ${top}H${base}V${foot}H${net}M${net + service} ${top}V${foot}M${net} ${mid}H${net + service}`} {...line} />
        <path d={`M${net} ${top - side}V${foot + side}`} stroke="var(--foreground)" strokeWidth={1.5} />
        <text x={net + 14} y={mid - 12} {...big}>{cost.where.net}</text>
        <text x={net + 15} y={mid - 42} {...small}>NET</text>
        <text x={base + run / 2} y={mid + 10} textAnchor="middle" {...big}>{cost.where.long}</text>
        <text x={base + run / 2} y={mid - 20} textAnchor="middle" {...small}>LONG</text>
        <text x={net + long * 0.72} y={foot + 25} textAnchor="end" {...big} fontSize={26}>{cost.where.wide}</text>
        <text x={net + long * 0.72 + 9} y={foot + 20} {...small}>WIDE</text>
      </svg>
    </figure>
  );
}
