"use client";

// What a set showed. The ghost of a good one over a miss comes first and is always there, because looking at the two is
// worth something whether or not a number differs. Then what was different, which with twenty balls is most often nothing
// that can be told apart from the camera's own error and luck, and then what to do next: look at it together, write down
// what the coach sees, pick the fix. It never says that a difference is why a ball went in.

import { useId, useState, type ReactNode } from "react";
import { Summary, Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { ByHand, DISPLAY, Label, LinkButton } from "../coach/bits";
import { LIMITS, clean, type Plan } from "../coach/plan";
import { capital, shotWords } from "../coach/words";
import { GHOST_COLOUR, YOU_COLOUR } from "../ghost/colours";
import { asksWay } from "../swing/body";
import { show, wordFor, type Change } from "../swing/compare";
import { METRICS, NEVER, metric, type Told } from "../swing/measure";
import type { Kept } from "./kept";
import { GhostOver, OneSwing, SwingControls, TwoSwings, useLaid } from "./stage";
import { answerOf, countOf, type Answer, type Ball, type Halves, type Mark, type Short } from "./why";

const COLOUR: Record<Mark, string> = { in: GHOST_COLOUR, out: YOU_COLOUR };
/** A few differences are shown big; the rest are with every other number. */
const MOST_BIG = 3;

const list = (words: readonly string[]) => (words.length < 2 ? (words[0] ?? "") : `${words.slice(0, -1).join(", ")} and ${words.at(-1)}`);
const small = (s: string) => s[0].toLowerCase() + s.slice(1);
const number = (balls: readonly Ball[], hit: number) => [...balls].sort((a, b) => a.t - b.t).findIndex((b) => b.t === hit) + 1;
const kinds = (n: number, mark: Mark) => (mark === "in" ? (n === 1 ? "good one" : "good ones") : n === 1 ? "miss" : "misses");

type Props = {
  kept: Kept;
  plan?: Plan;
  /** Made up, to show the page: said where every count and number is. */
  mock?: boolean;
  /** Under the heading: what's made up, or which example this is. */
  children?: ReactNode;
  onNote: (note: string) => void;
  onTold: (told: Told) => void;
  /** Goes on marking the same video, when there are balls left in it. */
  onMore?: () => void;
  /** The way to another video. */
  another?: ReactNode;
};

export function AnswerScreen({ kept, plan, mock = false, children, onNote, onTold, onMore, another }: Props) {
  const { balls, halves, films } = kept, said = answerOf(halves, balls);
  const ins = countOf(balls, "in"), outs = countOf(balls, "out"), of = (mark: Mark) => number(balls, films[mark].hit);
  const name = plan?.player;
  return (
    <TwoSwings films={films} hand={halves.in.hand}>
      <header className="flex flex-col gap-3">
        <h1 className={cn(DISPLAY, "text-[clamp(32px,8.6vw,56px)] leading-[1.02] text-balance [overflow-wrap:anywhere]")}>{name ? `${name}'s good one over a miss.` : "A good one over a miss."}</h1>
        <p className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[14.5px] leading-relaxed text-(--soft)">
          {plan && <span>{capital(shotWords(plan))}.</span>}
          <span>
            {balls.length} balls in one video, {ins} in and {outs} out.
          </span>
          {!mock && <ByHand />}
        </p>
        {children}
      </header>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-8 lg:grid-cols-[minmax(0,min(560px,calc((100svh-210px)*0.8)))_minmax(0,1fr)] lg:gap-14">
        <Hero miss={of("out")} good={of("in")} />
        <div className="flex min-w-0 flex-col gap-10">
          <Beside miss={of("out")} good={of("in")} mock={mock} />
          <Found said={said} balls={balls} halves={halves} mock={mock} onTold={onTold} />
        </div>
      </div>

      <Next plan={plan} mock={mock} note={kept.note ?? ""} short={said.short} onNote={onNote} onMore={onMore} another={another} />
    </TwoSwings>
  );
}

// ---- the picture ----------------------------------------------------------------------------------------------------

function Hero({ miss, good }: { miss: number; good: number }) {
  const laid = useLaid();
  if (!laid) return <p className="border p-6 text-[15px] leading-relaxed text-(--soft)">The two swings couldn&apos;t be laid over each other.</p>;
  return (
    <figure className="flex min-w-0 flex-col gap-3 lg:sticky lg:top-20 lg:self-start">
      <GhostOver className="border" label={`Ball ${good}, a good one, drawn as a see-through body over ball ${miss}, a miss. The two are lined up at the hit.`} />
      <SwingControls />
      <figcaption className="flex flex-wrap gap-x-6 gap-y-1 text-[14px]">
        <Key mark="out">The miss, ball {miss}</Key>
        <Key mark="in">The good one, ball {good}</Key>
      </figcaption>
      <p className="text-[13.5px] leading-relaxed text-pretty text-muted-foreground">Same size, feet in the same place at the hit, quarter speed. Each is the one nearest the middle of its kind, not the best or the worst.</p>
    </figure>
  );
}
const Key = ({ mark, children }: { mark: Mark; children: ReactNode }) => (
  <span className="flex items-center gap-2">
    <span aria-hidden className="size-2.5 shrink-0" style={{ background: COLOUR[mark] }} />
    {children}
  </span>
);

/** The two by themselves, on the same clock. */
function Beside({ miss, good, mock }: { miss: number; good: number; mock: boolean }) {
  if (!useLaid()) return null;
  return (
    <div className="grid max-w-[640px] grid-cols-2 gap-2.5">
      {([["out", `The miss, ball ${miss}`], ["in", `The good one, ball ${good}`]] as const).map(([mark, words]) => (
        <figure key={mark} className="flex min-w-0 flex-col gap-2">
          <OneSwing mark={mark} className="border" label={`${words}, ${mock ? "drawn" : "as it was filmed"}`} />
          <figcaption className="text-[13px] leading-snug">
            <Key mark={mark}>{words}</Key>
          </figcaption>
        </figure>
      ))}
    </div>
  );
}

// ---- what was different ---------------------------------------------------------------------------------------------

/** What was compared, as one line's worth of words. */
const namesOf = (changes: readonly Change[]) => list(METRICS.filter((m) => changes.some((c) => c.id === m.id)).map((m, i) => (i ? small(m.name) : m.name)));

function Found({ said, balls, halves, mock, onTold }: { said: Answer; balls: readonly Ball[]; halves: Halves; mock: boolean; onTold: (told: Told) => void }) {
  const { different, close, left, short, bunch } = said, compared = [...different, ...close], read = halves.in.swings.length + halves.out.swings.length;
  const big = different.slice(0, MOST_BIG), rest = [...different.slice(MOST_BIG), ...close];
  const heading = different.length ? "Different on the ones that went in." : compared.length ? "Nothing clear between them." : short ? `Too few ${short.length > 1 ? "of each" : kinds(2, short[0].mark)} to compare yet.` : "Not enough could be read to compare.";
  return (
    <section aria-label="What was different" className="flex flex-col gap-5 border-t pt-7">
      <Tag tone={mock ? "mock" : "you"} className="self-start">{mock ? "MOCK" : "MEASURED FROM VIDEO"}</Tag>
      <h2 className={cn(DISPLAY, "text-[clamp(27px,7vw,40px)] leading-[1.08] text-balance")}>{heading}</h2>
      {big.map((c) => (
        <Difference key={c.id} c={c} halves={halves} balls={balls} />
      ))}
      <div className="flex max-w-[60ch] flex-col gap-3 text-[16px] leading-relaxed text-pretty">
        {different.length ? (
          <p>That is what was different in this video. It doesn&apos;t say why a ball went in. You pick the fix, and the next count shows whether it moved.</p>
        ) : compared.length ? (
          <>
            <p>
              {namesOf(compared)} at the hit {compared.length > 1 ? "were" : "was"} compared, and no difference was bigger than the camera&apos;s own error and luck can make.
            </p>
            <p className="text-(--soft)">With {balls.length} balls only a big difference shows, so this is a common answer. It isn&apos;t a fault in the video. One phone also can&apos;t see {list(NEVER)}.</p>
          </>
        ) : short ? (
          <ShortWords short={short} />
        ) : (
          <p>Film from the side, so the hit goes across the picture, with the whole body in it and in good light.</p>
        )}
        {bunch && <p className="border-l border-(--line-strong) pl-4 text-(--soft)">{bunch === "late" ? "Most of the misses came late in the video, so anything you see may only be the player getting tired." : "Most of the misses came early in the video, so anything you see may only be the player warming up."}</p>}
      </div>
      <details className="border-t border-b">
        <Summary>Every ball, every number</Summary>
        <div className="flex flex-col gap-7 pt-1 pb-5">
          {rest.map((c) => (
            <Difference key={c.id} c={c} halves={halves} balls={balls} quiet />
          ))}
          {left.map(({ id, why }) => (
            <p key={id} className="text-[14.5px] leading-relaxed">
              {metric(id).name}
              <span className="block text-[13.5px] text-muted-foreground">Not compared: {why}.</span>
            </p>
          ))}
          <p className="max-w-[60ch] text-[13.5px] leading-relaxed text-muted-foreground">
            The body could be read on {read} of the {balls.length} balls. The numbers are as this camera sees them, for comparing balls in this one video. A difference is only called when at least 6 of each could be read, it&apos;s bigger than the camera gets wrong on one swing, and dealing the marks out at random would hardly ever make one like it.
          </p>
          {(asksWay(halves.in) || asksWay(halves.out)) && !mock && <WhichWay told={halves.in.told} onTold={onTold} />}
        </div>
      </details>
    </section>
  );
}

const ShortWords = ({ short }: { short: readonly Short[] }) => (
  <p>
    It takes 6 of each that can be read. About {list(short.map((s) => `${s.more} more ${kinds(s.more, s.mark)}`))} would do it{short.length === 1 && short[0].balls !== null ? `, which is about ${short[0].balls} more balls at this rate` : ""}. Film them in one video, with the phone in the same place.
  </p>
);

/** One number: the middle good one and the middle miss, and every ball that could be read on one line each. */
function Difference({ c, halves, balls, quiet = false }: { c: Change; halves: Halves; balls: readonly Ball[]; quiet?: boolean }) {
  return (
    <div className="flex max-w-[640px] flex-col gap-3">
      <p className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <span className={quiet ? "text-[15px]" : "text-[17px]"}>{metric(c.id).name}</span>
        <span className={cn("text-(--soft)", quiet ? "text-[13.5px]" : "text-[15px]")}>{c.real ? `${wordFor(c)} on the good ones` : "no clear difference"}</span>
      </p>
      {!quiet && (
        <p className="grid grid-cols-2 gap-4">
          {(["out", "in"] as const).map((mark) => (
            <span key={mark} className="flex flex-col gap-1">
              <span className={cn(DISPLAY, "text-[clamp(48px,14vw,76px)] leading-none")} style={{ color: COLOUR[mark] }}>
                {show(c.id, mark === "in" ? c.after : c.before)}
              </span>
              <Label>{mark === "in" ? "Good ones" : "Misses"}</Label>
            </span>
          ))}
        </p>
      )}
      <Spread c={c} halves={halves} balls={balls} />
    </div>
  );
}

const STRIP = { w: 360, left: 74, right: 10, row: 26, top: 8 };
/** Every ball as a dot, good ones over misses on one scale, with a tick at each middle. How far the two overlap is the point. */
function Spread({ c, halves, balls }: { c: Change; halves: Halves; balls: readonly Ball[] }) {
  // The same way round as the two numbers above it: a number that goes both ways is shown by its size.
  const middle = halves.in.summary.find((s) => s.id === c.id)?.middle ?? 0, way = middle * c.after < 0 ? -1 : 1;
  const rows = (["in", "out"] as const).map((mark) => ({
    mark, middle: mark === "in" ? c.after : c.before,
    dots: halves[mark].swings.flatMap((s) => (s.values[c.id] === undefined ? [] : [{ v: way * s.values[c.id]!, ball: number(balls, balls.reduce((a, b) => (Math.abs(b.t - s.t) < Math.abs(a.t - s.t) ? b : a)).t) }])),
  }));
  const all = rows.flatMap((r) => r.dots.map((d) => d.v)), [lo, hi] = [Math.min(...all), Math.max(...all)], pad = Math.max((hi - lo) * 0.06, metric(c.id).floor * 0.2);
  const x = (v: number) => STRIP.left + ((v - lo + pad) / (hi - lo + 2 * pad)) * (STRIP.w - STRIP.left - STRIP.right);
  const high = STRIP.top + 2 * STRIP.row + 18, words = { fontFamily: "var(--ghost-mono), ui-monospace, monospace", fontSize: 10, letterSpacing: "0.06em" };
  return (
    <svg viewBox={`0 0 ${STRIP.w} ${high}`} role="img" className="block h-auto w-full" aria-label={`${metric(c.id).name} on every ball that could be read. ${rows.map((r) => `${r.mark === "in" ? "Good ones" : "Misses"}: ${r.dots.map((d) => show(c.id, d.v)).join(", ")}`).join(". ")}.`}>
      {rows.map(({ mark, middle: m, dots }, i) => {
        const y = STRIP.top + (i + 0.5) * STRIP.row;
        return (
          <g key={mark}>
            <text x={0} y={y + 3.5} fill="var(--soft)" {...words}>{mark === "in" ? "GOOD ONES" : "MISSES"}</text>
            <line x1={STRIP.left} x2={STRIP.w - STRIP.right} y1={y} y2={y} stroke="var(--line)" />
            <line x1={x(m)} x2={x(m)} y1={y - 10} y2={y + 10} stroke={COLOUR[mark]} strokeWidth={2} />
            {dots.map((d) => (
              <circle key={d.ball} cx={x(d.v)} cy={y} r={4.5} fill={COLOUR[mark]} fillOpacity={0.75} stroke="#000" strokeWidth={1.5}>
                <title>{`Ball ${d.ball}: ${show(c.id, d.v)}`}</title>
              </circle>
            ))}
          </g>
        );
      })}
      <text x={x(lo)} y={high - 3} textAnchor="middle" fill="var(--muted-foreground)" {...words}>{show(c.id, lo)}</text>
      <text x={x(hi)} y={high - 3} textAnchor="middle" fill="var(--muted-foreground)" {...words}>{show(c.id, hi)}</text>
    </svg>
  );
}

const WAYS: readonly [Told, string][] = [["left", "Left"], ["right", "Right"], ["neither", "Towards or away from the camera"]];
/** Asked once for the whole video, when the pictures don't show it plainly. */
export function WhichWay({ told, onTold }: { told?: Told; onTold: (told: Told) => void }) {
  return (
    <div className="flex max-w-[520px] flex-col gap-3">
      <p className="text-[15px]">Which way were they hitting?</p>
      <div role="group" aria-label="Which way they were hitting" className="grid grid-cols-2 gap-2.5">
        {WAYS.map(([way, words]) => (
          <Button key={way} type="button" variant="outline" aria-pressed={told === way} onClick={() => onTold(way)} className={cn("h-auto! min-h-12 py-2! whitespace-normal! last:col-span-2", told === way && "border-foreground!")}>
            {words}
          </Button>
        ))}
      </div>
      <p className="text-[13.5px] leading-relaxed text-muted-foreground">Left or right as you see it in the picture. Your answer is used for every ball in this video.</p>
    </div>
  );
}

// ---- what next ------------------------------------------------------------------------------------------------------

function Next({ plan, mock, note, short, onNote, onMore, another }: { plan?: Plan; mock: boolean; note: string; short: readonly Short[] | null; onNote: (note: string) => void; onMore?: () => void; another?: ReactNode }) {
  const id = useId(), [words, setWords] = useState(note), them = plan?.player || "the player";
  const saved = clean(words, LIMITS.note);
  const fix = plan ? { href: `#/p/${plan.id}/${plan.cue ? "reply" : "edit"}`, words: "Pick the fix" } : { href: "#/new", words: "Set the fix for a player" };
  return (
    <section aria-label="What next" className="grid grid-cols-[minmax(0,1fr)] gap-10 border-t pt-8 lg:grid-cols-2 lg:gap-14">
      <div className="flex min-w-0 flex-col gap-4">
        <h2 className={cn(DISPLAY, "text-[clamp(25px,6.4vw,34px)] leading-[1.1] text-balance [overflow-wrap:anywhere]")}>Look at it with {them}.</h2>
        <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">Play the two through together. You know this shot better than a phone does.</p>
        <label htmlFor={id} className="flex flex-col gap-2">
          <Label>What do you see?</Label>
        </label>
        <textarea
          id={id}
          value={words}
          rows={3}
          maxLength={LIMITS.note}
          disabled={mock}
          placeholder={mock ? "Your own words go here." : "In your own words"}
          onChange={(e) => setWords(e.target.value)}
          onBlur={() => saved !== note && onNote(saved)}
          aria-describedby={`${id}-kept`}
          className="ghost-voice -mt-1 block w-full resize-y border bg-transparent px-4 py-3 text-[23px] leading-[1.25] placeholder:text-muted-foreground disabled:opacity-60"
        />
        <p id={`${id}-kept`} role="status" className="text-[13.5px] leading-relaxed text-muted-foreground">
          {mock ? "On a real set, what you write is kept on your phone beside the two swings." : saved && saved === note ? "Kept on this phone, beside the two swings. It isn't sent to anybody." : "What you write is kept on this phone, beside the two swings. It isn't sent to anybody."}
        </p>
        {!mock && (
          <LinkButton href={fix.href} onClick={() => saved !== note && onNote(saved)} className="h-14 w-full text-[12px]! sm:max-w-sm">
            {fix.words}
          </LinkButton>
        )}
      </div>
      <div className="flex min-w-0 flex-col gap-4 max-lg:border-t max-lg:pt-8">
        <h2 className={cn(DISPLAY, "text-[clamp(25px,6.4vw,34px)] leading-[1.1] text-balance")}>Mark more of the same shot.</h2>
        <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">
          {short ? "There are too few to compare so far." : "More balls make it easier to tell a real difference from luck."} {onMore ? "There are balls left in this one." : "Film 30 or 40 in one video, with the phone standing in the same place all the way through."}
        </p>
        {onMore && (
          <Button type="button" variant="outline" onClick={onMore} className="h-12 self-start">
            Go on marking
          </Button>
        )}
        {another}
        <p className="border-t pt-4 text-[15.5px] leading-relaxed text-pretty text-(--soft)">
          <span className="text-foreground">Two weeks after you set the fix</span>, film the same shot again from the same spot. A phone that stands somewhere else changes these numbers by itself.
          {plan && !mock && (
            <>
              {" "}
              <a href={`#/p/${plan.id}/swing`} className="underline underline-offset-4">
                Compare the two videos
              </a>
              .
            </>
          )}
        </p>
      </div>
    </section>
  );
}
