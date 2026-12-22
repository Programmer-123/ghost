"use client";

// One player's whole game, for their coach: what costs them the most, what to do about it, and whether the last fix
// worked. The part at the top is the one the page is about, and tapping another part of their game turns the page to
// that. The four steps are the same whatever the part: find it here, see why on film, pick one fix, prove it.

import { useState, type ReactNode } from "react";
import { ArrowRight } from "lucide-react";
import { Segment, Segments, Tag } from "@/components/ghost/blocks";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { DISPLAY, Label, LinkButton, RowLink } from "../coach/bits";
import { Back } from "../coach/menu";
import type { Plan, Store } from "../coach/plan";
import { capital, day, lineFor, outcome } from "../coach/words";
import { YOU_COLOUR } from "../ghost/colours";
import { ByTap, MadeUpMatches, WherePointsGo } from "./cost-view";
import { EACH, PART_WORDS, SINCE_WORDS, SPLIT_WORDS, THE, inHundred, matchesWords, percent, splitWords, whose } from "./cost-words";
import { breakPoints, firstServes, gameOf, lately, lead, mostly, partFor, planFor, since, spend, splits, type Cost, type Game, type Part, type Since, type Tally } from "./costs";
import { scoreOf, setsLine, type Match } from "./match";
import { newFor, sideOf, startFor } from "./start";
import { useMatches } from "./store";

type Way = { href: string; label: string };
export function GameScreen({ name, store, now, back }: { name: string; store: Store; now: number; back: Way }) {
  const [all] = useMatches();
  const [part, setPart] = useState<Part | undefined>();
  const [whole, setWhole] = useState(false);
  const g = gameOf(name, all.list, store);
  const tap = `#/match/new/${encodeURIComponent(name)}`;
  if (g.matches.length === 0) return <Empty name={name} tap={tap} back={back} />;

  const recent = lately(g), scope = whole ? g.matches : recent.matches;
  const s = spend(scope), top = lead(s)?.top;
  const cost = s.parts.find((c) => c.part === part) ?? top;
  const proved = g.plans.flatMap((p) => {
    const of = partFor(p), moved = of && since(g.matches, of, p.made);
    return of && moved && moved.is !== "early" && planFor(g, of)?.id === p.id ? [{ plan: p, part: of, moved }] : [];
  });
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-14 px-(--ghost-gutter) pt-2 pb-14">
      <div className="flex flex-col gap-9">
        <header className="flex flex-col gap-4">
          <Back href={back.href}>{back.label}</Back>
          <div className="flex flex-wrap items-end justify-between gap-x-8 gap-y-4">
            <div className="flex min-w-0 flex-col gap-2">
              <h1 className="text-[clamp(24px,6vw,32px)] leading-tight wrap-anywhere">{whose(name)} game</h1>
              <p className="flex flex-wrap items-baseline gap-x-3 gap-y-1 text-[14px] text-(--soft)">
                {recent.after && !whole ? `${matchesWords(scope.length)} since the ${PART_WORDS[partFor(recent.after)!].toLowerCase()} fix` : matchesWords(scope.length)}
                <ByTap matches={scope} />
              </p>
            </div>
            {recent.after && (
              <Segments aria-label="Which matches">
                <Segment pressed={!whole} onClick={() => setWhole(false)}>
                  Since the fix
                </Segment>
                <Segment pressed={whole} onClick={() => setWhole(true)}>
                  All {g.matches.length}
                </Segment>
              </Segments>
            )}
          </div>
          {g.matches.some((m) => m.sample) && <MadeUpMatches />}
        </header>
        <WherePointsGo matches={scope} name={name} part={cost?.part} onPart={setPart} />
      </div>

      {cost && <Path key={cost.part} g={g} cost={cost} name={name} now={now} tap={tap} />}
      {proved.length > 0 && <Proved proved={proved} name={name} onPart={setPart} />}
      <HowTheyWin matches={scope} name={name} />

      <section className="flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <h2 className="text-[21px] leading-tight">Matches</h2>
          <LinkButton href={tap} variant="outline">
            Tap a match in
          </LinkButton>
        </div>
        <div className="flex flex-col">
          {g.matches.map((m) => (
            <MatchRow key={m.id} m={m} />
          ))}
        </div>
      </section>
    </div>
  );
}

function Empty({ name, tap, back }: { name: string; tap: string; back: Way }) {
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-8 px-(--ghost-gutter) pt-2 pb-14">
      <Back href={back.href}>{back.label}</Back>
      <div className="flex max-w-[640px] flex-col gap-5">
        <Label>{whose(name)} game</Label>
        <h1 className={cn(DISPLAY, "text-[clamp(44px,13vw,80px)] leading-[0.98] text-balance")}>Where do {whose(name)} points go?</h1>
        <p className="text-[17px] leading-relaxed text-pretty text-(--soft)">
          You, or a parent at the side of the court, tap how each point ended: three taps, no camera. After a match this page says which part of {whose(name)} game costs the most, and what to do about it.
        </p>
        <LinkButton href={tap} className="h-14 self-start px-7!">
          Tap a match in
        </LinkButton>
      </div>
    </div>
  );
}

// ---- what to do about it ------------------------------------------------------------------------------------------

/** What filming twenty of them is called, or null where a camera behind the player can't help. */
const FILM: Record<Part, string | null> = {
  serve: "second serves", return: "returns", forehand: "forehands", backhand: "backhands", net: "volleys", depth: "rally balls", movement: null,
};
function Path({ g, cost, name, now, tap }: { g: Game; cost: Cost; name: string; now: number; tap: string }) {
  const { part } = cost;
  const plan = planFor(g, part), set = Boolean(plan?.cue);
  const about = part === "return" ? sideOf(cost) : (mostly(cost)?.where ?? null);
  const start = startFor(part, about ?? "");
  const film = FILM[part], moved = plan && since(g.matches, part, plan.made);
  const test = plan && outcome(plan);
  const went = part === "return" ? (about ? `Most were on the ${about}, so the list starts there.` : "") : about ? `Most went ${about === "net" ? "in the net" : about}, so look for what does that.` : "";
  return (
    <section className="flex flex-col gap-2">
      <h2 className="pb-3 text-[21px] leading-tight">What to do about {THE[part]}</h2>
      <ol className="grid grid-cols-[minmax(0,1fr)] lg:grid-cols-3 lg:gap-x-12">
        <Step n={1} title="See why" done={false}>
          {film ? (
            <>
              <p>Film about 20 {film} and mark each one in or out. The page lays one that went in over one that didn&apos;t, and says what the body did differently, if it&apos;s enough to tell.</p>
              <LinkButton href={plan ? `#/p/${plan.id}/why` : "#/why"} variant={set ? "outline" : "default"} className="self-start">
                Film 20 {film}
              </LinkButton>
            </>
          ) : (
            <p>The camera can&apos;t check this one yet. Watch where {name} stands when the other player hits, and what the feet do straight after {whose(name)} own shot.</p>
          )}
        </Step>
        <Step n={2} title="Pick one fix" done={set}>
          {plan && set ? (
            <>
              <p className="ghost-voice text-[26px] leading-[1.15] text-balance text-foreground">{plan.cue}</p>
              <p>
                Since {day(plan.made)}. {capital(lineFor(plan, now))}.
              </p>
              <LinkButton href={`#/p/${plan.id}`} variant="outline" className="self-start">
                Open the plan
              </LinkButton>
            </>
          ) : (
            <>
              <p>Pick what you see from a list, change the words to yours, and send it with a drill. {went}</p>
              <LinkButton href={newFor(name, part, about)} variant={film ? "outline" : "default"} className="self-start">
                Pick the fix
              </LinkButton>
            </>
          )}
        </Step>
        <Step n={3} title="Prove it" done={Boolean(test) && moved?.is !== "early"}>
          {plan && set && moved ? (
            <>
              {test && (
                <p>
                  {capital(start?.shot ?? "")}: <span className={mono.value}>{test.before.hit}/{test.before.of}</span> before, <span className={cn(mono.value, "text-(--you)")}>{test.after.hit}/{test.after.of}</span> after.
                </p>
              )}
              <p>{moved.after.of === 0 ? `No match since. The next one says whether ${THE[part]} costs ${name} less.` : `In matches: ${SINCE_WORDS[moved.is]}`}</p>
              <LinkButton href={tap} variant={moved.is === "early" ? "default" : "outline"} className="self-start">
                Tap the next match in
              </LinkButton>
            </>
          ) : (
            <p>Count 40 balls before the fix and again two weeks after, and tap the next match in. Then this page says whether {THE[part]} costs {name} less.</p>
          )}
        </Step>
      </ol>
    </section>
  );
}
function Step({ n, title, done, children }: { n: number; title: string; done: boolean; children: ReactNode }) {
  return (
    <li className="flex min-w-0 flex-col gap-3.5 border-t py-5 text-[15px] leading-relaxed text-pretty text-(--soft)">
      <h3 className="flex items-baseline gap-3 text-[17px] leading-tight text-foreground">
        <span className={cn(mono.value, "text-muted-foreground")}>{n}</span> {title} {done && <Tag tone="ghost">DONE</Tag>}
      </h3>
      {children}
    </li>
  );
}

// ---- did the last one work ----------------------------------------------------------------------------------------

function Proved({ proved, name, onPart }: { proved: { plan: Plan; part: Part; moved: Since }[]; name: string; onPart: (p: Part) => void }) {
  return (
    <section className="flex flex-col gap-4">
      <h2 className="text-[21px] leading-tight">Did it work?</h2>
      <ul className="flex flex-col">
        {proved.map(({ plan, part, moved }) => (
          <li key={plan.id} className="grid gap-x-12 gap-y-5 border-t py-6 last:border-b lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
            <div className="flex min-w-0 flex-col gap-3">
              <span className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                <span className={cn(DISPLAY, "text-[30px] leading-tight")}>{PART_WORDS[part]}</span>
              </span>
              <p className="ghost-voice text-[21px] leading-snug text-(--soft)">{plan.cue}</p>
              <button type="button" onClick={() => (onPart(part), window.scrollTo({ top: 0 }))} className="ghost-inlineLink self-start">
                See {THE[part]} <ArrowRight aria-hidden className="size-3.5" />
              </button>
            </div>
            <div className="flex min-w-0 flex-col gap-3">
              <div className="grid grid-cols-2 gap-6">
                <Rate t={moved.before} label="Before" dim />
                <Rate t={moved.after} label={`Since ${day(plan.made)}`} />
              </div>
              <p className="text-[15px] leading-relaxed text-pretty">
                {capital(EACH[part])} in every 100 points. {SINCE_WORDS[moved.is]} <span className="text-(--soft)">Who {name} played moves this too.</span>
              </p>
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
function Rate({ t, label, dim = false }: { t: Tally; label: string; dim?: boolean }) {
  return (
    <span className="flex min-w-0 flex-col gap-1.5">
      <Label>{label}</Label>
      <span className={cn(DISPLAY, "text-[clamp(52px,14vw,76px)] leading-none")} style={dim ? { opacity: 0.6 } : { color: YOU_COLOUR }}>
        {inHundred(t)}
      </span>
      <span className={cn(mono.value, "text-[13px] text-(--soft) whitespace-normal!")}>
        {t.won} in {t.of} points
      </span>
    </span>
  );
}

// ---- the shape of the points they win -----------------------------------------------------------------------------

function HowTheyWin({ matches, name }: { matches: readonly Match[]; name: string }) {
  const all = splits(matches), first = firstServes(matches), big = breakPoints(matches);
  if (all.length === 0) return null;
  const facts: [string, string, string][] = [
    ...(first.of ? ([["First serves in", `${percent({ won: first.in, of: first.of })}%`, `${first.in} of ${first.of}`]] as [string, string, string][]) : []),
    ...(big.had ? ([["Break points won", `${big.won}`, `of ${big.had}`]] as [string, string, string][]) : []),
    ...(big.faced ? ([["Break points saved", `${big.saved}`, `of ${big.faced}`]] as [string, string, string][]) : []),
  ];
  const said = all.flatMap((s) => splitWords(s, name) ?? []);
  return (
    <section className="flex flex-col gap-6">
      <div className="flex flex-col gap-2">
        <h2 className="text-[21px] leading-tight">How {name} wins points</h2>
        {said.length > 0 && <p className="max-w-[60ch] text-[16px] leading-relaxed text-pretty">{said.join(" ")}</p>}
      </div>
      <ul className="grid gap-x-16 gap-y-8 sm:grid-cols-2">
        {all.map((s) => {
          const words = SPLIT_WORDS[s.id];
          return (
            <li key={s.id} className="flex min-w-0 flex-col gap-3 border-t pt-4">
              <Label>{words.title}</Label>
              <Share words={words.a} t={s.a} />
              <Share words={words.b} t={s.b} />
            </li>
          );
        })}
      </ul>
      {facts.length > 0 && (
        <dl className="grid grid-cols-2 gap-x-6 gap-y-6 border-t pt-5 sm:grid-cols-3">
          {facts.map(([k, v, of]) => (
            <div key={k} className="flex flex-col gap-1.5">
              <dt>
                <Label>{k}</Label>
              </dt>
              <dd className="flex items-baseline gap-2">
                <span className={cn(DISPLAY, "text-[34px] leading-none")}>{v}</span> <span className={cn(mono.value, "text-[13px] text-(--soft)")}>{of}</span>
              </dd>
            </div>
          ))}
        </dl>
      )}
    </section>
  );
}
/** How many of one kind of point were won, as a bar out of a hundred with half marked. */
function Share({ words, t }: { words: string; t: Tally }) {
  return (
    <div className="grid grid-cols-[minmax(0,1fr)_auto] items-baseline gap-x-4 gap-y-1.5 text-[15px]">
      <span className="text-(--soft)">{words}</span>
      <span className={mono.value}>
        {percent(t)}% <span className="text-muted-foreground">{`${t.won}/${t.of}`}</span>
      </span>
      <span aria-hidden className="relative col-span-2 block h-1 bg-(--line)">
        <span className="absolute inset-y-0 left-0" style={{ width: `${percent(t)}%`, background: YOU_COLOUR }} />
        <span className="absolute -inset-y-1 left-1/2 w-px bg-(--line-strong)" />
      </span>
    </div>
  );
}

// ---- the matches --------------------------------------------------------------------------------------------------

function MatchRow({ m }: { m: Match }) {
  const over = scoreOf(m).over, s = spend([m]), top = s.parts[0];
  return (
    <RowLink href={`#/match/${m.id}`}>
      <span className="flex items-center justify-between gap-4">
        <span className="flex min-w-0 flex-col gap-1.5">
          <span className="truncate text-[18px] leading-tight">{m.against ? `Against ${m.against}` : "A match"}</span>
          <span className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1 text-[13.5px] text-(--soft)">
            {day(m.at)}
            {!m.done && <Tag tone="plain">NOT FINISHED</Tag>}
            {top && <span className="text-muted-foreground">{PART_WORDS[top.part]} cost most, {top.lost}</span>}
          </span>
        </span>
        <span className={cn(mono.value, "shrink-0 text-right text-[16px]")}>
          {setsLine(m) || `${s.won}-${s.lost}`}
          {over && <span className="block pt-1 text-[12px] text-muted-foreground">{over === "us" ? "WON" : "LOST"}</span>}
        </span>
      </span>
    </RowLink>
  );
}
