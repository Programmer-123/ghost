"use client";

// The coach's players, whoever needs something first at the top.

import { useState } from "react";
import { Plus } from "lucide-react";
import { Summary, Tag, type Tone } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { AddLink } from "../install/add";
import { PasteLink } from "../install/paste-link";
import { useApple, useInside } from "../install/phone";
import { matchesWords, PART_WORDS } from "../game/cost-words";
import { gameOf, lately, namesIn, spend, type Game } from "../game/costs";
import type { Match } from "../game/match";
import { YOU_COLOUR } from "../ghost/colours";
import { DISPLAY, Label, LinkButton, MadeUp, RowLink } from "./bits";
import { CopyDue, KeepCopy } from "./keep-copy";
import { firstOf, lastOf, membersOf, needsYou, peopleOf, rate, sortPlans, stateOf, teamsOf, type Count, type Plan, type State, type Store } from "./plan";
import { asSet } from "./practice";
import { headline, totalOf } from "./record";
import { STATE_WORDS, joinedAt, lineFor, shotWords, who } from "./words";

/** More players than this and there is a box to find one with. */
const MANY = 8;

const TONE: Record<State, Tone> = { fix: "plain", retest: "plain", look: "plain", quiet: "plain", start: "plain", practising: "muted", waiting: "muted", done: "muted" };

/** A player's row: who, what they're on, where they are, and the number then and now. */
export function PlayerRow({ plan, now, href, fresh = false, twin = false }: { plan: Plan; now: number; href?: string; /** Their count has just come in. */ fresh?: boolean; /** Somebody else here has the same name. */ twin?: boolean }) {
  const state = stateOf(plan, now);
  const compare = plan.counts.filter((c) => !c.other && asSet(c)); // only counts at the coach's own target
  const [first, last] = [firstOf(plan), lastOf({ ...plan, counts: compare })];
  const moved = first && last && first !== last;
  const inside = (
    <span className="flex items-center justify-between gap-4">
      <span className="flex min-w-0 flex-col gap-1.5">
        <span className="flex items-baseline gap-2.5">
          <span className={cn(DISPLAY, "min-w-0 truncate text-[25px] leading-[1.15]")}>{who(plan)}</span>
          {plan.sample && <Tag tone="mock">MOCK</Tag>}
          {fresh && <Tag tone="you">JUST IN</Tag>}
        </span>
        <span className="truncate text-[13.5px] text-(--soft)">{twin ? `Joined ${joinedAt(plan)}. Not the only ${who(plan)}.` : shotWords(plan)}</span>
        <span className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1 pt-0.5 text-[13px] text-muted-foreground">
          <Tag tone={TONE[state]}>{STATE_WORDS[state]}</Tag>
          {lineFor(plan, now)}
        </span>
      </span>
      {compare.length > 2 && <Spark counts={compare} />}
      {first && last && (
        <span className={cn(mono.value, "shrink-0 text-right text-[19px] leading-none sm:min-w-[118px]")}>
          {moved && <span className="text-muted-foreground">{rate(first)} → </span>}
          <span className="text-(--you)">{rate(last)}%</span>
        </span>
      )}
    </span>
  );
  return href ? <RowLink href={href}>{inside}</RowLink> : <div className="border-t py-4 last:border-b">{inside}</div>;
}

/** Their counts as a line, on a screen with room for one. It runs from 0 to 100, so a small change looks small. */
function Spark({ counts }: { counts: readonly Count[] }) {
  const [from, to] = [counts[0].at, counts[counts.length - 1].at];
  const at = (c: Count) => [4 + ((c.at - from) / Math.max(1, to - from)) * 112, 36 - rate(c) * 0.32] as const;
  const [x, y] = at(counts[counts.length - 1]);
  return (
    <svg aria-hidden viewBox="0 0 120 40" className="ml-auto hidden h-10 w-[120px] shrink-0 sm:block">
      <path d="M4 36H116M4 4H116" stroke="var(--line)" />
      <polyline points={counts.map((c) => at(c).join()).join(" ")} fill="none" stroke={YOU_COLOUR} strokeWidth={1.25} strokeLinejoin="round" opacity={0.8} />
      <circle cx={x} cy={y} r={2.5} fill={YOU_COLOUR} />
    </svg>
  );
}

/** Everybody with a match tapped in, and what costs them the most: the way in to their whole game. */
function Games({ matches, store }: { matches: readonly Match[]; store: Store }) {
  const names = namesIn(matches);
  return (
    <section className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <Label>In their matches</Label>
        <a href="#/match/new" className="ghost-inlineLink">
          Tap a match in
        </a>
      </div>
      {names.length > 0 && (
        <div className="flex flex-col">
          {names.map((name) => (
            <GameRow key={name} g={gameOf(name, matches, store)} />
          ))}
        </div>
      )}
    </section>
  );
}
function GameRow({ g }: { g: Game }) {
  const { name } = g, { matches: own, after } = lately(g);
  const s = spend(own), top = s.parts[0];
  return (
    <RowLink href={`#/game/${encodeURIComponent(name)}`}>
      <span className="flex items-center justify-between gap-4">
        <span className="flex min-w-0 flex-col gap-1.5">
          <span className="flex items-baseline gap-2.5">
            <span className={cn(DISPLAY, "min-w-0 truncate text-[25px] leading-[1.15]")}>{name}</span>
            {own.some((m) => m.sample) && <Tag tone="mock">MOCK</Tag>}
          </span>
          <span className="truncate text-[13.5px] text-(--soft)">{top ? `${PART_WORDS[top.part]} costs most` : "Nobody said how the points were lost"}</span>
          <span className="pt-0.5 text-[13px] text-muted-foreground">{`${matchesWords(own.length)}${after ? " since the last fix" : ""}`}</span>
        </span>
        {top && (
          <span className={cn(mono.value, "shrink-0 text-right text-[19px] leading-none")}>
            <span className="text-(--you)">{top.lost}</span> <span className="text-muted-foreground">of {s.lost} lost</span>
          </span>
        )}
      </span>
    </RowLink>
  );
}

export function Players({ store, matches, now, onStore, onClearSamples }: { store: Store; matches: readonly Match[]; now: number; onStore: (s: Store) => void; onClearSamples: () => void }) {
  const teams = teamsOf(store);
  const [find, setFind] = useState("");
  const plans = sortPlans(store.plans.filter((p) => !p.team), now); // a team's players are listed in it
  const waiting = store.plans.filter((p) => needsYou(stateOf(p, now))).length;
  const wanted = find.toLowerCase().split(/\s+/).filter(Boolean);
  const found = plans.filter((p) => wanted.every((w) => `${who(p)} ${shotWords(p)}`.toLowerCase().includes(w)));
  const is = (p: Plan) => stateOf(p, now);
  const groups: [string, Plan[]][] = [
    ["Needs you", found.filter((p) => needsYou(is(p)))],
    ["Still to start", found.filter((p) => is(p) === "start")],
    ["On track", found.filter((p) => is(p) === "practising" || is(p) === "waiting")],
  ];
  const done = found.filter((p) => is(p) === "done");
  const made = plans.some((p) => p.sample);
  const total = totalOf(store.plans, now);
  const players = peopleOf(store.plans);
  const [inside, apple] = [useInside(), useApple()];
  return (
    <div className="mx-auto w-full max-w-[1240px] flex-1 px-(--ghost-gutter) pt-6 pb-10">
      <div className="flex flex-col gap-9">
        <header className="flex flex-wrap items-end justify-between gap-5">
          <div className="flex flex-col gap-2">
            <Label>{players === 1 ? "1 player" : `${players} players`}</Label>
            <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,60px)] leading-none")}>{store.plans.length === 0 ? "No players yet." : waiting === 0 ? "All on track." : waiting === 1 ? "1 needs you." : `${waiting} need you.`}</h1>
            <a href="#/details" className="ghost-inlineLink self-start">
              Your details
            </a>
          </div>
          <div className="flex gap-2.5 max-sm:w-full">
            <LinkButton href="#/new" className="h-14 px-6! max-sm:flex-1 max-sm:px-3!">
              <Plus aria-hidden /> Player
            </LinkButton>
            <LinkButton href="#/new-team" variant="outline" className="h-14 px-6! max-sm:flex-1 max-sm:px-3!">
              <Plus aria-hidden /> Team
            </LinkButton>
          </div>
        </header>
        <CopyDue store={store} now={now} />
        <Games matches={matches} store={store} />
        {inside && apple && <PasteLink label="Paste a count you were sent" />}
        {teams.length > 0 && (
          <div className="flex flex-col">
            {teams.map((t) => {
              const members = membersOf(store, t.id);
              const people = peopleOf(members);
              const need = members.filter((p) => needsYou(stateOf(p, now))).length;
              return (
                <RowLink key={t.id} href={`#/team/${t.id}`}>
                  <span className="flex min-w-0 flex-col gap-1.5">
                    <span className={cn(DISPLAY, "truncate text-[25px] leading-[1.15]")}>{t.team.name}</span>
                    <span className="truncate text-[13.5px] text-(--soft)">{shotWords(t)}</span>
                    <span className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1 pt-0.5 text-[13px] text-muted-foreground">
                      <Tag tone={need ? "plain" : "muted"}>Team</Tag>
                      {members.length === 0 ? "Send them the link" : `${people === 1 ? "1 player" : `${people} players`}${need ? `, ${need} ${need === 1 ? "needs" : "need"} you` : ""}`}
                    </span>
                  </span>
                </RowLink>
              );
            })}
          </div>
        )}
        {plans.length > MANY && (
          <input type="search" value={find} onChange={(e) => setFind(e.target.value)} aria-label="Find a player" placeholder="Find a name or a shot" autoComplete="off" className="ghost-field h-12! px-3.5! text-[16px]!" />
        )}
        {groups.map(([title, of]) => of.length > 0 && (
          <section key={title} className="flex flex-col gap-3">
            <Label>{title}</Label>
            <List of={of} now={now} />
          </section>
        ))}
        {done.length > 0 && (
          <details key={String(wanted.length > 0)} open={wanted.length > 0 || undefined}>
            <Summary>{`Finished: ${done.length}`}</Summary>
            <div className="pt-1">
              <List of={done} now={now} />
            </div>
          </details>
        )}
        {plans.length > 0 && found.length === 0 && (
          <p role="status" className="text-[15px] text-(--soft)">Nobody here by that name or on that shot.</p>
        )}
        {total.rows.length > 0 && (
          <section className="flex flex-col">
            <span className="flex items-baseline gap-2.5 pb-3">
              <Label>Your results</Label>
              {total.mock && <Tag tone="mock">MOCK</Tag>}
            </span>
            <RowLink href="#/record">
              <span className="flex items-center justify-between gap-4">
                <span className={cn(DISPLAY, "min-w-0 text-[25px] leading-[1.15] text-balance")}>{headline(total)}</span>
                <span className={cn(mono.value, "shrink-0 text-right text-[19px] leading-none")}>
                  <span className="text-muted-foreground">{total.before} → </span>
                  <span className="text-(--you)">{total.after}%</span>
                </span>
              </span>
            </RowLink>
          </section>
        )}
        <section className="flex flex-col gap-3">
          <Label>From a video</Label>
          <div className="flex flex-col">
            <RowLink href="#/swing" className="min-h-15!">
              <span className="text-[17px]">Compare two swings</span>
            </RowLink>
            <RowLink href="#/shots" className="min-h-15!">
              <span className="text-[17px]">Find the backhands</span>
            </RowLink>
          </div>
        </section>
        <AddLink className="-mt-4" />
        {made && (
          <div className="flex flex-col items-start gap-3">
            <MadeUp className="w-full" />
            <Button variant="ghost" onClick={onClearSamples} className="px-0!">
              Clear them
            </Button>
          </div>
        )}
        {!made && (store.plans.length + teams.length > 0 || matches.some((m) => !m.sample)) && <KeepCopy store={store} onStore={onStore} />}
      </div>
    </div>
  );
}

const List = ({ of, now }: { of: readonly Plan[]; now: number }) => (
  <div className="flex flex-col">
    {of.map((p) => (
      <PlayerRow key={p.id} plan={p} now={now} href={`#/p/${p.id}`} />
    ))}
  </div>
);
