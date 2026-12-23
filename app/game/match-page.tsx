"use client";

// A match once nobody is tapping: the score, where the points went, and every one of them. On the phone of somebody who
// was asked to tap it in, the thing to do is send it back. On the coach's, it is one of that player's matches.

import { useState, type ReactNode } from "react";
import { Trash2 } from "lucide-react";
import { MockNote, Summary } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { useInside } from "../install/phone";
import { DISPLAY, Label, LinkButton, SendBox } from "../coach/bits";
import { Back } from "../coach/menu";
import type { Store } from "../coach/plan";
import { useLink } from "../coach/use-page";
import { day } from "../coach/words";
import { ByTap, WherePointsGo } from "./cost-view";
import { encodeMatch, type Match } from "./match";
import { EveryPoint } from "./match-points";
import { askToTap, coaches, finalScore, finalWords, isTheirs, matchName, matchSent } from "./match-words";

export type Out = { href: string; label: string };
/** A player's own page, with every match of theirs. */
export const gameHref = (name: string) => `#/game/${encodeURIComponent(name)}`;
/** Where a match belongs: with its player on a coach's phone, and nowhere of its own on anybody else's. */
export const homeOf = (m: Pick<Match, "player">, store: Store, back: Out): Out => (coaches(store) && m.player ? { href: gameHref(m.player), label: m.player } : back);

const Page = ({ children }: { children: ReactNode }) => <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-10 px-(--ghost-gutter) pt-2 pb-16">{children}</div>;
export const Title = ({ children }: { children: ReactNode }) => <h1 className={cn(DISPLAY, "text-[clamp(40px,11.4vw,68px)] leading-[1] text-balance wrap-anywhere")}>{children}</h1>;
const Next = ({ children }: { children: ReactNode }) => <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance wrap-anywhere">{children}</h2>;
export const Note = ({ children }: { children: ReactNode }) => <p className="max-w-[36em] text-[14.5px] leading-relaxed text-pretty text-(--soft)">{children}</p>;

export function TakeOff({ onDrop, label = "Take it off this phone" }: { onDrop: () => void; label?: string }) {
  const [sure, setSure] = useState(false);
  return (
    <Button variant="ghost" className="px-0!" onBlur={() => setSure(false)} onClick={() => (sure ? onDrop() : setSure(true))}>
      <Trash2 aria-hidden /> {sure ? "Tap again to take it off" : label}
    </Button>
  );
}

type Props = {
  m: Match;
  store: Store;
  back: Out;
  /** `here` is on this phone, `link` only came in one, and `gone` came in one after it was taken off this phone. */
  is?: "here" | "link" | "gone";
  onCarryOn?: () => void;
  onFinish?: () => void;
  onDrop?: () => void;
  /** Putting a point right. */
  onPick?: (i: number) => void;
  /** Keeping one that came in a link. */
  onKeep?: () => void;
};

export function MatchPage({ m, store, back, is = "here", onCarryOn, onFinish, onDrop, onPick, onKeep }: Props) {
  const link = useLink(), inside = useInside();
  const coaching = coaches(store), asked = Boolean(m.coach) && !isTheirs(store, m), any = m.points.length > 0;
  const home = homeOf(m, store, back);
  const send = (label: string, quiet = false) => <SendBox text={matchSent(m, link("match", encodeMatch(m)))} label={label} quiet={quiet} />;
  return (
    <Page>
      <Back href={home.href}>{home.label}</Back>
      <div className="grid grid-cols-[minmax(0,1fr)] content-start gap-8 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-4">
          <span className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <Label>{day(m.at)}</Label>
            <ByTap matches={[m]} />
          </span>
          <Title>{matchName(m)}.</Title>
          {m.sample && <MockNote>A made-up match, to show you the page.</MockNote>}
          <div className="flex flex-col gap-2 border-y py-5">
            <span className={cn(DISPLAY, "text-[clamp(46px,14vw,88px)] leading-none tabular-nums [word-spacing:.12em]")}>{any ? finalScore(m) : "0-0"}</span>
            <span className="text-[16px] leading-snug wrap-anywhere text-(--soft)">{any ? finalWords(m) : "Nothing tapped in yet."}</span>
          </div>
        </div>
        <div className="flex min-w-0 flex-col gap-8 lg:justify-end">
          {is === "link" && (
            <section className="flex flex-col gap-3">
              <Button onClick={onKeep} className="h-14 sm:max-w-sm">Keep it on this phone</Button>
              <Note>It came in the link, and it isn&apos;t on this phone until you keep it.</Note>
            </section>
          )}
          {is === "gone" && (
            <section className="flex flex-col gap-3">
              <Note>You took this match off this phone, so the link hasn&apos;t put it back.</Note>
              <Button onClick={onKeep} className="h-14 sm:max-w-sm">Put it back</Button>
              <LinkButton variant="ghost" href={home.href} className="self-start px-0!">No, leave it off</LinkButton>
            </section>
          )}
          {is === "here" && (!m.done || !any) && (
            <section className="flex flex-col gap-2.5 sm:flex-row">
              <Button onClick={onCarryOn} className="h-14 sm:px-7!">{any ? "Carry on tapping" : "Start tapping"}</Button>
              {any && <Button variant="outline" onClick={onFinish} className="h-14 sm:px-7!">Finish here</Button>}
            </section>
          )}
          {is === "here" && m.done && any && (
            <section className="flex flex-col gap-4">
              {asked ? (
                <>
                  <Next>Send it to {m.coach}.</Next>
                  {send(`Send it to ${m.coach}`)}
                  <Note>It stays on this phone until you send it{inside ? "" : ", and an iPhone forgets a page you haven't opened for a week"}. The link has the names and every point in it.</Note>
                </>
              ) : coaching && m.player ? (
                <>
                  <LinkButton href={home.href} className="h-auto! min-h-14! py-2! text-center leading-snug whitespace-normal! wrap-anywhere sm:self-start sm:px-7!">See {m.player}&apos;s game</LinkButton>
                  <details className="border-y">
                    <Summary className="w-full!">Send this match to somebody</Summary>
                    <div className="flex flex-col gap-4 pt-2 pb-5">
                      {send("Send it", true)}
                      <Note>The link has the names and every point in it.</Note>
                    </div>
                  </details>
                </>
              ) : (
                <>
                  {m.player && <LinkButton href={gameHref(m.player)} className="h-auto! min-h-14! py-2! text-center leading-snug whitespace-normal! wrap-anywhere sm:self-start sm:px-7!">See {m.player}&apos;s game</LinkButton>}
                  <Next>Not the coach? Send it to them.</Next>
                  {send("Send it to their coach", Boolean(m.player))}
                  <Note>It stays on this phone until you send it. The link has the names and every point in it.</Note>
                </>
              )}
            </section>
          )}
        </div>
      </div>
      {any && <WherePointsGo matches={[m]} />}
      <div className="flex max-w-[640px] flex-col gap-4">
        {any && (
          <details className="border-y">
            <Summary className="w-full!">Every point</Summary>
            <div className="flex flex-col gap-5 pt-2 pb-6">
              {onPick && is === "here" && <Note>Tap a point to put it right.</Note>}
              <EveryPoint m={m} onPick={is === "here" ? onPick : undefined} />
            </div>
          </details>
        )}
        {is === "here" && (
          <div className="flex flex-wrap gap-x-8 gap-y-1">
            {m.done && <Button variant="ghost" onClick={onCarryOn} className="px-0!">Carry on tapping</Button>}
            {onDrop && <TakeOff onDrop={onDrop} />}
          </div>
        )}
      </div>
    </Page>
  );
}

/** A match a coach has asked somebody else to tap in, on the coach's phone, until it comes back. */
export function Waiting({ m, store, back, onTap, onDrop }: { m: Match; store: Store; back: Out; onTap: () => void; onDrop: () => void }) {
  const link = useLink(), home = homeOf(m, store, back);
  return (
    <Page>
      <Back href={home.href}>{home.label}</Back>
      <div className="flex w-full max-w-[640px] flex-col gap-8">
        <div className="flex flex-col gap-4">
          <Label className="wrap-anywhere">{matchName(m)} · {day(m.at)}</Label>
          <Title>Send it to whoever&apos;s watching.</Title>
          <p className="text-[16px] leading-relaxed text-pretty text-(--soft)">It opens on any phone. When they send it back, open their link on this phone and it goes in with the rest of {m.player ? `${m.player}'s` : "their"} matches.</p>
        </div>
        <div className="flex flex-col gap-4">
          <SendBox text={askToTap(m, link("match", encodeMatch(m)))} label="Send it" />
          <Note>The link has the names and how it&apos;s being played in it, and nothing else about anybody.</Note>
        </div>
        <div className="flex flex-wrap gap-x-8 gap-y-1 border-t pt-4">
          <Button variant="ghost" onClick={onTap} className="px-0!">Tap it in yourself</Button>
          <TakeOff onDrop={onDrop} />
        </div>
      </div>
    </Page>
  );
}

/** Nothing on this phone goes by that address. */
export function NotHere({ back }: { back: Out }) {
  return (
    <div className="mx-auto flex w-full max-w-[640px] flex-1 flex-col justify-center gap-5 px-(--ghost-gutter) py-16">
      <h1 className={cn(DISPLAY, "text-[clamp(36px,10vw,56px)] leading-[1.02]")}>That match isn&apos;t on this phone.</h1>
      <p className="text-[16px] leading-relaxed text-(--soft)">It may have been taken off, or tapped in on another phone. If somebody sent you a link to it, open that.</p>
      <LinkButton variant="outline" href={back.href} className="self-start">{back.label}</LinkButton>
    </div>
  );
}
