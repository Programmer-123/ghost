"use client";

// What a session came to: how many counted, what the whole team got in, who still has to, and a message for the team's
// chat with no player's own count in it.

import { useState } from "react";
import { ArrowLeft } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { ByHand, DISPLAY, LinkButton, SendBox } from "./bits";
import { putSession, type Book, type Session } from "./book";
import { encode, rate, type Store, type Team } from "./plan";
import { ENOUGH, LINE_WORDS, clearWords, headline, whoWords } from "./record";
import { Slopes } from "./record-page";
import { RememberTeam } from "./remember";
import { dueDay, isLive, kindsIn, movedOf, placeWords, sessionMessage, tallyOf } from "./session";
import { BeforeShot } from "./session-before";
import { Tick } from "./session-setup";
import { TwinAsk } from "./twin-ask";
import { go, useLink } from "./use-page";
import { day, who } from "./words";

type Props = { team: Team; store: Store; book: Book; now: number; session: Session; onSave: (s: Store, b: Book) => void };

export function SessionEnd({ team, store, book, now, session, onSave }: Props) {
  const url = useLink()("team", encode(team));
  const [naming, setNaming] = useState(false);
  const place = placeWords(team);
  const live = isLive(session, now);
  const tally = tallyOf(store, session);
  const { done, left, here } = tally;
  const moved = movedOf(store, team, now);
  const due = dueDay(done.map((d) => d.plan), now);
  const n = done.length;
  const again = () => {
    onSave(store, putSession(book, { ...session, over: true }));
    go(`/team/${team.id}/session`);
  };
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-10 px-(--ghost-gutter) pt-2 pb-12">
      <header className="flex flex-col gap-2">
        <a href={live ? `#/team/${team.id}/session` : `#/team/${team.id}`} className="ghost-inlineLink self-start">
          <ArrowLeft aria-hidden className="size-4" /> <span className="wrap-anywhere">{live ? `The ${place.many}` : team.team.name}</span>
        </a>
        <h1 className={cn(DISPLAY, "text-[clamp(44px,12.4vw,80px)] leading-[0.98] text-balance wrap-anywhere")}>{n === 0 ? "Nobody has counted." : left.length === 0 ? (n === 1 ? "1 counted." : `All ${n} counted.`) : `${n} of ${here} counted.`}</h1>
        <p className="text-[15px] leading-relaxed text-(--soft)">
          <span className="wrap-anywhere">{team.team.name}</span>, {day(session.at)}.
        </p>
      </header>

      <TwinAsk team={team} store={store} book={book} onSave={onSave} />

      <div className="grid grid-cols-[minmax(0,1fr)] gap-12 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-10">
          {n > 0 && (
            <section aria-label="What the team got in" className="flex flex-col gap-3">
              <p className={cn(DISPLAY, "text-[clamp(96px,31vw,176px)] leading-[0.9] wrap-anywhere text-(--you)")}>
                {rate(tally)}
                <span className="text-[0.5em]">%</span>
              </p>
              <p className="text-[21px] leading-snug">
                <span className={cn(mono.value, "text-(--you)")}>
                  {tally.hit} of {tally.of}
                </span>{" "}
                in, {n === 1 ? "from one player" : n === 2 ? "both together" : `all ${n} together`}.
                <span className="block pt-1 text-[16px] text-(--soft)">{kindsIn(done)}</span>
              </p>
              <span>
                <ByHand />
              </span>
            </section>
          )}
          <BeforeShot team={team} store={store} session={session} live={live} />
          {tally.again && (
            <section aria-label="How the team moved" className="flex flex-col gap-5 border-t pt-6">
              <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance">{headline(moved)}</h2>
              {moved.rows.length >= ENOUGH ? (
                <>
                  <Slopes total={moved} className="py-2" />
                  <p className="text-[15.5px] leading-relaxed text-pretty">
                    {clearWords(moved)}{" "}
                    <span className="text-(--soft)">
                      {LINE_WORDS} {whoWords(moved)}
                    </span>
                  </p>
                </>
              ) : (
                <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">With {ENOUGH} or more, you&apos;ll see here if the team moved.</p>
              )}
            </section>
          )}
        </div>

        <div className="flex min-w-0 flex-col gap-10">
          {left.length > 0 && (
            <section aria-label="Still to count" className="flex flex-col gap-3">
              <h2 className="text-[21px] leading-tight">Still to count: {left.length}.</h2>
              <ul className="flex flex-wrap gap-x-5 gap-y-1.5 text-[19px] leading-snug">
                {left.map((p) => (
                  <li key={p.id} className="wrap-anywhere">
                    {who(p)}
                  </li>
                ))}
              </ul>
            </section>
          )}
          {n > 0 && (
            <section aria-label="Tell the team" className="flex flex-col gap-4">
              <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance">Tell the team.</h2>
              <SendBox text={sessionMessage(team, session, tally, moved, now, url, naming)} label="Send it to the team" />
              {left.length > 0 && (
                <label className="relative flex min-h-11 cursor-pointer items-center gap-3 text-[15px] leading-snug">
                  <Tick checked={naming} onChange={() => setNaming(!naming)} />
                  Say who&apos;s still to count
                </label>
              )}
              <p className="text-[14px] leading-relaxed text-(--soft)">No player&apos;s own count is in it.</p>
            </section>
          )}
          {due !== null && <RememberTeam team={team} store={store} book={book} now={now} on={due} className="border-t pt-6" />}
        </div>
      </div>

      <footer className="mt-auto flex flex-wrap items-center gap-x-6 gap-y-2 border-t pt-5">
        {live && (
          <LinkButton variant="outline" href={`#/team/${team.id}/session`} className="h-14 max-sm:w-full sm:px-7!">
            Back to the {place.many}
          </LinkButton>
        )}
        <Button type="button" variant="ghost" onClick={again} className="px-0!">
          Start another session
        </Button>
      </footer>
    </div>
  );
}
