"use client";

// "Two Sams. The same person?" Only the captain can say, and only once: the answer is kept. A typed name that nobody has
// counted for gives up its place without being asked about, so here the captain is told. Either can be undone. See twins.ts.

import { useId, useState } from "react";
import { flushSync } from "react-dom";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { keepApart, type Book } from "./book";
import { planOf, type Plan, type Store, type Team } from "./plan";
import { halfDone, joinTwins, questions, split, twoWords } from "./twins";
import { forgetJoined, noteJoined, useJoined, type Joined } from "./use-joined";
import { KIND_WORDS, day, joinedAt } from "./words";

type Props = { team: Team; store: Store; book: Book; onSave: (s: Store, b: Book) => void };

/** One pair at a time. Nothing at all when there is nobody to ask about and nothing to undo. */
export function TwinAsk({ team, store, book, onSave }: Props) {
  const id = useId();
  const [said, setSaid] = useState("");
  const joined = useJoined();
  // Only while they can still be told apart: once the captain has changed what was joined, there's no way back.
  const apart = joined?.team === team.id ? split(store, book, joined.steps) : null;
  const one = joined && apart && planOf(store, joined.steps[0].keep);
  const pair = questions(store, book, team.id)[0];
  // The button that was tapped goes, so whatever is said in its place gets the focus.
  const then = (at: "said" | "joined", what: () => void) => {
    flushSync(what);
    document.getElementById(`${id}-${at}`)?.focus({ preventScroll: true });
  };
  const answer = (same: boolean) => {
    const [x, y] = pair;
    if (!same) {
      return then("said", () => {
        setSaid(`Two people, then. Their lists stay apart.`);
        onSave(store, keepApart(book, x.id, y.id));
      });
    }
    const both = joinTwins(store, book, [x.id, y.id]);
    if (!both) return;
    then("joined", () => {
      setSaid("");
      onSave(both.store, both.book);
      noteJoined(team.id, true, [both.step]);
    });
  };
  const undo = (was: Joined, now: { store: Store; book: Book }, name: string) =>
    then("said", () => {
      setSaid(`Undone. ${twoWords(name)} Their lists stay apart.`);
      onSave(now.store, now.book);
      forgetJoined();
      void was.picturesBack();
    });
  if (!pair && !said && !one) return null;
  return (
    <section aria-label="Two players with one name" className="flex flex-col gap-4 border-y border-(--line-strong) py-5">
      <p id={`${id}-said`} tabIndex={-1} role="status" className="text-[15px] leading-relaxed text-(--soft) outline-none empty:hidden">
        {said}
      </p>
      {joined && apart && one && (
        <div className="flex items-center justify-between gap-4">
          <p id={`${id}-joined`} tabIndex={-1} role="status" className="min-w-0 text-[15px] leading-relaxed text-pretty wrap-anywhere text-(--soft) outline-none">
            {joined.asked ? `Joined. ${one.player} has ${one.counts.length} ${one.counts.length === 1 ? "count" : "counts"} on one list.` : `${one.player}'s count went to the ${one.player} you'd typed in. Not the same ${one.player}? Undo keeps both.`}
          </p>
          <Button variant="outline" onClick={() => undo(joined, apart, one.player)}>
            Undo
          </Button>
        </div>
      )}
      {pair && (
        <>
          <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance wrap-anywhere">{twoWords(pair[0].player)} The same person?</h2>
          <ul className="flex flex-col">
            {pair.map((p) => (
              <Row key={p.id} plan={p} marks={halfDone(store, p.id)} />
            ))}
          </ul>
          <div className="flex gap-2.5 sm:max-w-md">
            <Button type="button" onClick={() => answer(true)} className="h-14 min-w-0 flex-1 px-2!">
              Yes, join them
            </Button>
            <Button type="button" variant="outline" onClick={() => answer(false)} className="h-14 min-w-0 flex-1 px-2!">
              No, two people
            </Button>
          </div>
        </>
      )}
    </section>
  );
}

/** What one of them has done, which is what tells the captain who it is. */
function Row({ plan, marks }: { plan: Plan; /** The balls tapped in a set that isn't finished, a letter for each. */ marks: string }) {
  const last = plan.counts.at(-1);
  const more = plan.counts.length - 1;
  const tapped = `${marks.length} ${marks.length === 1 ? "ball" : "balls"} tapped`;
  return (
    <li className="flex items-baseline justify-between gap-3 border-t py-3 text-[15px] last:border-b">
      <span className="min-w-0">
        {last ? `${KIND_WORDS[last.kind]}, ${day(last.at)}` : `${tapped} so far`}
        <span className="block text-[13.5px] text-(--soft)">
          {more > 0 && `${more} more before it. `}
          {last && marks && `${tapped} since. `}Joined {joinedAt(plan)}.
        </span>
      </span>
      <span className={cn(mono.value, "shrink-0 text-(--you)")}>
        {last ? `${last.hit} of ${last.of}` : `${marks.split("i").length - 1} of ${marks.length}`}
      </span>
    </li>
  );
}
