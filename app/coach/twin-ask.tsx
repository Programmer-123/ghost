"use client";

// "Two Sams. The same person?" Only the captain can say, and only once: the answer is kept. See twins.ts.

import { useState } from "react";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { keepApart, type Book } from "./book";
import { movePictures } from "./move-pictures";
import type { Plan, Store, Team } from "./plan";
import { joinTwins, questions, twoWords } from "./twins";
import { KIND_WORDS, day, joinedAt } from "./words";

type Props = { team: Team; store: Store; book: Book; onSave: (s: Store, b: Book) => void };

/** One pair at a time. Nothing at all when there is nobody to ask about. */
export function TwinAsk({ team, store, book, onSave }: Props) {
  const [said, setSaid] = useState("");
  const pair = questions(store, book, team.id)[0];
  const answer = (same: boolean) => {
    const [x, y] = pair;
    if (!same) {
      setSaid(`Two people, then. Their lists stay apart.`);
      return onSave(store, keepApart(book, x.id, y.id));
    }
    const one = joinTwins(store, book, [x.id, y.id]);
    if (!one) return;
    void movePictures(one.gone, one.plan.id);
    const n = one.plan.counts.length;
    setSaid(`Joined. ${one.plan.player} has ${n} ${n === 1 ? "count" : "counts"} on one list.`);
    onSave(one.store, one.book);
  };
  if (!pair && !said) return null;
  return (
    <section aria-label="Two players with one name" className="flex flex-col gap-4 border-y border-(--line-strong) py-5">
      <p role="status" className="text-[15px] leading-relaxed text-(--soft) empty:hidden">
        {said}
      </p>
      {pair && (
        <>
          <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance wrap-anywhere">{twoWords(pair[0].player)} The same person?</h2>
          <ul className="flex flex-col">
            {pair.map((p) => (
              <Row key={p.id} plan={p} />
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
function Row({ plan }: { plan: Plan }) {
  const last = plan.counts[plan.counts.length - 1];
  const more = plan.counts.length - 1;
  return (
    <li className="flex items-baseline justify-between gap-3 border-t py-3 text-[15px] last:border-b">
      <span className="min-w-0">
        {KIND_WORDS[last.kind]}, {day(last.at)}
        <span className="block text-[13.5px] text-(--soft)">
          {more > 0 && `${more} more before it. `}Joined {joinedAt(plan)}.
        </span>
      </span>
      <span className={cn(mono.value, "shrink-0 text-(--you)")}>
        {last.hit} of {last.of}
      </span>
    </li>
  );
}
