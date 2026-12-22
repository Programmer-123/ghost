"use client";

// The two ways for a player to reach their coach. On a player's phone they came in a link, which anyone could have
// changed, so each says exactly where it goes and nothing says the page has checked it.

import { ArrowRight } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { LinkButton } from "./bits";
import { chatUrl, shownBook, shownPhone, type Details } from "./details";
import type { Plan } from "./plan";
import { coachName } from "./words";

/** Is there a way to reach them? */
export const canReach = (p: Pick<Plan, "by">) => Boolean(p.by?.phone || p.by?.book);

/** A button for each way to reach the coach, with where it goes written on it. `book` = only the booking page, where the
 *  coach is already being written to. */
export function Reach({ plan, only }: { plan: Pick<Plan, "coach" | "by">; only?: "book" }) {
  const { phone, book } = plan.by ?? {};
  const ways = [
    ...(phone && !only ? [{ words: `Message ${coachName(plan)}`, where: `WhatsApp ${shownPhone(phone)}`, href: chatUrl(phone) }] : []),
    ...(book ? [{ words: "Book a lesson", where: shownBook(book), href: book }] : []),
  ];
  if (!ways.length) return null;
  return (
    <div className="flex flex-col gap-2.5 sm:flex-row sm:flex-wrap">
      {ways.map((w) => (
        <LinkButton key={w.href} variant="outline" href={w.href} target="_blank" rel="noreferrer" className="h-auto! min-h-14! flex-col gap-1! py-2.5! text-center whitespace-normal! sm:min-w-56">
          <span className="text-foreground wrap-anywhere">{w.words}</span>
          <span className="font-sans text-[13px] tracking-normal normal-case wrap-anywhere">{w.where}</span>
        </LinkButton>
      ))}
    </div>
  );
}

/** A link that would send this player somewhere other than the coach they already have: what it says, what still stands,
 *  and the way to take it. `ways` = what `otherWays` found. */
export function OtherWays({ plan, ways, onTake }: { /** As this phone has it. */ plan: Pick<Plan, "coach" | "by">; ways: Pick<Details, "phone" | "book">; onTake: () => void }) {
  const coach = coachName(plan);
  const news = [...(ways.phone ? [["number", shownPhone(ways.phone)]] : []), ...(ways.book ? [["booking page", shownBook(ways.book)]] : [])];
  const { phone, book } = plan.by ?? {};
  return (
    <section aria-label={`A different ${news.map(([what]) => what).join(" and ")}`} className="flex flex-col gap-3 border-y border-(--line-strong) py-5">
      <p className="text-[17px] leading-relaxed text-pretty wrap-anywhere">
        This link has a different {news.map(([what, where]) => `${what} for ${coach}: ${where}`).join(", and a different ")}. Check with {coach} first.
      </p>
      <p className="text-[14px] leading-relaxed text-(--soft) wrap-anywhere">
        Anyone who passes a link on can change it. {phone ? `Your messages still go to ${shownPhone(phone)}.` : book ? `Book a lesson still opens ${shownBook(book)}.` : ""}
      </p>
      <Button variant="outline" onClick={onTake} className="self-start">
        {news.length > 1 ? "Use the new ones" : `Use the new ${news[0]?.[0]}`}
      </Button>
    </section>
  );
}

/** For a coach who hasn't said anything about themselves yet, on the screens where it would show. */
export const FirstDetails = ({ plan, photo, from }: { plan: Plan; photo: Blob | null | undefined; from: "report" | "result" }) =>
  plan.by && photo === null && !plan.by.line && !canReach(plan) ? (
    <a href={`#/details/${plan.id}/${from}`} className="ghost-inlineLink self-start">
      Put your photo and name on it <ArrowRight aria-hidden className="size-4" />
    </a>
  ) : null;
