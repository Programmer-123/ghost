"use client";

// Who it's from, wherever a player sees their coach: the line under the name, and the two ways to reach them. What is
// in them came from the coach's own page (details-page.tsx), or in a link, and was checked when it was read.

import { ArrowRight } from "lucide-react";
import { LinkButton } from "./bits";
import { chatUrl, hostOf } from "./details";
import type { Plan } from "./plan";
import { coachName } from "./words";

/** The coach's line, under their name. */
export const Line = ({ plan }: { plan: Pick<Plan, "by"> }) => (plan.by?.line ? <p className="text-[15px] leading-snug text-(--soft) wrap-anywhere">{plan.by.line}</p> : null);

/** Is there a way to reach them? */
export const canReach = (p: Pick<Plan, "by">) => Boolean(p.by?.phone || p.by?.book);

/** A button for each way to reach the coach, with where it goes written on it: a link can come from anyone. `book` = only
 *  the booking page, where the coach is already being written to. */
export function Reach({ plan, only }: { plan: Pick<Plan, "coach" | "by">; only?: "book" }) {
  const { phone, book } = plan.by ?? {};
  const ways = [
    ...(phone && !only ? [{ words: `Message ${coachName(plan)}`, where: "WhatsApp", href: chatUrl(phone) }] : []),
    ...(book ? [{ words: "Book a lesson", where: hostOf(book), href: book }] : []),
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

/** For a coach who hasn't said anything about themselves yet, on the screens where it would show. */
export const FirstDetails = ({ plan, photo, from }: { plan: Plan; photo: Blob | null | undefined; from: "report" | "result" }) =>
  plan.by && photo === null && !plan.by.line && !canReach(plan) ? (
    <a href={`#/details/${plan.id}/${from}`} className="ghost-inlineLink self-start">
      Put your photo and name on it <ArrowRight aria-hidden className="size-4" />
    </a>
  ) : null;
