"use client";

// The captain changed the shot while people were on court. What they had already done tonight, on the shot before, is
// said here: it's kept on their own lists, it isn't in tonight's total, and a set left half done can still be finished.

import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { LinkButton } from "./bits";
import type { Session } from "./book";
import { ballsFor, type Plan, type Store, type Team } from "./plan";
import { beforeOf } from "./session";
import { shotWords, who } from "./words";

/** What they were hitting then. The same shot at another target is told apart by the target. */
const at = (t: Team, p: Plan) => (shotWords(p) !== shotWords(t) ? `on the ${shotWords(p)}` : p.aim.on === "court" ? "on the old box" : "at the old target");

export function BeforeShot({ team, store, session, live }: { team: Team; store: Store; session: Session; /** It's still on, so a set can be finished in it. */ live: boolean }) {
  const { done, open } = beforeOf(store, team, session);
  const places = [...new Set([...done, ...open].map((d) => at(team, d.plan)))];
  if (places.length === 0) return null;
  const where = places.length === 1 ? places[0] : "on the shots before";
  const [hit, of] = [done.reduce((n, d) => n + d.count.hit, 0), done.reduce((n, d) => n + d.count.of, 0)];
  return (
    <section aria-label="Before the shot changed" className="flex flex-col gap-4 border-y py-5">
      <p className="text-[16px] leading-relaxed text-pretty wrap-anywhere">
        You changed the {where.endsWith("old box") ? "box" : where.endsWith("old target") ? "target" : "shot"}.{" "}
        <span className="text-(--soft)">
          {done.length === 0 ? (
            <>Nobody had finished {where}.</>
          ) : (
            <>
              {done.length} counted {where}
              {done.length > 2 && (
                <>
                  : <span className={mono.value}>{hit} of {of}</span> in
                </>
              )}
              . {done.length === 1 ? "It's kept, and isn't" : "They're kept, and aren't"} in this session&apos;s total.
            </>
          )}
        </span>
      </p>
      {open.map(({ plan, kind, n }) => (
        <div key={plan.id + kind} className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
          <p className="min-w-0 text-[16px] leading-relaxed text-pretty wrap-anywhere">
            {who(plan)} had <span className={cn(mono.value, "text-(--you)")}>{n} of {ballsFor(kind)}</span> tapped {at(team, plan)}.
          </p>
          <LinkButton variant="outline" href={live ? `#/team/${team.id}/session/count/${plan.id}/${kind}` : `#/p/${plan.id}/count/${kind}`} aria-label={`Finish it: ${who(plan)}, ${n} of ${ballsFor(kind)} ${at(team, plan)}`} className="h-12">
            Finish it
          </LinkButton>
        </div>
      ))}
    </section>
  );
}
