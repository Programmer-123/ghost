"use client";

// What comes after a re-test, on both phones, so that it never ends at a number: the coach picks what's next, and the
// player asks for it. The page says what the count did, and never that the fix is what did it.

import type { ReactNode } from "react";
import { BeforeAfter, ByHand, Label, LinkButton, RowLink, SendBox } from "./bits";
import { encode, filmsToo, justCounts, nextRetest, rate, retestsOf, type Plan } from "./plan";
import { useLink } from "./use-page";
import { VERDICT_WORDS, bookOf, coachName, day, lessonMessage, lineFor, nextWords, outcome, ownNext, resultNote, who, type Own } from "./words";

const lower = (s: string) => s.slice(0, 1).toLowerCase() + s.slice(1);

const Said = ({ title, children }: { title: string; children: ReactNode }) => (
  <div className="flex flex-col gap-2">
    <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance">{title}</h2>
    <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">{children}</p>
  </div>
);

/** The coach's: the result, one main thing to do about it, and one other. */
export function AfterRetest({ plan, next, own, now, onTold, settle }: { plan: Plan; /** The fix they've moved on to since. */ next?: Plan; own: Own; now: number; /** They've been messaged about it. */ onTold: () => void; /** What more balls would settle, when it's too close to call. */ settle?: ReactNode }) {
  const url = useLink()("plan", encode(plan));
  const o = outcome(plan);
  if (!o) return null;
  const { means } = o;
  const here = `#/p/${plan.id}`;
  const again = nextRetest(plan) !== null; // the second check is still to come
  const set = `#/new/${plan.id}`;
  const report = (
    <LinkButton variant="outline" href={`${here}/report`} className="h-14 sm:px-7!">
      Write the lesson report
    </LinkButton>
  );
  const tell = <SendBox text={resultNote(plan, now, url, own)} label={`Tell ${who(plan)}`} quiet={means === "down" || !again} onSent={onTold} />;
  const buttons = "flex flex-col gap-2.5 sm:flex-row";
  return (
    <>
      <BeforeAfter plan={plan} />
      <Said title={VERDICT_WORDS[means]}>
        {next ? `This one is finished. ${who(plan)} is on the next fix now.` : again ? `${nextWords(plan, means)} ${means === "up" ? `Or wait: ${lower(lineFor(plan, now))}` : lineFor(plan, now)}.` : means === "level" && !justCounts(plan) ? "Both checks are in. Change the cue, or pick another fix." : nextWords(plan, means)}
      </Said>
      {!next && means === "level" && settle}
      {next ? (
        <div className={buttons}>
          <LinkButton href={`#/p/${next.id}`} className="h-14 sm:px-7!">
            See the next fix
          </LinkButton>
          {report}
        </div>
      ) : justCounts(plan) ? (
        <div className={buttons}>
          <LinkButton href={`${here}/edit`} className="h-14 sm:px-7!">
            Give them one thing
          </LinkButton>
          {report}
        </div>
      ) : means === "up" ? (
        <div className={buttons}>
          <LinkButton href={set} className="h-14 sm:px-7!">
            Pick the next fix
          </LinkButton>
          {report}
        </div>
      ) : means === "short" && again && !plan.remote ? (
        <LinkButton href={`${here}/count/retest`} className="h-14 self-start max-sm:w-full sm:px-7!">
          Count a full 40
        </LinkButton>
      ) : means === "level" && again ? (
        <>
          {tell}
          <LinkButton variant="outline" href={set} className="h-14 self-start max-sm:w-full sm:px-7!">
            Change the cue
          </LinkButton>
        </>
      ) : means === "short" && again ? (
        tell
      ) : (
        <>
          <LinkButton href={set} className="h-14 self-start max-sm:w-full sm:px-7!">
            Change the cue
          </LinkButton>
          {tell}
        </>
      )}
    </>
  );
}

/** The fixes a player finished before this one, each with the counts it began and ended on. */
export function BeforeThis({ plans, hrefOf }: { plans: readonly Plan[]; hrefOf: (p: Plan) => string }) {
  if (plans.length === 0) return null;
  return (
    <section aria-label="Before this" className="flex flex-col gap-3">
      <Label>Before this</Label>
      <div className="flex flex-col">
        {plans.map((p) => {
          const o = outcome(p);
          return (
            <RowLink key={p.id} href={hrefOf(p)}>
              <span className="flex items-center justify-between gap-4">
                <span className="flex min-w-0 flex-col gap-1">
                  <span className="ghost-voice text-[20px] leading-snug text-pretty wrap-anywhere">{p.cue || "No cue"}</span>
                  <span className="text-[13px] text-muted-foreground">{day(p.made)}{o ? ` to ${day(o.after.at)}` : ""}</span>
                </span>
                {o && (
                  <span className="shrink-0 font-mono text-[17px] whitespace-nowrap">
                    <span className="text-muted-foreground">{rate(o.before)} → </span>
                    <span className="text-(--you)">{rate(o.after)}%</span>
                  </span>
                )}
              </span>
            </RowLink>
          );
        })}
      </div>
    </section>
  );
}

/** The player's: what their own two counts were, and how to ask for the next lesson. */
export function YourResult({ plan, now }: { plan: Plan; now: number }) {
  const url = useLink()("counts", encode(plan));
  const o = outcome(plan);
  if (!o) return null;
  const book = bookOf(plan as { by?: { book?: string } });
  const second = retestsOf(plan).length > 1;
  return (
    <section aria-label="Your result" className="flex flex-col gap-5 border-t pt-6">
      <BeforeAfter plan={plan} />
      <Said title={VERDICT_WORDS[o.means]}>{ownNext(plan, o.means, now)}</Said>
      <SendBox text={lessonMessage(plan, url)} label={o.means === "up" || second ? "Ask what's next" : `Ask ${coachName(plan)}`} />
      {filmsToo(plan) && <p className="text-[14px] leading-relaxed text-(--soft)">Then send your video in the same chat.</p>}
      {book && (
        <LinkButton variant="outline" href={book} target="_blank" rel="noreferrer" className="self-start">
          Book a lesson
        </LinkButton>
      )}
      <span><ByHand /></span>
    </section>
  );
}
