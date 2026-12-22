"use client";

// "This week": who to get back to, why, and the message, one tap each. Whoever has been messaged steps aside, and
// everybody else is at the foot with what went well. Who is in it and what each is sent is worked out in week.ts.

import { useRef, useState, type ReactNode } from "react";
import { CalendarPlus } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { DISPLAY, Label, LinkButton, MadeUp, RowLink, SendButton } from "./bits";
import { BRAND_FILE } from "./brand";
import { mondayFile } from "./ics";
import { BringBack } from "./keep-copy";
import { Back } from "./menu";
import { sendFile } from "./picture";
import { daysBetween, encode, membersOf, type Ask, type SayId, type Store } from "./plan";
import { SAYS } from "./says";
import { useLink } from "./use-page";
import { GROUPS, askOf, messageFor, numbersOf, praiseFor, teamLine, toldWords, weekOf, whyLine, type Fine, type Row } from "./week";
import { ago, lineFor, ownOf, shotWords, teamMessage, who } from "./words";

/** Fewer players than this and the totals say nothing the list doesn't. */
const FEW = 3;

const nameOf = (r: Pick<Row, "plan" | "team">) => r.team?.team.team.name ?? who(r.plan);

export function WeekScreen({ store, now, onStore, onTold }: { store: Store; now: number; onStore: (s: Store) => void; /** A player or a team has been messaged, or with no `about`, it never went. */ onTold: (id: string, about?: Ask) => void }) {
  const link = useLink();
  const page = useRef<HTMLDivElement>(null);
  const [said, setSaid] = useState("");
  const w = weekOf(store, now);
  const own = ownOf(store);
  const none = store.plans.length === 0;
  const today = new Date(now).toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long" });

  /** Noted, and the keyboard goes to the next one: the button it was on has moved. */
  const sent = (id: string, name: string, about: Ask) => {
    const buttons = () => [...(page.current?.querySelectorAll<HTMLElement>("[data-send]") ?? [])];
    const at = buttons().findIndex((b) => b.closest(`[data-row="${id}"]`));
    onTold(id, about);
    setSaid(`${name}, messaged.`);
    window.setTimeout(() => (buttons()[at] ?? page.current?.querySelector<HTMLElement>("h1"))?.focus({ preventScroll: true }));
  };
  const message = (r: Row) => (r.team ? teamMessage(r.team.team, membersOf(store, r.plan.id), now, link("team", encode(r.plan))) : messageFor(r.plan, r.why, now, link("plan", encode(r.plan)), own));
  const first = w.left.find((r) => askOf(r.why));

  return (
    <div ref={page} className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-9 px-(--ghost-gutter) pt-2 pb-12">
      <header className="flex flex-col gap-3">
        <Back href="#/players">Players</Back>
        <Label>{today}</Label>
        <h1 tabIndex={-1} className={cn(DISPLAY, "text-[clamp(40px,11vw,60px)] leading-none text-balance outline-none")}>
          {none ? "No players yet." : w.left.length ? `${w.left.length} to get back to.` : w.told.length ? "That's everyone." : "All on track."}
        </h1>
        {store.plans.some((p) => p.sample) && <MadeUp className="mt-2" />}
        <p role="status" className="sr-only">{said}</p>
      </header>

      {none ? (
        <Nobody store={store} onStore={onStore} />
      ) : (
        <>
          {w.of >= FEW && ( // two players are read faster than counted
            <dl aria-label="The last seven days" className="grid grid-cols-3 border-y">
              <Figure n={w.counted} of={w.of}>counted in 7 days</Figure>
              <Figure n={w.quiet}>gone quiet</Figure>
              <Figure n={w.due}>{w.due === 1 ? "re-test due" : "re-tests due"}</Figure>
            </dl>
          )}
          <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-2 lg:gap-x-20">
            <div className="flex min-w-0 flex-col gap-10">
              {GROUPS.map(({ title, whys, say }) => {
                const rows = w.left.filter((r) => whys.includes(r.why));
                return rows.length > 0 && (
                  <Group key={title} title={title} n={rows.length} say={say} store={store}>
                    {rows.map((r) => {
                      const about = askOf(r.why);
                      const text = message(r);
                      return (
                        <Line key={r.plan.id} row={r} line={r.team ? teamLine(r.team) : whyLine(r.plan, r.why, now)}>
                          {about && text ? (
                            <SendButton text={text} who={nameOf(r)} variant={r === first ? "default" : "outline"} onSent={() => sent(r.plan.id, nameOf(r), about)}>
                              Message
                            </SendButton>
                          ) : (
                            <LinkButton variant="outline" href={`#/p/${r.plan.id}`} className="px-4!">
                              Open<span className="sr-only"> {nameOf(r)}</span>
                            </LinkButton>
                          )}
                        </Line>
                      );
                    })}
                  </Group>
                );
              })}
              {w.left.length === 0 && <p className="text-[16px] leading-relaxed text-pretty text-(--soft)">{w.told.length ? "Everyone who needed something from you has a message. They come back here if nothing comes in for a week." : "Nobody needs anything from you today. A player shows up here when a re-test is due, or when no count has come in for over a week."}</p>}
            </div>

            <div className="flex min-w-0 flex-col gap-10">
              {w.told.length > 0 && (
                <Group title="Messaged" n={w.told.length}>
                  {w.told.map((r) => (
                    <Line key={r.plan.id} row={r} quiet line={toldWords(r.told!, now)}>
                      {daysBetween(r.told!.at, now) <= 0 && (
                        <Button variant="ghost" onClick={() => onTold(r.plan.id)} className="px-0!">
                          Not sent<span className="sr-only"> to {nameOf(r)}</span>
                        </Button>
                      )}
                    </Line>
                  ))}
                </Group>
              )}
              {w.fine.length > 0 && (
                <Group title="On track" n={w.fine.length} say={w.fine.some((f) => f.news) ? "praise" : undefined} store={store}>
                  {w.fine.map((f) => (
                    <Line key={f.plan.id} row={f} quiet line={f.news?.line ?? lineFor(f.plan, now)}>
                      {f.news && (f.praised ? <Label className="py-3.5">Told {ago(f.plan.told!.at, now)}</Label> : (
                        <SendButton text={praiseFor(f.plan, f.news, own)} who={nameOf(f)} variant="ghost" onSent={() => sent(f.plan.id, nameOf(f), "praise")}>
                          Tell them
                        </SendButton>
                      ))}
                    </Line>
                  ))}
                </Group>
              )}
              <footer className="flex flex-col gap-4">
                <div className="flex flex-col">
                  <RowLink href="#/week/words" className="min-h-14! last:border-b-0">
                    <span className="text-[17px]">Change what you say</span>
                  </RowLink>
                  <EveryMonday now={now} />
                </div>
                <p className="text-[14px] leading-relaxed text-pretty text-(--soft)">For a player under 18, message their parent. This page only knows what has come back to this phone: no count isn&apos;t the same as no practice. When you last messaged each player is kept here too, and nowhere else.</p>
              </footer>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function Figure({ n, of, children }: { n: number; of?: number; children: ReactNode }) {
  return (
    <div className="flex min-w-0 flex-col-reverse justify-end gap-1.5 border-l py-4 pl-3.5 first:border-l-0 first:pl-0 sm:py-5 sm:pl-6">
      <dt className="text-[13px] leading-snug text-(--soft)">{children}</dt>
      <dd className={cn(DISPLAY, "text-[clamp(38px,11vw,60px)] leading-none")}>
        {n}
        {of !== undefined && <span className="text-[0.42em] tracking-normal text-muted-foreground"> of {of}</span>}
      </dd>
    </div>
  );
}

/** The players there for one reason, and the words most of them get, which are the coach's to change. */
function Group({ title, n, say, store, children }: { title: string; n: number; say?: SayId; store?: Store; children: ReactNode }) {
  return (
    <section aria-label={title} className="flex flex-col gap-3">
      <h2 className="flex items-baseline justify-between gap-4">
        <Label className="text-foreground">{title}</Label>
        <Label>{n}</Label>
      </h2>
      {say && (
        <p className="flex items-center justify-between gap-5">
          <span className="ghost-voice min-w-0 text-[18px] leading-snug text-pretty whitespace-pre-line text-(--soft) wrap-anywhere">{store?.says?.[say] ?? SAYS[say].ours}</span>
          <a href={`#/week/words/${say}`} className="ghost-inlineLink shrink-0">
            Change<span className="sr-only"> what you say: {SAYS[say].title}</span>
          </a>
        </p>
      )}
      <ul className="flex flex-col">{children}</ul>
    </section>
  );
}

/** One player: who, why, and where they were. The name opens their page. */
function Line({ row, line, quiet = false, children }: { row: Pick<Row, "plan" | "team"> | Fine; line: string; quiet?: boolean; children: ReactNode }) {
  const { plan } = row;
  const team = "team" in row ? row.team : undefined;
  const at = team ? null : numbersOf(plan);
  return (
    <li data-row={plan.id} className="flex items-center justify-between gap-3 border-t last:border-b">
      <a href={team ? `#/team/${plan.id}` : `#/p/${plan.id}`} className={cn("flex min-w-0 flex-1 flex-col gap-1", quiet ? "py-2.5" : "py-3.5")}>
        <span className="flex flex-wrap items-baseline gap-x-2.5">
          <span className={cn("min-w-0 wrap-anywhere", quiet ? "text-[17px] leading-snug" : cn(DISPLAY, "text-[23px] leading-[1.15]"))}>{nameOf({ plan, team })}</span>
          {team && <Tag tone="muted">Team</Tag>}
          {plan.sample && <Tag tone="mock">MOCK</Tag>}
        </span>
        <span className={cn("leading-snug text-pretty text-(--soft)", quiet ? "text-[13.5px]" : "text-[14.5px]")}>{line}</span>
        {!quiet && (
          <span className="flex flex-wrap items-baseline gap-x-2.5 text-[13px] leading-snug text-muted-foreground">
            <span className="min-w-0 wrap-anywhere">{shotWords(plan)}</span>
            {at && (
              <span className={mono.value}>
                {at.last !== null && `${at.first} → `}
                <span className="text-(--you)">{at.last ?? at.first}%</span>
              </span>
            )}
          </span>
        )}
      </a>
      {children}
    </li>
  );
}

function Nobody({ store, onStore }: { store: Store; onStore: (s: Store) => void }) {
  return (
    <div className="flex max-w-[640px] flex-col items-start gap-5">
      <p className="text-[16px] leading-relaxed text-pretty text-(--soft)">Set one up after your next lesson. From then on, this says whose count has come in, whose hasn&apos;t, and whose re-test is due, with a message ready for each.</p>
      <LinkButton href="#/new" className="h-14 px-7! max-sm:w-full">
        Set up a player
      </LinkButton>
      <div className="flex flex-col gap-3 pt-4">
        <p className="text-[14px] leading-relaxed text-pretty text-(--soft)">Had some already? They&apos;re kept in the browser you set them up in, and the one on your Home Screen is another. Open this there, or bring back a copy.</p>
        <BringBack store={store} onStore={onStore} />
      </div>
    </div>
  );
}

/** The file for their calendar. It's made here, and has nobody's name in it. */
function EveryMonday({ now }: { now: number }) {
  const save = () => {
    const { origin, pathname, hostname } = window.location;
    const file = mondayFile({ url: `${origin}${pathname}#/week`, title: "Your players this week", host: hostname }, now);
    void sendFile(new File([file], `${BRAND_FILE}-monday.ics`, { type: "text/calendar" }));
  };
  return (
    <button type="button" onClick={save} className="flex min-h-14 items-center justify-between gap-4 border-y py-3 text-left transition-colors hover:bg-(--accent)">
      <span className="flex flex-col gap-1">
        <span className="text-[17px] leading-tight">Every Monday at 9</span>
        <span className="text-[14px] leading-snug text-(--soft)">Puts a link to this page in your calendar</span>
      </span>
      <CalendarPlus aria-hidden className="size-[18px] shrink-0 stroke-[1.25] text-muted-foreground" />
    </button>
  );
}
