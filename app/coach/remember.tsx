"use client";

// "Put it in my calendar", for a player and for a captain. See calendar.ts for how an iPhone takes the file.

import { useState, type ReactNode } from "react";
import { ArrowDown, CalendarPlus } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { storedHook } from "../ghost/target/on-court";
import type { Book } from "./book";
import { BRAND_FILE } from "./brand";
import { calendarText, openInCalendar, teamReminder, type Reminder } from "./calendar";
import { REMINDERS_KEY, encodeList, parseReminders, putReminded, remindedOf, sinceWords, type Reminded } from "./list-link";
import { daysBetween, encode, membersOf, type Store, type Team } from "./plan";
import { useLink } from "./use-page";
import { day } from "./words";

/** The last reminder made for each team, in this browser. */
export const useReminders = storedHook(REMINDERS_KEY, parseReminders);

const SECTION = "remember";
const ONLY_YOU = "a calendar only you can see";

/** The button, and what to do with what opens. */
function Put({ reminder, own = false, had = false, onPut, children }: { reminder: Reminder; /** There are names in it. */ own?: boolean; /** One was made before, which some calendars will keep beside this one. */ had?: boolean; onPut?: () => void; children: ReactNode }) {
  const [said, setSaid] = useState("");
  const put = () => {
    const how = openInCalendar(calendarText(reminder, Date.now()), `${BRAND_FILE}-count-again`);
    const next = how === "went" ? `${own ? `Pick ${ONLY_YOU}, then tap Add` : "Tap Add in what opens"}. Nothing opened? Try it in Safari.` : `Saved as a file. Open it to add the day to ${own ? ONLY_YOU : "your calendar"}.`;
    setSaid(had ? `${next} If there are two now, delete the older one.` : next);
    onPut?.();
  };
  return (
    <>
      <Button type="button" variant="outline" onClick={put} className="h-auto! min-h-12! self-start py-2.5 whitespace-normal! max-sm:w-full">
        <CalendarPlus aria-hidden /> {children}
      </Button>
      <p role="status" className="text-[14px] leading-relaxed text-(--soft) empty:hidden">
        {said}
      </p>
    </>
  );
}

const Day = ({ at, end }: { at: number; end: string }) => <span className="whitespace-nowrap">{day(at) + end}</span>;

/** The day, and why it goes in a calendar. `said` is what the day is, such as "Count 40 again on". */
const TheDay = ({ said, on }: { said: string; on: number }) => (
  <p className="text-[16px] leading-relaxed text-pretty">
    {said} <Day at={on} end="." /> <span className="text-(--soft)">Nothing here can remind you, so let your phone.</span>
  </p>
);

/** A player's own. */
export function Remember({ reminder, said, className }: { reminder: Reminder; said: string; className?: string }) {
  return (
    <div className={cn("flex flex-col gap-3", className)}>
      <TheDay said={said} on={reminder.on} />
      <Put reminder={reminder}>Put it in my calendar</Put>
    </div>
  );
}

type Props = { team: Team; store: Store; book: Book; now: number };

/** The reminder that's still to come, and what the team has that it doesn't. */
function behind(all: readonly Reminded[], { team, store, book, now }: Props): { last?: Reminded; since: string } {
  const last = all.find((r) => r.team === team.id && daysBetween(now, r.on) > 0);
  return { last, since: last ? sinceWords(last, store, book, team) : "" };
}

/** A line near the top of the team's page when the reminder is behind, since the way to make it again is at the end. */
export function ReminderBehind(props: Props) {
  const { since } = behind(useReminders()[0], props);
  if (!since) return null;
  const down = () => {
    const section = document.getElementById(SECTION);
    section?.scrollIntoView({ block: "center" });
    section?.querySelector("button")?.focus({ preventScroll: true });
  };
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 border-l border-(--line-strong) pl-4">
      <p className="text-[15px] leading-relaxed text-(--soft)">{since}</p>
      <Button type="button" variant="outline" onClick={down}>
        <ArrowDown aria-hidden /> Add it again
      </Button>
    </div>
  );
}

/** The captain's own. The list goes in it, because their phone may not have it in two weeks; or only the day does, for a
 *  calendar somebody else can see. */
export function RememberTeam({ on, className, ...props }: Props & { on: number; className?: string }) {
  const { team, store, now } = props;
  const link = useLink();
  const [all, setAll] = useReminders();
  const { last, since } = behind(all, props);
  const members = membersOf(store, team.id);
  const list = encodeList(team, members, now);
  const plain = teamReminder(team, on, link("team", encode(team)), null);
  const keep = (names: boolean) => () => setAll(putReminded(all, remindedOf(team, members, now, on, names)));
  const copy = (
    <>
      If this phone forgets everyone, only{" "}
      <a href="#/players" className="underline underline-offset-4">
        a copy you&apos;ve kept
      </a>{" "}
      brings them back.
    </>
  );
  return (
    <section id={SECTION} aria-label="A reminder" className={cn("flex flex-col gap-7", className)}>
      <div className="flex flex-col gap-3">
        <TheDay said="Count everyone again on" on={on} />
        {last && (
          <p className="text-[15px] leading-relaxed text-pretty">
            {since ? `${since} You made it` : `You made a reminder${last.held ? "" : " without names"}`} on <Day at={last.at} end="," /> for <Day at={last.on} end="." />
          </p>
        )}
        {list && (
          <>
            <p className="text-[14px] leading-relaxed text-pretty text-(--soft)">
              Everyone&apos;s name and counts go in it, because an iPhone forgets a page you haven&apos;t tapped for a week. <span className="text-foreground">Use {ONLY_YOU}, not a family or club one.</span>
            </p>
            <Put reminder={teamReminder(team, on, link("list", list), now)} own had={Boolean(last)} onPut={keep(true)}>
              {last?.held ? "Add it again" : "Put it in my calendar"}
            </Put>
          </>
        )}
        {!list && (
          <>
            <p className="text-[14px] leading-relaxed text-pretty text-(--soft)">This list is too long to go in it, so it&apos;s only the day and your team&apos;s link. {copy}</p>
            <Put reminder={plain} had={Boolean(last)} onPut={keep(false)}>
              Put it in my calendar
            </Put>
          </>
        )}
      </div>
      {list && (
        <div className="flex flex-col gap-3">
          <p className="text-[14px] leading-relaxed text-pretty text-(--soft)">Or put in only the day and your team&apos;s link. {copy}</p>
          <Put reminder={plain} had={Boolean(last)} onPut={keep(false)}>
            Put it in without names
          </Put>
        </div>
      )}
    </section>
  );
}
