"use client";

// "Put it in my calendar", for a player and for a captain. See calendar.ts for how an iPhone takes the file.

import { useState } from "react";
import { CalendarPlus } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { BRAND_FILE } from "./brand";
import { calendarText, openInCalendar, teamReminder, type Reminder } from "./calendar";
import { encodeList } from "./list-link";
import { encode, membersOf, type Store, type Team } from "./plan";
import { useLink, useNow } from "./use-page";
import { day } from "./words";

/** The offer, with its day. `said` is what the day is, such as "Your re-test is". */
export function Remember({ reminder, said, holds, className }: { reminder: Reminder; said: string; /** What goes in it that they should know about. */ holds?: string; className?: string }) {
  const [how, setHow] = useState<"went" | "saved" | null>(null);
  return (
    <div className={cn("flex flex-col gap-3", className)}>
      <p className="text-[16px] leading-relaxed text-pretty">
        {said} <span className="whitespace-nowrap">{day(reminder.on)}.</span> <span className="text-(--soft)">Nothing here can remind you, so let your phone.</span>
      </p>
      {holds && <p className="text-[14px] leading-relaxed text-pretty text-(--soft)">{holds}</p>}
      <Button type="button" variant="outline" onClick={() => setHow(openInCalendar(calendarText(reminder, Date.now()), `${BRAND_FILE}-count-again`))} className="h-auto! min-h-12! self-start py-2.5 whitespace-normal! max-sm:w-full">
        <CalendarPlus aria-hidden /> Put it in my calendar
      </Button>
      <p role="status" className="text-[14px] leading-relaxed text-(--soft) empty:hidden">
        {how === "went" ? "Tap Add in what opens. Nothing opened? Try it in Safari." : how === "saved" ? "Saved as a file. Open it to add the day to your calendar." : ""}
      </p>
    </div>
  );
}

/** The captain's own. The list goes in it, because their phone may not have it in two weeks. */
export function RememberTeam({ team, store, on, className }: { team: Team; store: Store; on: number; className?: string }) {
  const link = useLink();
  const list = encodeList(team, membersOf(store, team.id), useNow());
  const reminder = teamReminder(team, on, list ? link("list", list) : link("team", encode(team)), list !== null);
  return (
    <Remember
      reminder={reminder}
      said="Count everyone again on"
      holds={list ? "Their names and counts go in it, because an iPhone forgets a page you haven't tapped for a week." : "This list is too long to go in it, and an iPhone forgets a page you haven't tapped for a week. Keep a copy from the players page."}
      className={className}
    />
  );
}
