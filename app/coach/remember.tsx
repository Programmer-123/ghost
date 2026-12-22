"use client";

// "Put it in my calendar", for a player and for a captain. See calendar.ts for how an iPhone takes the file.

import { useState } from "react";
import { CalendarPlus } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { BRAND_FILE } from "./brand";
import { calendarText, openInCalendar, type Reminder } from "./calendar";
import { day } from "./words";

/** The offer, with its day. `said` is what the day is, such as "Your re-test is". */
export function Remember({ reminder, said, className }: { reminder: Reminder; said: string; className?: string }) {
  const [how, setHow] = useState<"went" | "saved" | null>(null);
  return (
    <div className={cn("flex flex-col gap-3", className)}>
      <p className="text-[16px] leading-relaxed text-pretty">
        {said} <span className="whitespace-nowrap">{day(reminder.on)}.</span> <span className="text-(--soft)">Nothing here can remind you, so let your phone.</span>
      </p>
      <Button type="button" variant="outline" onClick={() => setHow(openInCalendar(calendarText(reminder, Date.now()), `${BRAND_FILE}-count-again`))} className="h-auto! min-h-12! self-start py-2.5 whitespace-normal! max-sm:w-full">
        <CalendarPlus aria-hidden /> Put it in my calendar
      </Button>
      <p role="status" className="text-[14px] leading-relaxed text-(--soft) empty:hidden">
        {how === "went" ? "Tap Add in what opens. Nothing opened? Try it in Safari." : how === "saved" ? "Saved as a file. Open it to add the day to your calendar." : ""}
      </p>
    </div>
  );
}
