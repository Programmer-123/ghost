// Lines saying what the coach didn't judge, or physics didn't measure, and why: one ruled row per
// reason, so one guessed elbow reads as one row. The file's own list and reasons; nothing is
// decided here.

import { EyeOff } from "lucide-react";
import { Rows } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { groupNotJudged, listWords, type NotJudged } from "./compare";
import { look } from "./look";

export function ReasonList({ label, items }: { label: "Not judged" | "Not measured"; items: NotJudged[] }) {
  const groups = groupNotJudged(items);
  if (groups.length === 0) return null;
  return (
    <Rows as="ul" aria-label={label}>
      {groups.map((group) => (
        <li
          key={group.reason}
          className="flex flex-col gap-1 py-3 text-[13px] leading-relaxed sm:grid sm:grid-cols-[9.5rem_minmax(0,1fr)] sm:gap-4"
        >
          <span className={cn(look.label, "flex items-center gap-2 text-muted-foreground sm:pt-0.5")}>
            <EyeOff aria-hidden className="size-3.5 shrink-0" />
            {label}
            <span className="sr-only">:</span>
          </span>
          <span className="text-pretty">
            <span className="text-foreground">{listWords(group.checks)}.</span>{" "}
            <span className="text-muted-foreground">{group.reason.charAt(0).toUpperCase() + group.reason.slice(1)}.</span>
          </span>
        </li>
      ))}
    </Rows>
  );
}
