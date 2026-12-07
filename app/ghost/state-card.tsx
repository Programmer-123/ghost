// Loading, empty and failed states in the swing view: a ruled region with an icon, the message,
// then what you can do about it. The wording always comes from the caller.

import type { ReactNode } from "react";
import { CircleAlert, Inbox, LoaderCircle } from "lucide-react";
import { cn } from "@/lib/utils";
import { look } from "./look";

const ICONS = { loading: LoaderCircle, error: CircleAlert, empty: Inbox } as const;

export function StateCard({
  tone,
  role,
  actions,
  className,
  children,
}: {
  tone: keyof typeof ICONS;
  /** "status" for loading, "alert" for a failure; none for a plain empty list. */
  role?: "status" | "alert";
  actions?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  const Icon = ICONS[tone];
  return (
    <div
      role={role}
      className={cn(
        look.card,
        "flex flex-col items-center gap-4 px-5 py-9 text-center sm:px-8 sm:py-12",
        tone === "error" && "border-destructive/50",
        className,
      )}
    >
      <Icon
        aria-hidden
        className={cn(
          "size-5 shrink-0",
          tone === "error" ? "text-destructive" : tone === "loading" ? "text-foreground" : "text-muted-foreground",
          tone === "loading" && "motion-safe:animate-spin",
        )}
      />
      <div
        className={cn(
          "max-w-xl text-pretty",
          tone === "error" ? "text-sm leading-relaxed text-foreground" : cn(look.label, "text-muted-foreground"),
        )}
      >
        {children}
      </div>
      {actions && <div className="flex flex-wrap justify-center gap-2">{actions}</div>}
    </div>
  );
}
