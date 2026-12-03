// Small pieces the evidence page repeats: the status chip, the results.json path under a number, the link
// to the script that wrote it, and inline `code` from CLAIMS.md. Server components; no state.

import type { ReactNode } from "react";
import { Check, CircleAlert, CircleDashed, FileCode2, Hourglass, X } from "lucide-react";
import { cn } from "@/lib/utils";
import { look } from "../look";
import type { Status } from "./results";

export const REPO_BLOB = "https://github.com/Programmer-123/ghost/blob/main/";

/** "invalid": the entry is there but not in its writer's shape, so the page can't say anything about it. */
const STATUS: Record<Status | "invalid", { text: string; icon: typeof Check; className: string }> = {
  "not-measured": { text: "Not measured yet", icon: Hourglass, className: "border-dashed text-muted-foreground" },
  met: { text: "Met", icon: Check, className: "border-primary/60 text-primary" },
  missed: { text: "Missed", icon: X, className: "border-destructive/60 text-destructive" },
  result: { text: "Result in", icon: CircleDashed, className: "text-foreground" },
  invalid: { text: "Can't be read", icon: CircleAlert, className: "border-dashed border-destructive/60 text-destructive" },
};

export function StatusChip({ status, className }: { status: Status | "invalid"; className?: string }) {
  const s = STATUS[status];
  const Icon = s.icon;
  return (
    <span className={cn(look.chip, "inline-flex shrink-0 items-center gap-1 border", s.className, className)}>
      <Icon aria-hidden className="size-3.5" />
      {s.text}
    </span>
  );
}

export function Chip({ children, dashed, className }: { children: ReactNode; dashed?: boolean; className?: string }) {
  return (
    <span className={cn(look.chip, "inline-flex shrink-0 items-center border", dashed && "border-dashed text-muted-foreground", className)}>
      {children}
    </span>
  );
}

export function MockChip() {
  return <Chip dashed>MOCK</Chip>;
}

/** Where a number lives in results.json, under the number. */
export function PathTag({ path, className }: { path: string; className?: string }) {
  return <code className={cn("block font-mono text-[11px] leading-4 break-all text-muted-foreground", className)}>{path}</code>;
}

/** A repo path as a link to the file on GitHub when it is in this checkout, else as plain code. */
export function ScriptLink({ path, linked }: { path: string; linked: boolean }) {
  const code = <code className="font-mono text-[12px]">{path}</code>;
  if (!linked) return code;
  return (
    <a
      href={`${REPO_BLOB}${path}`}
      className="inline-flex items-center gap-1 rounded-sm underline decoration-muted-foreground/60 underline-offset-4 hover:text-primary hover:decoration-primary"
    >
      <FileCode2 aria-hidden className="size-3.5 shrink-0" />
      {code}
    </a>
  );
}

/** Text from CLAIMS.md or a script's own words, with `backtick` spans shown as code. */
export function Prose({ text }: { text: string }) {
  const parts = text.split(/(`[^`]+`)/g);
  return (
    <>
      {parts.map((p, i) =>
        p.startsWith("`") && p.endsWith("`") && p.length > 2 ? (
          <code key={i} className="rounded bg-(--media) px-1 py-px font-mono text-[0.9em]">
            {p.slice(1, -1)}
          </code>
        ) : (
          p
        ),
      )}
    </>
  );
}

/** A labelled figure: the value big, what it is, and where it lives in results.json. */
export function Figure({
  label,
  value,
  path,
  detail,
  className,
}: {
  label: string;
  value: ReactNode;
  path: string;
  detail?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("flex min-w-0 flex-col gap-1", className)}>
      <p className="text-xs leading-4 text-muted-foreground">{label}</p>
      <p className="text-lg leading-6 font-semibold tabular-nums [overflow-wrap:anywhere]">{value}</p>
      {detail && <p className="text-xs leading-relaxed text-muted-foreground">{detail}</p>}
      <PathTag path={path} />
    </div>
  );
}

/** A number the page shows exactly as the file holds it. */
export function written(value: number): string {
  return String(value);
}
