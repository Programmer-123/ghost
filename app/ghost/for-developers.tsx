// Setup detail for the team, not for viewers (a shell command, an environment variable, a file name): folded away
// under "For developers", word for word, so the plain sentence above it is all a viewer reads. No state, so client
// panels and server pages can both use it.

import type { ReactNode } from "react";
import { Summary } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";

export function ForDevelopers({ className, children }: { className?: string; children: ReactNode }) {
  return (
    <details className={cn("w-full pl-4", className)}>
      <Summary>For developers</Summary>
      <div className="flex flex-col gap-2 pb-1 text-xs leading-relaxed text-pretty break-words text-muted-foreground">{children}</div>
    </details>
  );
}

/** A shell command inside `ForDevelopers`: mono, and free to break anywhere so it never pushes the page wider. */
export function DevCommand({ children }: { children: ReactNode }) {
  return <code className="w-fit max-w-full border px-3 py-2 font-mono text-xs break-all text-foreground">{children}</code>;
}
