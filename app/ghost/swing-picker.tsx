// Step 1 of the demo: pick a swing. The demo swing comes first with a big Start button.
// Saved samples always work; live swings appear when Dev's Python service is running
// (reached through the same-origin /api proxy).

import { ArrowRight, Play, RotateCcw } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { DevCommand, ForDevelopers } from "./for-developers";
import { look } from "./look";
import type { ApiState, SwingEntry } from "./sources";
import { StateCard } from "./state-card";

export type CatalogueState =
  | { status: "loading" }
  | { status: "error"; message: string; onRetry: () => void }
  | { status: "ready" };

export function SwingPicker({
  catalogue,
  entries,
  api,
  selectedKey,
  onPick,
  onRetryApi,
}: {
  catalogue: CatalogueState;
  entries: SwingEntry[];
  api: ApiState;
  selectedKey: string | null;
  onPick: (key: string) => void;
  onRetryApi: () => void;
}) {
  const demo = entries.find((e) => e.isDefault);
  return (
    <div className="flex flex-col gap-5">
      {demo && (
        <div>
          <Button
            size="lg"
            className="min-h-[52px] w-full px-[26px] text-[11.5px] tracking-[0.22em] sm:w-auto"
            onClick={() => onPick(demo.key)}
          >
            <Play data-icon="inline-start" />
            Start with the demo swing
          </Button>
        </div>
      )}
      {catalogue.status === "loading" && (
        <StateCard tone="loading" role="status">
          Loading swings…
        </StateCard>
      )}
      {catalogue.status === "error" && (
        <StateCard
          tone="error"
          role="alert"
          actions={
            <Button variant="outline" onClick={catalogue.onRetry}>
              <RotateCcw data-icon="inline-start" />
              Try again
            </Button>
          }
        >
          <p>The saved swings couldn&apos;t load: {catalogue.message}</p>
        </StateCard>
      )}
      {catalogue.status === "ready" && entries.length === 0 && <StateCard tone="empty">No swings yet.</StateCard>}
      {entries.length > 0 && (
        <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {entries.map((entry) => {
            const picked = entry.key === selectedKey;
            return (
              <li key={entry.key} className="flex">
                <button
                  type="button"
                  onClick={() => onPick(entry.key)}
                  aria-current={picked ? "true" : undefined}
                  className={cn(
                    "group flex w-full flex-col gap-4 border p-5 text-left transition-colors hover:border-(--line-strong) sm:p-6",
                    picked && "border-foreground hover:border-foreground",
                  )}
                >
                  <span className="flex items-start justify-between gap-3">
                    <span className="flex flex-wrap gap-x-3 gap-y-1">
                      <Tag tone={entry.origin === "api" ? "plain" : "soft"}>{entry.origin === "api" ? "Live" : "Saved sample"}</Tag>
                      {entry.isDefault && <Tag tone="plain">Demo swing</Tag>}
                    </span>
                    <ArrowRight
                      aria-hidden
                      className="size-4 shrink-0 text-muted-foreground transition-colors group-hover:text-foreground"
                    />
                  </span>
                  <span className="flex flex-col gap-2">
                    <span className={cn(look.title, "text-balance")}>{entry.label}</span>
                    <span className="text-[13px] leading-relaxed text-pretty text-muted-foreground">
                      {entry.origin === "api"
                        ? "The coach measures it live; ghosts are computed on request"
                        : "Coach's call and ghosts saved ahead of time"}
                    </span>
                  </span>
                  <span className={cn(look.value, "mt-auto border-t pt-3 text-[11.5px] break-all whitespace-normal text-muted-foreground")}>
                    {entry.id}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
      <ApiStatus api={api} onRetry={onRetryApi} />
    </div>
  );
}

function ApiStatus({ api, onRetry }: { api: ApiState; onRetry: () => void }) {
  const retry = (
    <Button variant="outline" size="sm" onClick={onRetry} disabled={api.status === "checking"}>
      <RotateCcw data-icon="inline-start" />
      Check again
    </Button>
  );
  const dot = (
    <span
      aria-hidden
      className={cn(
        "mt-[7px] size-1.5 shrink-0 rounded-full",
        api.status === "online" ? "bg-foreground" : "bg-muted-foreground",
        api.status === "checking" && "motion-safe:animate-pulse",
      )}
    />
  );
  return (
    <div className="flex flex-col gap-3 border-t pt-4 text-[13px] leading-relaxed text-muted-foreground">
      <p className={cn(look.label, "text-foreground")}>Live swings</p>
      {api.status === "checking" && (
        <p role="status" className="flex gap-2.5">
          {dot}
          <span>Looking for live swings…</span>
        </p>
      )}
      {api.status === "offline" && (
        <>
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between sm:gap-6">
            <p role="status" className="flex gap-2.5">
              {dot}
              <span>The live Python service isn&apos;t running, so these are the saved samples.</span>
            </p>
            <div className="shrink-0">{retry}</div>
          </div>
          {/* The shell command is for the team, not judges: folded away, word for word. */}
          <ForDevelopers>
            <p>To add live swings, run this from the repo folder:</p>
            <DevCommand>python -m uvicorn pipeline.server:app --app-dir services --port 8000</DevCommand>
          </ForDevelopers>
        </>
      )}
      {api.status === "online" && (
        <>
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between sm:gap-6">
            <p role="status" className="flex gap-2.5">
              {dot}
              <span>
                {api.swings.length === 0
                  ? "No uploaded swings yet."
                  : `${api.swings.length} live ${api.swings.length === 1 ? "swing" : "swings"} from the Python service.`}
              </span>
            </p>
            <div className="shrink-0">{retry}</div>
          </div>
          {api.swings.length === 0 && (
            // How to list swings here is for the team, not judges: folded away, word for word.
            <ForDevelopers>
              <p>
                The live service is running but has no processed swings. Point{" "}
                <code className="font-mono break-all text-foreground">GHOST_SWINGS_DIR</code> at a processed session (
                <span className="font-mono break-all">services/pipeline/README.md</span>).
              </p>
            </ForDevelopers>
          )}
        </>
      )}
    </div>
  );
}
