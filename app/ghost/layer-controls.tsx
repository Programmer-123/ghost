"use client";

// The reference layers' switches under the 3D view (live swings only): REFERENCE, another player's
// swing at your size (a thin violet line), and PRO SHAPE, the pros' pose at each phase mark (dashed,
// shape only). Also the remembered "Compare me with" setting and PRO SHAPE's sources. A layer the
// service has none of for this swing gets a line saying why, in the service's words.

import { ExternalLink, LoaderCircle } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { REFERENCE_COLOUR } from "./colours";
import { look } from "./look";
import { COMPARE_WITH, COMPARE_WITH_WORDS, type CompareWith, type ProShapeLayer } from "./reference";

/** Where a layer stands for the swing on screen. */
export type LayerStatus = { kind: "loading" } | { kind: "ready" } | { kind: "none"; reason: string };

const TOGGLE = "aria-pressed:border-primary aria-pressed:bg-accent aria-pressed:text-primary";

export function LayerControls({
  reference,
  proShape,
  proLayer,
  showReference,
  showProShape,
  onReference,
  onProShape,
  compareWith,
  onCompareWith,
}: {
  reference: LayerStatus;
  proShape: LayerStatus;
  /** PRO SHAPE's answer, when there is one: its sources go underneath. */
  proLayer: ProShapeLayer | null;
  showReference: boolean;
  showProShape: boolean;
  onReference: (on: boolean) => void;
  onProShape: (on: boolean) => void;
  compareWith: CompareWith;
  onCompareWith: (group: CompareWith) => void;
}) {
  const offered = reference.kind !== "none" || proShape.kind !== "none";
  const missing = [
    reference.kind === "none" ? reference.reason : null,
    proShape.kind === "none" ? proShape.reason : null,
  ].filter((reason): reason is string => reason !== null);

  return (
    <div className="flex flex-col gap-2 border-t pt-3">
      {offered && (
        <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center sm:gap-3">
          <p className={cn(look.label, "text-muted-foreground")}>Reference layers</p>
          <div className={look.phoneRow}>
            {reference.kind !== "none" && (
              <LayerToggle
                label="Reference"
                loading={reference.kind === "loading"}
                pressed={showReference}
                onPress={() => onReference(!showReference)}
              />
            )}
            {proShape.kind !== "none" && (
              <LayerToggle
                label="Pro shape"
                dashed
                loading={proShape.kind === "loading"}
                pressed={showProShape}
                onPress={() => onProShape(!showProShape)}
              />
            )}
          </div>
          {proShape.kind !== "none" && (
            <label className="flex items-center gap-2 text-sm text-muted-foreground">
              Compare me with
              <select
                value={compareWith}
                onChange={(event) => onCompareWith(event.target.value as CompareWith)}
                className="h-9 rounded-full border bg-background px-3 text-sm text-foreground focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
              >
                {COMPARE_WITH.map((group) => (
                  <option key={group} value={group}>
                    {COMPARE_WITH_WORDS[group]}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>
      )}
      {missing.map((reason) => (
        <p key={reason} className="text-xs text-pretty text-muted-foreground">
          {reason}
        </p>
      ))}
      {showProShape && proShape.kind === "ready" && proLayer && proLayer.sources.length > 0 && <ProSources layer={proLayer} />}
    </div>
  );
}

function LayerToggle({
  label,
  dashed = false,
  loading,
  pressed,
  onPress,
}: {
  label: string;
  dashed?: boolean;
  loading: boolean;
  pressed: boolean;
  onPress: () => void;
}) {
  return (
    <Button
      variant="outline"
      className={cn(look.pill, look.phoneRowItem, TOGGLE)}
      aria-pressed={pressed}
      disabled={loading}
      onClick={onPress}
    >
      {loading ? (
        <LoaderCircle data-icon="inline-start" aria-hidden className="motion-safe:animate-spin" />
      ) : (
        <span
          aria-hidden
          data-icon="inline-start"
          className={dashed ? "w-4 border-t-2 border-dashed" : "h-0.5 w-4 rounded-full"}
          style={dashed ? { borderColor: REFERENCE_COLOUR } : { backgroundColor: REFERENCE_COLOUR }}
        />
      )}
      {label}
    </Button>
  );
}

/** The clips PRO SHAPE's template was made from, each linked to where it was published. */
function ProSources({ layer }: { layer: ProShapeLayer }) {
  const n = layer.sources.length;
  return (
    <details className="text-xs text-muted-foreground">
      <summary className="w-fit cursor-pointer rounded hover:text-foreground focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">
        PRO SHAPE sources: {n} {n === 1 ? "clip" : "clips"} (shape only: no speed, timing or ball flight comes from them)
      </summary>
      <ul className="mt-2 grid gap-x-6 gap-y-1 sm:grid-cols-2">
        {layer.sources.map((source, i) => {
          const about = [source.player, source.channel, source.credit].filter((part): part is string => part !== null);
          const title = source.title ?? `Clip ${i + 1}`;
          return (
            <li key={`${source.url ?? title}-${i}`} className="min-w-0 truncate">
              {source.url ? (
                <a
                  href={source.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 text-foreground underline-offset-2 hover:underline"
                >
                  {title}
                  <ExternalLink aria-hidden className="size-3 shrink-0" />
                  <span className="sr-only">(opens in a new tab)</span>
                </a>
              ) : (
                <span className="text-foreground">{title}</span>
              )}
              {about.length > 0 && <span> · {about.join(" · ")}</span>}
            </li>
          );
        })}
      </ul>
    </details>
  );
}
