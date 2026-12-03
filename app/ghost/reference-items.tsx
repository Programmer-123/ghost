"use client";

// Watch-both pieces shared by the coach's transcript and the watch-both panel: the contact sheet the
// code made (your hit on top in orange, a reference hit below in violet) and each difference Claude
// named, with the code's verdict. A NOT SUPPORTED one is struck through ("looked different,
// measurement says no"); a CANNOT MEASURE one says it couldn't be measured, and why. Every number is
// the tool's, with the tool's label.

import { useState } from "react";
import { CircleCheck, CircleHelp, CircleSlash } from "lucide-react";
import { cn } from "@/lib/utils";
import { formatQuantity, sheetSrc, words, type ContactSheet, type Difference, type Quantity, type Verdict } from "./agent-events";
import { LabelTag, Value } from "./agent-values";
import { REFERENCE_COLOUR, YOU_COLOUR } from "./colours";
import { look } from "./look";

/** The service's words for each verdict (coach/reference_tools.py ON_SCREEN), for events without them. */
const ON_SCREEN: Record<Verdict, string> = {
  SUPPORTED: "measured",
  "NOT SUPPORTED": "looked different, measurement says no",
  "CANNOT MEASURE": "looked different, can't be measured",
};

export function SheetCard({ sheet }: { sheet: ContactSheet }) {
  const src = sheetSrc(sheet);
  // The src whose picture failed to load: a recorded look's sheet stays on the computer that made it.
  const [failed, setFailed] = useState<string | null>(null);
  const you = sheet.you?.hit_id ?? "?";
  const ref = sheet.reference?.hit_id ?? "?";
  return (
    <figure className="flex flex-col gap-2">
      {src && failed !== src ? (
        // eslint-disable-next-line @next/next/no-img-element -- a PNG the local service makes on demand, sized by the code that drew it
        <img
          src={src}
          alt={`Contact sheet: your hit ${you} at five phases on the top row, reference hit ${ref} on the bottom row.`}
          className="w-full border bg-(--media)"
          onError={() => setFailed(src)}
        />
      ) : (
        <p className="border border-dashed px-4 py-8 text-center text-xs leading-relaxed text-pretty text-muted-foreground">
          The contact sheet&apos;s picture is kept on the computer that made it, and its service isn&apos;t answering here, so
          the picture isn&apos;t shown.
        </p>
      )}
      <figcaption className="flex flex-wrap items-baseline gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span>
          <span className={look.label} style={{ color: YOU_COLOUR }}>
            Top
          </span>{" "}
          your hit <span className={look.value}>{you}</span>
        </span>
        <span>
          <span className={look.label} style={{ color: REFERENCE_COLOUR }}>
            Bottom
          </span>{" "}
          reference hit <span className={look.value}>{ref}</span>
          {sheet.reference?.player_id ? ` (${sheet.reference.player_id})` : ""}
          {sheet.reference?.mirrored ? ", mirrored: they hit left-handed" : ""}
        </span>
        {sheet.label === "MOCK" && <LabelTag label="MOCK" />}
      </figcaption>
    </figure>
  );
}

function rangeText(q: Quantity | null | undefined): string | null {
  if (!q?.range || q.range.length !== 2) return null;
  const [lo, hi] = q.range.map((v) => formatQuantity({ ...q, value: v, unc: undefined }));
  return `80% range ${lo} to ${hi}`;
}

function Numbers({ difference: d }: { difference: Difference }) {
  if (d.verdict === "CANNOT MEASURE") return null;
  if (d.against === "pro") {
    if (!d.you?.median && !d.pros) return null;
    return (
      <dl className="mt-3 grid grid-cols-[auto_1fr] items-baseline gap-x-4 gap-y-1.5 border-t pt-3 text-[13px]">
        <dt className={cn(look.label, "text-[9.5px]")} style={{ color: YOU_COLOUR }}>You</dt>
        <dd className="flex flex-wrap items-center gap-x-2">
          <Value value={d.you?.median ?? null} />
          <span className="text-xs text-muted-foreground tabular-nums">{rangeText(d.you?.median)}</span>
        </dd>
        <dt className={cn(look.label, "text-[9.5px]")} style={{ color: REFERENCE_COLOUR }}>Pros</dt>
        <dd className="flex flex-wrap items-center gap-x-1.5 text-xs text-muted-foreground">
          {d.pros?.p10 && d.pros.p90 ? (
            <>
              10-90% range <Value value={d.pros.p10} /> to <Value value={d.pros.p90} />
            </>
          ) : (
            "not given"
          )}
        </dd>
      </dl>
    );
  }
  if (!d.you?.median && !d.reference?.median && !d.difference) return null;
  return (
    <dl className="mt-3 grid grid-cols-[auto_1fr] items-baseline gap-x-4 gap-y-1.5 border-t pt-3 text-[13px]">
      <dt className={cn(look.label, "text-[9.5px]")} style={{ color: YOU_COLOUR }}>You</dt>
      <dd className="flex flex-wrap items-center gap-x-2">
        <Value value={d.you?.median ?? null} />
        {typeof d.you?.hits === "number" && <span className="text-xs text-muted-foreground">median of {d.you.hits} hits</span>}
      </dd>
      <dt className={cn(look.label, "text-[9.5px]")} style={{ color: REFERENCE_COLOUR }}>
        Reference
      </dt>
      <dd className="flex flex-wrap items-center gap-x-2">
        <Value value={d.reference?.median ?? null} />
        {typeof d.reference?.hits === "number" && (
          <span className="text-xs text-muted-foreground">median of {d.reference.hits} clean hits</span>
        )}
      </dd>
      <dt className={cn(look.label, "text-[9.5px] text-muted-foreground")}>Difference</dt>
      <dd className="flex flex-wrap items-center gap-x-2">
        <Value value={d.difference ?? null} />
        <span className="text-xs text-muted-foreground tabular-nums">{rangeText(d.difference)}</span>
      </dd>
    </dl>
  );
}

/** One difference with its verdict. */
export function DifferenceRow({ difference: d }: { difference: Difference }) {
  const supported = d.verdict === "SUPPORTED";
  const struck = d.verdict === "NOT SUPPORTED";
  const cannot = d.verdict === "CANNOT MEASURE";
  const Icon = supported ? CircleCheck : cannot ? CircleHelp : CircleSlash;
  const what = `${words(d.feature) || "a difference"}${d.phase ? ` at ${d.phase}` : ""}`;
  const how = d.reads_as ?? words(d.direction);
  return (
    <li className={cn("border px-4 py-3.5 text-sm", cannot && "border-dashed")}>
      <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
        <Icon aria-hidden className={cn("size-4 shrink-0", supported ? "text-foreground" : "text-muted-foreground")} />
        <span className={cn(supported ? "text-foreground" : "text-(--soft)", struck && "text-muted-foreground line-through")}>{what}</span>
        <span className={cn("ghost-tag", supported ? "is-plain" : "text-muted-foreground")}>{d.verdict}</span>
        {d.against === "pro" && <span className="ghost-tag is-reference">vs PRO SHAPE · SHAPE ONLY</span>}
      </div>
      {how && <p className={cn("mt-1 text-[13px] text-pretty", struck && "text-muted-foreground line-through")}>{how}</p>}
      <p className="mt-0.5 text-xs text-pretty text-muted-foreground">
        {d.on_screen ?? ON_SCREEN[d.verdict]}
        {d.why ? `: ${d.why}` : ""}
      </p>
      {d.group_note && <p className="mt-0.5 text-xs text-pretty text-muted-foreground">{d.group_note}</p>}
      {d.trust_note && <p className="mt-0.5 text-xs text-pretty text-muted-foreground">{d.trust_note}</p>}
      <Numbers difference={d} />
    </li>
  );
}
