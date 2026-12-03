// One card per claim (and per other results.json entry): its target, the script's result line or "not measured
// yet", the figures the card picks out with their keys, any entries other scripts nest under it, the scripts
// that write it and the raw entry. Every word about the result is the script's own; the chip is worded from it.

import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import { look } from "../look";
import { Chip, Figure, MockChip, PathTag, Prose, ScriptLink, StatusChip } from "./bits";
import { figureText, plainFigures, type CardSpec, type FigureSpec, type SubSpec } from "./cards";
import { bullet, stripMock, type ClaimDoc, type Entry, type Slot } from "./results";

export function when(iso: string | null): string | null {
  if (!iso) return null;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return new Intl.DateTimeFormat("en-GB", { dateStyle: "medium", timeStyle: "short", timeZone: "Europe/London" }).format(d);
}

function Figures({ entry, specs }: { entry: Entry; specs: FigureSpec[] }) {
  const shown = specs.map((s) => ({ s, text: figureText(entry.raw, s) })).filter((f) => f.text !== null);
  if (shown.length === 0) return null;
  return (
    <div className="grid grid-cols-1 gap-x-5 gap-y-4 min-[420px]:grid-cols-2">
      {shown.map(({ s, text }) => (
        <Figure
          key={s.path}
          label={s.label}
          value={text}
          path={`${entry.path}.${s.path}${s.of ? ` / ${s.of}` : ""}`}
          className={s.kind === "text" ? "min-[420px]:col-span-2 [&>p:nth-child(2)]:text-sm [&>p:nth-child(2)]:font-normal [&>p:nth-child(2)]:whitespace-normal" : undefined}
        />
      ))}
    </div>
  );
}

function Scripts({ paths, entry, linked }: { paths: string[]; entry: Entry | null; linked: (p: string) => boolean }) {
  const own = entry?.script ?? null;
  const all = [...new Set([...(own ? [own] : []), ...paths])];
  if (all.length === 0) return null;
  return (
    <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
      <span>Written by</span>
      {all.map((p) => (
        <ScriptLink key={p} path={p} linked={linked(p)} />
      ))}
    </p>
  );
}

function Raw({ path, value }: { path: string; value: unknown }) {
  return (
    <details className="group text-xs">
      <summary className="inline-flex min-h-11 cursor-pointer items-center rounded-md text-muted-foreground select-none hover:text-foreground">
        Raw entry: <code className="ml-1 font-mono">{path}</code>
      </summary>
      <pre className="mt-1 max-h-72 overflow-auto rounded-xl border bg-(--media) p-3 font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-all">
        {JSON.stringify(value, null, 1)}
      </pre>
    </details>
  );
}

function ResultLine({ entry }: { entry: Entry }) {
  const words = entry.result ? stripMock(entry.result) : null;
  return (
    <div className="flex flex-col gap-1">
      <p className={cn(look.label, "text-muted-foreground")}>Result</p>
      <p className="text-[15px] leading-relaxed text-pretty first-letter:uppercase">{words ?? "Not measured yet"}</p>
      {entry.why && <p className="text-sm leading-relaxed text-muted-foreground first-letter:uppercase">{entry.why}</p>}
      <PathTag path={`${entry.path}.result${entry.why ? `, ${entry.path}.why` : ""}`} />
    </div>
  );
}

function Sub({ spec, slot, fileMock, linked }: { spec: SubSpec; slot: Slot<Entry> | undefined; fileMock: boolean; linked: (p: string) => boolean }) {
  return (
    <div className="flex flex-col gap-3 rounded-2xl border bg-(--media) p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <p className="ghost-swing-title text-[15px] leading-snug">{spec.title}</p>
        <div className="flex flex-wrap gap-1.5">
          <StatusChip status={slot?.state === "ok" ? slot.value.status : slot?.state === "invalid" ? "invalid" : "not-measured"} />
          {slot?.state === "ok" && slot.value.label && slot.value.label !== "MOCK" && <Chip>{slot.value.label}</Chip>}
          {(fileMock || (slot?.state === "ok" && slot.value.mock)) && <MockChip />}
        </div>
      </div>
      {slot?.state === "ok" ? (
        <>
          {slot.value.result && <ResultLine entry={slot.value} />}
          <Figures entry={slot.value} specs={spec.figures} />
          {slot.value.rule && (
            <p className="text-xs leading-relaxed text-muted-foreground">
              Rule: <Prose text={slot.value.rule} />
            </p>
          )}
          <Scripts paths={spec.scripts} entry={slot.value} linked={linked} />
          <Raw path={spec.key} value={slot.value.raw} />
        </>
      ) : slot?.state === "invalid" ? (
        <Invalid path={spec.key} reason={slot.reason} raw={slot.raw} />
      ) : (
        <>
          <p className="text-sm text-muted-foreground">
            Nothing in results.json yet (<code className="font-mono">{spec.key}</code>).
          </p>
          <Scripts paths={spec.scripts} entry={null} linked={linked} />
        </>
      )}
    </div>
  );
}

function Invalid({ path, reason, raw }: { path: string; reason: string; raw: unknown }) {
  return (
    <div role="alert" className="flex flex-col gap-2 rounded-xl border border-destructive/50 p-3 text-sm">
      <p>
        <code className="font-mono">{path}</code> is in results.json but not in the shape its script writes, so none of it is
        shown: {reason}.
      </p>
      <Raw path={path} value={raw} />
    </div>
  );
}

/** The claim's target (the entry's own, else CLAIMS.md's), or what a non-claim entry is. */
function TargetBlock({ spec, target, docTarget, claim }: { spec: CardSpec; target: string | null; docTarget: string | null; claim: string | null }) {
  const label = spec.about ? "What it is" : "Target";
  let body: ReactNode;
  if (spec.about) body = <p className="text-pretty first-letter:uppercase">{spec.about}</p>;
  else if (target)
    body = (
      <>
        <p className="text-pretty first-letter:uppercase">{target}</p>
        <PathTag path={`${spec.key}.target`} />
      </>
    );
  else if (docTarget)
    body = (
      <>
        <p className="text-pretty first-letter:uppercase">
          <Prose text={docTarget} />
        </p>
        <p className="text-[11px] text-muted-foreground">
          From <code className="font-mono">docs/showcase/CLAIMS.md</code>, set before any data existed.
        </p>
      </>
    );
  else if (claim)
    body = (
      <>
        <p className="text-pretty first-letter:uppercase">{claim}</p>
        <PathTag path={`${spec.key}.claim`} />
      </>
    );
  else return null;
  return (
    <div className="flex flex-col gap-1 text-sm leading-relaxed">
      <p className={cn(look.label, "text-muted-foreground")}>{label}</p>
      {body}
    </div>
  );
}

export function ClaimCard({
  spec,
  slot,
  subs,
  doc,
  fileMock,
  linked,
}: {
  spec: CardSpec;
  slot: Slot<Entry> | undefined;
  subs: Array<{ spec: SubSpec; slot: Slot<Entry> | undefined }>;
  doc: ClaimDoc | undefined;
  fileMock: boolean;
  linked: (p: string) => boolean;
}) {
  const entry = slot?.state === "ok" ? slot.value : null;
  const title = doc?.title ?? spec.title;
  const docTarget = bullet(doc, "Target");
  const docScript = bullet(doc, "Script");
  const target = entry?.target ?? null;
  const mock = fileMock || Boolean(entry?.mock);
  const headingId = `card-${spec.key.replaceAll(".", "-")}`;
  const figures = entry ? (spec.figures.length > 0 ? spec.figures : plainFigures(entry)) : [];

  return (
    <article aria-labelledby={headingId} className={cn(look.card, look.pad, "mb-4 flex min-w-0 break-inside-avoid flex-col gap-4")}>
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex min-w-0 flex-col gap-1">
          <p className={cn(look.label, "text-muted-foreground")}>{spec.tag}</p>
          <h3 id={headingId} className={cn(look.title, "text-balance")}>
            {title}
          </h3>
        </div>
        <div className="flex flex-wrap gap-1.5">
          <StatusChip status={slot?.state === "invalid" ? "invalid" : (entry?.status ?? "not-measured")} />
          {entry?.label && entry.label !== "MOCK" && <Chip>{entry.label}</Chip>}
          {mock && <MockChip />}
        </div>
      </header>

      <TargetBlock spec={spec} target={target} docTarget={docTarget?.text ?? null} claim={entry?.claim ?? null} />

      {slot?.state === "invalid" ? (
        <Invalid path={spec.key} reason={slot.reason} raw={slot.raw} />
      ) : entry ? (
        <>
          <ResultLine entry={entry} />
          <Figures entry={entry} specs={figures} />
          {entry.rule && (
            <p className="text-xs leading-relaxed text-muted-foreground">
              Rule: <Prose text={entry.rule} />
            </p>
          )}
        </>
      ) : (
        <div className="flex flex-col gap-1 rounded-2xl border border-dashed px-4 py-3">
          <p className="text-[15px]">Not measured yet</p>
          <p className="text-sm leading-relaxed text-muted-foreground">
            No script has written <code className="font-mono">{spec.key}</code> to results.json yet.
            {docScript && (
              <>
                {" "}
                CLAIMS.md: <Prose text={docScript.text} />
              </>
            )}
          </p>
        </div>
      )}

      {subs.map((s) => (
        <Sub key={s.spec.key} spec={s.spec} slot={s.slot} fileMock={fileMock} linked={linked} />
      ))}

      {(entry || spec.scripts.length > 0) && (
        <footer className="mt-auto flex flex-col gap-1 border-t pt-3">
          <Scripts paths={spec.scripts} entry={entry} linked={linked} />
          {entry?.scoredAt && <p className="text-xs text-muted-foreground">Scored {when(entry.scoredAt)} (London)</p>}
          {entry && <Raw path={spec.key} value={entry.raw} />}
        </footer>
      )}
    </article>
  );
}
