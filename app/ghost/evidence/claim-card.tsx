// One card per claim (and per other results.json entry): its target, the script's result line or "not measured
// yet", the figures the card picks out as read-out rows with their keys, any entries other scripts nest under it,
// the scripts that write it and the raw entry. Every word about the result is the script's own; the status tag is
// worded from it. Long wording (the full target, the rule, how it will be measured) sits behind a disclosure.

import type { ReactNode } from "react";
import { HonestyTag, Rows } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { look } from "../look";
import { Chip, Disclosure, Figure, NotYet, PathTag, Prose, Raw, StatusChip, WrittenBy } from "./bits";
import { figureText, plainFigures, type CardSpec, type FigureSpec, type SubSpec } from "./cards";
import { bullet, stripMock, type ClaimDoc, type Entry, type Slot } from "./results";

export function when(iso: string | null): string | null {
  if (!iso) return null;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return new Intl.DateTimeFormat("en-GB", { dateStyle: "medium", timeStyle: "short", timeZone: "Europe/London" }).format(d);
}

/** Text this long or shorter is shown whole; longer, its first sentence shows and the whole of it is one click away. */
const SHORT = 170;

/** The first sentence of a target, for the line that says what is checked; null when the text is short enough to show whole. */
function firstSentence(text: string): string | null {
  if (text.length <= SHORT) return null;
  const m = /^(.+?\.)\s+(?=[A-Z(“"])/.exec(text);
  return m && m[1].length < text.length ? m[1] : null;
}

function Figures({ entry, specs }: { entry: Entry; specs: FigureSpec[] }) {
  const shown = specs.map((s) => ({ s, text: figureText(entry.raw, s) })).filter((f) => f.text !== null);
  if (shown.length === 0) return null;
  return (
    <Rows>
      {shown.map(({ s, text }) => (
        <Figure key={s.path} label={s.label} value={text} path={`${entry.path}.${s.path}${s.of ? ` / ${s.of}` : ""}`} wide={s.kind === "text"} />
      ))}
    </Rows>
  );
}

function Scripts({ paths, entry, linked }: { paths: string[]; entry: Entry | null; linked: (p: string) => boolean }) {
  const own = entry?.script ?? null;
  const all = [...new Set([...(own ? [own] : []), ...paths])];
  return <WrittenBy paths={all} linked={linked} />;
}

function ResultLine({ entry }: { entry: Entry }) {
  const words = entry.result ? stripMock(entry.result) : null;
  return (
    <div className="flex flex-col gap-1.5">
      <p className={cn(look.label, "text-muted-foreground")}>Result</p>
      <p className="text-[17px] leading-snug text-pretty text-foreground first-letter:uppercase">{words ?? "Not measured yet"}</p>
      {entry.why && <p className="text-sm leading-relaxed text-pretty text-muted-foreground first-letter:uppercase">{entry.why}</p>}
      <PathTag path={`${entry.path}.result${entry.why ? `, ${entry.path}.why` : ""}`} />
    </div>
  );
}

function RuleOf({ rule }: { rule: string }) {
  return (
    <Disclosure summary="The rule">
      <p className="text-pretty">
        Rule: <Prose text={rule} />
      </p>
    </Disclosure>
  );
}

function Sub({ spec, slot, fileMock, linked }: { spec: SubSpec; slot: Slot<Entry> | undefined; fileMock: boolean; linked: (p: string) => boolean }) {
  return (
    <div className="flex flex-col gap-3 border-l border-(--line-strong) pl-4 sm:pl-5">
      <div className="flex flex-col gap-1.5">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <StatusChip status={slot?.state === "ok" ? slot.value.status : slot?.state === "invalid" ? "invalid" : "not-measured"} />
          {slot?.state === "ok" && slot.value.label && slot.value.label !== "MOCK" && <Chip>{slot.value.label}</Chip>}
          {(fileMock || (slot?.state === "ok" && slot.value.mock)) && <HonestyTag label="MOCK" />}
        </div>
        <p className="ghost-swing-title text-[17px] leading-snug text-balance">{spec.title}</p>
      </div>
      {slot?.state === "ok" ? (
        <>
          {slot.value.result && <ResultLine entry={slot.value} />}
          <Figures entry={slot.value} specs={spec.figures} />
          {slot.value.rule && <RuleOf rule={slot.value.rule} />}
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
    <div role="alert" className="flex flex-col gap-2 border border-destructive/50 p-4 text-sm leading-relaxed">
      <p>
        <code className="font-mono">{path}</code> is in results.json but not in the shape its script writes, so none of it is
        shown: {reason}.
      </p>
      <Raw path={path} value={raw} />
    </div>
  );
}

/** The claim's target (the entry's own, else CLAIMS.md's), or what a non-claim entry is: the line that says what is checked. */
function TargetBlock({ spec, target, docTarget, claim }: { spec: CardSpec; target: string | null; docTarget: string | null; claim: string | null }) {
  const label = spec.about ? "What it is" : "Target";
  const text = spec.about ?? target ?? docTarget ?? claim;
  if (text === null) return null;
  const prose = !spec.about && !target && docTarget !== null;
  const words = (t: string): ReactNode => (prose ? <Prose text={t} /> : t);
  const first = spec.about ? null : firstSentence(text);
  let source: ReactNode = null;
  if (spec.about) source = null;
  else if (target) source = <PathTag path={`${spec.key}.target`} />;
  else if (docTarget)
    source = (
      <p className="text-[11px] text-muted-foreground">
        From <code className="font-mono">docs/showcase/CLAIMS.md</code>, set before any data existed.
      </p>
    );
  else source = <PathTag path={`${spec.key}.claim`} />;
  return (
    <div className="flex flex-col gap-1.5">
      <p className={cn(look.label, "text-muted-foreground")}>{label}</p>
      <p className="text-[15px] leading-relaxed text-pretty text-foreground first-letter:uppercase">{words(first ?? text)}</p>
      {first && (
        <Disclosure summary={`${label} in full`}>
          <p className="text-pretty first-letter:uppercase">{words(text)}</p>
        </Disclosure>
      )}
      {source}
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
    <article aria-labelledby={headingId} className="mb-12 flex min-w-0 break-inside-avoid flex-col gap-5 border-t pt-5">
      <header className="flex flex-col gap-2">
        <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
          <p className={cn(look.label, "text-foreground")}>{spec.tag}</p>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <StatusChip status={slot?.state === "invalid" ? "invalid" : (entry?.status ?? "not-measured")} />
            {entry?.label && entry.label !== "MOCK" && <Chip>{entry.label}</Chip>}
            {mock && <HonestyTag label="MOCK" />}
          </div>
        </div>
        <h3 id={headingId} className="ghost-swing-display text-[26px] leading-[1.1] text-balance sm:text-[30px]">
          {title}
        </h3>
      </header>

      <TargetBlock spec={spec} target={target} docTarget={docTarget?.text ?? null} claim={entry?.claim ?? null} />

      {slot?.state === "invalid" ? (
        <Invalid path={spec.key} reason={slot.reason} raw={slot.raw} />
      ) : entry ? (
        <>
          <ResultLine entry={entry} />
          <Figures entry={entry} specs={figures} />
          {entry.rule && <RuleOf rule={entry.rule} />}
        </>
      ) : (
        <div className="flex flex-col gap-2">
          <NotYet className="text-[26px] sm:text-[30px]" />
          <p className="text-sm leading-relaxed text-muted-foreground">
            No script has written <code className="font-mono text-(--soft)">{spec.key}</code> to results.json yet.
          </p>
          {docScript && (
            <Disclosure summary="How it will be measured">
              <p className="text-pretty">
                CLAIMS.md: <Prose text={docScript.text} />
              </p>
            </Disclosure>
          )}
        </div>
      )}

      {subs.map((s) => (
        <Sub key={s.spec.key} spec={s.spec} slot={s.slot} fileMock={fileMock} linked={linked} />
      ))}

      {(entry || spec.scripts.length > 0) && (
        <footer className="mt-auto flex flex-col gap-2 border-t pt-3">
          <Scripts paths={spec.scripts} entry={entry} linked={linked} />
          {entry?.scoredAt && <p className="font-mono text-[11px] tracking-[0.04em] text-muted-foreground">Scored {when(entry.scoredAt)} (London)</p>}
          {entry && <Raw path={spec.key} value={entry.raw} className="border-t-0" />}
        </footer>
      )}
    </article>
  );
}
