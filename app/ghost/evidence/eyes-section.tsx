// Eyes against instruments, directly under C1: the same fault trials scored twice. The instruments are the coach,
// which works from numbers the code measured (C1's own count). The eyes are Claude shown only the contact sheets.
// Before the trials it says "not measured yet" with the rule; after them, the two counts side by side against the
// same bar, the paired table with its McNemar p, and the script's own reading. Every number is
// eyes_vs_instruments' in results.json, shown as written, with its key underneath (data shape: eyes.ts).

import type { ReactNode } from "react";
import { Check, Eye, Ruler, X } from "lucide-react";
import { cn } from "@/lib/utils";
import { LabelTag } from "../agent-values";
import { look } from "../look";
import { Chip, MockChip, PathTag, Prose, ScriptLink, StatusChip } from "./bits";
import { when } from "./claim-card";
import { agreesWithC1, EYES_KEY, parseEyes, type Eyes, type EyesTrial } from "./eyes";
import { bullet, chanceWords, CONDITION_WORDS, percent, pWords, shortHash, stripMock, type C1, type ClaimDoc, type Count, type Entry, type Slot } from "./results";

type Linked = (p: string) => boolean;

const RULE_FILES = ["scripts/vision_eval.py", "services/coach/eyes_score.py", "services/coach/trial_score.py", "docs/showcase/TRIAL_RULES.md"];

export function EyesSection({
  slot,
  c1,
  doc,
  mock,
  linked,
}: {
  slot: Slot<Entry> | undefined;
  c1: Slot<C1>;
  doc: ClaimDoc | undefined;
  mock: boolean;
  linked: Linked;
}) {
  const parsed = parseEyes(slot);
  const eyes = parsed.state === "ok" ? parsed.value : null;
  const isMock = mock || (eyes?.entry.mock ?? false);
  const check = eyes ? agreesWithC1(eyes, c1) : null;
  return (
    <section aria-labelledby="eyes-heading" className="flex flex-col gap-4">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div className="flex flex-col gap-1">
          <p className={cn(look.label, "text-muted-foreground")}>Beside C1 · a control, never instead of it</p>
          <h2 id="eyes-heading" className="ghost-swing-display text-[24px] leading-tight tracking-[-0.4px] sm:text-[28px]">
            Eyes against instruments
          </h2>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <StatusChip status={parsed.state === "invalid" ? "invalid" : (eyes?.entry.status ?? "not-measured")} />
          {isMock && <MockChip />}
        </div>
      </header>
      <p className="max-w-3xl text-sm leading-relaxed text-pretty text-muted-foreground">
        Ghost&apos;s rule is that code measures and Claude decides. This checks whether the measuring was needed. The same fault
        trials are scored twice by the same map: once for the coach, which works from numbers the code measured, and once
        for Claude shown only pictures of the swings. If the eyes alone do as well, this page says so.
      </p>

      {check && !check.agrees && (
        <p role="note" className="rounded-2xl border border-dashed border-destructive/50 px-4 py-3 text-sm leading-relaxed">
          <span className="font-semibold">Check this against C1.</span> The instruments&apos; count here should be C1&apos;s own, and it isn&apos;t:{" "}
          {check.why}. Run <code className="font-mono">scripts/trial_report.py</code>, then{" "}
          <code className="font-mono">scripts/vision_eval.py</code>, so both are written from the same trial log.
        </p>
      )}

      {parsed.state === "invalid" ? (
        <div role="alert" className={cn(look.card, look.pad, "flex flex-col gap-2 border-destructive/50 text-sm")}>
          <p>
            <code className="font-mono">{EYES_KEY}</code> is in results.json but not in the shape{" "}
            <code className="font-mono">scripts/vision_eval.py</code> writes, so none of it is shown: {parsed.reason}.
          </p>
          <Raw value={parsed.raw} />
        </div>
      ) : eyes === null ? (
        <NotMeasured c1={c1} doc={doc} />
      ) : (
        <Scored eyes={eyes} mock={isMock} />
      )}

      {eyes && eyes.warnings.length > 0 && (
        <div className="rounded-2xl border border-dashed px-4 py-3 text-xs leading-relaxed text-muted-foreground">
          <p className="font-semibold text-foreground">Left out of this section, because results.json doesn&apos;t have them in the shape it reads:</p>
          <ul className="mt-1 list-disc pl-5">
            {eyes.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      <footer className="flex flex-col gap-1">
        <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
          <span>Written by</span>
          {RULE_FILES.map((p) => (
            <ScriptLink key={p} path={p} linked={linked(p)} />
          ))}
        </p>
        {eyes && <Raw value={eyes.entry.raw} />}
      </footer>
    </section>
  );
}

function Raw({ value }: { value: unknown }) {
  return (
    <details className="text-xs">
      <summary className="inline-flex min-h-11 cursor-pointer items-center rounded-md text-muted-foreground select-none hover:text-foreground">
        Raw entry: <code className="ml-1 font-mono">{EYES_KEY}</code>
      </summary>
      <pre className="mt-1 max-h-96 overflow-auto rounded-xl border bg-(--media) p-3 font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-all">
        {JSON.stringify(value, null, 1)}
      </pre>
    </details>
  );
}

// ---- before the trials ------------------------------------------------------------------------------

function NotMeasured({ c1, doc }: { c1: Slot<C1>; doc: ClaimDoc | undefined }) {
  const bar = c1.state === "ok" ? (c1.value.target?.named_fault ?? null) : null;
  const rule = bullet(doc, "Beside C1");
  return (
    <div className={cn(look.card, look.pad, "grid gap-6 border-dashed lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]")}>
      <div className="flex flex-col gap-3">
        <p className={cn(look.label, "text-muted-foreground")}>Result</p>
        <p className="ghost-swing-display text-[32px] leading-none tracking-[-0.8px] sm:text-[40px]">Not measured yet</p>
        <p className="text-sm leading-relaxed text-muted-foreground">
          <code className="font-mono">scripts/vision_eval.py</code> hasn&apos;t written <code className="font-mono">{EYES_KEY}</code> to
          results.json. It writes it after the blind trials, once <code className="font-mono">scripts/trial_report.py</code> has scored C1
          and every answer from the contact sheets is logged.
        </p>
        <div className="grid gap-3 min-[480px]:grid-cols-2">
          <Who icon={<Ruler aria-hidden className="size-4" />} name="Instruments" what="The coach, from measured numbers" />
          <Who icon={<Eye aria-hidden className="size-4" />} name="Eyes" what="Claude, from contact sheets only" />
        </div>
      </div>
      <div className="flex flex-col gap-3 text-sm leading-relaxed">
        <p className={cn(look.label, "text-muted-foreground")}>The rule, fixed before any trial</p>
        {bar && bar.bar !== null && (
          <div className="flex flex-col gap-1 rounded-2xl border bg-(--media) p-4">
            <p>
              Both are held to C1&apos;s bar:{" "}
              <span className={cn(look.value, "font-semibold")}>
                {bar.bar} of {bar.of}
              </span>{" "}
              fault trials, where chance gets each one right {chanceWords(bar.chance)}.
            </p>
            <PathTag path="c1.target.named_fault.bar, .of, .chance" />
          </div>
        )}
        {rule ? (
          <>
            <p>
              <span className="font-semibold">{rule.key}: </span>
              <Prose text={rule.text} />
            </p>
            <p className="text-[11px] text-muted-foreground">
              Quoted from <code className="font-mono">docs/showcase/CLAIMS.md</code>.
            </p>
          </>
        ) : (
          <p className="text-muted-foreground">
            The rule is in <code className="font-mono">docs/showcase/CLAIMS.md</code> (C1) and{" "}
            <code className="font-mono">docs/showcase/TRIAL_RULES.md</code>.
          </p>
        )}
      </div>
    </div>
  );
}

function Who({ icon, name, what }: { icon: ReactNode; name: string; what: string }) {
  return (
    <div className="flex flex-col gap-1 rounded-2xl border bg-(--media) p-3">
      <p className={cn(look.label, "inline-flex items-center gap-1.5 text-muted-foreground")}>
        {icon}
        {name}
      </p>
      <p className="ghost-swing-title text-[15px] leading-snug">{what}</p>
    </div>
  );
}

// ---- after the trials -------------------------------------------------------------------------------

/** 0 to 100% with chance, the bar, the result and its Wilson interval, on the same scale in both cards. Positions
 * only; every label is the file's, and the line under it says the same in words. */
function Strip({ count }: { count: Count }) {
  const pos = (share: number) => `${Math.min(100, Math.max(0, share * 100))}%`;
  const at = count.of > 0 ? count.right / count.of : 0;
  const bar = count.bar !== null && count.of > 0 ? count.bar / count.of : null;
  return (
    <div className="relative mx-2 mt-7 mb-9 h-2 rounded-full bg-(--media)" aria-hidden>
      {[0, 0.25, 0.5, 0.75, 1].map((t) => (
        <span key={t} className="absolute top-3 -translate-x-1/2 text-[10px] text-muted-foreground tabular-nums" style={{ left: pos(t) }}>
          {Math.round(t * 100)}%
        </span>
      ))}
      {count.wilson_95 && (
        <span
          className="absolute top-1/2 h-2 -translate-y-1/2 rounded-full bg-foreground/35"
          style={{ left: pos(count.wilson_95[0]), width: `${(count.wilson_95[1] - count.wilson_95[0]) * 100}%` }}
        />
      )}
      <span className="absolute -top-2 h-6 w-px bg-muted-foreground" style={{ left: pos(count.chance) }} />
      <span className="absolute -top-7 -translate-x-1/2 text-[11px] whitespace-nowrap text-muted-foreground" style={{ left: pos(count.chance) }}>
        chance
      </span>
      {bar !== null && (
        <>
          <span className="absolute -top-2 h-6 w-0.5 bg-primary" style={{ left: pos(bar) }} />
          <span className="absolute top-7 -translate-x-1/2 text-[11px] whitespace-nowrap text-primary" style={{ left: pos(bar) }}>
            bar {count.bar}
          </span>
        </>
      )}
      <span className="absolute top-1/2 size-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-(--panel) bg-foreground" style={{ left: pos(at) }} />
    </div>
  );
}

function pText(value: number): ReactNode {
  return (
    <>
      p {value === 0 ? "" : "= "}
      {pWords(value)}
    </>
  );
}

function Side({
  icon,
  name,
  what,
  count,
  mock,
  path,
  chip,
  children,
}: {
  icon: ReactNode;
  name: string;
  what: string;
  count: Count;
  mock: boolean;
  path: string;
  chip?: string | null;
  children: ReactNode;
}) {
  return (
    <div className={cn(look.card, look.pad, "flex min-w-0 flex-col gap-3")}>
      <div className="flex flex-col gap-1">
        <p className={cn(look.label, "inline-flex items-center gap-1.5 text-muted-foreground")}>
          {icon}
          {name}
        </p>
        <h3 className={look.title}>{what}</h3>
      </div>
      {/* Always its own row, so the two cards' numbers line up whatever chips each has. */}
      <div className="flex min-h-6 flex-wrap items-center gap-1.5">
        {count.met !== null && (
          <Chip className={cn("gap-1", count.met ? "border-primary/60 text-primary" : "border-dashed text-muted-foreground")}>
            {count.met ? <Check aria-hidden className="size-3.5" /> : <X aria-hidden className="size-3.5" />}
            {count.met ? "Reached the bar" : "Under the bar"}
          </Chip>
        )}
        {chip && <Chip>{chip}</Chip>}
      </div>
      <p className="ghost-swing-display flex flex-wrap items-baseline gap-x-3 leading-none">
        <span className="text-[56px] tracking-[-1.5px] sm:text-[64px]">{count.right}</span>
        <span className="text-lg text-muted-foreground sm:text-xl">of {count.of} fault trials</span>
        {mock && <LabelTag label="MOCK" />}
      </p>
      <Strip count={count} />
      <p className="text-sm leading-relaxed text-muted-foreground">
        {count.bar !== null && <>bar {count.bar} · </>}chance {chanceWords(count.chance)}
        {count.p_value !== null && <> · {pText(count.p_value)}</>}
        {count.wilson_95 && (
          <>
            {" "}
            · Wilson 95% {percent(count.wilson_95[0])} to {percent(count.wilson_95[1])}
          </>
        )}
      </p>
      <PathTag path={`${path}.right, .of, .bar, .chance, .p_value, .wilson_95, .met`} />
      {children}
    </div>
  );
}

function Mark({ ok, children }: { ok: boolean; children: ReactNode }) {
  return (
    <span className={cn("inline-flex items-center gap-1.5", ok ? "text-primary" : "text-destructive")}>
      {ok ? <Check aria-hidden className="size-3.5 shrink-0" /> : <X aria-hidden className="size-3.5 shrink-0" />}
      <span className="text-foreground">{children}</span>
      <span className="sr-only">{ok ? "(right)" : "(a miss)"}</span>
    </span>
  );
}

function instrumentsSaid(t: EyesTrial): ReactNode {
  if (t.instruments_answer === "fix") return <code className="font-mono text-[13px]">{t.instruments_fix ?? "fix"}</code>;
  return t.instruments_answer === "decline" ? "Declined" : "No answer";
}

function eyesSaid(t: EyesTrial): string {
  if (t.eyes_said !== null) return CONDITION_WORDS[t.eyes_said];
  return t.eyes_status && t.eyes_status !== "answered" ? `No answer (${t.eyes_status})` : "No answer";
}

function Cell({ value, note, k, used }: { value: number; note: string; k: string; used?: boolean }) {
  return (
    <td className={cn("rounded-xl border bg-(--media) px-3 py-3 align-top", used && "border-foreground/50")}>
      <span className="ghost-swing-display block text-[28px] leading-none tabular-nums">{value}</span>
      <span className="mt-1 block text-xs leading-snug text-muted-foreground">{note}</span>
      <code className="mt-1 block font-mono text-[10px] leading-4 break-all text-muted-foreground">.{k}</code>
    </td>
  );
}

function Scored({ eyes, mock }: { eyes: Eyes; mock: boolean }) {
  const { instruments, paired } = eyes;
  const even = eyes.eyes.even_guess;
  const key = EYES_KEY;
  return (
    <div className="flex flex-col gap-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <Side
          icon={<Ruler aria-hidden className="size-4" />}
          name="Instruments"
          what="The coach, from measured numbers"
          count={instruments}
          mock={mock}
          path={`${key}.instruments`}
          chip={instruments.label}
        >
          <p className="text-xs leading-relaxed text-muted-foreground">
            This is C1&apos;s own count, scored by the same code. A decline or no answer counts as a miss
            {instruments.declines !== null && <> ({instruments.declines} declined</>}
            {instruments.declines !== null && instruments.no_answer !== null && <>, {instruments.no_answer} with no answer</>}
            {instruments.declines !== null && <>)</>}.
          </p>
          <PathTag path={`${key}.instruments.declines, .no_answer, .label · the same as c1.named_fault`} className="mt-auto" />
        </Side>
        <Side icon={<Eye aria-hidden className="size-4" />} name="Eyes" what="Claude, from contact sheets only" count={eyes.eyes} mock={mock} path={`${key}.eyes`}>
          <p className="text-xs leading-relaxed text-muted-foreground">
            No numbers, no hit table, nothing the coach said. “Play normally”, a refusal or no answer counts as a miss
            {eyes.eyes.said_play_normally !== null && <> ({eyes.eyes.said_play_normally} said play normally</>}
            {eyes.eyes.said_play_normally !== null && eyes.eyes.no_answer !== null && <>, {eyes.eyes.no_answer} gave no answer</>}
            {eyes.eyes.said_play_normally !== null && <>)</>}.
            {even && (
              <>
                {" "}
                The eyes pick from five answers. A guess spread evenly over the five is right {chanceWords(even.chance)} on a fault trial
                {even.p_value !== null && <>; against that chance, {pText(even.p_value)}</>}
                {even.bar !== null && <>, and the bar would be {even.bar}</>}. They are held to the coach&apos;s bar instead, at{" "}
                {chanceWords(eyes.eyes.chance)}, which no blind guess beats.
              </>
            )}
          </p>
          <PathTag path={`${key}.eyes.said_play_normally, .no_answer, .even_guess.chance, .even_guess.p_value, .even_guess.bar`} className="mt-auto" />
        </Side>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className={cn(look.card, look.pad, "flex min-w-0 flex-col gap-3")}>
          <div className="flex flex-col gap-1">
            <h3 className={look.title}>The same trials, counted four ways</h3>
            <p className="text-sm leading-relaxed text-muted-foreground">
              Each of the {paired.of} fault trials lands in one cell. The paired test uses only the two outlined cells: the trials one
              of them got right and the other didn&apos;t.
            </p>
          </div>
          <table className="w-full border-separate border-spacing-1.5 text-left text-sm">
            <caption className="sr-only">Fault trials by who named the fault, from {key}.paired in results.json</caption>
            <thead>
              <tr className="text-xs text-muted-foreground">
                <td />
                <th scope="col" className="px-3 py-1 font-medium">Eyes right</th>
                <th scope="col" className="px-3 py-1 font-medium">Eyes wrong</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row" className="w-[26%] pr-1 text-xs font-medium text-muted-foreground">Instruments right</th>
                <Cell value={paired.both_right} note="Both named the fault" k="both_right" />
                <Cell value={paired.only_instruments_right} note="Only the instruments" k="only_instruments_right" used />
              </tr>
              <tr>
                <th scope="row" className="pr-1 text-xs font-medium text-muted-foreground">Instruments wrong</th>
                <Cell value={paired.only_eyes_right} note="Only the eyes" k="only_eyes_right" used />
                <Cell value={paired.both_wrong} note="Neither" k="both_wrong" />
              </tr>
            </tbody>
          </table>
          <PathTag path={`${key}.paired.of and the key in each cell`} />
          <div className="flex flex-col gap-2 border-t pt-4">
            <p className="ghost-swing-title text-[15px] leading-snug">Exact McNemar test, two-sided</p>
            <p className="flex flex-wrap items-baseline gap-x-2">
              <span className={cn(look.value, "ghost-swing-display text-[30px] leading-none")}>
                p {paired.mcnemar_p === 0 ? "" : "= "}
                {pWords(paired.mcnemar_p)}
              </span>
              {mock && <LabelTag label="MOCK" />}
            </p>
            <p className="text-xs leading-relaxed text-muted-foreground">
              {paired.discordant === 0 ? (
                <>They were right and wrong on the same trials, so nothing separates them.</>
              ) : (
                <>
                  Of the {paired.discordant} trials only one of them got right, {paired.only_instruments_right} went to the instruments and{" "}
                  {paired.only_eyes_right} to the eyes. Two equally good answerers split at least this unevenly {percent(paired.mcnemar_p)} of the
                  time.
                </>
              )}
              {paired.differ !== null && paired.discordant > 0 && (
                <>
                  {" "}
                  {paired.differ
                    ? `That is below ${paired.alpha ?? "the bar"}: they differ by more than chance on these trials.`
                    : `That is not below ${paired.alpha ?? "the bar"}: these trials can't tell them apart, which doesn't show they are equal.`}
                </>
              )}
            </p>
            <PathTag path={`${key}.paired.mcnemar_p, .discordant, .alpha, .differ`} className="mt-auto" />
          </div>
        </div>

        <div className="flex min-w-0 flex-col gap-4">
          <div className={cn(look.card, look.pad, "flex flex-col gap-2")}>
            <p className={cn(look.label, "inline-flex flex-wrap items-center gap-2 text-muted-foreground")}>
              The honest reading {mock && <LabelTag label="MOCK" />}
            </p>
            <p className="ghost-swing-title text-[17px] leading-snug text-pretty sm:text-[19px]">{eyes.reading ?? stripMock(eyes.entry.result ?? "")}</p>
            <p className="text-xs leading-relaxed text-muted-foreground">
              Worded by the script from the counts, by the rule written before the trials: if the eyes reach the bar too, Ghost
              says the eyes alone named the fault.
            </p>
            <PathTag path={`${key}.${eyes.reading ? "reading" : "result"}`} />
          </div>
          {eyes.by_condition.length > 0 && (
            <div className={cn(look.card, look.pad, "flex flex-col gap-3")}>
              <h3 className={look.title}>Fault by fault</h3>
              <dl className="grid grid-cols-2 gap-2 min-[1500px]:grid-cols-4">
                {eyes.by_condition.map(([c, v]) => (
                  <div key={c} className="flex flex-col gap-1 rounded-xl border bg-(--media) px-3 py-2.5">
                    <dt className="text-xs text-muted-foreground">{CONDITION_WORDS[c as keyof typeof CONDITION_WORDS] ?? c}</dt>
                    <dd className="grid grid-cols-[auto_1fr] items-baseline gap-x-2 gap-y-0.5 text-sm">
                      <span className="text-xs text-muted-foreground">Instruments</span>
                      <span className={cn(look.value, "font-semibold")}>
                        {v.instruments_right} of {v.of}
                      </span>
                      <span className="text-xs text-muted-foreground">Eyes</span>
                      <span className={cn(look.value, "font-semibold")}>
                        {v.eyes_right} of {v.of}
                      </span>
                    </dd>
                  </div>
                ))}
              </dl>
              <PathTag path={`${key}.by_condition.<fault>.instruments_right, .eyes_right, .of`} />
            </div>
          )}
        </div>
      </div>

      {eyes.trials.length > 0 && (
        <details className={cn(look.card, "group")}>
          <summary className="flex min-h-12 cursor-pointer list-none items-center gap-2 rounded-[20px] px-4 py-3 text-sm select-none hover:bg-(--media) sm:px-6 [&::-webkit-details-marker]:hidden">
            <span aria-hidden className="text-muted-foreground group-open:rotate-90 motion-safe:transition-transform">›</span>
            Every fault trial, with both answers
          </summary>
          <div className="flex flex-col gap-2 px-4 pb-4 sm:px-6">
            {/* relative: the cells' screen-reader-only words are absolutely placed, and must scroll with the table. */}
            <div role="region" aria-label="Every fault trial, with both answers" tabIndex={0} className="relative overflow-x-auto rounded-xl border">
              <table className="w-full min-w-[560px] text-left text-sm">
                <caption className="sr-only">One row per fault trial, from {key}.trials in results.json</caption>
                <thead className="border-b text-xs text-muted-foreground">
                  <tr className="align-bottom">
                    <th scope="col" className="sticky left-0 z-10 bg-(--panel) px-3 py-2.5 font-medium">Trial</th>
                    <Th label="Secret instruction" k="condition" />
                    <Th label="Instruments: the coach's fix" k="instruments_fix, instruments_right" />
                    <Th label="Eyes: the instruction Claude named" k="eyes_said, eyes_right" />
                  </tr>
                </thead>
                <tbody>
                  {eyes.trials.map((t) => (
                    <tr key={t.trial} className="border-b align-top last:border-b-0">
                      <th scope="row" className="sticky left-0 z-10 bg-(--panel) px-3 py-2.5 font-semibold tabular-nums">{t.trial}</th>
                      <td className="px-3 py-2.5 whitespace-nowrap">{CONDITION_WORDS[t.condition]}</td>
                      <td className="px-3 py-2.5">
                        <Mark ok={t.instruments_right}>{instrumentsSaid(t)}</Mark>
                      </td>
                      <td className="px-3 py-2.5">
                        <Mark ok={t.eyes_right}>{eyesSaid(t)}</Mark>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-xs leading-relaxed text-muted-foreground">
              The coach is right when its fix is one of that fault&apos;s fixes in the map written before the trials. The eyes are right when
              they name the trial&apos;s own instruction. The play-normally trials are not part of this count.
            </p>
          </div>
        </details>
      )}

      <p className="text-xs leading-relaxed text-muted-foreground">
        {eyes.session && (
          <>
            Session <code className="font-mono">{eyes.session}</code>.{" "}
          </>
        )}
        {eyes.model && (
          <>
            The eyes: <code className="font-mono">{eyes.model}</code>.{" "}
          </>
        )}
        {eyes.commitment && (
          <>
            The secret order against its commitment: {eyes.commitment.status}
            {eyes.commitment.committed && (
              <>
                {" "}
                (<code className="font-mono" title={eyes.commitment.committed}>{shortHash(eyes.commitment.committed)}…</code>
                {eyes.commitment.committed_at && <>, committed {when(eyes.commitment.committed_at)}</>})
              </>
            )}
            .{" "}
          </>
        )}
        {eyes.entry.scoredAt && <>Scored {when(eyes.entry.scoredAt)} (London). </>}
        <span className="font-mono">{key}.session, .model, .order_commitment, .scored_at</span>
      </p>

      {eyes.entry.rule && (
        <details className="text-xs">
          <summary className="inline-flex min-h-11 cursor-pointer items-center rounded-md text-muted-foreground select-none hover:text-foreground">
            The rule, as the script carries it: <code className="ml-1 font-mono">{key}.rule</code>
          </summary>
          <p className="mt-1 max-w-3xl leading-relaxed text-muted-foreground">
            <Prose text={eyes.entry.rule} />
          </p>
        </details>
      )}
    </div>
  );
}

function Th({ label, k }: { label: string; k: string }) {
  return (
    <th scope="col" className="px-3 py-2.5 font-medium">
      <span className="block text-foreground">{label}</span>
      <code className="block font-mono text-[10px] font-normal">{k}</code>
    </th>
  );
}
