// Eyes against instruments, directly under C1: the same fault trials scored twice. The instruments are the coach,
// which works from numbers the code measured (C1's own count). The eyes are Claude shown only the contact sheets.
// Before the trials it says "not measured yet" with the rule; after them, the two counts side by side against the
// same bar, the paired table with its McNemar p, and the script's own reading. Every number is
// eyes_vs_instruments' in results.json, shown as written, with its key underneath (data shape: eyes.ts).

import type { ReactNode } from "react";
import { Check, Eye, Ruler, X } from "lucide-react";
import { HonestyTag, Pips, Tag } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { look } from "../look";
import { Disclosure, GroupLabel, MockChip, Note, NotYet, PathTag, Prose, Raw, SectionHead, StatusChip, WrittenBy } from "./bits";
import { IntervalStrip } from "./c1-section";
import { when } from "./claim-card";
import { agreesWithC1, EYES_KEY, parseEyes, type Eyes, type EyesTrial } from "./eyes";
import { bullet, chanceWords, CONDITION_WORDS, percent, pWords, shortHash, stripMock, type C1, type ClaimDoc, type Count, type Entry, type Slot } from "./results";

type Linked = (p: string) => boolean;

const RULE_FILES = ["scripts/vision_eval.py", "services/coach/eyes_score.py", "services/coach/trial_score.py", "docs/showcase/TRIAL_RULES.md"];

/** The most pips a row draws; a bigger count is written in words only. */
const PIP_MAX = 60;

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
    <section aria-labelledby="eyes-heading" className="flex flex-col gap-8 border-t border-(--line-strong) pt-6">
      <div className="flex flex-col gap-1">
        <SectionHead
          id="eyes-heading"
          eyebrow="Beside C1 · a control, never instead of it"
          title="Eyes against instruments"
          tags={
            <>
              <StatusChip status={parsed.state === "invalid" ? "invalid" : (eyes?.entry.status ?? "not-measured")} />
              {isMock && <MockChip />}
            </>
          }
          checked={<>Ghost&apos;s rule is that code measures and Claude decides. This checks whether the measuring was needed.</>}
        />
        <Disclosure summary="How it is scored" className="mt-2 max-w-3xl border-b">
          <p className="text-pretty">
            The same fault trials are scored twice by the same map: once for the coach, which works from numbers the code measured, and once for
            Claude shown only pictures of the swings. If the eyes alone do as well, this page says so.
          </p>
        </Disclosure>
      </div>

      {check && !check.agrees && (
        <Note tone="error">
          <span className="text-foreground">Check this against C1.</span> The instruments&apos; count here should be C1&apos;s own, and it isn&apos;t:{" "}
          {check.why}. Run <code className="font-mono">scripts/trial_report.py</code>, then{" "}
          <code className="font-mono">scripts/vision_eval.py</code>, so both are written from the same trial log.
        </Note>
      )}

      {parsed.state === "invalid" ? (
        <div role="alert" className="flex flex-col gap-2 border border-destructive/50 p-4 text-sm leading-relaxed">
          <p>
            <code className="font-mono">{EYES_KEY}</code> is in results.json but not in the shape{" "}
            <code className="font-mono">scripts/vision_eval.py</code> writes, so none of it is shown: {parsed.reason}.
          </p>
          <Raw path={EYES_KEY} value={parsed.raw} />
        </div>
      ) : eyes === null ? (
        <NotMeasured c1={c1} doc={doc} />
      ) : (
        <Scored eyes={eyes} mock={isMock} />
      )}

      {eyes && eyes.warnings.length > 0 && (
        <Note tone="error" className="text-xs">
          <span className="font-medium text-foreground">Left out of this section, because results.json doesn&apos;t have them in the shape it reads:</span>
          {eyes.warnings.map((w) => (
            <span key={w} className="mt-1 block">
              – {w}
            </span>
          ))}
        </Note>
      )}

      <footer className="flex flex-col gap-2 border-t pt-3">
        <WrittenBy paths={RULE_FILES} linked={linked} />
        {eyes && <Raw path={EYES_KEY} value={eyes.entry.raw} className="border-t-0" />}
      </footer>
    </section>
  );
}

/** Who answers: a mono label with its mark, and what it works from. */
function Who({ icon, name, what }: { icon: ReactNode; name: string; what: string }) {
  return (
    <div className="grid grid-cols-[8.5rem_minmax(0,1fr)] items-baseline gap-x-4 border-t py-3">
      <p className={cn(look.label, "inline-flex items-center gap-2 text-muted-foreground")}>
        {icon}
        {name}
      </p>
      <p className="text-[15px] leading-snug text-foreground">{what}</p>
    </div>
  );
}

// ---- before the trials ------------------------------------------------------------------------------

function NotMeasured({ c1, doc }: { c1: Slot<C1>; doc: ClaimDoc | undefined }) {
  const bar = c1.state === "ok" ? (c1.value.target?.named_fault ?? null) : null;
  const rule = bullet(doc, "Beside C1");
  return (
    <div className="grid gap-x-16 gap-y-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
      <div className="flex min-w-0 flex-col gap-6">
        <div className="flex flex-col gap-3">
          <GroupLabel>Result</GroupLabel>
          <NotYet />
          <p className="max-w-[60ch] text-sm leading-relaxed text-pretty text-muted-foreground">
            <code className="font-mono text-(--soft)">scripts/vision_eval.py</code> hasn&apos;t written <code className="font-mono text-(--soft)">{EYES_KEY}</code> to
            results.json. It writes it after the blind trials, once <code className="font-mono text-(--soft)">scripts/trial_report.py</code> has scored C1
            and every answer from the contact sheets is logged.
          </p>
        </div>
        <div className="flex flex-col [&>*:last-child]:border-b">
          <Who icon={<Ruler aria-hidden className="size-3.5" />} name="Instruments" what="The coach, from measured numbers" />
          <Who icon={<Eye aria-hidden className="size-3.5" />} name="Eyes" what="Claude, from contact sheets only" />
        </div>
      </div>
      <div className="flex min-w-0 flex-col gap-3">
        <GroupLabel>The rule, fixed before any trial</GroupLabel>
        {bar && bar.bar !== null && (
          <div className="grid grid-cols-[minmax(0,1fr)_auto] items-end gap-x-6 gap-y-2 border-y py-5">
            <p className="max-w-[44ch] text-[15px] leading-relaxed text-pretty text-foreground">
              Both are held to C1&apos;s bar:{" "}
              <span className={cn(look.value, "text-foreground")}>
                {bar.bar} of {bar.of}
              </span>{" "}
              fault trials, where chance gets each one right {chanceWords(bar.chance)}.
            </p>
            <p aria-hidden className="ghost-display text-[52px] leading-none tabular-nums sm:text-[60px]">
              {bar.bar}
            </p>
            <PathTag className="col-span-full" path="c1.target.named_fault.bar, .of, .chance" />
          </div>
        )}
        {rule ? (
          <Disclosure summary="Beside C1, as CLAIMS.md words it" className="border-t-0 border-b">
            <p className="max-w-[72ch] text-pretty">
              <span className="text-foreground">{rule.key}: </span>
              <Prose text={rule.text} />
            </p>
            <p className="text-[11px] text-muted-foreground">
              Quoted from <code className="font-mono">docs/showcase/CLAIMS.md</code>.
            </p>
          </Disclosure>
        ) : (
          <p className="text-sm text-muted-foreground">
            The rule is in <code className="font-mono">docs/showcase/CLAIMS.md</code> (C1) and{" "}
            <code className="font-mono">docs/showcase/TRIAL_RULES.md</code>.
          </p>
        )}
      </div>
    </div>
  );
}

// ---- after the trials -------------------------------------------------------------------------------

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
    <div className="flex min-w-0 flex-col gap-3 border-r border-b p-5 sm:p-6">
      <div className="flex flex-col gap-1.5">
        <p className={cn(look.label, "inline-flex items-center gap-2 text-muted-foreground")}>
          {icon}
          {name}
        </p>
        <h3 className="text-[17px] leading-snug text-foreground">{what}</h3>
      </div>
      {/* Always its own row, so the two sides' numbers line up whatever tags each has. */}
      <div className="flex min-h-5 flex-wrap items-center gap-x-3 gap-y-1">
        {count.met !== null && (
          <Tag tone={count.met ? "plain" : "muted"} className="inline-flex items-center gap-1">
            {count.met ? <Check aria-hidden className="size-3" /> : <X aria-hidden className="size-3" />}
            {count.met ? "Reached the bar" : "Under the bar"}
          </Tag>
        )}
        {chip && <Tag>{chip}</Tag>}
      </div>
      <p className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <span className="ghost-display text-[72px] leading-[0.9] tabular-nums sm:text-[88px]">{count.right}</span>
        <span className="font-mono text-[13px] tracking-[0.04em] text-(--soft)">of {count.of} fault trials</span>
        {mock && <HonestyTag label="MOCK" />}
      </p>
      {count.of <= PIP_MAX && <Pips lit={count.right} hollow={count.of - count.right} />}
      <IntervalStrip count={count} />
      <p className="font-mono text-[12px] leading-relaxed tracking-[0.02em] text-(--soft)">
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
    <span className={cn("inline-flex items-center gap-1.5", ok ? "text-foreground" : "text-destructive")}>
      {ok ? <Check aria-hidden className="size-3.5 shrink-0" /> : <X aria-hidden className="size-3.5 shrink-0" />}
      <span className="text-foreground">{children}</span>
      <span className="sr-only">{ok ? "(right)" : "(a miss)"}</span>
    </span>
  );
}

function instrumentsSaid(t: EyesTrial): ReactNode {
  if (t.instruments_answer === "fix") return <code className="font-mono text-[12.5px]">{t.instruments_fix ?? "fix"}</code>;
  return t.instruments_answer === "decline" ? "Declined" : "No answer";
}

function eyesSaid(t: EyesTrial): string {
  if (t.eyes_said !== null) return CONDITION_WORDS[t.eyes_said];
  return t.eyes_status && t.eyes_status !== "answered" ? `No answer (${t.eyes_status})` : "No answer";
}

function Cell({ value, note, k, used }: { value: number; note: string; k: string; used?: boolean }) {
  return (
    <td className={cn("border px-3 py-3 align-top", used ? "border-foreground/60" : "border-(--line)")}>
      <span className="ghost-display block text-[36px] leading-none tabular-nums">{value}</span>
      <span className="mt-1.5 block text-xs leading-snug text-muted-foreground">{note}</span>
      <code className="mt-1 block font-mono text-[10px] leading-4 break-all text-muted-foreground">.{k}</code>
    </td>
  );
}

function Scored({ eyes, mock }: { eyes: Eyes; mock: boolean }) {
  const { instruments, paired } = eyes;
  const even = eyes.eyes.even_guess;
  const key = EYES_KEY;
  return (
    <div className="flex flex-col gap-10">
      <div className="grid border-t border-l lg:grid-cols-2">
        <Side
          icon={<Ruler aria-hidden className="size-3.5" />}
          name="Instruments"
          what="The coach, from measured numbers"
          count={instruments}
          mock={mock}
          path={`${key}.instruments`}
          chip={instruments.label}
        >
          <p className="text-xs leading-relaxed text-pretty text-muted-foreground">
            This is C1&apos;s own count, scored by the same code. A decline or no answer counts as a miss
            {instruments.declines !== null && <> ({instruments.declines} declined</>}
            {instruments.declines !== null && instruments.no_answer !== null && <>, {instruments.no_answer} with no answer</>}
            {instruments.declines !== null && <>)</>}.
          </p>
          <PathTag path={`${key}.instruments.declines, .no_answer, .label · the same as c1.named_fault`} className="mt-auto" />
        </Side>
        <Side icon={<Eye aria-hidden className="size-3.5" />} name="Eyes" what="Claude, from contact sheets only" count={eyes.eyes} mock={mock} path={`${key}.eyes`}>
          <p className="text-xs leading-relaxed text-pretty text-muted-foreground">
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

      <div className="grid gap-x-16 gap-y-10 lg:grid-cols-2">
        <div className="flex min-w-0 flex-col gap-4">
          <div className="flex flex-col gap-1.5">
            <h3 className="ghost-swing-display text-[24px] leading-tight sm:text-[28px]">The same trials, counted four ways</h3>
            <p className="text-sm leading-relaxed text-pretty text-muted-foreground">
              Each of the {paired.of} fault trials lands in one cell. The paired test uses only the two outlined cells: the trials one
              of them got right and the other didn&apos;t.
            </p>
          </div>
          <table className="w-full border-separate border-spacing-1 text-left text-sm">
            <caption className="sr-only">Fault trials by who named the fault, from {key}.paired in results.json</caption>
            <thead>
              <tr className="text-muted-foreground">
                <td />
                <th scope="col" className={cn(look.label, "px-3 py-1 font-normal")}>Eyes right</th>
                <th scope="col" className={cn(look.label, "px-3 py-1 font-normal")}>Eyes wrong</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row" className={cn(look.label, "w-[26%] pr-1 font-normal text-muted-foreground")}>Instruments right</th>
                <Cell value={paired.both_right} note="Both named the fault" k="both_right" />
                <Cell value={paired.only_instruments_right} note="Only the instruments" k="only_instruments_right" used />
              </tr>
              <tr>
                <th scope="row" className={cn(look.label, "pr-1 font-normal text-muted-foreground")}>Instruments wrong</th>
                <Cell value={paired.only_eyes_right} note="Only the eyes" k="only_eyes_right" used />
                <Cell value={paired.both_wrong} note="Neither" k="both_wrong" />
              </tr>
            </tbody>
          </table>
          <PathTag path={`${key}.paired.of and the key in each cell`} />
          <div className="flex flex-col gap-2 border-t pt-4">
            <p className={cn(look.label, "text-foreground")}>Exact McNemar test, two-sided</p>
            <p className="flex flex-wrap items-baseline gap-x-3">
              <span className="ghost-display text-[44px] leading-none tabular-nums">
                p {paired.mcnemar_p === 0 ? "" : "= "}
                {pWords(paired.mcnemar_p)}
              </span>
              {mock && <HonestyTag label="MOCK" />}
            </p>
            <p className="text-xs leading-relaxed text-pretty text-muted-foreground">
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
            <PathTag path={`${key}.paired.mcnemar_p, .discordant, .alpha, .differ`} />
          </div>
        </div>

        <div className="flex min-w-0 flex-col gap-10">
          <div className="flex flex-col gap-3 border-l border-(--line-strong) pl-5">
            <p className={cn(look.label, "inline-flex flex-wrap items-center gap-3 text-foreground")}>
              The honest reading {mock && <HonestyTag label="MOCK" />}
            </p>
            <p className="text-[19px] leading-snug text-pretty text-foreground sm:text-[22px]">{eyes.reading ?? stripMock(eyes.entry.result ?? "")}</p>
            <p className="text-xs leading-relaxed text-pretty text-muted-foreground">
              Worded by the script from the counts, by the rule written before the trials: if the eyes reach the bar too, Ghost
              says the eyes alone named the fault.
            </p>
            <PathTag path={`${key}.${eyes.reading ? "reading" : "result"}`} />
          </div>
          {eyes.by_condition.length > 0 && (
            <div className="flex flex-col gap-3">
              <GroupLabel>Fault by fault</GroupLabel>
              <div aria-hidden className={cn(look.label, "-mb-1 grid grid-cols-[minmax(0,1fr)_7rem_7rem] gap-x-4 text-muted-foreground")}>
                <span />
                <span className="text-right">Instruments</span>
                <span className="text-right">Eyes</span>
              </div>
              <dl className="flex flex-col [&>*:last-child]:border-b">
                {eyes.by_condition.map(([c, v]) => (
                  <div key={c} className="grid grid-cols-[minmax(0,1fr)_7rem_7rem] items-baseline gap-x-4 border-t py-2.5">
                    <dt className="text-[13.5px] text-(--soft)">{CONDITION_WORDS[c as keyof typeof CONDITION_WORDS] ?? c}</dt>
                    <dd className="contents">
                      <span className="sr-only">Instruments</span>
                      <span className={cn(look.value, "text-right text-foreground")}>
                        {v.instruments_right} of {v.of}
                      </span>
                      <span className="sr-only">Eyes</span>
                      <span className={cn(look.value, "text-right text-foreground")}>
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

      <div className="flex flex-col [&>*:last-child]:border-b">
        {eyes.trials.length > 0 && (
          <Disclosure summary="Every fault trial, with both answers" bodyClassName="pl-0">
            {/* relative: the cells' screen-reader-only words are absolutely placed, and must scroll with the table. */}
            <div role="region" aria-label="Every fault trial, with both answers" tabIndex={0} className="relative overflow-x-auto border-y">
              <table className="w-full min-w-[560px] text-left text-sm">
                <caption className="sr-only">One row per fault trial, from {key}.trials in results.json</caption>
                <thead className="border-b text-muted-foreground">
                  <tr className="align-bottom">
                    <th scope="col" className={cn(look.label, "sticky left-0 z-10 bg-(--panel) px-3 py-2.5 font-normal")}>Trial</th>
                    <Th label="Secret instruction" k="condition" />
                    <Th label="Instruments: the coach's fix" k="instruments_fix, instruments_right" />
                    <Th label="Eyes: the instruction Claude named" k="eyes_said, eyes_right" />
                  </tr>
                </thead>
                <tbody>
                  {eyes.trials.map((t) => (
                    <tr key={t.trial} className="border-b align-top last:border-b-0">
                      <th scope="row" className="sticky left-0 z-10 bg-(--panel) px-3 py-2.5 font-mono text-[13px] font-normal text-foreground tabular-nums">{t.trial}</th>
                      <td className="px-3 py-2.5 whitespace-nowrap text-foreground">{CONDITION_WORDS[t.condition]}</td>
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
            <p className="text-xs leading-relaxed text-pretty text-muted-foreground">
              The coach is right when its fix is one of that fault&apos;s fixes in the map written before the trials. The eyes are right when
              they name the trial&apos;s own instruction. The play-normally trials are not part of this count.
            </p>
          </Disclosure>
        )}
        {eyes.entry.rule && (
          <Disclosure
            summary={
              <>
                The rule, as the script carries it: <code className="ml-1 font-mono tracking-[0.02em] normal-case">{key}.rule</code>
              </>
            }
          >
            <p className="max-w-[72ch] text-pretty">
              <Prose text={eyes.entry.rule} />
            </p>
          </Disclosure>
        )}
      </div>

      <p className="text-xs leading-relaxed text-muted-foreground">
        {eyes.session && (
          <>
            Session <code className="font-mono text-(--soft)">{eyes.session}</code>.{" "}
          </>
        )}
        {eyes.model && (
          <>
            The eyes: <code className="font-mono text-(--soft)">{eyes.model}</code>.{" "}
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
    </div>
  );
}

function Th({ label, k }: { label: string; k: string }) {
  return (
    <th scope="col" className="px-3 py-2.5 font-normal">
      <span className="block text-[12.5px] text-foreground">{label}</span>
      <code className="block font-mono text-[10px] font-normal text-muted-foreground">{k}</code>
    </th>
  );
}
