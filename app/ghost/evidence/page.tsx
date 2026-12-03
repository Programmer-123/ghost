// /ghost/evidence: the claims and their scores, all read from docs/showcase/results.json on the server
// (load.ts). C1, the blind trials, leads; the other claims follow, one card each, then anything else the file
// holds. Nothing here measures or computes a result: it shows what the scripts wrote, says which key each
// number is, and says "not measured yet" where no script has written one. Data shape: results.ts.

import type { Metadata } from "next";
import { cn } from "@/lib/utils";
import { LabelTag } from "../agent-values";
import { look } from "../look";
import { StateCard } from "../state-card";
import "../swing-view.css";
import { MockChip, ScriptLink } from "./bits";
import { C1Section } from "./c1-section";
import { CLAIM_CARDS, COVERED, OTHER_CARDS, type CardSpec } from "./cards";
import { ClaimCard } from "./claim-card";
import { EyesSection } from "./eyes-section";
import { loadClaimsDoc, loadResults, repoHas } from "./load";
import { ModelCardSection } from "./model-card-section";
import { PhysicsCheckSection } from "./physics-check-section";
import { CLAIMS_PATH, RESULTS_PATH, type Results } from "./results";

export const metadata: Metadata = {
  title: "Evidence · Ghost",
  description: "Was the ghost right? The blind court trials and every other claim, scored by scripts and read from results.json.",
};

export default function EvidencePage() {
  const load = loadResults();
  const docs = loadClaimsDoc();
  const doc = (id: string) => docs.find((d) => d.id === id);
  const mock = load.ok && load.results.mock;

  return (
    <main className="dark ghost-swing flex flex-1 flex-col bg-background text-foreground">
      <div className="mx-auto flex w-full max-w-[1600px] flex-1 flex-col gap-10 px-4 pb-12 sm:px-6 lg:px-16">
        <header className="flex flex-col gap-4">
          <div className="flex flex-col gap-2">
            <p className={cn(look.label, "text-muted-foreground")}>Ghost · Evidence</p>
            <h1 className="ghost-swing-display max-w-4xl text-[32px] leading-[1.1] tracking-[-1px] text-balance sm:text-[44px]">
              Was the ghost right? The scores, as the scripts wrote them.
            </h1>
            <p className="max-w-3xl text-[15px] leading-relaxed text-pretty text-muted-foreground sm:text-base">
              Six claims were written down before any data existed, each with its bar. Every number on this page is read from{" "}
              <code className="font-mono text-[0.9em] text-foreground">{RESULTS_PATH}</code>, which only scripts write; the grey line under a
              number names its key. A claim nothing has scored yet says so, and a miss is shown as a miss.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-muted-foreground">
            <span className="inline-flex items-center gap-1.5"><LabelTag label="MEASURED" /> measured on court for that hit</span>
            <span className="inline-flex items-center gap-1.5"><LabelTag label="PREDICTED" /> worked out before the retest</span>
            <span className="inline-flex items-center gap-1.5"><LabelTag label="MOCK" /> made-up test data</span>
            {mock && <MockChip />}
          </div>
          {load.override && (
            <p role="note" className="rounded-2xl border border-dashed px-4 py-2.5 text-sm text-muted-foreground">
              This page is reading <code className="font-mono text-foreground">{load.file}</code> (set by GHOST_RESULTS_FILE), not{" "}
              <code className="font-mono">{RESULTS_PATH}</code>.
            </p>
          )}
          {mock && (
            <p role="note" className="rounded-2xl border border-dashed px-4 py-2.5 text-sm">
              <span className="font-semibold">MOCK.</span> This results file says it is made up, for testing the page. None of its numbers is a
              result, and every card below is marked MOCK.
            </p>
          )}
        </header>

        {load.ok ? (
          <Loaded results={load.results} doc={doc} mock={mock} />
        ) : (
          <StateCard tone="error" role="alert" className="items-start text-left">
            <p className="font-semibold">The results can&apos;t be shown: {load.reason}.</p>
            <p className="mt-2 text-muted-foreground">
              {load.kind === "missing"
                ? `It comes with the repo, and the claim scripts write it (see ${CLAIMS_PATH}). Nothing is shown in its place.`
                : "Only the claim scripts should write it; run the last one again, or check the file's recent changes in git. Nothing is shown in its place."}
            </p>
          </StateCard>
        )}

        <footer className="flex flex-wrap items-center gap-x-3 gap-y-1 border-t pt-4 text-xs text-muted-foreground">
          <span>The claims, their bars and how each is scored:</span>
          <ScriptLink path={CLAIMS_PATH} linked={repoHas(CLAIMS_PATH)} />
        </footer>
      </div>
    </main>
  );
}

function Loaded({ results, doc, mock }: { results: Results; doc: (id: string) => ReturnType<typeof loadClaimsDoc>[number] | undefined; mock: boolean }) {
  const card = (spec: CardSpec) => (
    <ClaimCard
      key={spec.key}
      spec={spec}
      slot={results.entries.get(spec.key)}
      subs={spec.subs.map((s) => ({ spec: s, slot: results.entries.get(s.key) }))}
      doc={/^C\d$/.test(spec.tag) ? doc(spec.tag) : undefined}
      fileMock={mock}
      linked={repoHas}
    />
  );
  const others: CardSpec[] = [
    ...OTHER_CARDS.filter((c) => results.entries.has(c.key)),
    ...[...results.entries.keys()]
      .filter((k) => !COVERED.has(k))
      .map((k): CardSpec => ({ key: k, tag: "Other", title: k, scripts: [], figures: [], subs: [] })),
  ];
  return (
    <>
      <C1Section slot={results.c1} doc={doc("C1")} mock={mock} linked={repoHas} />
      <EyesSection slot={results.entries.get("eyes_vs_instruments")} c1={results.c1} doc={doc("C1")} mock={mock} linked={repoHas} />

      <section aria-labelledby="claims-heading" className="flex flex-col gap-4">
        <div className="flex flex-col gap-1">
          <p className={cn(look.label, "text-muted-foreground")}>Claims C2 to C6, and the vision eval</p>
          <h2 id="claims-heading" className="ghost-swing-display text-[24px] leading-tight tracking-[-0.4px] sm:text-[28px]">
            The other claims
          </h2>
        </div>
        {/* Columns, not a grid: cards differ a lot in height, so each column packs its own (reading order is C2 down to the vision eval). */}
        <div className="-mb-4 gap-4 md:columns-2 2xl:columns-3">{CLAIM_CARDS.map(card)}</div>
      </section>
      <ModelCardSection slot={results.entries.get("model_card")} mock={mock} linked={repoHas} />

      <PhysicsCheckSection slot={results.entries.get("physics_check")} mock={mock} linked={repoHas} />

      {others.length > 0 && (
        <section aria-labelledby="others-heading" className="flex flex-col gap-4">
          <div className="flex flex-col gap-1">
            <p className={cn(look.label, "text-muted-foreground")}>Not one of the six claims</p>
            <h2 id="others-heading" className="ghost-swing-display text-[24px] leading-tight tracking-[-0.4px] sm:text-[28px]">
              Also in results.json
            </h2>
          </div>
          <div className="-mb-4 gap-4 md:columns-2 2xl:columns-3">{others.map(card)}</div>
        </section>
      )}
    </>
  );
}
