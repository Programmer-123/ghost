// Ghost demo screen. Owner: Sammy.
// Pick a swing, see the coach's call, watch the ghost make the fix, then both PREDICTED ball
// paths on the court. Flow: ghost-demo.tsx. Data: app/ghost/README.md.

import { Suspense } from "react";
import type { Metadata } from "next";
import { AgentPanel } from "./agent-panel";
import { CoachPredictionProvider } from "./coach-prediction";
import { GhostDemoFromUrl } from "./ghost-demo";
import { OnCourtPanel } from "./on-court-panel";
import { WatchBothPanel } from "./watch-both-panel";

export const metadata: Metadata = {
  title: "Ghost · Swing coach",
  description: "See a squash swing you haven't played yet: the coach's one fix, your ghost making it, and both PREDICTED ball paths.",
};

export default function GhostPage() {
  return (
    <main className="dark flex flex-1 flex-col bg-background text-foreground">
      {/* As wide as the site header (1600 px, the same gutters), so the 3D view grows with the window.
          No top padding: the site shell's --site-page-top sets the gap below the header on every page. */}
      <div className="mx-auto flex w-full max-w-[1600px] flex-1 flex-col gap-16 px-(--ghost-gutter) pb-16 sm:gap-20">
        {/* The site header names the product and links to "Try your swing"; the steps below head the page. */}
        <h1 className="sr-only">Ghost demo: one swing, the coach&apos;s one fix, shown by your ghost</h1>
        {/* The demo reads ?swing= in the browser, so the prerendered page shows this until then. */}
        <Suspense
          fallback={
            <p role="status" className="ghost-label border p-6">
              Loading swings…
            </p>
          }
        >
          <GhostDemoFromUrl />
        </Suspense>
        {/* Each big section below the demo opens under a full-width hairline, like a new chapter of the same instrument. */}
        {/* The coach panel shares its latest PREDICTED wall point with the front wall below (coach-prediction.tsx). */}
        <CoachPredictionProvider>
          {/* Claude runs a coaching session with tools (services/coach/session_agent.py); recorded runs replay without a key. */}
          <div className="border-t pt-8 sm:pt-10">
            <AgentPanel />
          </div>
          {/* The front wall with every hit's MEASURED point and the ghost's PREDICTED ring, and one hit on three clocks (Prompt 11). */}
          <div className="border-t pt-8 sm:pt-10">
            <OnCourtPanel />
          </div>
        </CoachPredictionProvider>
        {/* Claude looks at a hit beside a reference hit; the code checks each difference it names (services/coach/watch_both.py). */}
        <div className="border-t pt-8 sm:pt-10">
          <WatchBothPanel />
        </div>
      </div>
    </main>
  );
}
