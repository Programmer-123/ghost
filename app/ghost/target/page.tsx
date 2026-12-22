// Target practice (/ghost/target): the player picks a squash shot and how hard they'll hit it, sees where to hit the
// front wall and where the first bounce should land, taps Start and props the phone up on court. The session report
// then counts each set's shots in its own target (services/report, services/targetmode); the `targets:` snippet it
// reads is under "For developers". No server and no network: the targets stay in this browser.

import type { Metadata } from "next";
import { SportSwitch } from "./sport-switch";
import { TargetPage } from "./target-page";
import "../swing-view.css";

export const metadata: Metadata = {
  title: "Target practice · Ghost",
  description: "Pick a shot, prop your phone up on court and hit the box. Your report counts how many landed.",
};

export default function TargetRoute() {
  return (
    <main className="dark flex flex-1 flex-col bg-background text-foreground">
      <div className="ghost-swing mx-auto flex w-full max-w-[1400px] flex-1 flex-col gap-4 px-(--ghost-gutter) sm:gap-8">
        <header className="flex min-w-0 flex-col gap-2 sm:gap-3">
          <SportSwitch current="squash" />
          <h1 className="ghost-swing-display text-[30px] leading-[1.05] sm:text-[44px]">Target practice</h1>
          <p className="text-[15px] leading-relaxed text-pretty text-(--soft)">Pick a shot, prop up your phone, hit the box.</p>
        </header>
        <TargetPage />
      </div>
    </main>
  );
}
