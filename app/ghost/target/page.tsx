// Target practice (/ghost/target): before each block the player picks a target zone on the front wall; the
// phone or iPad, propped up on court, shows it big while they play; the page writes the `targets:` snippet for
// session.yaml, and the session report then counts each block's drives in its own zone (services/report,
// services/targetmode). No server and no network: the targets stay in this browser.

import type { Metadata } from "next";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { cn } from "@/lib/utils";
import { look } from "../look";
import { SportSwitch } from "./sport-switch";
import { TargetPage } from "./target-page";
import "../swing-view.css";

export const metadata: Metadata = {
  title: "Target practice · Ghost",
  description: "Pick a target zone on the front wall for each block, show it on court while you play, and copy it into session.yaml.",
};

export default function TargetRoute() {
  return (
    <main className="dark flex flex-1 flex-col bg-background text-foreground">
      <div className="ghost-swing mx-auto flex w-full max-w-[1400px] flex-1 flex-col gap-8 px-(--ghost-gutter) pt-6 pb-14">
        <header className="flex flex-col gap-2.5">
          <Link
            href="/ghost"
            className={cn(look.label, "inline-flex min-h-11 w-fit items-center gap-2.5 text-muted-foreground transition-colors hover:text-foreground")}
          >
            <ArrowLeft aria-hidden className="size-3.5" strokeWidth={1.5} />
            Ghost
          </Link>
          <h1 className="ghost-swing-display text-[34px] leading-[1.05] sm:text-[44px]">Target practice</h1>
          <p className="max-w-3xl text-[15px] leading-relaxed text-pretty text-(--soft)">
            Pick where on the front wall this block should go. Prop the phone up where you can see it and aim there on every drive. Afterwards
            the report counts how many hit the zone, where the rest went, and what your in-zone drives did differently.
          </p>
          <SportSwitch current="squash" />
        </header>
        <TargetPage />
      </div>
    </main>
  );
}
