// Bowling target practice (/ghost/target/bowling): before each block of deliveries at the nets the bowler picks a
// length and a line on the pitch; the phone or iPad, propped up at the end of the run-up, shows it big while they
// bowl; the page writes the `bowling:` snippet for session.yaml, and the bowling report (services/bowltarget) then
// counts each block's deliveries in its own zone. No server and no network: the targets stay in this browser.

import type { Metadata } from "next";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { cn } from "@/lib/utils";
import { look } from "../../look";
import { BowlingPage } from "./bowling-page";
import "../../swing-view.css";

export const metadata: Metadata = {
  title: "Bowling target practice · Ghost",
  description: "Pick a length and a line on the pitch for each block, show it at the nets while you bowl, and copy it into session.yaml.",
};

export default function BowlingTargetRoute() {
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
          <h1 className="ghost-swing-display text-[34px] leading-[1.05] sm:text-[44px]">Bowling target practice</h1>
          <p className="max-w-3xl text-[15px] leading-relaxed text-pretty text-(--soft)">
            Pick where on the pitch this block should land: a length and a line. Prop the phone up where you can see it at the end of your run-up and
            aim there on every delivery. Afterwards the report counts how many pitched in the zone, where the rest went, and what your in-zone
            deliveries did differently.
          </p>
        </header>
        <BowlingPage />
      </div>
    </main>
  );
}
