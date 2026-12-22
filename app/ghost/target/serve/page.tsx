// Target practice for the tennis serve (/ghost/target/serve): before each block the player picks a target zone in
// the service box (wide, body or T, or any spot); the phone or iPad, propped up on court, shows it big while they
// serve; the page writes the `targets:` snippet for the serve session's session.yaml, and the serve report then
// counts each block's serves in its own zone (services/serve: targets.py, zone.py, practice.py). No server and no
// network: the targets stay in this browser.

import type { Metadata } from "next";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { cn } from "@/lib/utils";
import { look } from "../../look";
import { ServePage } from "../serve-page";
import { SportSwitch } from "../sport-switch";
import "../../swing-view.css";

export const metadata: Metadata = {
  title: "Serve target practice · Ghost",
  description: "Pick a target zone in the service box for each block of serves, show it on court while you serve, and copy it into the session's config.",
};

export default function ServeTargetRoute() {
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
          <h1 className="ghost-swing-display text-[34px] leading-[1.05] sm:text-[44px]">Serve target practice</h1>
          <p className="max-w-3xl text-[15px] leading-relaxed text-pretty text-(--soft)">
            Pick where in the service box this block of serves should bounce. Prop the phone up where you can see it and aim there on every serve.
            Afterwards the serve report counts how many landed in the zone, where the rest went, and what your in-zone serves did differently.
          </p>
          <SportSwitch current="serve" />
        </header>
        <ServePage />
      </div>
    </main>
  );
}
