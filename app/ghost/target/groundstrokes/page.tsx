// Groundstroke target practice (/ghost/target/groundstrokes): before each block of rallying the player picks a
// target zone in the half court beyond the net (a forehand or backhand, cross-court or down the line, deep or a
// short angle, or their own rectangle); the phone or iPad, propped up on court, shows it big while they play; the
// page writes the `groundstrokes:` snippet for session.yaml, and the report (services/groundtarget) then counts each
// block's shots in its own zone from rallytrack's ball tracking. No server and no network: the targets stay here.

import type { Metadata } from "next";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { cn } from "@/lib/utils";
import { look } from "../../look";
import { SportSwitch } from "../sport-switch";
import { GroundPage } from "./ground-page";
import "../../swing-view.css";

export const metadata: Metadata = {
  title: "Groundstroke target practice · Ghost",
  description: "Pick a target zone on the tennis court for each block of groundstrokes, show it on court while you rally, and copy it into session.yaml.",
};

export default function GroundTargetRoute() {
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
          <h1 className="ghost-swing-display text-[34px] leading-[1.05] sm:text-[44px]">Groundstroke target practice</h1>
          <p className="max-w-3xl text-[15px] leading-relaxed text-pretty text-(--soft)">
            Pick where this block of forehands or backhands should land. Prop the phone up where you can see it and aim there on every shot.
            Afterwards the report counts how many of your shots landed in the zone, shows where they went, and says what your in-zone shots did
            differently.
          </p>
          <SportSwitch current="groundstrokes" />
        </header>
        <GroundPage />
      </div>
    </main>
  );
}
