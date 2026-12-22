"use client";

// The few words about saving on the page's other screens, each with the way to the account screen.

import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import { LinkButton } from "../coach/bits";
import { useKeep } from "./client";
import { POSTING } from "./on";
import { shortWords } from "./words";

/** At the top of every coach screen, before the players (`children`): "Sign in", or whether everything is saved. A phone
 *  has room for one of the two. That's the players, and the menu says how the saving is going, but "Not saved" takes
 *  their place. */
export function AccountLink({ players, children }: { players: boolean; children: ReactNode }) {
  const words = shortWords(useKeep());
  const loud = words === "Not saved";
  return (
    <>
      {words && (
        <a href="#/account" className={cn("ghost-inlineLink whitespace-nowrap", !loud && players && "max-sm:hidden!")}>
          {loud ? <span className="text-foreground">{words}</span> : words}
        </a>
      )}
      <div className={cn("contents", loud && "max-sm:hidden")}>{children}</div>
    </>
  );
}

/** Under the players, until they are saved somewhere else too. */
export function SaveThem() {
  if (useKeep().signed !== false) return null;
  return (
    <section className="flex flex-col gap-4 border-t pt-7">
      <div className="flex flex-col gap-2">
        <h2 className="text-[21px] leading-tight">On every phone you use</h2>
        <p className="max-w-[44em] text-[15px] leading-relaxed text-pretty text-(--soft)">Sign in with your face or fingerprint. Your players are saved as you go, locked so that only you can read them, and there on your laptop too.{POSTING && " And when a player finishes a count, it comes to you by itself."}</p>
      </div>
      <LinkButton href="#/account" className="self-start max-sm:w-full">
        Save my players
      </LinkButton>
    </section>
  );
}
