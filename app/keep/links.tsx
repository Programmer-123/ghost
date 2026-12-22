"use client";

// The few words about saving on the page's other screens, each with the way to the account screen.

import { LinkButton } from "../coach/bits";
import { useKeep } from "./client";
import { shortWords } from "./words";

/** At the top of every coach screen: "Sign in", or whether everything is saved. */
export function AccountLink() {
  const words = shortWords(useKeep());
  return words ? (
    <a href="#/account" className="ghost-inlineLink">
      {words === "Not saved" ? <span className="text-foreground">{words}</span> : words}
    </a>
  ) : null;
}

/** Under the players, until they are saved somewhere else too. */
export function SaveThem() {
  if (useKeep().signed !== false) return null;
  return (
    <section className="flex flex-col gap-4 border-t pt-7">
      <div className="flex flex-col gap-2">
        <h2 className="text-[21px] leading-tight">On every phone you use</h2>
        <p className="max-w-[44em] text-[15px] leading-relaxed text-pretty text-(--soft)">Sign in with your face or fingerprint. Your players are saved as you go, locked so that only you can read them, and there on your laptop too.</p>
      </div>
      <LinkButton href="#/account" className="self-start max-sm:w-full">
        Save my players
      </LinkButton>
    </section>
  );
}
