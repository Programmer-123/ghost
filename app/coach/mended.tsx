"use client";

// What is shown when a screen breaks. Without it one bad name, or one browser that lacks something, leaves a black page
// with no way back, which looks as if every player has been lost.

import { Component, type ReactNode } from "react";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ghost/controls";
import { DISPLAY, LinkButton } from "./bits";

type At = string | null;
export class Mended extends Component<{ /** The address. Another one is another try. */ at: At; children: ReactNode }, { broken: boolean; at: At }> {
  state = { broken: false, at: this.props.at };

  static getDerivedStateFromError() {
    return { broken: true };
  }
  /** Not a `key`, which would start every screen again, and lose what is half chosen on it, whenever the address moves. */
  static getDerivedStateFromProps({ at }: { at: At }, was: { at: At }) {
    return at === was.at ? null : { at, broken: false };
  }

  render() {
    if (!this.state.broken) return this.props.children;
    return (
      <div role="alert" className="mx-auto flex w-full max-w-[640px] flex-1 flex-col justify-center gap-5 px-(--ghost-gutter) py-16">
        <h1 className={cn(DISPLAY, "text-[clamp(36px,10vw,56px)] leading-[1.02]")}>This screen broke.</h1>
        <p className="text-[16px] leading-relaxed text-(--soft)">That&apos;s our fault, not yours. The players and counts on this phone are still here.</p>
        <div className="flex flex-wrap gap-2">
          <Button onClick={() => window.location.reload()} className="h-14 px-7!">
            Try again
          </Button>
          <LinkButton variant="outline" href="#/players" className="h-14">
            Go to the start
          </LinkButton>
        </div>
      </div>
    );
  }
}
