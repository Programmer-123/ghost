"use client";

// A line at the top of the page, and of a count, when this browser is refusing to keep what it's given (../ghost/saving), which it
// does without telling anybody. What's on the screen is still there to send or save until the page closes.

import { useEffect } from "react";
import { PLANS_KEY } from "./plan";
import { useNotKept } from "./use-page";

const WAY_OUT = "A private tab or a full phone can do this.";

export function NotKept({ className }: { className?: string }) {
  const what = useNotKept();
  // A laptop asks before it closes the page. An iPhone doesn't, which is why it says so here too.
  useEffect(() => {
    if (!what) return;
    const ask = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", ask);
    return () => window.removeEventListener("beforeunload", ask);
  }, [what]);
  if (!what) return null;
  const refused = what.split(" ");
  const coach = refused.includes(PLANS_KEY); // a player's own phone has a count to send, and no copy to save
  const match = refused.some((r) => r.startsWith("ghost.game.")); // a match being tapped in (../game/match)
  const photo = refused.every((r) => r === "photo");
  const pictures = refused.every((r) => r === "pictures" || r === "checks" || r === "photo");
  return (
    <div role="alert" className={className}>
      <p className="border border-destructive px-4 py-3 text-[14.5px] leading-relaxed text-pretty">
        {photo ? "This browser isn't keeping your photo. It goes when you close this page." : pictures ? "This browser isn't keeping swing pictures. They go when you close this page, so send them first." : match ? "This browser isn't saving. Send this match before you close this page, or it's lost." : coach ? "This browser isn't saving. What you've changed goes when you close this page." : "This browser isn't saving. Send your count before you close this page, or it's lost."} {WAY_OUT}
        {coach && (
          <>
            {" "}
            <a href="#/players" className="underline underline-offset-4">
              Save a copy of your players
            </a>
            .
          </>
        )}
      </p>
    </div>
  );
}
