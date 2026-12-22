"use client";

// How to put it on a Home Screen: one button where the browser offers it, and Apple's own steps where it doesn't. On an
// iPhone the Home Screen version keeps its own storage, so this also says how to bring players and counts across.

import { useEffect, type ReactNode } from "react";
import { Plus, SquareArrowOutUpRight } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { BRAND } from "../coach/brand";
import { DISPLAY, LinkButton } from "../coach/bits";
import { KeepCopy } from "../coach/keep-copy";
import type { Store } from "../coach/plan";
import { go, swap } from "../coach/use-page";
import { useKeep } from "../keep/client";
import { KEEPING } from "../keep/on";
import { iconCode, readIcon } from "./carry";
import { askToAdd, useAdded, useApple, useDevice, useInside, useWay, type Way } from "./phone";

const Step = ({ children }: { children: ReactNode }) => (
  <li className="grid grid-cols-[34px_1fr] items-baseline border-t py-4 [counter-increment:step] last:border-b before:text-[24px] before:leading-none before:font-extralight before:text-(--faint) before:content-[counter(step)]">
    <span className="text-[16px] leading-relaxed text-pretty text-(--soft) [&_b]:font-normal [&_b]:text-foreground">{children}</span>
  </li>
);

/** Every tap, in the words on the phone's own screen. */
function Steps({ way, what }: { way: Way; what: string }) {
  if (way === "share") {
    return (
      <ol className="flex flex-col">
        <Step>
          Tap <b>Share</b>, the box with an arrow. Can&apos;t see it? It&apos;s in the menu button at one end of the address.
        </Step>
        <Step>
          Tap <b>Add to Home Screen</b>. It may be further down, or under <b>View More</b>.
        </Step>
        <Step>
          Leave <b>Open as Web App</b> on, if it&apos;s there, and tap <b>Add</b>.
        </Step>
        <Step>
          Open {BRAND} from your Home Screen once while you have signal. That&apos;s when your {what} keeps it for later.
        </Step>
      </ol>
    );
  }
  if (way === "file") {
    return (
      <ol className="flex flex-col">
        <Step>
          In Safari&apos;s menu bar, open <b>File</b> and choose <b>Add to Dock</b>.
        </Step>
        <Step>
          Open {BRAND} from the Dock once while you&apos;re online. That&apos;s when your {what} keeps it for later.
        </Step>
      </ol>
    );
  }
  return (
    <ol className="flex flex-col">
      <Step>Open your browser&apos;s menu, the dots or lines near the address.</Step>
      <Step>
        Tap <b>Add to Home screen</b> or <b>Install</b>.
      </Step>
    </ol>
  );
}

/** `icon` is what a player takes with them, in this screen's own address, which is the one an iPhone's icon opens. */
export function AddScreen({ icon, store, mine, own, onStore }: { icon?: string; store: Store; mine: Store; /** Players of their own on this phone. */ own: boolean; onStore: (s: (was: Store) => Store) => void }) {
  const [way, what, apple, inside, added] = [useWay(), useDevice(), useApple(), useInside(), useAdded()];
  const signed = useKeep().signed;
  const code = iconCode(mine);
  useEffect(() => {
    if (apple && !inside && icon === undefined && code) swap(`icon=${code}`);
  }, [apple, inside, icon, code]);

  const plans = readIcon(icon ?? "");
  const counts = plans.reduce((n, p) => n + p.counts.length, 0);
  const screen = way === "file" ? "Dock" : "Home Screen";
  return (
    <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-10 px-(--ghost-gutter) pt-6 pb-12 lg:grid-cols-2 lg:gap-x-20">
      <div className="flex flex-col gap-5">
        <h1 className={cn(DISPLAY, "text-[clamp(44px,12.4vw,76px)] leading-[0.98] text-balance")}>{inside ? `It's on your ${what}.` : added ? "It's on there." : `Put it on your ${screen}.`}</h1>
        <p className="max-w-[31em] text-[17px] leading-relaxed text-pretty text-(--soft)">
          {inside
            ? "You're in it. It opens, counts and saves with no signal."
            : added
              ? "Look for the orange line. It opens, counts and saves with no signal, and everything on this phone is in it."
              : `Then it opens like an app, and it counts and saves with no signal. No app store and no login.${apple && way === "share" ? ` Your ${what} won't clear it if you're away for a week, as it can in Safari.` : ""}`}
        </p>
        {inside || added ? (
          <LinkButton href="#" className="h-14 self-start px-7! max-sm:w-full">
            Carry on
          </LinkButton>
        ) : (
          way === "button" && (
            <Button onClick={() => void askToAdd()} className="h-14 self-start px-7! max-sm:w-full">
              <Plus aria-hidden /> Add {BRAND}
            </Button>
          )
        )}
      </div>

      {!inside && !added && way !== "button" && (
        <div className="flex flex-col gap-10">
          {KEEPING && apple && own && (
            <section className="flex flex-col gap-4">
              <h2 className="text-[21px] leading-tight">{signed ? "Your players come with you." : "First, save your players."}</h2>
              <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">
                Your {what} keeps the {screen} version apart from Safari, so it starts empty. {signed ? "" : "Save your players here. Then "}
                {signed ? "Open" : "open"} {BRAND} from your {screen} and sign in, and they&apos;re all there.
              </p>
              {!signed && (
                <LinkButton variant="outline" href="#/account" className="self-start max-sm:w-full">
                  Save my players
                </LinkButton>
              )}
            </section>
          )}
          {!KEEPING && apple && own && (
            <section className="flex flex-col gap-4">
              <h2 className="text-[21px] leading-tight">First, make a copy of your players.</h2>
              <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">
                Your {what} keeps the {screen} version apart from Safari, so it starts empty. Save a copy to Files here. Then open {BRAND} from your {screen} and tap Bring back a copy.
              </p>
              <KeepCopy store={store} onStore={onStore} brief />
            </section>
          )}
          <section className="flex flex-col gap-4">
            <h2 className="text-[21px] leading-tight">{apple && own ? "Then add it." : plans.length ? "Add it from this page." : way === "menu" ? "From your browser's menu." : "How to add it."}</h2>
            {plans.length > 0 && apple && (
              <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">
                {plans.length === 1 ? "Your plan" : `Your ${plans.length} plans`}
                {counts > 0 && ` and ${counts === 1 ? "the count" : `the ${counts} counts`} you've made`} go with it, as long as you add it from here.
              </p>
            )}
            <Steps way={way} what={what} />
          </section>
          {apple && (
            <section className="flex flex-col gap-3">
              <h2 className="text-[21px] leading-tight">When you&apos;re sent a link</h2>
              <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">
                Links in a chat still open in Safari. Copy the message instead, open {BRAND} from your {screen}, and tap Paste a link.
              </p>
            </section>
          )}
        </div>
      )}
    </div>
  );
}

/** A quiet way there, for the foot of a screen. Nothing once it's open from the Home Screen already. */
export function AddLink({ icon, className }: { icon?: string; className?: string }) {
  const inside = useInside();
  if (inside) return null;
  return (
    <Button variant="ghost" onClick={() => go(icon ? `icon=${icon}` : "/app")} className={cn("self-start px-0!", className)}>
      <SquareArrowOutUpRight aria-hidden /> Put it on your Home Screen
    </Button>
  );
}
