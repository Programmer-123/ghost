"use client";

// The way to everything else, from every screen: the header that stays at the top, and the menu it opens. The name goes
// to the front page, whoever's phone it is, or to their own page when it was opened from a Home Screen icon. The menu
// opens over the screen, so a form half filled in or a video half marked is still there when it's closed. A new part of
// the site that a person can open by itself gets a line here.

import { useCallback, useId, useState, type ReactNode } from "react";
import { ArrowLeft, Menu as MenuIcon, X } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { KEPT_HREF, PAGES, pageHref } from "../front/pages";
import { pickUps, standing } from "../front/pick-up";
import { useKeep } from "../keep/client";
import { AccountLink } from "../keep/links";
import { KEEPING } from "../keep/on";
import { shortWords } from "../keep/words";
import { Label, RowLink } from "./bits";
import { BRAND } from "./brand";
import type { Plan, Store } from "./plan";
import { capital, shotWords } from "./words";

type Props = {
  /** This phone has a coach's players or teams on it. */
  players: boolean;
  /** How many of them need the coach. */
  waiting: number;
  /** Where that is worth saying in the header: not on the list, which says it itself. */
  due: boolean;
  /** A coach's screen, on a site where they can sign in and save (app/keep). */
  account: boolean;
  mine: Store;
  /** The plan opened last, which this phone may not have kept yet. */
  seen: Plan | null;
  /** Opened from an icon on the Home Screen, where the plain address is their own page and not the front page. */
  inside: boolean;
};

const need = (n: number) => `${n} ${n === 1 ? "needs" : "need"} you`;

/** Stays in reach on a long page. Tapping the name when it has nowhere to go still goes to the top. */
export function Header({ players, waiting, due, account, mine, seen, inside }: Props) {
  const [open, setOpen] = useState(false);
  const close = useCallback(() => setOpen(false), []);
  const list = players && (
    <a href="#/players" className="ghost-inlineLink">
      <span className={cn(due && "max-sm:sr-only")}>Players</span>
      {due && <span className="text-foreground">{need(waiting)}</span>}
    </a>
  );
  return (
    <header className="sticky top-0 z-20 bg-black pt-[env(safe-area-inset-top)]">
      <div className="mx-auto flex h-14 w-full max-w-[1240px] items-center justify-between gap-3 px-(--ghost-gutter) sm:h-16">
        <a href={inside ? "#" : pageHref("front")} onClick={() => window.scrollTo(0, 0)} className="site-brand" aria-label={`${BRAND}, ${inside ? "home" : "front page"}`}>
          {BRAND.toUpperCase()}
        </a>
        <nav aria-label="Main" className="flex shrink-0 items-center gap-4 max-[380px]:gap-0 sm:gap-7">
          {KEEPING && account ? <AccountLink players={players}>{list}</AccountLink> : list}
          <button type="button" aria-haspopup="dialog" aria-expanded={open} aria-label="Menu" onClick={() => setOpen(true)} className="ghost-inlineLink min-w-11 justify-end">
            <span className={cn(players && "max-[380px]:hidden")}>Menu</span>
            <MenuIcon aria-hidden className={cn("size-5 stroke-[1.25]", players ? "min-[381px]:hidden" : "hidden")} />
          </button>
        </nav>
      </div>
      {open && <Menu players={players} waiting={waiting} account={account} mine={mine} seen={seen} inside={inside} onClose={close} />}
    </header>
  );
}

function Menu({ players, waiting, account, mine, seen, inside, onClose }: Omit<Props, "due"> & { onClose: () => void }) {
  const title = useId();
  // The browser's own dialog: it keeps the keyboard inside, and gives it back to the button when it closes.
  const show = useCallback((box: HTMLDialogElement | null) => {
    if (box && !box.open) box.showModal();
  }, []);
  const plans = pickUps(mine, seen);
  return (
    <dialog ref={show} aria-labelledby={title} onClose={onClose} className="fixed inset-0 m-0 h-full max-h-none w-full max-w-none overflow-auto overscroll-contain border-0 bg-black p-0 text-foreground">
      <div className="mx-auto flex min-h-full w-full max-w-[1240px] flex-col gap-8 px-(--ghost-gutter) pt-[env(safe-area-inset-top)] pb-[max(28px,env(safe-area-inset-bottom))]">
        <div className="flex h-14 shrink-0 items-center justify-between gap-4 sm:h-16">
          <h2 id={title}>
            <Label>Menu</Label>
          </h2>
          <Button variant="outline" onClick={onClose} aria-label="Close the menu" className="size-11 p-0!">
            <X aria-hidden />
          </Button>
        </div>
        {/* A line for the screen that's already open changes no address, so a tap on any of them closes the menu. */}
        <nav aria-label="Everything" onClick={(e) => (e.target as Element).closest("a") && onClose()} className="grid grid-cols-[minmax(0,1fr)] gap-8 lg:grid-cols-2 lg:gap-x-20">
          {(players || (KEEPING && account)) && (
            <Group title="Coaching">
              {players && (
                <>
                  <Line href="#/players" more={waiting > 0 ? need(waiting) : undefined}>Your players</Line>
                  <Line href="#/new">Set up a player</Line>
                  <Line href="#/new-team">Set up a team</Line>
                  <Line href="#/details">Your details</Line>
                </>
              )}
              {KEEPING && account && <AccountLine />}
            </Group>
          )}
          {plans.length > 0 && (
            <Group title="Your practice">
              {plans.map(({ plan, href }) => (
                <Line key={plan.id} href={href} more={capital(standing(plan))}>
                  {capital(shotWords(plan))}
                </Line>
              ))}
            </Group>
          )}
          <Group title="Practise">
            <Line href="#/my-shot">Pick your own shot</Line>
            <Line href="#/ghosting">Ghosting, called out loud</Line>
            <Line href="#/live">Practise with live cues</Line>
          </Group>
          <Group title="From a video">
            <Line href="#/film">Count a video</Line>
            <Line href="#/shots">Find the backhands</Line>
            <Line href="#/swing">Compare two swings</Line>
            <Line href="#/filming">Where to put the phone</Line>
          </Group>
          <Group title={BRAND}>
            <Line href={pageHref("front")}>Front page</Line>
            {(["coach", "play", "team"] as const).map((id) => (
              <Line key={id} href={pageHref(id)}>{PAGES[id].title.replace(`${BRAND} for`, "For")}</Line>
            ))}
            {!inside && <Line href="#/app">Put it on your Home Screen</Line>}
            {KEPT_HREF && <Line href={KEPT_HREF}>What stays on your phone</Line>}
          </Group>
        </nav>
      </div>
    </dialog>
  );
}

/** Where a coach signs in, and sees whether their players are saved. */
function AccountLine() {
  const words = shortWords(useKeep());
  const out = words === "Sign in";
  return <Line href="#/account" more={out ? undefined : words}>{out ? "Sign in" : "On every phone you use"}</Line>;
}

const Group = ({ title, children }: { title: string; children: ReactNode }) => (
  <section className="flex flex-col gap-3">
    <Label>{title}</Label>
    <div className="flex flex-col">{children}</div>
  </section>
);

const Line = ({ href, more, children }: { href: string; more?: string; children: ReactNode }) => (
  <RowLink href={href} className="min-h-14! py-2!">
    <span className="flex flex-wrap items-baseline justify-between gap-x-4">
      <span className="text-[18px] leading-snug">{children}</span>
      {more && <span className="text-[14px] text-(--soft)">{more}</span>}
    </span>
  </RowLink>
);

/** The screen this one belongs to, at the top of every screen that has one. */
export const Back = ({ href, children, className }: { href: string; children: ReactNode; className?: string }) => (
  <a href={href} className={cn("ghost-inlineLink self-start", className)}>
    <ArrowLeft aria-hidden className="size-4" /> {children}
  </a>
);
