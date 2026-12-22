"use client";

// Sending Regroove to someone, with the right page for who they are, and the short list of pages at the foot of each.

import { useState, useSyncExternalStore } from "react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { SendBox } from "../coach/bits";
import { HEADING, WRAP } from "./look";
import { PAGES, pageHref, pageUrl, type PageId } from "./pages";

const never = () => () => {};
/** Where the site is, for an address to send. Drawn on a server there is none yet. */
export const useBase = () => useSyncExternalStore(never, () => document.baseURI, () => "https://getregroove.com/");

const TO: { page: PageId; who: string; words: string }[] = [
  { page: "front", who: "A friend", words: "Is your practice working? Be the coach for 30 seconds, then count your own shots. No app, no login." },
  { page: "coach", who: "A coach", words: "This could be useful for your players. You set one fix, count their shot, and count it again two weeks later, so you both see if it moved. No app, no login." },
  { page: "team", who: "A team", words: "How about this for our group chat? One link, everyone counts the same shot, and we see if the team moves. No app, no login." },
];

export function Send({ to = "front", title = "Know someone who'd use it?" }: { to?: PageId; title?: string }) {
  const [page, setPage] = useState<PageId>(to);
  const base = useBase();
  const on = TO.find((t) => t.page === page) ?? TO[0];
  return (
    <section className={cn(WRAP, "grid grid-cols-[minmax(0,1fr)] gap-8 pb-16 lg:grid-cols-[1fr_1.4fr] lg:gap-20 lg:pb-24")}>
      <h2 className={HEADING}>{title}</h2>
      <div className="flex min-w-0 flex-col gap-5">
        <Segments aria-label="Who it's for" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-2!">
          {TO.map((t) => (
            <Segment key={t.page} pressed={t === on} onClick={() => setPage(t.page)}>
              {t.who}
            </Segment>
          ))}
        </Segments>
        <SendBox text={`${on.words} ${pageUrl(on.page, base)}`} label="Send it" />
      </div>
    </section>
  );
}

const MORE: [string, string][] = [
  ["Count a video", "#/film"],
  ["Compare two swings", "#/swing"],
  ["Ghosting, called out loud", "#/ghosting"],
];

/** Every page there is, for someone who came in by another door. */
export function Pages({ on }: { on: PageId }) {
  const links: [string, string][] = [
    ...(on === "front" ? [] : ([["What Regroove is", pageHref("front")]] as [string, string][])),
    ...(["coach", "play", "team"] as const).filter((id) => id !== on).map((id): [string, string] => [PAGES[id].title.replace("Regroove for", "For"), pageHref(id)]),
    ...MORE,
  ];
  return (
    <nav aria-label="Other pages" className={cn(WRAP, "pb-8")}>
      <ul className="flex flex-wrap gap-x-8 border-t pt-4">
        {links.map(([name, href]) => (
          <li key={href}>
            <a href={href} className="ghost-inlineLink">
              {name}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
}
