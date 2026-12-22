"use client";

// One team, for its captain: the link and the code that bring everyone in, and who has counted so far. A player's count is
// here once the captain has opened the link that player sent, or by itself when the captain is signed in (../keep).

import { useCallback, useMemo, useState } from "react";
import { Download, Pencil, Trash2 } from "lucide-react";
import { Summary } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { ByHand, DISPLAY, Label, LinkButton, SendBox } from "./bits";
import { BRAND_FILE } from "./brand";
import { drawPoster } from "./poster";
import { fileOf, sendFile } from "./picture";
import { Back } from "./menu";
import { encode, hasTwin, membersOf, peopleIn, sameAim, sortPlans, type Plan, type Store, type Team } from "./plan";
import { PlayerRow } from "./players";
import { easiest, qrPath } from "./qr";
import { ENOUGH, headline, totalOf } from "./record";
import { Slopes } from "./record-page";
import { useAddress } from "../keep/address";
import { useLink } from "./use-page";
import { usePicture } from "./use-stills";
import { capital, coachName, shotWords, targetWords, teamMessage } from "./words";

/** A code to scan, black on white with the white border a camera needs. */
export function Code({ squares, label }: { squares: boolean[][]; label: string }) {
  const n = squares.length + 8;
  return (
    <svg viewBox={`-4 -4 ${n} ${n}`} role="img" aria-label={label} shapeRendering="crispEdges" className="block h-auto w-full max-w-[280px]">
      <rect x={-4} y={-4} width={n} height={n} fill="#fff" />
      <path d={qrPath(squares)} fill="#000" />
    </svg>
  );
}

export function TeamScreen({ team, store, now, from, onDrop }: { team: Team; store: Store; now: number; /** The player whose count has just come in. */ from?: string; onDrop: () => void }) {
  const [sure, setSure] = useState(false);
  const link = useLink();
  const url = link("team", encode(team));
  const members = useMemo(() => sortPlans(membersOf(store, team.id), now), [store, team.id, now]);
  // How it's going is said about the shot they're on now. The ones before it are on the page of every re-test.
  const onIt = members.filter((p) => sameAim(p.aim, team.aim));
  const counted = peopleIn(onIt);
  const [on, before] = [members.filter((p) => !p.ended), members.filter((p) => p.ended)];
  const total = totalOf(onIt, now);
  // A long booking page can make a code too fine to scan, so it goes without one first. The link that's sent has it all.
  const squares = useMemo(() => {
    const { by } = team;
    const less = [by, { phone: by?.phone }, undefined];
    return easiest(less.map((d) => link("team", encode({ ...team, by: d }))));
  }, [team, link]);
  const make = useCallback(async () => (squares ? fileOf(await drawPoster(team, squares), `${BRAND_FILE}-${team.team.name.toLowerCase().replace(/\W+/g, "-")}`, false) : null), [team, squares]);
  const poster = usePicture(make);
  const name = team.team.name;
  const itself = useAddress() !== null; // their counts come here by themselves
  const row = (p: Plan) => <PlayerRow key={p.id} plan={p} now={now} href={`#/p/${p.id}`} fresh={p.id === from} twin={hasTwin(members, p)} />;
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-10 px-(--ghost-gutter) pt-2 pb-12">
      <header className="flex flex-col gap-3">
        <Back href="#/players">Players</Back>
        <h1 className={cn(DISPLAY, "text-[clamp(44px,12.4vw,80px)] leading-[0.98] text-balance wrap-anywhere")}>{name}</h1>
        <p className="text-[15px] leading-relaxed text-(--soft)">
          {capital(shotWords(team))}. {targetWords(team)}.
        </p>
      </header>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-12 lg:grid-cols-2 lg:gap-x-20">
        <section aria-label="Bring them in" className="flex min-w-0 flex-col gap-6">
          <div className="flex flex-col gap-2">
            <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance">One link for all of them.</h2>
            <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">Each player puts in their name, films or taps their balls, and {itself ? "their count comes to you" : "sends you their count"}. Any phone, no app, no login.</p>
          </div>
          <SendBox text={teamMessage(team, members, now, url)} label="Send it to the team" />
          {squares && (
            <div className="flex flex-col gap-4 border-t pt-6">
              <h2 className="text-[21px] leading-tight">Or let them scan it.</h2>
              <Code squares={squares} label={`A code that opens the link for ${name}`} />
              <Button type="button" variant="outline" disabled={!poster} onClick={() => poster && void sendFile(poster)} className="self-start">
                <Download aria-hidden /> Save it for a noticeboard
              </Button>
            </div>
          )}
        </section>

        <section aria-label="Who has counted" className="flex min-w-0 flex-col gap-5">
          <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance">{counted === 0 ? (peopleIn(members) ? "Nobody has counted this shot yet." : "Nobody has counted yet.") : total.rows.length >= ENOUGH ? headline(total) : counted === 1 ? "1 player has counted." : `${counted} players have counted.`}</h2>
          {total.rows.length >= ENOUGH && <Slopes total={total} className="py-2" />}
          {on.length > 0 && <div className="flex flex-col">{on.map(row)}</div>}
          {before.length > 0 && (
            <details open={before.some((p) => p.id === from) || undefined}>
              <Summary>Earlier: {before.length}</Summary>
              <div className="flex flex-col pt-2">{before.map(row)}</div>
            </details>
          )}
          <p className="text-[14px] leading-relaxed text-(--soft)">
            {itself
              ? "Each count lands here by itself when a player finishes it. If somebody sends you a link instead, open it once on this phone."
              : "Open the link each player sends back, once, on this phone. That's what puts them on this list: their count travels inside the link. In the team's chat, anyone else who taps it only sees the count."}
          </p>
          {members.some((p) => p.counts.length > 0) && <span><ByHand /></span>}
        </section>
      </div>

      <footer className="flex flex-wrap items-center gap-x-6 gap-y-1 border-t pt-4">
        <LinkButton variant="ghost" href={`#/new-team/${team.id}`} className="px-0!">
          <Pencil aria-hidden /> Change the shot
        </LinkButton>
        <Button type="button" variant="ghost" className="px-0!" onBlur={() => setSure(false)} onClick={() => (sure ? onDrop() : setSure(true))}>
          <Trash2 aria-hidden /> {sure ? `Tap again to remove ${members.length ? "it and its players" : "it"}` : `Remove ${name}`}
        </Button>
        <Label className="py-2 sm:ml-auto">Counts go to {coachName(team)}</Label>
      </footer>
    </div>
  );
}
