// Every address a stranger can be sent, and what a chat or a search shows for it: the four pages anyone can open, and one
// small address for each kind of link. The part of a link after "#" never reaches the site, so without its own address
// every link would show the same preview. No React, so the static build, the picture maker and the tests can read it.

export const PAGE_IDS = ["front", "coach", "play", "team"] as const;
export type PageId = (typeof PAGE_IDS)[number];
export const LINK_IDS = ["plan", "counts", "result", "team", "drill", "match"] as const;
export type LinkId = (typeof LINK_IDS)[number];

export type Card = {
  /** Its folder on the static site, from the front page. */
  path: string;
  title: string;
  about: string;
  /** The picture's file name, and its words: | starts a line, *orange*, _grey_. */
  picture: string;
  art: string;
};

export const PAGES: Record<PageId, Card> = {
  front: {
    path: "",
    title: "Regroove: is your practice working?",
    about: "Pick one thing to fix. Count how many shots go in now, and again in two weeks. See if it moved, or if it could just be luck.",
    picture: "preview.png",
    art: "Is your|practice|*working?*",
  },
  coach: {
    path: "coach/",
    title: "Regroove for coaches",
    about: "Set one fix for a player, count their shot before and after, and send them the number. On your phone, with no app and no login.",
    picture: "preview-coach.png",
    art: "Show players|if it's really|*working.*",
  },
  play: {
    path: "play/",
    title: "Regroove for players",
    about: "Count one shot now and again in two weeks, and see if it moved. On your phone, with no app and no login.",
    picture: "preview-play.png",
    art: "Make your|practice|*count.*",
  },
  team: {
    path: "team/",
    title: "Regroove for teams",
    about: "One link for the whole team. Everyone counts the same shot, and you see if the team moves. No app, no login.",
    picture: "preview-team.png",
    art: "One link|for the|*whole team.*",
  },
};

export const LINKS: Record<LinkId, Card> = {
  plan: {
    path: "plan/",
    title: "Your one thing to work on",
    about: "From your coach. See what to change, where to aim, and count how many go in. No app, no login.",
    picture: "preview-plan.png",
    art: "Your one|thing to|*work on.*",
  },
  counts: {
    path: "count/",
    title: "A count from your player",
    about: "Open it where you keep your players, and it's added to theirs.",
    picture: "preview-count.png",
    art: "A count|from your|*player.*",
  },
  result: {
    path: "result/",
    title: "Before and after",
    about: "The same shot, counted before the fix and counted again.",
    picture: "preview-result.png",
    art: "The same shot,|counted _before_|and *after.*",
  },
  team: {
    path: "join/",
    title: "How many can you get in?",
    about: "Your team is counting the same shot. Put in your name and count yours. No app, no login.",
    picture: "preview-join.png",
    art: "How many|can you|*get in?*",
  },
  drill: {
    path: "drill/",
    title: "Your movement drill",
    about: "Your phone calls where to go, and keeps the time and the rest. Turn the sound up. No app, no login.",
    picture: "preview-drill.png",
    art: "Your phone|calls it.|*You move.*",
  },
  match: {
    path: "match/",
    title: "Point by point",
    about: "Tap how each point ends, or see how they all did. The score keeps itself. No app, no login.",
    picture: "preview-match.png",
    art: "Tap how|each point|*ends.*",
  },
};

/** True on the static site, which has a real folder for each page. The app and the one-file preview have only "#". */
const FOLDERS = process.env.SITE_FOLDERS === "1";

/** Where a page is, from any page of the site. The front page has a name of its own, because a coach who has players
 *  gets them at the plain address. */
export const pageHref = (id: PageId): string => (id === "front" ? "#/about" : FOLDERS ? PAGES[id].path : `#/${id}`);

/** What stays on your phone, in full. site/build.mjs writes that page, so only the public site has it. */
export const KEPT_HREF: string | null = FOLDERS ? "privacy/" : null;

/** A page's whole address, to send to someone. `base` is where the site is. */
export const pageUrl = (id: PageId, base: string): string => (FOLDERS ? new URL(PAGES[id].path, base).href : id === "front" ? base.replace(/#.*$/, "") : new URL(pageHref(id), base).href);

/** The address of a plan, a count, a result or a team, which is all in the part after "#". */
export function linkUrl(what: LinkId, code: string, base: string): string {
  return new URL(`${FOLDERS ? LINKS[what].path : ""}#${what}=${code}`, base).href;
}
