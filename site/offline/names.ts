// What the worker, the page and the off switch have to agree on.

/** Everything the site keeps on a phone so it opens with no signal is in a cache whose name starts with this. What a coach
 *  or a player has typed or counted is never in one: that is in localStorage and the page's own databases. */
export const OURS = "regroove-";
/** The pages, scripts, styles, fonts and pictures. A new number whenever the layout inside changes. */
export const SITE_CACHE = "regroove-site-1";
/** The body tracker keeps its own files (app/swing). The worker only reads them, from any cache that starts with this. */
export const TRACKER_CACHE = "regroove-tracker-";

/** release.json, which the build writes: every file of one release with its fingerprint. */
export type Release = { on: true; id: string; files: Record<string, string>; pages: string[] };
/** What release.json says once the off switch has been used. */
export type Off = { on: false };

/** From the page to the worker: is there a newer release? The answer is the newest one whole on this phone. */
export type Ask = { regroove: "look" };
export type Answer = { regroove: "kept"; id: string } | { regroove: "off" };

/** Every page says which release it belongs to. */
export const idOf = (html: string) => /<meta name="regroove-release" content="([0-9a-f]+)">/.exec(html)?.[1] ?? null;
