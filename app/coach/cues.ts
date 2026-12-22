// What a coach might see in a shot, and one thing to say about each: a list to pick from, so nobody has to type
// courtside. The words are only a start. The coach picks one and can change it before a player sees it, and nothing
// here says a player has the fault. The cards are in cues/, one file for each sport, loaded when a form opens. No
// React, so cues.test.ts can run it.

import type { Shot } from "../ghost/target/shots";
import { FIXES, type FixId } from "./fixes";
import type { Plan } from "./plan";
import { sportOf } from "./sport";
import { spotOf } from "./spots";

/** One thing to see, and one thing to say. `when` = where it applies, or where other coaches would say something else. */
export type Card = { id: string; fault: string; cue: string; when: string; /** Its own drill, if it has one. */ drill: string; /** Balls to hit at this shot, for a card with no drill of its own. */ feed: string; /** One of the nine that links leave out. */ fix: FixId | null; /** Which shot it is for, where the list has more than one. */ shot?: string };
type Kept = { id: string; fault: string; cue: string; when: string; drill: string; shots: string[]; words: string[]; side: "forehand" | "backhand" | "either" };

const LIBRARY: Record<string, () => Promise<{ default: unknown }>> = {
  squash: () => import("./cues/squash.json"),
  tennis: () => import("./cues/tennis.json"),
  golf: () => import("./cues/golf.json"),
  badminton: () => import("./cues/badminton.json"),
  cricket: () => import("./cues/cricket.json"),
};
/** Shots only one sport has, for a coach who types the shot and not the sport. Tennis and golf are told in sport.ts. */
const TELLS: readonly [RegExp, string][] = [
  [/\b(badminton|shuttle|shuttlecock|net (shot|kill|brush)|(backhand|forehand|punch) clear|jump smash)\b/, "badminton"],
  [/\b(cricket|bowling|batting|forward defence|cover drive|off drive|on drive|(pull|sweep|hook|cut|flick) shot|leg spin|off spin|googly|yorker)\b/, "cricket"],
];

/** The nine squash fixes as a coach would see them, rather than as what to do about them. */
const SEEN: Record<FixId, string> = {
  turn_shoulders_more: "Shoulders not turning enough",
  turn_shoulders_less: "Body opening up to the front wall",
  contact_forward: "Hitting it too late",
  contact_back: "Rushing, and hitting it too early",
  straighten_elbow: "Arm cramped at the hit",
  bend_elbow: "Arm stiff at the hit",
  close_stance: "Feet facing the front wall",
  firm_wrist: "Racket face wobbling",
  hold_wrist_cock: "Racket head dropping too early",
};
const LATE = (f: { id: FixId }) => Number(f.id === "contact_forward"); // the one of the nine a coach says most
const NINE: readonly Card[] = [...FIXES].sort((a, b) => LATE(b) - LATE(a)).map((f) => ({ id: f.id, fault: SEEN[f.id], cue: f.cue, when: "", drill: f.drill, feed: "", fix: f.id }));
/** What a squash coach says most, whatever the shot, so it comes first. */
const FIRST: readonly Card[] = [
  { id: "low", fault: "Standing too tall", cue: "Bend your knees and get down to the ball.", when: "Any low ball, most of all in the front corners", drill: "Hit slow feeds. Get down before you swing, and stay down until the ball has gone.", feed: "", fix: null },
  { id: "room", fault: "Too close to the ball", cue: "Give yourself room to swing.", when: "", drill: "Drop-feed the ball a little wider than feels right, then step in to it.", feed: "", fix: null },
  { id: "reach", fault: "Reaching from too far away", cue: "Get closer to the ball before you swing.", when: "", drill: "Start on the T. Have the ball fed to the corner, and take one more step than you think you need.", feed: "", fix: null },
];

// Something to do on court for a card that has no drill, so picking one never leaves that box empty. Only how to get
// twenty balls at the shot: what to think about is the cue's job.
const ONE = "with just this one thing in mind";
const COURT_FEED: Record<Shot["id"], string> = {
  "straight-drive": `Drop-feed 20 from behind the service box, ${ONE}.`,
  "cross-court-drive": `Drop-feed 20 from behind the service box, ${ONE}.`,
  drop: `Feed yourself 20 short balls near the front wall, ${ONE}.`,
  boast: `Drop-feed 20 from the back corner, ${ONE}.`,
  lob: `Feed yourself 20 from the front corner, ${ONE}.`,
  "volley-drive": `Feed yourself 20 high balls near the service line, ${ONE}.`,
  "volley-drop": `Feed yourself 20 high balls near the service line, ${ONE}.`,
};
/** The same for a shot in words, by the name a card gives it. The first that fits. */
const WORD_FEED: Record<string, readonly [RegExp, string][]> = {
  tennis: [
    [/return/, `Have 20 easy serves hit to you, ${ONE}.`],
    [/serve/, `Hit 20 serves at half pace, ${ONE}.`],
    [/volley/, `Have 20 easy balls fed to you at the net, ${ONE}.`],
    [/./, `Drop-feed 20 from the baseline, ${ONE}.`],
  ],
  golf: [
    [/chip|pitch|bunker|wedge/, `Play 20 from the same spot, ${ONE}.`],
    [/./, `Hit 20 at half pace, ${ONE}.`],
  ],
  badminton: [
    [/serve/, `Hit 20 serves in a row, ${ONE}.`],
    [/./, `Have 20 easy shuttles fed to you, ${ONE}.`],
  ],
  cricket: [
    [/bowl|spin|googly|arm ball/, `Bowl 20 at half pace, ${ONE}.`],
    [/./, `Have 20 slow balls thrown to you, ${ONE}.`],
  ],
};
const FEEDS = new Set([...Object.values(COURT_FEED), ...Object.values(WORD_FEED).flatMap((f) => f.map(([, feed]) => feed))]);
/** Whether a drill is one of these, rather than the coach's own words. */
export const isFeed = (drill: string) => FEEDS.has(drill);

const feedFor = (sport: string | null, shot: string) => WORD_FEED[sport ?? ""]?.find(([shots]) => shots.test(shot))?.[1] ?? "";

const flat = (s: string) => ` ${s.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim()} `;
/** How well a name fits what the coach typed: its length if it is in there. Better at the end, since a "second serve
 *  return" is a return, and better still when it is the shot's own name and not another word for it. */
const fit = (name: string, typed: string, own: 0 | 1) => (flat(name).trim() && typed.includes(flat(name)) ? flat(name).length + (typed.endsWith(flat(name)) ? 6 : 0) + own : 0);
const fits = (c: Kept, typed: string) => Math.max(0, ...c.shots.map((s) => fit(s, typed, 1)), ...c.words.map((w) => fit(w, typed, 0)));

/** The cards for a shot, best first. Empty when there are none for it. */
export function pick(cards: readonly Kept[], aim: Plan["aim"]): Card[] {
  const card = (c: Kept, feed: string): Card => ({ id: c.id, fault: c.fault, cue: c.cue, when: c.when, drill: c.drill, feed: c.drill ? "" : feed, fix: null });
  if (aim.on === "court") {
    const own = cards.filter((c) => (c.shots.includes(aim.shot) || c.shots.includes("any")) && (c.side === "either" || c.side === aim.stroke)).map((c) => card(c, COURT_FEED[aim.shot]));
    // A drive's nine are about the drive. For any other shot the ones made for it come first.
    return [...FIRST, ...(aim.shot === "straight-drive" || aim.shot === "cross-court-drive" ? [...NINE, ...own] : [...own, ...NINE])];
  }
  const spot = spotOf({ aim });
  if (spot) {
    // A ready-made shot names the cards that fit it, so nothing is guessed from its words.
    const own = (c: Kept) => spot.cards.findIndex((s) => c.shots.includes(s));
    const list = cards.filter((c) => own(c) >= 0 && !spot.not?.includes(c.id)).sort((a, b) => own(a) - own(b));
    // Most of the list is this very shot's, so only a card from beside it says which shot it's for.
    return list.map((c) => ({ ...card(c, feedFor(spot.sport, spot.shot)), ...(own(c) > 0 ? { shot: spot.cards[own(c)] === "any" ? "any shot" : spot.cards[own(c)] } : {}) }));
  }
  const typed = flat(aim.shot);
  const other = typed.includes(" backhand ") ? "forehand" : typed.includes(" forehand ") ? "backhand" : null;
  const able = cards.filter((c) => c.side !== other).map((c) => ({ c, fits: fits(c, typed) }));
  const best = Math.max(0, ...able.map((a) => a.fits));
  if (!best) return [];
  // The best fits say which shot was meant, and every card for that shot belongs in the list. A card for three shots
  // that fits by one of their names only means that one.
  const meant = new Set(able.filter((a) => a.fits >= best - 1).flatMap((a) => {
    const named = a.c.shots.filter((s) => fit(s, typed, 1) >= best - 1);
    return named.length ? named : a.c.shots;
  }));
  // The ones for every shot come last.
  const list = able.filter((a) => a.c.shots.some((s) => meant.has(s) || s === "any")).sort((a, b) => Number(a.c.shots.includes("any")) - Number(b.c.shots.includes("any")) || b.fits - a.fits).map((a) => a.c);
  const name = (c: Kept) => c.shots.find((s) => meant.has(s));
  const mixed = new Set(list.map(name)).size > 1;
  return list.map((c) => ({ ...card(c, feedFor(libraryOf(aim), name(c) ?? typed)), ...(mixed ? { shot: name(c) ?? "any shot" } : {}) }));
}

/** Which file has a shot's cards. */
export function libraryOf(aim: Plan["aim"]): string | null {
  if (aim.on === "court") return "squash";
  if (spotOf({ aim })?.cards.length === 0) return null;
  const typed = flat(aim.shot);
  const named = Object.keys(LIBRARY).find((s) => s !== "squash" && typed.includes(` ${s} `)) ?? TELLS.find(([shots]) => shots.test(typed))?.[1];
  // The sport they picked, or else what their words give away. In "other" only a sport they name has cards.
  const sport = aim.sport && aim.sport !== "other" ? aim.sport : (named ?? sportOf({ aim }));
  return sport in LIBRARY && sport !== "squash" ? sport : null;
}

export async function cardsOf(library: string): Promise<readonly Kept[]> {
  const load = LIBRARY[library];
  return load ? ((await load()).default as Kept[]) : [];
}
