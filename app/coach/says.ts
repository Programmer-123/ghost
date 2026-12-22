// The messages a coach sends most, in their own words: written once, kept on their phone, and used for everyone, with
// the player's name and numbers dropped in. What a coach changes is only the part that's theirs. The page adds what to
// do next and the link after it, so no wording can lose those, and a wording with no name or number in it still reads as
// one. No React and nothing imported but types, so says.test.ts can run it and words.ts can use it.

import type { SayId } from "./plan";

/** What can be dropped in, as it's written in the wording. */
export const BLANKS = ["name", "shot", "last count", "first count", "what went well"] as const;
export type Blank = (typeof BLANKS)[number];
/** What goes in each for one player. One with nothing to say is left out, or "". */
export type Values = Partial<Record<Blank, string>>;

type Say = { title: string; when: string; ours: string; blanks: readonly Blank[] };
export const SAYS: Record<SayId, Say> = {
  quiet: { title: "When it's gone quiet", when: "No count for a week or more", ours: "Hi [name], how's the [shot] going?", blanks: ["name", "shot", "last count"] },
  retest: { title: "Time to count again", when: "Their re-test is due", ours: "Hi [name], your first [shot] count was [first count]. It's time to count again and see if it moved.", blanks: ["name", "shot", "first count"] },
  // What went well is a count, worked out from theirs, so the praise can't say more than the numbers do.
  praise: { title: "When it's going well", when: "A good count, or a re-test that went up", ours: "Hi [name], [what went well]. Keep it going.", blanks: ["name", "what went well"] },
};

const BLANK = /\[\s*([^[\]]*?)\s*\]/g;
const known = (inside: string) => BLANKS.find((b) => b === inside.toLowerCase().replace(/\s+/g, " "));
const blanksIn = (text: string) => [...text.matchAll(BLANK)].map(([all, inside]) => ({ all, blank: known(inside) }));
/** Anything in brackets that isn't one of ours, which goes out just as it was typed. */
export const strangers = (text: string) => blanksIn(text).flatMap(({ all, blank }) => (blank ? [] : [all]));

const capital = (s: string) => s.slice(0, 1).toUpperCase() + s.slice(1);
const opens = (before: string) => /(^|[.!?\u2026]\s*|\n\s*)$/.test(before);

/** A wording with one player's blanks filled in. A player with no name is just left out of it, and a sentence that needs
 *  a number they haven't got goes, so what's left always reads as a message. "" when nothing is. */
export function fill(text: string, values: Values): string {
  const called = values.name ? text : nobody(text);
  const said = called
    .split(/(?<=[.!?\u2026])(?=\s)|(?=\n)/)
    .filter((sentence) => blanksIn(sentence).every(({ blank }) => !blank || values[blank]))
    .join("");
  return said
    .replace(BLANK, (all: string, inside: string, at: number) => {
      const blank = known(inside);
      if (!blank) return all;
      const value = values[blank] ?? "";
      return blank !== "name" && opens(said.slice(0, at)) ? capital(value) : value;
    })
    .trim();
}
/** The same words said to nobody by name: "Hi [name], how's it going?" is "Hi, how's it going?". */
function nobody(text: string): string {
  const said = text.replace(/,?[^\S\n]*\[\s*name\s*\](?=\s*(?:[.!?\u2026\n]|$))/gi, "").replace(/[^\S\n]*\[\s*name\s*\]/gi, "").replace(/^[\s,;:]+/, "");
  return /^\s*\[\s*name\s*\]/i.test(text) ? capital(said) : said;
}

/** Two parts of a message as one, with a full stop between them when the first has nothing at its end. */
export const joinUp = (first: string, then: string) => (!then ? first : !first ? then : `${first}${/[\p{L}\p{N}"'\u2019)]$/u.test(first) ? "." : ""} ${then}`);
