// What a blind check says about itself. It may say a coach's eye found a change; never that the player hits the target
// more, or that the fix is what did it.

import { luck, scoreOf, type Done } from "./trial";

/** The big line, and what it means. */
export function verdictWords({ told, picks }: Pick<Done, "told" | "picks">): { title: string; body: string } {
  const s = scoreOf(picks);
  if (told) return { title: "This one wasn't blind.", body: "You could tell which swings were new, so the number doesn't prove anything. Ask another coach to pick, ideally one who hasn't seen the videos." };
  if (s.means === "few") return { title: "Too few picks to say.", body: `It takes 6 at least, and you made ${s.of}. When you can't tell most of them apart, that's an answer too: the change isn't easy to see yet.` };
  if (s.means === "luck") return { title: "Not clear yet.", body: `Somebody guessing could get this. Either the change is small, or it isn't there in every swing.` };
  const rare = `Guessing gets this far about ${often(luck(s.new, s.of))}.`;
  if (s.means === "new") return { title: "The change shows.", body: rare };
  return { title: "Their old swing was closer.", body: `${rare} The new one may be on its way somewhere else, so look at both again before the next lesson.` };
}

/** A chance as somebody would say it. */
export function often(chance: number): string {
  const n = Math.round(chance * 100);
  return n < 1 ? "less than once in 100 tries" : n === 1 ? "once in 100 tries" : `${n} times in 100 tries`;
}

/** Under its row on the player's page. */
export function rowWords(done: Done | null): string {
  if (!done) return "Pick the better swing without knowing which is new";
  const s = scoreOf(done.picks);
  return done.told ? "Done, but it wasn't blind. Try another coach" : `You picked the new swing ${s.new} of ${s.of} times, not knowing which it was`;
}

/** What a coach can send, when there's something to say. */
export function blindMessage(player: string, done: Done): string | null {
  const s = scoreOf(done.picks);
  if (done.told || s.means !== "new") return null;
  return `${player ? `Hi ${player}, ` : ""}I looked at your old swings and your new ones side by side, without knowing which was which. I picked the new one ${s.new} times out of ${s.of}.${done.cue ? ` "${done.cue}" is showing.` : ""} Keep going.`;
}
