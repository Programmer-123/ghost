// Sign-in and saving across devices, on or off for the whole page. scripts/build-coach-site.mjs turns each on when
// site/address.json does (`saving` and `posting`); without that, none of it is in the page. These are for a word or a
// button here and there. What brings a whole part of it in asks `process.env.COACH_KEEP === "on"` itself, at the place:
// the build leaves a part out only when it can see that from the one file.

export const KEEPING = process.env.COACH_KEEP === "on";
/** A player's count goes to their coach by itself, when the coach is signed in. The build allows it only with the saving. */
export const POSTING = process.env.COACH_POST === "on";
