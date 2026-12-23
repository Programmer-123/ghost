# A match read from one phone behind the court

Nobody taps anything in. The reader (not in this folder yet) turns the video into a file: a line for every point, with the
ball's flights over the court in metres. This folder turns that file into the same `Match` the tapping screen makes, so
the report in `app/game` works on it unchanged.

| File | What it does |
| --- | --- |
| `film.ts` | The file's shape, reading it safely, and turning it into a `Match`. `SURE` is where it starts asking. |
| `film-page.tsx` | The page: where the points went, "Who won it?" for the unsure ones, every point played back. |
| `replay.tsx` | One point on a drawn court. Only flights the code followed are drawn. |
| `land-map.tsx` | Where serves and shots were seen to land. |
| `fit.ts` | Uses the typed final score to put guesses right. Tested, not on the page: on real matches it helped less than asking. |

**Not wired in yet.** No route opens `FilmPage`, and nothing uploads a video. Where an hour of video gets worked through is
still to be decided, and the privacy page has to say so first.

**What is what.** Flights and landings are measured from the video. Who won, how it ended and which shot it was are read by
Claude from what was measured, never by guessing a number. The page says READ FROM THE VIDEO, and TAPPED BY HAND stays for
matches somebody tapped.

**How right it is (23 Dec 2026).** Two matches found online, each read with settings taken only from the other, against the
scoreboard in the video: who won 58 of 70 and 71 of 96 by itself; 65 of 70 and 90 of 96 once the 21 and 38 it was unsure of
are answered. How points ended (net, long, wide, winner) hasn't been checked one by one. No match filmed in 4K, and none
of our own, has been tried.
