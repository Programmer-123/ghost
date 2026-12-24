# A match read from one phone behind the court

Nobody taps anything in. The reader (not in this folder yet) turns the video into a file: a line for every point, with the
ball's flights over the court in metres. This folder turns that file into the same `Match` the tapping screen makes, so
the report in `app/game` works on it unchanged.

| File | What it does |
| --- | --- |
| `film.ts` | The file's shape, reading it safely, and turning it into a `Match`. `SURE` is where it starts asking. |
| `film-page.tsx` | The page: where the points went, "Who won it?" for the unsure ones, every point played back. |
| `replay.tsx` | One point on a drawn court. Only flights the code followed are drawn. |
| `land-map.tsx` | Where serves and shots were seen to land, and the points won for each third of the service box. On the test matches the third was the same as SwingVision's own mark for 109 of 124 serves. |
| `fit.ts` | Uses the typed final score to put guesses right. Tested, not on the page: on real matches it helped less than asking. |

**Not wired in yet.** No route opens `FilmPage`, and nothing uploads a video. Where an hour of video gets worked through is
still to be decided, and the privacy page has to say so first.

**What is what.** Flights and landings are measured from the video. Who won, how it ended and which shot it was are read by
Claude from what was measured, never by guessing a number. The page says READ FROM THE VIDEO, and TAPPED BY HAND stays for
matches somebody tapped.

**Who is who.** `us` is always the end the player began the video at. A point after a change of ends says `turned`, and
`endOf` gives the end they stand at for it. `score` is the game score the reader worked out as the point began.

**How right it is (23 Dec 2026).** Three matches found online, ordinary HD, against the scoreboard in each video, which the
reader never sees. The first had never been used for anything before; the other two are read with settings from each other.

| Match | Phone | Points found | Added by mistake | Right about who won | Asks about | Right after that |
| --- | --- | --- | --- | --- | --- | --- |
| Hard court, day | 3.9 m up | 23 of 24 | 2 | 21 | 5 | 22 |
| Clay, day | 3.2 m up | 89 of 96 | 0 | 74 | 33 | 86 |
| Hard court, night | 1.6 m up | 70 of 70 | 2 | 60 | 20 | 65 |

How a point ended (in, out or in the net) is weaker: the same as the filming app's own marks on 134 of 187. No match filmed
in 4K, and none of our own, has been tried.
