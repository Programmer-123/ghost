# Movement drills, called out loud

A coach picks positions, order, pace, sets and rest, and sends the drill as a link. The player leans their phone somewhere safe; it calls a position, they go there and back with no ball, and it keeps the time and the rest. Squash and tennis.

`#/ghosting` is the coach's page. `/drill/#drill=<code>` is what the player opens. There's no camera: the phone counts what it called, never what the player did, and the page says so.

| File | What it does |
|---|---|
| `drill.ts` | What a drill is, its limits, and the link. A link from outside always goes through `readDrill` |
| `run.ts` | A session as plain state: `tick(run, ms)` gives the next state and what to say. No clock and no sound of its own |
| `courts.ts` | Positions (where the foot lands, not the ball) and lines, in metres, and where to put the phone |
| `presets.ts` | Starting drills |
| `words.ts`, `kept.ts` | Messages and safety words; the last drill and the last 30 sessions, on that phone only |
| `set-up.tsx`, `ghosting-app.tsx`, `run-screen.tsx`, `court.tsx` | The coach's page, the player's page, the page on court, the court picture |

The voice is `app/live/voice.ts`, shared with the live cues.

## What a call is

A tick, then the position. The tick stands for the other player's hit. The body goes just after that hit, not on it: good tennis players split about 0.3 s after it ([seven professionals and 21 juniors](https://pmc.ncbi.nlm.nih.gov/articles/PMC5304278/)), and world-class returners landed about 0.15 s after it ([Mecheri 2019](https://pure.port.ac.uk/ws/portalfiles/portal/12833430/SplitStep_Mecheri2019.pdf)). So the cue is "hop on the tick, go as you land", never "land on the tick". The words start as soon as the voice is ready, about 0.05 s after the tick plus the phone's own delay, because a word takes time to hear. Nobody has tested a caller like this one.

It practises the movement. It doesn't train reading an opponent, because there's nobody to read.

- **At random** shares the calls out evenly, and seldom calls a place twice running.
- **Like a rally** (squash) calls the back most: 10% front, 31% middle, 58% back, split evenly left and right. That's where elite men played their shots from in 41 matches ([Murray and others, 2016](https://repository.mdx.ac.uk/download/426f588f545dffbe76d42233473a4449a81f67ea2685c8bb921a71889da20b56/427298/jss_squash_paper_new_rules.pdf)). It counts shots, not movements, and nobody has counted juniors or club players for us.
- Either way a call comes up to half a second late, so nobody learns to leave on the beat. The set is no longer for it. An older copy of the site plays "like a rally" evenly at random.

## The limits, and whose they are

One call every 3 to 12 seconds, at most 2 minutes a set and 20 minutes of moving. Faster than 4 seconds: at most 1 minute a set, and at least as much rest as work. The player can slow a drill down between sets, and back up to the coach's pace, never past it.

- **From coaches:** 30 seconds on and 30 off for club players, up to a minute each for better ones, "a rate that allows you to maintain your balance", and stop when you could do one more ([Millman 2007](https://squashmagazine.com/2007/04/get-the-most-out-of-ghosting/)); start with four movements ([Boss Squash](https://bosssquash.com/blog/squash-ghosting-patterns/)).
- **Ours:** the seconds for each call, the 20 minutes, and every tennis number. No source we found gives seconds for each movement. A coach should correct them.
- **A pace that's too fast:** the page says so when a squash drill needs more than 1.4 m/s, there and back in a straight line. That's the average in the same men's rallies. Their training table works out at about 1.4 to 2.4 seconds a movement, which can't be a full trip to a corner and back, so it isn't copied.
- **New players and under 12s:** two and three seconds slower, and three sets for the young ones. Ours: no study was found.
- One of those coaches is [not a fan](https://squashmagazine.com/2010/01/do-you-have-stars-in-your-eyes-or-was-it-a-ghost-movement-patterns-for-training/) of somebody calling out stations, and prefers patterns that copy a rally. That's why "in order" and a shot for each position are there.

## Stopping

A tap on Pause, or Space. Stop or Escape ends it. It pauses itself if the page is hidden or the phone slept, and counts back in when it carries on. The page names the signs to stop for and to get help, before the first set and after a stop.

## Not checked

- Heard on a real iPhone, on a court: the voice, the silent switch, whether it carries from the back wall, and whether it stops music.
- Tried by any player or coach. The paces are a first guess.
- Whether they got there. The player taps All, Most or Some; nothing measures it.
