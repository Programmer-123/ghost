# Movement drills, called out loud

A coach picks positions, order, pace, sets and rest, and sends the drill as a link. The player leans their phone somewhere safe; it calls a position, they go there and back with no ball, and it keeps the time and the rest. Squash and tennis.

`#/ghosting` is the coach's page. `/drill/#drill=<code>` is what the player opens. There's no camera: the phone counts what it called, never what the player did, and the page says so.

| File | What it does |
|---|---|
| `drill.ts` | What a drill is, its limits, and the link. A link from outside always goes through `readDrill` |
| `run.ts` | A session as plain state: `tick(run, ms)` gives the next state and what to say. No clock and no sound of its own |
| `courts.ts` | Positions and lines, in metres, and where to put the phone |
| `presets.ts` | Starting drills |
| `words.ts`, `kept.ts` | Messages and safety words; the last drill and the last 30 sessions, on that phone only |
| `set-up.tsx`, `ghosting-app.tsx`, `run-screen.tsx`, `court.tsx` | The coach's page, the player's page, the page on court, the court picture |

The voice is `app/live/voice.ts`, shared with the live cues.

## What a call is

A tick, then the position. The tick stands for the other player's hit, so the split step has something to land on; the words follow about when a good returner's feet land (they took off about 9 ms and landed about 152 ms after contact, [Mecheri 2019](https://pure.port.ac.uk/ws/portalfiles/portal/12833430/SplitStep_Mecheri2019.pdf)). It practises the movement. It doesn't train reading an opponent, because there's nobody to read.

At random never calls the same place twice running, and shares the calls out evenly over a set.

## The limits, and whose they are

One call every 3 to 12 seconds, at most 2 minutes a set and 20 minutes of moving. Faster than 4 seconds: at most 1 minute a set, and at least as much rest as work. The player can slow a drill down between sets, and back up to the coach's pace, never past it.

- **From coaches:** 30 seconds on and 30 off for club players, up to a minute each for better ones, "a rate that allows you to maintain your balance", and stop when you could do one more ([Millman 2007](https://squashmagazine.com/2007/04/get-the-most-out-of-ghosting/)); start with four movements ([Boss Squash](https://bosssquash.com/blog/squash-ghosting-patterns/)).
- **Ours:** the seconds for each call, the 20 minutes, and every tennis number. No source we found gives seconds for each movement. A coach should correct them.
- One of those coaches is [not a fan](https://squashmagazine.com/2010/01/do-you-have-stars-in-your-eyes-or-was-it-a-ghost-movement-patterns-for-training/) of somebody calling out stations, and prefers patterns that copy a rally. That's why "in order" and a shot for each position are there.

## Stopping

A tap on Pause, or Space. Stop or Escape ends it. It pauses itself if the page is hidden or the phone slept, and counts back in when it carries on. The page names the signs to stop for and to get help, before the first set and after a stop.

## Not checked

- Heard on a real iPhone, on a court: the voice, the silent switch, whether it carries from the back wall, and whether it stops music.
- Tried by any player or coach. The paces are a first guess.
- Whether they got there. The player taps All, Most or Some; nothing measures it.
