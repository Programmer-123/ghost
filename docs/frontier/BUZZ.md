# buzz: does a tap on the wrist change the swing at all?

One small, capped side test, agreed on 16 Dec 2026. During a block of shots the watch buzzes at random on some swings
and not on others, and logs what it did. Then `services/buzz` compares the two kinds. Nothing in Ghost's coach,
trials, measuring code, model or web app uses it. **No buzzed swing exists yet**: every result of this package so far
is MOCK, except the swing timings below, which are MEASURED from your 11 Dec recordings.

There are no technical cues in it ("buzz = lift the racket"). Those only make sense if this first test shows an effect.

## The rule, fixed before the first buzz

1. Nothing is compared before **200 swings with a contact**. `buzz.report` only counts until then.
2. At 200 the question is asked once: do swings with a buzz in time differ from silent swings, on five numbers from
   before contact taken together?
3. **If not (p of 0.05 or more), drop the idea.** If so, it is worth a second test.

The five numbers: hardest pull on the wrist, fastest turn of the forearm, how far the forearm rolls in the last 0.1 s,
how long the forward swing takes, and how long the racket stays back.

## Why the buzz comes when the racket is back

Your forward swing is short. On your 25 normal swings of 11 Dec that the watcher caught, it takes about 170 ms from the
first hard pull to contact (MEASURED). A hand needs about 140 to 190 ms to change its path after a touch, and the buzz
itself takes time to start. So a buzz during the forward swing comes too late to change that swing.

Before it there is a still moment with the racket back, held the same way every time, about 0.9 to 1.0 s before contact.
That is what the watch waits for. It learns the position from your first 8 hits, then looks for it live.

Each swing then gets one draw, in shuffled groups of ten:

| Draw | In ten | What happens | Why |
|---|---|---|---|
| in time | 4 | buzz 0 to 300 ms after the racket is back | there is time to act on it |
| silent | 4 | nothing | the comparison |
| too late | 2 | buzz as the forward swing starts | it can't change the swing before contact, so if those numbers move, the buzz is shaking the sensor |

The list comes from a random seed that the watch logs. `buzz.trials` makes the list again and refuses a recording that
does not match it.

## Run it

**At home, once (5 minutes).** Put the new build on the watch ([README](../../apps/GhostCapture/README.md#buzz-test)).
Watch on the racket wrist, Silent Mode on. Open Ghost, switch **Buzz test** on, rest your forearm on a table and tap
**Buzz check, arm still**. It plays three kinds of buzz 8 times each for about half a minute and stops by itself. This
tells us how long a buzz takes to start, how long it lasts and how much it shakes the sensor. Apple publishes none of
those.

**On court.**

1. Tap **Arm** (the watch only buzzes with your wrist down while the workout runs), then switch **Buzz test** on. Keep
   one **Buzz type** for the whole test.
2. Record as usual, from the phone or with **Record here**. Forehand straight drives, the same feed every time. Take
   the racket back early and let it settle, as you do now.
3. **Hit normally and ignore the buzz.** Don't try to do anything with it.
4. Blocks stop at 4 minutes (5 on the watch). The watch learns your position in the first block and keeps it while
   **Buzz test** stays on. If you take the watch off or move it, switch Buzz test off and on again.
5. Carry on until about 215 hits, over as many blocks as you like. After each block, say roughly how many buzzes you
   felt. It isn't used in the comparison, but if you felt none the test means nothing.

Name the blocks `buzz`. A trial block (T01 to T99) or a block whose name starts with `normal` never buzzes: the coach
is judged on the first and compares you with the second.

**Then**, from `services/`:

    python -m buzz.check  <the buzzcheck _watch folder>
    python -m buzz.report <every buzz block's _watch folder> --check <the buzzcheck _watch folder>

Give `buzz.report` every block, every time.

## What the answer means

| It says | It means |
|---|---|
| NOT ENOUGH YET | under 200 swings; nothing has been compared |
| DROP IT | no change this test could see: stop here |
| KEEP GOING | a buzz in time changed the swing. Not that it made it better |
| CAN'T TELL | the numbers moved, but the same way for the too-late buzz, and more than 10% of the in-time buzzes could still have been shaking the watch. Check the video |

**How small a change it can see.** With 200 swings, about half of your usual swing-to-swing spread, 8 times in 10. From
the spread of your 11 Dec normal swings (MEASURED) that is about 1.6 to 1.9 g on a hardest pull of 33 g, 4 to 7 ms on
a forward swing of 170 ms, and 37 to 51 ms on the time the racket stays back. The two turn numbers have no spread yet,
because those recordings hold no gyroscope.

## What it can't say

- **A DROP is about a buzz with no meaning.** You are told to ignore it, so a buzz that tells you something could still
  work where this one doesn't. The agreed rule is to drop it anyway and not go looking for a version that works.
- Nothing about the ball, or whether the shot was better. It reads the watch alone.
- Nothing about learning. A changed swing during the test is not a better swing next week.
- One player, one court, one kind of shot.
- The watcher was set on 52 real swings from one session. On the same recordings it caught 28 of 31 swings after
  learning from the rest. Those are the swings it was tuned on, so expect somewhat fewer on a new day. A missed swing
  gets no draw and no buzz, and is simply left out.
- "Too late" is close to the edge: that buzz comes about 160 ms before contact, near the fastest touch reactions
  measured. A very quick reaction could reach the last few samples.

## Sources

- Touch to a changed hand path: [Reschechtko and Pruszynski 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7474452)
  (20 people: 175 ms from touch alone, 138 ms with sight as well).
  [Godlove and others 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4156317) found about 190 ms in monkeys.
- Buzzing with the wrist down needs a running workout:
  [Apple, `play(_:)`](https://developer.apple.com/documentation/watchkit/wkinterfacedevice/play(_:)). The same page
  says a new buzz cuts off the one before it.
- Why this stays small: a [2017 review of nine studies](https://pmc.ncbi.nlm.nih.gov/articles/PMC5530110) of vibration
  feedback in sport found no agreement that it helps performance, and none of the nine showed a significant learning
  effect. It also calls the studies' average quality poor. Live buzz feedback for the wrist is already
  [sold in golf by HackMotion](https://www.hackmotion.com/hackmotion-sensor-4/).

## Checked so far

`python -m pytest -q buzz`, all on MOCK recordings: a player who swings 10% harder after a buzz is found, one who
doesn't is dropped, no effect is called an effect about 1 time in 20, and a changed log is refused. With a Swift
compiler (a Mac, or `SWIFTC=...`) the same tests compile the watch's `BuzzCore.swift` and check that it writes the same
log as the Python reference, swing by swing.
