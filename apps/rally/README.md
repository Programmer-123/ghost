# Ghost Rally

A squash rally in front of a laptop's camera, with empty hands, where **the better swing wins the point**. Two people stand
side by side and hit the same ball, on a TV or a laptop. You can also play the computer, or take turns in a small room.

It is a side test with one question: **is it fun enough that people ask for another go, and does the swing they win with look like
a coach's?** First built 21 December 2026 as a timing game, rebuilt the same night so that the shape of the swing decides
everything. On 22 December it became a game for two people at once. It shares nothing with the coach page or the measuring code, and nothing it shows is a measurement of
anyone's squash.

**Stop rule:** by Sunday 10 January 2027, plug it into a TV and let ten people play in pairs. Carry on if six of the ten ask for
another go without being offered one. Otherwise drop it. The game reports nothing to anyone, so somebody has to watch and count.
The opening page keeps a tally for that evening on that computer: how many two-player games, and how often the same two went again.

## How it plays

Face the screen as if it were the side wall. A swing has three parts, and each lights up as you do it:

| Part | What you do | What the camera checks |
| --- | --- | --- |
| **Hand up** | Hitting hand up by your shoulder before the ball bounces | The wrist was near shoulder height, on the hitting side, at some moment around the bounce |
| **In front** | Meet the ball level with your front hip | Your hand crosses in front of your chest as the ball gets there |
| **Through** | Finish high on the other side | The wrist ends high and across |

- All three together push the other player back; push far enough and the point is yours. One or none pushes you back.
  **A flick loses the point, however well it's timed.** How hard you swing changes nothing.
- Five computer players, each asking for a different thing: Steady gives you time, Rusher needs the hand up already, Floater changes
  the pace, Runner has to be dropped short, Ghost does all of it. Three good swings in a row speed them up, three bad ones slow them down.
- After a match you see every swing you made drawn over the guide swing, one thing to fix, and ten balls on just that.
- **Taking turns:** the same four balls each, up to five points a ball, first to three rounds. The winner stays on.
  Left-handers get the court the other way round.
- **This week's twelve balls** are the same for everyone and new on Monday.
- Everything works from where you stand: raise a hand to start, both hands for the other choice.

Play it with nothing in your hand and room to swing.

### Two at once

Press **Two players**, stand side by side two steps apart and about four big steps from the camera, and both raise the hand you hit with.
A three, two, one, and the first ball comes. No menu, no names, no lesson.

- You take it in turns to hit one ball, as in squash. Whoever stands nearer the front wall on the screen is nearer it on court.
- **All three parts** send a quick ball and push the other player back. **Two** send a plain one. **One or none** floats, and the other
  person can put it away, as long as they do it with a proper swing. A flick never can.
- A miss loses the point. So do three loose swings in a row. After twenty shots only all three parts are safe, so every rally ends. First to five.
- The rally speeds up as it goes, and the sound climbs with it. Each player's balls also speed up after three clean swings and slow down after three
  poor ones, so an adult and a child can play each other.
- Two points behind, you start the next rally on top. Lose badly and you start the next game one to three points up.
- The winning swing is replayed as a row of pictures. At the end each player gets one thing to fix and all their swings over the guide.
- If somebody walks off, the game waits, says who, and after fifteen seconds gets ready for the next two. If somebody raised the wrong hand, it
  notices after two missed balls and swaps.
- Both raise a hand to go again. A laptop held upright, a phone, or a room without space for two takes turns instead.

## What it can't see

- **No racket.** Racket face, wrist and grip are invisible, and they matter. The racket on screen is drawn from the forearm by rule.
- One camera sees no depth, so "in front" is judged from when the hand crosses the chest, not from where the ball would be.
- Your legs and feet are drawn if seen and never judged.
- In real squash the ball has gone before the hand finishes. Here a full finish sends it deep, because the finish is the part of
  "swing through it" that a camera can see.
- **Nobody has shown that winning here improves a real forehand.** The three parts come from beginners' guides
  ([Squash Canada](https://squash.ca), squashchamps.com, bosssquash.com). Getting the racket up early is also the forehand cue most often taught in the
  project's own cue library (four separate coaches). After a game against the computer, "hand up" and "swing through" come with one line for a real racket, in the exact
  words aryan approved there. The camera never checks that line. No coach has looked at the game.

## Run it

```
npm run build:rally
```
```
npx serve out/play
```

Browsers only allow the camera on `https` or `localhost`. `out/play/` is a plain static site that any https address can serve;
nothing publishes it yet. Adding `?cpu` to the address turns off the graphics chip, in case the tracker misbehaves on it.

| File | What it does |
| --- | --- |
| `src/swing.ts` | Steadies the body points, and says how to stand |
| `src/shape.ts` | The three parts of a swing, and the guide swing |
| `src/match.ts` | The rules against the computer and for taking turns, with no screen or clock, so a match can be replayed and tested |
| `src/live.ts`, `src/versus.ts` | Two people at once: the rules, and the screens |
| `src/pose.ts` | The camera and the tracker |
| `src/court.ts`, `src/figure.ts`, `src/sound.ts`, `src/ui.ts`, `src/main.ts` | Drawing, sound, screens |
| `src/store.ts` | Bests and wins, kept in this browser only |
| `src/actor.ts` | The made-up player: the opening demo, playing without a camera, and the tests |

## Privacy

- The camera picture is read in the browser tab and thrown away. Nothing is recorded or uploaded, and there is no server.
- The tracker (Google's MediaPipe) tries to send Google a usage report without pictures. The page's security policy
  only lets it talk to its own address, so that is blocked too. `play.mjs` fails if any request leaves.

## Licences

The tracker's code (`@mediapipe/tasks-vision`) and the model (Pose Landmarker lite) are both Apache 2.0, which allows
commercial use. The model's licence is in Google's
[model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf). The build ships the
licence and notice files beside them. The card rules out identifying people and counting on it for more than one person,
so two people at once means two trackers, each shown only its own half of the picture with one person in it.

## What was checked

```
node --import jiti/register --test apps/rally/src/*.test.ts
```
```
npm run build:rally -- --test && node apps/rally/play.mjs
```

- **Real forehands, one player.** Two side-on clips from 11 December (30 pictures a second) with 35 hits, against the
  moment of contact from the sound. 31 were found, a typical 0 to 6 ms from contact with a spread of 15 to 26 ms. The hand was up in time on 30 of
  the 31 at Rusher's pace; 16 of the 31 finished high. In a third clip, of deliberately wrong wrist-roll swings, only 4 of 15 were found
  and none had the hand up.
- **The same clip played through the page** with the real tracker, balls timed to the real hits: ten swings, none missed, 4 points to 0
  up on Steady.
- **Beginners against experts** in a public tennis set (THETIS, research use only, nothing from it is in the game): hand up on
  43% of beginners' swings and 59% of experts', through on 71% and 83%. So the parts lean the right way. They are not a test of skill.
- **Made-up players, hundreds of matches.** Good timing with no shape never beats anyone. A steady beginner beats Steady nearly always and Rusher
  a third of the time. Matches last from 45 seconds to about four minutes.
- **Two at once, recorded swings.** One player's real forehands against the same player's deliberately wrong wrist-roll swings, 60 matches
  with the balls timed to the real hits: the forehands won all 60. Two sets of the same real forehands against each other: 27 to 33, with
  scores around 5 to 3 or 4 and matches of about 100 seconds. In THETIS, each of the 24 experts against each of the 31 beginners once: the expert won 58%. The better
  swing is favoured, but nobody is sure to win.
- **Two at once, real tracker.** Two copies of the real clip side by side in one picture, 5.5 seconds apart, at 30% speed because the test machine has no
  graphics chip: both halves followed in 98% of pictures, and all 20 real hits found, 17 of them within 30 ms and the
  worst 60 ms out.
- **Two at once, made-up players:** a player with good shape beats a flicker every time, equal players split the matches, and a rally always ends.
- **Whole games in a browser**, at laptop, TV and phone sizes, with made-up players: two at once (one goes missing, both go again, one is left-handed), a match,
  a flicker who loses and gets the lesson, taking turns, the week's balls, and no camera. From pressing **Two players** to the first ball took 7 seconds.
- **Not checked: a real person playing it at home, any real phone or TV, and whether anybody finds it fun.** That is what the ten people are for.
