# Ghost Rally

A squash rally in front of a laptop or phone camera, with an empty hand, where **the better swing wins the point**. Play the
computer, or two people take turns on one screen.

It is a side test with one question: **is it fun enough that people ask for another go, and does the swing they win with look like
a coach's?** First built 21 December 2026 as a timing game, rebuilt the same night so that the shape of the swing decides
everything. It shares nothing with the coach page or the measuring code, and nothing it shows is a measurement of
anyone's squash.

**Stop rule:** by Sunday 10 January 2027, plug it into a TV and let ten people play in pairs. Carry on if six of the ten ask for
another go without being offered one. Otherwise drop it. The game reports nothing to anyone, so somebody has to watch and count.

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
- **Two players, one screen:** the same four balls each, up to five points a ball, first to three rounds. The winner stays on.
  Left-handers get the court the other way round.
- **This week's twelve balls** are the same for everyone and new on Monday.
- Everything works from where you stand: raise a hand to start, both hands for the other choice.

Play it with nothing in your hand and room to swing.

## What it can't see

- **No racket.** Racket face, wrist and grip are invisible, and they matter. The racket on screen is drawn from the forearm by rule.
- One camera sees no depth, so "in front" is judged from when the hand crosses the chest, not from where the ball would be.
- Your legs and feet are drawn if seen and never judged.
- In real squash the ball has gone before the hand finishes. Here a full finish sends it deep, because the finish is the part of
  "swing through it" that a camera can see.
- **Nobody has shown that winning here improves a real forehand.** The three parts come from beginners' guides
  ([Squash Canada](https://squash.ca), squashchamps.com, bosssquash.com). No coach has looked at the game.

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
| `src/match.ts` | The rules, with no screen or clock, so a match can be replayed and tested |
| `src/pose.ts` | The camera and the tracker |
| `src/court.ts`, `src/figure.ts`, `src/sound.ts`, `src/main.ts` | Drawing, sound, screens |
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
which is why two players take turns.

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
- **Whole games in a browser**, at laptop and phone sizes, with a made-up player: a match, a flicker who loses and gets the
  lesson, two players (one left-handed), the week's balls, and no camera.
- **Not checked: a real person playing it at home, any real phone or TV, and whether anybody finds it fun.** That is what the ten people are for.
