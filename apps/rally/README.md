# Ghost Rally

A one-minute game you play by swinging an empty hand in front of a laptop or phone camera. A ball comes off a squash
wall, you swing as the ring closes, and it flies back and breaks a tile. You race a ghost: your own best round, the last
player's, a friend's from a link, or the computer's on a first go (always labelled as the computer).

It is a side test with one question: **is it fun enough that people come back?** Built 21 December 2026. It shares
nothing with the coach page or the measuring code, and nothing it shows is a measurement of anyone's squash.

**Stop rule:** ask ten people to play. If fewer than five play again a week later, drop it. "How often have I played?" on
the opening page gives each player one line to send back; the game itself reports nothing to anyone.

## How it plays

- **When you swing steers left and right.** Early pulls the ball across you, late pushes it wide, as in any racket sport.
- **How high your hand is steers up and down.**
- **How hard you swing changes nothing.** A small, gentle swing scores the same as a big one.
- Every four balls in a row raise the multiplier, up to five times. A miss halves the run. Every fifth ball in a row also
  takes the tiles next to the one it hits. The lit tile is worth 250 more.
- The wall is the same for everyone on a given day and new the next.
- With the camera on, everything works from where you stand: raise a hand to go again, both hands for the next player.

Play it with nothing in your hand and room to swing.

## Run it

```
npm run build:rally
```
```
npx serve out/play
```

Browsers only allow the camera on `https` or `localhost`. `out/play/` is a plain static site; the "Coach site" workflow puts
it on GitHub Pages under `/play/`. Adding `?cpu` to the address turns off the graphics chip, in case the tracker misbehaves
on it.

| File | What it does |
| --- | --- |
| `src/swing.ts` | Finds swings in the body points: when, how high, whichever way you face |
| `src/rally.ts` | The rules, with no screen or clock, so a round can be replayed and tested |
| `src/take.ts`, `src/figure.ts` | A finished round, the link that carries it, the ghost's body |
| `src/pose.ts` | The camera and the tracker |
| `src/court.ts`, `src/sound.ts`, `src/main.ts` | Drawing, sound, screens |
| `src/store.ts` | Bests and days played, kept in this browser only |

## Privacy

- The camera picture is read in the browser tab and thrown away. Nothing is recorded or uploaded, and there is no server.
- The tracker (Google's MediaPipe) tries to send Google a usage report without pictures. The page's security policy
  only lets it talk to its own address, so that is blocked too. `play.mjs` fails if any request leaves.
- Your own ghost's body positions stay in your browser. A link to a friend holds a name, a score and where and when each
  shot landed, after the `#`, which browsers don't send to a server.

## Licences

The tracker's code (`@mediapipe/tasks-vision`) and the model (Pose Landmarker lite) are both Apache 2.0, which allows
commercial use. The model's licence is in Google's
[model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf). The build ships the
licence and notice files beside them. The card rules out identifying people and counting on it for more than one person.

## What was checked

```
node --import jiti/register --test apps/rally/src/*.test.ts
```
```
npm run build:rally -- --test && node apps/rally/play.mjs
```

- **Swing timing, on real swings.** 21 forehands from one court session (11 December, one player, filmed from behind at 30
  pictures a second), against the moment of contact from the sound and the watch. All 21 were found. Their time sat a
  steady 0.11 s before contact, give or take 0.033 s (one standard deviation); at 15 pictures a second, 0.04 to 0.05 s. The
  warm-up takes the steady part out.
- **Delay.** On the same swings the game knew of a swing 0.045 s after its fastest moment at 30 pictures a second, before
  the camera's own delay (taken as 0.07 s when the browser doesn't say).
- **A whole round in a browser**, from the opening page to a friend's link, with a made-up player, at laptop and phone
  sizes, and the same clip played through the page's real camera path.
- **Not checked: a real person facing a camera at home, any real phone, and whether anybody finds it fun.** The first two need
  one evening. The last is the point of the test.
