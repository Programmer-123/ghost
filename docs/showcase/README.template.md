<!-- TEMPLATE NOTES (this block is not copied into README.md)

This file is the text of the repo's README.md. Don't edit README.md itself: edit this file,
then write README.md again. From services/, with the Python environment active:

    python ../scripts/readme.py           writes README.md
    python ../scripts/readme.py --check   changes nothing, and fails when README.md is out of date

Results are never typed here. Where a result belongs, write a placeholder:

    {{result c1}}

The script swaps it for that key's result line in docs/showcase/results.json, followed by the
key in code font. While the key is missing, not measured, MOCK or a dry run, it writes
"not measured yet" and no number. A placeholder may name any key that holds a "result",
with dots for a nested one, such as {{result c3.virtual_watch}}.

Numbers in this file. A target or a recording setting is not a result, but the number check
(scripts/check_numbers.py) still has to know it. Each one written in digits needs a line in
scripts/number_allowlist.txt. Write small design counts as words: nine tools, five balls.

Two curly brackets together anywhere else in this file stop the script, so a mistyped
placeholder can't reach README.md. That is why the diagram's first line has a space between
its closing brackets.
-->
# Ghost

**Ghost shows you a squash swing you haven't played yet, then checks on court that it was right.**

![The ghost screen: the swing as played in orange, and the translucent cyan ghost making the coach's fix beside it](docs/showcase/img/ghost-overlay.jpg)

<sub>The ghost screen in the web app, on the saved demo swing from the hackathon: an over-rotation acted on purpose and filmed on an iPhone. Orange is the swing as played. Cyan is the same swing with one fix applied.</sub>

<sub>More pictures, including the 11 Dec court session from both cameras: [the gallery](docs/showcase/GALLERY.md).</sub>

A phone and a watch record one swing. Code measures the swing and where the ball really went. A Claude agent picks the smallest change worth making and shows it as a see-through "ghost" of the player making that change. It writes down what it expects the change to do, and the next swing tests it.

This is aryan's solo build for an Anthropic builders showcase, written with Claude Code. It covers one stroke, the forehand straight drive: the ball is hit to the front wall and comes back along the side wall. One player, one court.

## Where it stands

Written on Fri 11 Dec 2026.

- **Built:** the iPhone and Apple Watch capture apps, the measuring code (body pose, the racket and front-wall sounds, the watch put on the phone's clock), the Claude coach with its number checker and locked predictions, and the web app with the 3D ghost, the court and the evidence page.
- **Run on real courts:** the measuring code has run on clips filmed on court on Thu 3 Dec, Sat 5 Dec and Fri 11 Dec 2026. On 11 Dec the player hit a normal block, then a block with a tennis-style wrist roll played on purpose, then a normal block again. What the watch saw, from [watch_fault_check.py](scripts/watch_fault_check.py): {{result watch_fault_check}}. The report is [watch-fault-check.md](docs/showcase/watch-fault-check.md), and the pictures are in [the gallery](docs/showcase/GALLERY.md). Claude coach turns run on hits from that session offered no fix, because nothing had measured where the ball hit the wall. They are not counted in any claim.
- **Not done yet:** the blind trials planned for Wed 9 Dec did not happen, and the two counted data days slipped. So all six claims below still read "not measured yet", and their targets have not changed.

## The loop

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420} } }%%
flowchart TD
    film["One iPhone films one forehand drive<br/>240 fps video, 48 kHz sound"]
    watch["An Apple Watch on the racket wrist<br/>records how the wrist moves"]
    measure["Code measures the swing and the real ball"]
    model["A model trained on the player's own hits<br/>predicts what a change would do"]
    agent["A Claude agent with tools picks the smallest fix,<br/>shows it as a translucent ghost,<br/>and logs its prediction with a hash"]
    retest["The next swing tests the prediction,<br/>and the loop starts again"]
    film --> measure
    watch --> measure
    measure --> model
    model --> agent
    agent --> retest
    classDef player stroke:#FF8A3D,stroke-width:2px
    classDef ghost stroke:#5BE7F0,stroke-width:2px
    class film,watch,measure,retest player
    class model,agent ghost
```

Orange (`#FF8A3D`) is what the player did. Cyan (`#5BE7F0`) is the ghost or the fix. The app uses the same two colours.

One rule sits behind the whole loop: **code measures, Claude explains and decides.** Claude never guesses an angle, a speed or any other number. It may only quote a number that a tool or the code computed in the same turn.

## The six claims

Ghost makes six claims. Each has a target that was written down before any counted data existed. The dates, and every later change, are in [CLAIMS.md](docs/showcase/CLAIMS.md). A miss is reported as a miss.

The plan was two counted data days, Sat 5 Dec and Sun 6 Dec 2026, then 20 blind trials on court on Wed 9 Dec 2026. Recording slipped, so none of that counted data exists yet. Until a script has measured a claim, its result here says "not measured yet".

| Claim | Target, set before the data | Result |
|---|---|---|
| **C1 The ghost was right.** The player is told in secret to play a fault. From the measurements alone, the coach must name the fix that matches it. | In 20 blind trials on court, it names the fault in at least 8 of the 16 fault trials. Guessing gets there 2.7% of the time. The other four trials are "play normally", where the right answer is to offer no fix. | {{result c1}} |
| **C2 Measured, not assumed.** Ball speed, and the spot where the ball hits the front wall, come from each hit's own sound and video. | Sound and video agree on the ball's flight time to within one video frame. A taped cross on the front wall is placed from video to within 5 cm. Speed uncertainty is under 5%. | {{result c2}} |
| **C3 Three sensors, one moment.** The watch, the video and the sound are put on one clock. | Watch-to-phone timing error of 3 milliseconds or less. Prediction error is shown with and without the watch. | {{result c3}} |
| **C4 It learned from my swings.** A model trained on one day of the player's hits predicts the next day's. | Trained on Saturday's hits and tested on Sunday's, it beats "predict the average" and the hackathon's assumed physics. Its 80% ranges hold about 80% of the real results. | {{result c4}} |
| **C5 Claude runs the session.** Claude runs the coaching with tools, and every number it shows is right. | Over 20 or more recorded turns, a hand check of 50 shown sentences with numbers finds no wrong number. Claude offers no fix unless five retest balls could show the gain. | {{result c5}} |
| **C6 It works every time.** Each clip is measured in full, soon after it is filmed. | At least 36 of 40 clips in a row are measured in full within 60 seconds of the phone stopping the recording, failures included. | {{result c6}} |

A script reads every result above from [docs/showcase/results.json](docs/showcase/results.json), and only scripts write that file. The name in code font after a number is the key in that file it came from. Made-up test data (MOCK) is never shown as a result. With the app running, its evidence page at http://localhost:3000/ghost/evidence shows the same results in more detail. The full wording of each claim is in [CLAIMS.md](docs/showcase/CLAIMS.md), and the trial rules are in [TRIAL_RULES.md](docs/showcase/TRIAL_RULES.md).

## How Claude is used

- **Claude runs the session.** The coach is a Claude agent that works through nine tools: `get_session`, `get_swing`, `get_history`, `find_smallest_fix`, `simulate`, `show`, `log_prediction`, `compare_retest` and `remember`. The tools read the measured hits, search for the smallest change that helps, put the ghost on screen, log the prediction and score the retest. Claude chooses what to call and writes the words ([session_agent.py](services/coach/session_agent.py), [tools.py](services/coach/tools.py)).
- **A number checker sits between Claude and the screen.** Each sentence is checked against the numbers the tools returned in that turn, by size, unit and direction. A sentence with a number no tool gave is not shown. Claude gets one chance to write its reply again. If that fails too, the player sees an error instead of a reply ([numbers.py](services/coach/numbers.py)).
- **Predictions are locked before the retest.** `log_prediction` adds a line to a log where each line carries the hash of the line before it, so an old line can't be changed without breaking the chain. The code, not Claude, picks which balls count as the retest.
- **Claude may say no.** When no change has a predicted gain that five retest balls could show, the coach says it has no fix it can back.
- **Claude writes the model card from its own statistics.** It answers four set questions about the hits by running its own code in a sandbox with no network. The card is refused while it holds a number that no run returned ([model_card.py](services/coach/model_card.py)). Result: {{result model_card}}.
- **Eyes against instruments.** As a control, a separate script shows Claude only pictures of each trial's swings, with no numbers, and asks which instruction the player was given. Its count is set beside the coach's. If the eyes alone reach the bar, Ghost says so ([vision_eval.py](scripts/vision_eval.py), [eyes_score.py](services/coach/eyes_score.py)). Result: {{result eyes_vs_instruments}}.

What Claude never does:

- **Guess a number.** The checker above stops it. The checker can't tell when a real number is used for the wrong thing, which is why C5 adds a check by hand.
- **Read the trials' secret order.** In a trial the coach is told only the trial's name. No tool reads the order file, and a tool result that holds one of the instruction words is withheld.
- **Change a prediction during a trial.** A trial gets one answer. The log refuses a second.

## Honest limits

- **One stroke, one player, one court.** Every claim is about one player's forehand straight drives, hit from balls he feeds himself. The model never sees a ball from a rally.
- **The faults in the trials are played on purpose.** The trials can show whether the coach names a fault the player was told to play, and whether the miss then shrank. They can't show that it finds faults that turn up by themselves in a match.
- **Naming the fault is the main result.** Whether the miss shrank, and how close the predicted change was, are reported beside it, never instead of it.
- **Some things rest on the player.** He knows his own instruction, because he has to play it. On the retest he must keep the fault and change only what the cue says. The code can't check that.
- **The learned model may not be used.** It must first beat "predict the average" on a day it never trained on. If it doesn't, the coach uses hand-written rules and C1 is labelled "RULES baseline".
- **Two of the hackathon's physics numbers are still assumed,** and are labelled ASSUMED: the ball's launch angle, and how much a roll of the forearm lowers the launch. A script sets the player's clean drives beside both ([physics_check.py](scripts/physics_check.py)). Result: {{result physics_check}}.
- **No internet on court.** If the court has no connection, the code's top fix is logged as the trial's answer. Claude's turn on the same balls is run later, labelled REPLAYED, and reported beside C1, never in it.
- **The secret order.** Its hash has to be committed before the data days. Only the commit on GitHub can show that it was.
- **Labels.** A ball number is MEASURED only when the measurement code produced it for that hit. A simulated number is PREDICTED. Made-up data is MOCK. The saved demo swings in the app are from the hackathon, and their ball paths are PREDICTED.

## Try it

### With no keys and no Python

You need Git and Node.js 22 or newer.

```
git clone https://github.com/Programmer-123/ghost.git
```

```
cd ghost
```

```
npm ci
```

```
npm run dev
```

Open http://localhost:3000/ghost and press **Start with the demo swing**, then **Show the ghost**, then **Show the court**. The results are at http://localhost:3000/ghost/evidence.

Turns of the Claude coach that have been recorded and committed under `public/agent-runs/` replay on the same page with no key, labelled RECORDED. When none is committed, the coach panel says so.

### The full setup on a Mac

This adds the Python service that measures clips and runs the Claude coach. Use Python 3.11 or 3.12. Open a second terminal in the repo folder.

```
cd services
```

```
python3 -m venv .venv
```

```
source .venv/bin/activate
```

```
pip install -r requirements.txt
```

```
python -m uvicorn pipeline.server:app --reload --port 8000
```

Check http://localhost:8000/health, then open http://localhost:3000/ghost again.

- **Keys.** The coach needs `ANTHROPIC_API_KEY` in a file called `.env.local` at the repo root. `.env.example` shows what goes in it. Never commit `.env.local`.
- **No recordings yet?** The coach then works from a built-in MOCK hit table, labelled MOCK.
- **Keep it local.** The service has no login, so run it on your own laptop.

To run the Python tests, from `services/` with the environment active:

```
python -m pytest -q
```

To measure clips of your own, you also need ffmpeg and the pose model:

```
brew install ffmpeg
```

```
mkdir -p ~/ghost-models
```

```
curl -fL -o ~/ghost-models/pose_landmarker_heavy.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
```

Recordings go in `data/raw/`, which git ignores. Filming is in [apps/GhostCapture/README.md](apps/GhostCapture/README.md), and the steps from a clip to the hit table are in [services/README.md](services/README.md).

## Where things are

| Folder | What is in it |
|---|---|
| `apps/GhostCapture/` | The iPhone app that films a swing, and the watch app that records the wrist. |
| `services/pipeline/` | Clip in, body pose and racket tracking, 3D skeleton out. Also the local server. |
| `services/acoustic/` | Finds the racket and wall sounds in a recording and turns them into flight times and ball speeds. |
| `services/sync/` | Puts the watch on the phone's clock. |
| `services/wrist/` | Reads the wrist recording and works out how the forearm rolled in each swing. |
| `services/measure/` | Builds the hit table: one row per hit, with its swing, ball and watch numbers. |
| `services/model/` | The model trained on the player's own hits, and the test that decides whether the coach may use it. |
| `services/coach/` | The Claude agent, its tools, the number checker, the trial log and the scoring rules. |
| `app/ghost/` | The web app: 3D replay, the ghost, the court, the coach panel and the evidence page. |
| `docs/showcase/` | The claims, the trial rules, the decisions and `results.json`. |
| `scripts/` | The scripts that score each claim and write `results.json`, and the checks. |

## Built with

Next.js, React, TypeScript and Tailwind CSS for the web app. Three.js for the 3D scenes. Python with FastAPI, NumPy, SciPy, OpenCV and MediaPipe for the measuring. The Anthropic Python SDK for the Claude agent, and ElevenLabs for the spoken cue. Swift for the iPhone and watch apps. The showcase code was written with Claude Code.

How it was built: aryan set the direction, filmed the recordings on court and decided the rules and claims, handing some technical calls to a second Claude model for its verdict. Claude Code wrote nearly all of the code, in parallel threads run from one Claude project, plus a Claude Code session on aryan's Mac for the work that needs the recordings. The frontier research packages in [docs/frontier](docs/frontier), apart from the second-camera how-to, were each written by one Claude agent and then attacked by a separate Claude reviewer, with its own probe scripts. Every review sent its package back with fixes before it merged. They are report only: none of them feeds the coach or the claims.

## History

This repo started as a copy of a four-person hackathon repo at the git tag `hackathon-final`. Everything after that tag is showcase work. The hackathon team's credits are in [CREDITS.md](CREDITS.md).

_This file is written by `scripts/readme.py` from [docs/showcase/README.template.md](docs/showcase/README.template.md) and `docs/showcase/results.json`. To change it, edit the template and run the script._
