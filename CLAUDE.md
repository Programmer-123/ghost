# Claude Code instructions

Follow the rules in AGENTS.md (shared with Codex):

@AGENTS.md

For UI work also follow UI_WORKFLOW.md. The showcase brief, the claims and the hit table contract live in `docs/showcase/SHOWCASE.md`. Older contracts between the hackathon pieces live in `docs/interfaces.md`.

## What this repo is

This is aryan's solo showcase build of **Ghost**, for an Anthropic builders showcase. Submission: **Thu 10 Dec 2026, 20:00 London time**. It started as a copy of the four-person hackathon repo (`DP-LEGEND/hackathon-test`) at the git tag `hackathon-final`. Everything after that tag is showcase work. aryan owns every folder now.

**Ghost shows you a squash swing you haven't played yet, then checks on court that it was right.** One iPhone films one forehand drive at 240 fps with 48 kHz sound. One Apple Watch Series 4 on the racket wrist records about 100 samples a second of motion. Code measures the swing and the real ball. A model trained on the player's own hits predicts what a change would do. A Claude agent with tools picks the smallest fix, shows it as a translucent "ghost" beside the player, logs its prediction, and the next swing tests it.

Scope: forehand straight drive only, one player, one court.

## Product rules

- **Code measures, Claude explains and decides.** Claude never guesses an angle, a speed or any other number. It only quotes numbers a tool or the code computed in the same turn.
- A ball number is labelled **MEASURED** only when the measurement code produced it for that hit. It is labelled **PREDICTED** whenever it is simulated. Mock or made-up data is labelled **MOCK** on screen.
- Every number shown in the app, the README or the video comes from `docs/showcase/results.json`, and only scripts write that file. Never type a result into it by hand.
- Colours: orange `#FF8A3D` = what the player did, cyan `#5BE7F0` = the ghost or the fix.

## Rules that never bend

1. Never push to the git remote called `hackathon`. Only ever push to `origin` (`Programmer-123/ghost`). The `hackathon` remote's push URL is set to `NO_PUSH_FROZEN` on purpose. Leave it that way.
2. Never read, print or commit `.env.local`. Never hard-code a key. Never commit videos, audio, CSVs, zips, jsonl data, model weights, or anything under `data/raw/` or `data/processed/`.
3. Never change anything in `~/Downloads`, `~/hackathon-test` or `~/hackathon-demo`. You may read from them.

## How to run things

Web app (Node.js 22 or newer):

```
npm ci
```
```
npm run dev
```

Open http://localhost:3000/ghost

Python (3.11 or 3.12). On aryan's Mac the environment is `~/ghost-env`. Activate it in each new terminal, then work from inside `services/`:

```
source ~/ghost-env/bin/activate
```
```
cd services
```

A fresh machine makes its own environment once: `python3 -m venv .venv`, `source .venv/bin/activate`, `pip install -r requirements.txt`.

Then:

```
python -m uvicorn pipeline.server:app --reload --port 8000   # local service, check http://localhost:8000/health
python -m pytest -q                                           # Python tests
```

Checks before every pull request: `npm run lint` for any web change, `npm run build` for changes to types or pages, and `python -m pytest -q` for any Python change. Report which checks you actually ran, and never claim a check passed that you did not run.

Secrets: API keys live only in `.env.local` at the repo root (see `.env.example`). The Python service loads it by itself. Recordings go in `data/raw/`, which is git-ignored. The layout is in `docs/showcase/SHOWCASE.md`.

## How to work with aryan

- Plain words, one step at a time. Put each terminal command in its own code block.
- Give a short plan before anything bigger than a small fix.
- Small commits on a branch. Never commit to `main`.
- Start every new task from an up-to-date main, then create the task's branch:

```
git checkout main
```
```
git pull
```
```
git checkout -b feat/<thing>
```

- Push the branch to `origin` and give aryan the pull request link: `https://github.com/Programmer-123/ghost/compare/main...<branch>`. aryan merges pull requests himself on GitHub.
- At the end of every task say what changed, how to try it, and which checks you ran.
