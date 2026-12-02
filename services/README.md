# Python services (Ghost)

One Python environment for everything in this folder. Run every command from inside `services/`.

| Folder | Owner | What it does |
|---|---|---|
| `pipeline/` | Dev | Slow-mo clip in, MediaPipe pose plus racket tape tracking, skeleton JSON out. Runs the local API server. |
| `physics/` | aryan | Metrics, fault library, ghost skeleton edits, predicted ball flight. Pure functions with tests. |
| `coach/` | aryan and Dev | The Claude coach: picks one fix from the metrics, calls the physics tools, runs the retest loop. |

Setup and run commands for Mac and Windows are in the root `CLAUDE.md`.

- The Next.js app talks to the server in `pipeline/server.py` (http://localhost:8000) through a route in `app/api/`, never with secrets in the browser.
- Request and response shapes are agreed in `docs/interfaces.md` (draft types in `lib/ghost/types.ts`).
- Clips go in `data/raw/` at the repo root. Videos are git-ignored, so never commit them.

## The coach agent (claim C5)

Claude runs a coaching turn by calling nine tools: `get_session`, `get_swing`, `get_history`, `find_smallest_fix`, `simulate`, `show`, `log_prediction`, `compare_retest` and `remember`. Code measures and predicts; Claude picks, explains and gives one spoken cue of 12 words or fewer, with no numbers. The fix finder is RULES, not learned, until the model from Prompt 10 replaces it.

- `coach/tools.py`: the tools. Every number they return carries a unit and a label (MEASURED, PREDICTED, MOCK or ASSUMED).
- `coach/session_agent.py`: the loop (the SDK's streaming tool runner) and the number checker between Claude and the screen. A sentence with a number no tool returned in that turn is never shown; Claude gets one rewrite, then the player sees an error.
- `coach/agent_api.py`: `GET /agent/status` and `POST /agent/turn` (Server-Sent Events) on the local service. The page reaches them through `app/api/[...path]`.
- `coach/hits.py`: reads the newest `data/processed/sessions/*/hits.parquet`, or the 24-hit MOCK table in `coach/tests/fixtures/` when there is none. Set `GHOST_SESSION=<folder>` to pick a session.
- `coach/trial_log.py`: predictions are appended to `data/processed/trials/predictions.jsonl`, each line chained to the last by its hash. Practice on the MOCK table writes to `data/processed/mock/` instead.

Run it on your Mac (it needs `ANTHROPIC_API_KEY` in `.env.local` at the repo root):

```
cd services
python -m uvicorn pipeline.server:app --port 8000
```

Then `npm run dev` in another terminal and open http://localhost:3000/ghost. The agent panel is under the demo.

Every turn is saved to `public/agent-runs/<run_id>.json` with no keys or email addresses, so the page can replay it without a key, labelled RECORDED. The player id in `session.yaml` ends up in recordings, so keep it a short id such as `player1`, not a name. Commit only the runs you want on the hosted page.

Score the recordings for C5 (no API calls), or run fresh live turns first (calls the API, costs money):

```
python ../scripts/agent_eval.py
python ../scripts/agent_eval.py --live --blocks late
```

Only turns that went to the real API on a real hit table count toward C5. Runs from the tests' stub client are marked `live_api: false` and MOCK runs are reported apart. The tests (`coach/tests/test_*agent*.py`, `test_numbers.py`, `test_hits.py`) use a stubbed client and never call the API.
