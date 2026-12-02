# Decisions

One line per decision, newest last. Say what was decided and why.

- 29 Nov 2026: scope is forehand straight drive, one iPhone, one Apple Watch Series 4, one player.
- 1 Dec 2026: no court before Thu 3 Dec, so the pilot is Thu 3 Dec, and the coach agent is built against the hit table contract before the hit table exists.
- 2 Dec 2026 (acoustic, made overnight without aryan): onset fine timing uses an AIC change-point pick on a causal 1 kHz high-pass; the zero-phase band-pass used for detection biased picks about 0.4 ms early on synthetic hits.
- 2 Dec 2026: slowed-down audio is detected from the impacts' own spectrum (5 to 7.5 kHz against 1 to 3 kHz in the 8 ms after each strong onset), threshold -30 dB. A whole-file spectrum did not separate the renders from real-time files. Files near the threshold are refused, not trusted.
- 2 Dec 2026: claps are labelled before walls, so a run of claps is never read as racket-wall pairs. "clap" is a fifth label beside racket, wall, floor and unknown, because the sync code needs the claps.
- 2 Dec 2026: a racket with no wall sound gets a targeted second search inside its flight window at a 6 dB threshold. The racket's echo fills the 20 ms before the wall sound, so the wall's step is smaller.
- 2 Dec 2026: when a level dip of 15 dB or more sits within 30 ms of a second onset, that hit's wall-time uncertainty is widened to cover the onset just after the dip. On the 14 Nov iPad audio this makes the median wall uncertainty about 10 ms, so C2's 5% speed target depends on GhostCapture's raw sound removing the dip.
- 2 Dec 2026: session.yaml uses tape-measure language (distance from the front wall, from the forehand side wall, height); code converts it to ball.py's court coordinates. launch_dir_deg follows ball.py's azimuth convention (+ = towards the right wall).
- 2 Dec 2026: speeds from recordings with no session.yaml (the old hackathon audio) use the plan's example positions and are labelled ASSUMED GEOMETRY, never MEASURED.
- 2 Dec 2026 (coach agent, made overnight without aryan): the agent is the SDK's streaming tool runner inside the local FastAPI service, because its tools read local files. It sends the whole short history each request (thread=False): one code path, easy to replay.
- 2 Dec 2026: until the Prompt 10 model exists, find_smallest_fix is RULES, not learned. Of the hackathon fault rules only straight_arm (elbow) can be checked against the hit table; the others are listed as not checked, with the reason. Gains come from an aim model (shoulder turn 1.0 and forearm roll -0.3 degrees of launch direction per degree, each plus or minus 50%), sizes are capped by the player's own 10th to 90th percentile, and speed change is null with a note.
- 2 Dec 2026: the agent was built and tested on a 24-hit MOCK table (services/coach/tests/fixtures/mock_hits.json). Every number from it is labelled MOCK, and practice on it writes its trial log and notebook under data/processed/mock/, never the real ones.
- 2 Dec 2026: the number checker gates the stream sentence by sentence, so an unchecked sentence never reaches the page. After a failure Claude rewrites once with the numbers named; a second failure shows an error instead of a reply.
- 2 Dec 2026: a cue needs a prediction logged in the same turn, and a logged prediction needs a cue. log_prediction refuses when the low end of the range is at or below zero and allows one prediction per turn. Captions, hypotheses and notebook lines are number-checked by the tools themselves.
- 2 Dec 2026: tools return JSON strings, because the SDK treats a returned list or dict as content blocks.
- 2 Dec 2026: the service checks ANTHROPIC_API_KEY before it builds a client. The tests never load .env.local and never call the API.
- 2 Dec 2026: the hackathon's rule-based /coach/{id} route stays for the existing demo; the agent lives at /agent.
- 2 Dec 2026: no recorded run is committed yet. Tonight's runs came from the test stub, and a RECORDED label on one would mislead. Recordings carry live_api, and C5 counts only real-API turns on real hit tables.
- 2 Dec 2026: the agent panel names the clip and contact frame that show asks for but does not draw agent ghosts in 3D yet.
