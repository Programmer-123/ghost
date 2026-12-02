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
