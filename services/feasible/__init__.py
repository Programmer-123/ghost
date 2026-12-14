"""Feasible: can this player's body actually make the ghost's swing? Report only. Owner: aryan.

signals.py   the hinge angles the repo computes (physics.metrics), one fixed filter, angular speed and acceleration.
dynamics.py  a planar four-link arm on a turning trunk: inverse dynamics for joint power, and its forward model.
envelope.py  each player's capacity envelope from their own swings, or the ASSUMED population ranges of motion.
check.py     one ghost against an envelope: FEASIBLE, STRETCH or INFEASIBLE, the binding joint and its excess.
sim.py       the MOCK players, their swings and the planted ghosts. io.py: every file read or written.
validate.py  the checks F1 to F6 (--synthetic) and the real-data report (--real). devtune.py: the settings' sweep.
Nothing in the coach, the trials, the measuring code, the model or the web app imports this package. It never
changes a ghost or a fix, and every output carries "report_only": true. docs/frontier/FEASIBLE.md explains it.
"""
