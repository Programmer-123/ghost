"""visionprops: vision proposes, code disposes. Report only. Owner: aryan.

Claude looks at a strip of rendered skeleton key frames (frames.py, drawn in memory, never video) and proposes
at most three candidate instruments, each a small pure function in discovery's instrument format with a
one-sentence rationale and the fault it names (prompt.py). Every proposal goes through discovery's own sandbox,
hash-chained registry and pre-registered gate, logged before it is evaluated (pipeline.py). The gate, on held-out
hits, decides whether an instrument carries real information; Claude never supplies a number. client.py wraps
the one API call; tests and --synthetic use stub.py's canned replies. world.py is discovery's two-day simulator
with one planted visual timing fault (MOCK). io.py holds every file read and write. Nothing in the coach, the
trials, the measuring code or the model imports this package, and every output says "report_only": true.
"""
