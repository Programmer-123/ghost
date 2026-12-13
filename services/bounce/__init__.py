"""bounce: the first floor bounce of each drive after the front wall, from the behind-the-player phone video.

court.py     the court's named floor and wall points and lines (WSF sizes), in the repo's court coordinates.
camera.py    a small pinhole camera (copied, not imported, so the frontier packages stay apart).
floor.py     the floor map: the phone's camera solved from clicked court points (pilot_eye.yaml floor_px) or read
             from an opted-in autocal report (PREDICTED), with its expected error per pixel in the bounce zone.
track.py     ball candidates (measure.wall_point's own detector, imported) and tracks that survive a kink.
fit.py       the bounce: two ballistic arcs that meet on the floor, fitted to the ball's image track.
finder.py    one hit: frames after the wall sound, the kink, the floor sound as a soft prior, honest failures.
io.py, synth.py, validate.py, __main__.py: files, the MOCK renderer, the checks and the command line.
Report only: nothing in coach, measure, model or the trial code imports it. Every output says report_only.
"""
