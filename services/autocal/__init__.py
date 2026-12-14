"""autocal: place the phone from the court lines in the video, so a new player needs no tape measure.

From one or a few frames of a phone clip, autocal finds the court's painted lines and wall corners (cv2 only),
matches them to the standard court model with no clicks, and solves the phone's position, orientation and
focal length with an uncertainty. It suggests a session.yaml `phone:` block and a pilot_eye.yaml `wall_px`
block, labelled PREDICTED, written only to --out. `python -m autocal.validate --synthetic` checks it on
rendered court views (MOCK); `--real <session folder>` compares it with a tape-measured session.
Report only: nothing in the coach, the trials, the measuring code, the model or the web app imports it.
"""
