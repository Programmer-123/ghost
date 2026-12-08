"""Racket: the racket face and the contact point, from the camera and the watch. Owner: aryan.

Nothing here touches the counted pipeline. Every output is report only ("report_only": true).
- model, camera, so3: the racket's named points, a pinhole camera and rotation maths.
- pose, observe: one frame, one camera, and what a camera can see of the face (Cramer-Rao).
- sim: a MOCK forehand swing with a racket, cameras, a watch gyro and a ball. Truth for everything.
- gyro, swing: the swing-level estimator. The camera fixes the racket while it is seen obliquely,
  the watch's gyro carries that orientation forward to contact.
- ball, contact: the ball labels the face (PREDICTED from an ASSUMED impact), and where the ball met the strings.
- tape, render, labelpage, io, validate: tape markers, made-up frames, the click page, files, the checks.
"""

REPORT_ONLY = True
LABEL_MOCK, LABEL_PREDICTED, LABEL_ASSUMED = "MOCK", "PREDICTED", "ASSUMED"
