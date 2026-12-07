"""Two cameras turned into 3D measurements with error bars. REPORT ONLY. Owner: aryan.

A second camera (the iPad) stands in front of the player while the iPhone films from behind.
This package says where to stand it (twoview.place), ties the two clocks by sound and by
motion (clock, triangulate), calibrates each camera from the court's lines (calibrate),
and triangulates joints, the racket and the ball in court coordinates, each with a
covariance (triangulate, rigid, flight). handoff.Points3D passes the 3D points on.
Everything simulated is MOCK, assumed device numbers are ASSUMED, and nothing here is read
by the coach, the trials or the counted measurement.
"""

REPORT_ONLY = True
MOCK = "MOCK"
ASSUMED = "ASSUMED"
PREDICTED = "PREDICTED"
