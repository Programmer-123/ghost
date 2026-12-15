"""shotq: each drive judged by where the ball went, its best and worst, and the body. Report only. Owner: aryan.

Treat each player as their own data set. A pre-registered rule (shotq.rule) labels every straight forehand drive
good, bad, uncertain or unlabelled from its ball outcome on known planes: the front-wall point (measure.wall_point)
and the first floor bounce (bounces.json from the bounce package, read as data). A label never claims more than
its inputs: MEASURED only when every input is. The reel (shotq.reel) cuts the player's 5 best and 5 worst labelled
drives from the clip with their numbers in orange. The contrast (shotq.contrast) compares good with bad shots on
a short pre-registered list of body measures, with bootstrap intervals, held-out blocks and confounders shown.
shotq.calibration reads bounce.courttest's court calibration (--bounce-calibration) and widens bounce's uncertainty;
shotq.wallcal reads mapclick.walltest's (--wall-calibration) for the wall point; shotq.maphash checks their maps.
Report only: nothing in the coach, the measuring code, the model or the trial code imports it.
"""
