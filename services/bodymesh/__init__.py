"""bodymesh: mesh model joints refined with 240 fps 2D joints, fixed bones and the watch. Report only. Owner: aryan.

A body mesh model (SAM 3D Body or GVHMR) runs on aryan's Mac on some frames of a hit. This package is the cloud
side: core.py (joint layout, mapping table, labels), contract.py (the model-output file), refine.py (the
least-squares smoother and its left-right swap test), sim.py (the MOCK world), compare.py (against
MediaPipe and the truth), io.py (every file read and written), run_model.py (the Mac runner, never run here),
validate.py and tune.py (the commands). Importing it never imports torch or any body-model package. Nothing in
the coach, the trials, the measuring code, the model or the web app imports it, and every output says
"report_only": true. The doc is docs/frontier/BODYMESH.md.
"""
