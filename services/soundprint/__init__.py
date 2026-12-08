"""soundprint: read where on the strings the ball met the racket from the racket's sound. Report only.

A centred strike rings the strings; an off-centre one sounds duller, with more low frame energy. window.py cuts a
short window at the hit table's paired racket onset (never the wall sound), features.py measures its spectrum
(normalised for loudness and for the phone's distance), synth.py is the MOCK racket sound model, model.py holds
ridge regression, a k-nearest-neighbours baseline and the block-held-out scoring, io.py does all file reading and
writing, and validate.py runs the checks. Nothing in the coach, the trials, the measuring code, the acoustic code
or the model imports this package, and every output says "report_only": true. Owner: aryan.
"""
