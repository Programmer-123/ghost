"""Mechanics: where a swing's speed comes from, and why shots scatter. Report only. Owner: aryan.

chain     splits the racket hand's speed at contact between pelvis, trunk, upper arm and forearm, times the
          chain's peaks, and gives a band for racket-head speed (PREDICTED, with ASSUMED inputs).
scatter   tests one law fixed before the court data exists: wall-height scatter grows with how fast the
          forearm rolls at contact, because a timing slip becomes a face-angle slip.
validate  every pass bar, on made-up data with known answers (MOCK) and on the committed swings.

Nothing here is imported by the coach, the trial runner, the measuring code or the model.
"""
