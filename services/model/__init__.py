"""The model and the smallest fix (Plan Prompt 10, claims C3 and C4). Owner: aryan.

    data.py       the fixed feature list, the outcomes, and which rows are clean enough to use
    learners.py   predict-the-average, the hackathon's physics (compare()), ridge, a Gaussian process, grey box
    evaluate.py   leave one block out, train on one session and test on another, the shuffle test, the ablation
    store.py      the stored model and its held-out result, and the run-time "learned or RULES" decision
    fix.py        the smallest fix: edit the skeleton, re-measure it, predict the ball, rank by the low end
    agent.py      what the coach's find_smallest_fix calls when the stored model has earned it
    synthetic.py  a made-up session with known relations, for the tests (labelled MOCK)

The report is scripts/model_report.py, which writes docs/showcase/model-report.md and, from real session
data only, c3 and c4 in docs/showcase/results.json.
"""
