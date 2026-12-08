"""gradphys: how much each joint moves the wall point, through impact and flight. Report only. Owner: aryan.

cx        the repo's impact rule and flight written so a complex number can pass through them (complex step).
chain     joint angles over time, then the racket at contact (forward kinematics with fixed bone lengths),
          then the launch, then the wall point. One pure function of one input vector.
sens      exact derivatives by complex step, central finite differences to check them, physical units,
          ranking, the delta method and its Monte Carlo check.
sim, real made-up swings and planted worlds (MOCK); real swing files and sessions (PREDICTED).
validate  python -m gradphys.validate --synthetic [--seed-set N] | --real.
Nothing in the coach, the trial runner, the measuring code, physics, the model or the web imports this.
"""
