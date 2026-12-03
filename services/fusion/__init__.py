"""One estimate of a squash swing, with error bars (frontier build 1, report only). Owner: aryan.

fuse() finds the most probable motion of 12 body joints through a swing given the pose model's joints, bone
lengths that never change, motion that is smooth in time and, when there is one, the watch's gyro. It returns
joint paths with exact bone lengths and a standard deviation on every number read off them.

    core.fuse(times, joints, ...) -> FusionResult      sources/   one FactorSource per kind of information
    io         every file reader                       synth      the simulator (MOCK)
    validate   python -m fusion.validate --synthetic | --real

Nothing here is read by the coach, the trial runner or the measuring code. The doc is docs/frontier/FUSION.md.
"""
