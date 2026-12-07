"""The sources of information the estimator ships with, one FactorSource each. Owner: aryan.

    camera.CameraSource      the pose model's joints, noisier in depth, with Huber's loss
    bones.BoneSource         bone lengths that never change, and the hip centre at the origin
    motion.MotionSource      smooth motion: white noise on acceleration, per joint
    gyro.GyroSource          the watch's gyro on the racket forearm, pre-integrated between frames
    points.Points3D          3D joint positions from a second sensor, on their own time stamps
    points.Range             the distance from a known point to a joint

A new sensor is one more class like these; the solver (fusion/solver.py) is never edited.
"""

from __future__ import annotations

from fusion.sources.bones import BoneSource
from fusion.sources.camera import CameraSource
from fusion.sources.gyro import GyroSource
from fusion.sources.motion import MotionSource
from fusion.sources.points import Points3D, Range

__all__ = ["BoneSource", "CameraSource", "GyroSource", "MotionSource", "Points3D", "Range"]
