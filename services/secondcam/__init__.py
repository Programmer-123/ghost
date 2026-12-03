"""A second camera beside the phone: checks that its recordings can sit on the phone's clock. Owner: aryan.

The phone that films from behind stays the only camera the counted measurement reads. A second device (an
iPad running the same GhostCapture app) is an extra recording, kept in its own folder, and nothing here feeds
the hit table, the model or the trials. Every output says "report_only": true.

    python -m secondcam.hometest <folder>     the home test: do the two clocks tie up by sound, and the watch's?
    python -m secondcam.validate --synthetic  known-answer checks on made-up takes (MOCK); --real for a recording

The clocks are tied by sound: both devices hear the same claps, and each device's frames share a clock with
its own sound. Set-up and the on-court steps are in docs/frontier/SECOND_CAMERA.md.
"""
