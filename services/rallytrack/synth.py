"""The MOCK world: truth, the list world, pixel windows, sound and the watch, for the worlds below. Owner: aryan.

Cloud only, no footage. Every planted size is ASSUMED and everything a simulated run prints is MOCK. The two worlds
the MOCK bars are read on (BARS.md section 5) are the constants VERDICT and MISMATCH below, committed before the first
run on validate seeds; the three REPORT worlds follow them. A test pins them to the registered table.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class World:
    """One planted world. A pair (lo, hi) is drawn evenly; one draw per session unless the name says otherwise."""

    name: str
    size: tuple[int, int]  # frame width, height
    render_fps: float
    seen_every: int  # the tracker sees every n-th rendered frame ...
    seen_phase: int  # ... starting at this one
    exposure_ms: tuple[float, float]
    rolling_ms: tuple[float, float]  # rolling shutter, first row to last
    offset_ms: tuple[float, float]  # video minus audio offset, one draw per clip
    hfov_deg: float  # what the estimator is told
    hfov_within_deg: float  # the true field of view is within this of it
    distortion_px: tuple[float, float]  # shift at the frame corner, one radial term
    cam_height_m: tuple[float, float]
    cam_back_m: tuple[float, float]  # behind the near baseline
    cam_off_m: float  # off the centre line, up to this either side
    line_clicks: bool  # 12 line clicks besides the named points in frame
    click_sd_px: tuple[float, float]
    contrast: tuple[float, float]  # ball over court, grey levels of the ball channel
    noise_sd: tuple[float, float]  # pixel noise, grey levels of the ball channel
    mesh_factor: float  # contrast times this through the net mesh
    line_factor: float  # and this over a painted line
    shift_sd_px: float  # common centroid shift per clip, SD each axis
    clutter_rate: float  # false candidates per frame (Poisson mean)
    other_balls: tuple[int, int]  # other courts with a ball in play
    lost_in_front: float  # a ball in front of a player's image box is not found on this share of frames
    player_w_m: float
    player_h_m: float
    cd: tuple[float, float]  # drag coefficient, one draw per rally
    wind_mps: tuple[float, float]  # steady, any direction
    topspin_rpm: tuple[float, float]
    slice_share: float
    slice_rpm: tuple[float, float]
    serve_rpm: tuple[float, float]
    tilt_deg: float  # spin axis tilt, rally shots
    serve_tilt_deg: float
    lift_per_s: float  # CL = this x S (S = radius x spin / speed) ...
    lift_max: float  # ... at most this
    spin_decay_s: float
    restitution: tuple[float, float]
    friction: tuple[float, float]
    contact_ms: tuple[float, float]
    speed_mps: tuple[float, float]
    serve_speed_mps: tuple[float, float]
    more_shots: tuple[int, int]  # a serve and this many more shots
    near_line_share: float
    air_temp_c: tuple[float, float]
    temp_told_within_c: float | None  # None: the estimator is told nothing and uses 20 C
    sound_wind_pull: float  # up to this share of the speed of sound
    onset_sd_hit_ms: float
    onset_sd_bounce_ms: float
    heard_hit_near: float
    heard_hit_far: float
    heard_bounce_12m: float  # within 12 m ...
    heard_bounce_30m: float  # ... and at 30 m, a straight line between
    false_onsets_per_s: float
    wearer_near_share: float
    watch_missed: float
    watch_swings_per_rally: float
    watch_offset_s: float
    watch_drift_ppm: float
    clap_groups: int
    claps_per_group: int
    watch_tie_extra_sd_ms: float


VERDICT = World(
    name="verdict", size=(1920, 1080), render_fps=240.0, seen_every=4, seen_phase=0,
    exposure_ms=(0.5, 3.0), rolling_ms=(2.0, 4.0), offset_ms=(-20.0, 20.0),
    hfov_deg=69.4, hfov_within_deg=1.5, distortion_px=(0.0, 0.0),
    cam_height_m=(2.6, 3.2), cam_back_m=(5.0, 6.4), cam_off_m=1.5, line_clicks=True, click_sd_px=(1.0, 2.0),
    contrast=(60.0, 120.0), noise_sd=(3.0, 5.0), mesh_factor=0.8, line_factor=0.6, shift_sd_px=0.15,
    clutter_rate=0.3, other_balls=(0, 2), lost_in_front=0.85, player_w_m=0.5, player_h_m=1.8,
    cd=(0.45, 0.57), wind_mps=(0.0, 0.0),
    topspin_rpm=(500.0, 3500.0), slice_share=0.2, slice_rpm=(500.0, 2500.0), serve_rpm=(1000.0, 4000.0),
    tilt_deg=25.0, serve_tilt_deg=60.0, lift_per_s=0.6, lift_max=0.35, spin_decay_s=6.0,
    restitution=(0.70, 0.80), friction=(0.50, 0.75), contact_ms=(3.5, 5.5),
    speed_mps=(18.0, 32.0), serve_speed_mps=(35.0, 55.0), more_shots=(3, 9), near_line_share=0.40,
    air_temp_c=(8.0, 32.0), temp_told_within_c=3.0, sound_wind_pull=0.0,
    onset_sd_hit_ms=0.3, onset_sd_bounce_ms=0.5, heard_hit_near=0.98, heard_hit_far=0.90,
    heard_bounce_12m=0.80, heard_bounce_30m=0.40, false_onsets_per_s=0.4,
    wearer_near_share=0.5, watch_missed=0.03, watch_swings_per_rally=0.5,
    watch_offset_s=41.3, watch_drift_ppm=25.0, clap_groups=2, claps_per_group=5, watch_tie_extra_sd_ms=0.0,
)

MISMATCH = replace(
    VERDICT, name="mismatch", exposure_ms=(2.5, 4.0), rolling_ms=(3.0, 4.0), offset_ms=(-40.0, 40.0),
    hfov_within_deg=3.0, distortion_px=(0.5, 1.5), cam_height_m=(1.9, 2.4), cam_back_m=(4.0, 5.0), cam_off_m=3.0,
    line_clicks=False, click_sd_px=(2.0, 3.0), contrast=(30.0, 60.0), noise_sd=(5.0, 8.0), mesh_factor=0.6,
    line_factor=0.4, shift_sd_px=0.30, clutter_rate=1.0, other_balls=(2, 3), lost_in_front=0.95,
    player_w_m=0.6, player_h_m=1.9, wind_mps=(0.0, 5.0), lift_per_s=0.75, lift_max=0.45, spin_decay_s=2.0,
    restitution=(0.78, 0.88), friction=(0.75, 0.95), contact_ms=(3.0, 7.0), temp_told_within_c=None,
    sound_wind_pull=0.015, onset_sd_hit_ms=1.0, onset_sd_bounce_ms=1.5, heard_hit_near=0.90, heard_hit_far=0.60,
    heard_bounce_12m=0.40, heard_bounce_30m=0.10, false_onsets_per_s=2.0, watch_missed=0.15,
    watch_swings_per_rally=1.5, watch_tie_extra_sd_ms=5.0,
)

# Three more worlds, REPORT only (SPEC 6.6), each on a small fixed set.
NATIVE60 = replace(VERDICT, name="native60", render_fps=60.0, seen_every=1, exposure_ms=(4.0, 12.0),
                   rolling_ms=(8.0, 14.0))
UHD = replace(VERDICT, name="uhd", size=(3840, 2160))
ALL240 = replace(VERDICT, name="all240", seen_every=1)

WORLDS = {w.name: w for w in (VERDICT, MISMATCH, NATIVE60, UHD, ALL240)}
