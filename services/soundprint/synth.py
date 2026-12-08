"""The MOCK racket sound model: a struck string bed plus frame modes, heard by a phone on a squash court. Owner: aryan.

Every number here is ASSUMED and everything this file makes is MOCK. It is never shown as a recording.

The racket. Contact is (u, v) metres from the sweet spot, which sits at the middle of a round string bed of
radius a: u along the shaft (towards the tip), v across. The sound is a sum of decaying modes plus a short
"pop" of the ball on the strings:
- string bed (0,1), (1,1), (2,1) modes at f_s x 1, 1.593, 2.136 (a round membrane's ratios), with amplitudes
  J0(2.405 rho), |J1(3.832 rho)|, 0.6 |J2(5.136 rho)|, rho = r / a, and a ring that is shorter near the rim
  (decay time x (1 - 0.4 rho));
- the frame's first bending mode, amplitude 0.6 (0.08 + |u| / a) (its node sits at the sweet spot), and its
  first torsion mode, 0.5 (0.05 + |v| / a); the (1,1) and (2,1) string modes have 0.75 and 0.6 times the
  (0,1) mode's decay time; rho is capped at 0.95;
- the pop: noise low-passed at 6 kHz x (1 - 0.4 rho) and high-passed at 1 kHz, amplitude 3 (1 - 0.5 rho^2) and
  decay time 1.2 ms x (1 - 0.3 rho): quieter, duller and shorter near the rim.
These contact-effect sizes are World fields (frame_gain, frame_floor, torsion_gain, torsion_floor,
mode_decay_ratios, j2_gain, pop_gain, pop_rim_drop, pop_decay_rim, rho_cap), printed by validate as ASSUMED.
Mode frequencies are of the order of tennis values in Brody, Cross and Lindsey (2002), "The Physics and Technology
of Tennis": a string bed near 500 to 650 Hz and a frame's first bending mode near 100 to 200 Hz. A squash
racket's smaller head is put a little higher (600 Hz, 180 Hz, torsion 400 Hz). None is a squash measurement.

Ball speed v sets loudness (modes x (v / 30)^1, pop x (v / 30)^1.5) and the contact time T = 3.5 ms x
(v / 30)^-0.2, which weights each mode by 1 / sqrt(1 + (f T)^2): faster hits sound a little brighter, so speed
is a real confound here (check S3).

The court. The phone, d metres away, hears the sound straight (amplitude 1 / d, less air absorption), off the
floor (gain 0.8, the longer path from the two heights), and as reverberation: the dry sound convolved with
decaying noise whose total energy over the straight sound's is (d / r_c)^2, r_c = 0.057 sqrt(V / RT60) (the
critical distance for a 300 m^3 court; RT60 1.5, 1.2 and 0.8 s below 1 kHz, 1 to 4 kHz and above 4 kHz). Each
block has its own microphone tilt (+-0.5 dB per octave) and string tension (+-2% on the string modes); each hit
jitters every mode's amplitude (25%) and frequency (2%). Pink court noise is fixed in absolute level: 30 dB
below a centred 30 m/s hit at 5 m. Each hit is its own 0.46 s clip: noise, the racket sound at 0.20 s and its
wall sound (acoustic.synth.impact, 3 to 9 dB louder than the racket sound in the onset detector's band over the
first 3 ms: heard from behind, the front wall is the louder sound, 3 to 20 dB in acoustic/events.py's
QUIET_RACKET_DROP_DB from the 5 Dec pilot) 100 to 160 ms later, so the repo's acoustic.events finds and pairs the
two.

A world with `null=True` makes the sound from one contact point and the label from another, drawn independently:
the sound then says nothing about the label (check S5).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt
from scipy.special import jv

from acoustic.audio import Audio
from acoustic.events import hits_from_events, label_events
from acoustic.onsets import bandpass
from acoustic.onsets import onsets as find_onsets
from acoustic.synth import impact
from soundprint import window as win
from soundprint.core import MOCK, SoundprintError
from soundprint.features import SOUND_SPEED_MPS, SoundPath, air_absorption_db_per_m

RATE = 48000
RACKET_AT_S = 0.20
CLIP_S = 0.46
SEGMENT = 8192  # samples of racket sound rendered (0.17 s at 48 kHz)
SPEED_REF_MPS = 30.0
BESSEL_ZEROS = (2.4048, 3.8317, 5.1356)


@dataclass(frozen=True)
class World:
    """Every planted size of the MOCK model (all ASSUMED). The default is the pre-registered main world."""

    name: str = "main"
    string_hz: float = 600.0
    frame_bend_hz: float = 180.0
    frame_torsion_hz: float = 400.0
    torsion: bool = True
    head_radius_m: float = 0.11
    frame_tau_s: float = 0.030
    torsion_tau_s: float = 0.020
    string_tau_s: float = 0.008
    string_rim_drop: float = 0.4
    frame_law: str = "linear"  # frame bending excitation grows with |u| ("linear") or with u^2 ("square")
    pop_tau_s: float = 0.0012
    pop_corner_hz: float = 6000.0
    pop_dull: float = 0.4
    amp_jitter: float = 0.25
    freq_jitter: float = 0.02
    block_freq_jitter: float = 0.02
    block_tilt_db_per_oct: float = 0.5
    contact_sd_m: tuple[float, float] = (0.035, 0.025)  # (u, v)
    speed_range_mps: tuple[float, float] = (20.0, 60.0)
    speed_exp_modes: float = 1.0
    speed_exp_pop: float = 1.5
    contact_time_s: float = 0.0035
    contact_time_exp: float = -0.2
    snr_db: float = 30.0
    volume_m3: float = 300.0
    rt60_s: tuple[float, float, float] = (1.5, 1.2, 0.8)
    floor_gain: float = 0.8
    phone_height_m: float = 1.3
    contact_height_m: float = 0.6
    contact_height_sd_m: float = 0.10
    phone_distance_m: float = 5.0
    block_distance_sd_m: float = 0.3
    hit_distance_sd_m: float = 0.15
    tape_unc_m: float = 0.10  # the stated phone distance is off by this much (sd), once per block
    # The contact-effect sizes (dry_sound): what the features read. Frame bending amplitude
    # frame_gain x (frame_floor + |u| / a), or frame_gain x (frame_floor + frame_square_gain x (u / a)^2) for the
    # square law; torsion torsion_gain x (torsion_floor + |v| / a); the (1,1) and (2,1) string modes decay
    # mode_decay_ratios x the (0,1) mode's time, and the (2,1) mode's amplitude is j2_gain x |J2|; the pop's
    # amplitude is pop_gain x (1 - pop_rim_drop x rho^2) and its decay time pop_tau_s x (1 - pop_decay_rim x rho);
    # rho = r / a is capped at rho_cap.
    frame_gain: float = 0.6
    frame_floor: float = 0.08
    frame_square_gain: float = 2.5
    torsion_gain: float = 0.5
    torsion_floor: float = 0.05
    mode_decay_ratios: tuple[float, float] = (0.75, 0.6)
    j2_gain: float = 0.6
    pop_gain: float = 3.0
    pop_rim_drop: float = 0.5
    pop_decay_rim: float = 0.3
    rho_cap: float = 0.95
    null: bool = False

    def planted(self) -> dict[str, Any]:
        return asdict(self)


MAIN = World()
NULL = replace(MAIN, name="null", null=True)
# Added before any result was seen, to show the estimator when the sound model is partly wrong: other mode
# frequencies, a square-law frame, no torsion mode, a pop that is not duller near the rim, a string ring that does
# not shorten, more jitter, more noise and a livelier court. It keeps what the features read: the round
# membrane's mode ratios and Bessel amplitude laws, the pop growing quieter near the rim, and a string mode
# (720 Hz) and frame mode (150 Hz) inside the features' search bands. So M2 is a weak test of a racket that
# sounds structurally different.
MISMATCH = replace(MAIN, name="mismatch", string_hz=720.0, frame_bend_hz=150.0, torsion=False, frame_law="square",
                   pop_dull=0.0, string_rim_drop=0.0, amp_jitter=0.40, snr_db=20.0, rt60_s=(2.0, 1.6, 1.0))


@dataclass(frozen=True)
class Block:
    index: int
    string_factor: float
    tilt_db_per_oct: float
    distance_m: float  # the phone's true distance for this block
    stated_distance_m: float  # what session.yaml would say (tape error)


@dataclass(frozen=True)
class HitSpec:
    """One simulated hit: where the sound came from, its label, and how it was heard."""

    u_m: float
    v_m: float
    label_u_m: float
    label_v_m: float
    speed_mps: float
    distance_m: float
    stated_distance_m: float
    contact_height_m: float
    block: Block
    seed: tuple[int, ...]

    @property
    def label_distance_m(self) -> float:
        return math.hypot(self.label_u_m, self.label_v_m)


def draw_contact(world: World, rng: np.random.Generator) -> tuple[float, float]:
    """A contact point on the strings (rho at most 0.9), u ~ N(0, 3.5 cm), v ~ N(0, 2.5 cm) by default."""
    for _ in range(100):
        u = float(rng.normal(0.0, world.contact_sd_m[0]))
        v = float(rng.normal(0.0, world.contact_sd_m[1]))
        if math.hypot(u, v) <= 0.9 * world.head_radius_m:
            return u, v
    raise SoundprintError("could not draw a contact point on the strings: the contact spread is too wide")


def draw_block(world: World, seed: int, index: int) -> Block:
    rng = np.random.default_rng([seed, index, 11])
    d = world.phone_distance_m + float(rng.normal(0.0, world.block_distance_sd_m))
    return Block(index=index, string_factor=1.0 + float(rng.normal(0.0, world.block_freq_jitter)),
                 tilt_db_per_oct=float(rng.normal(0.0, world.block_tilt_db_per_oct)), distance_m=d,
                 stated_distance_m=d + float(rng.normal(0.0, world.tape_unc_m)))


def draw_hit(world: World, seed: int, block: Block, k: int) -> HitSpec:
    rng = np.random.default_rng([seed, block.index, k, 13])
    u, v = draw_contact(world, rng)
    lu, lv = draw_contact(world, rng) if world.null else (u, v)
    speed = float(rng.uniform(*world.speed_range_mps))
    dist = block.distance_m + float(rng.normal(0.0, world.hit_distance_sd_m))
    h = world.contact_height_m + float(rng.normal(0.0, world.contact_height_sd_m))
    return HitSpec(u_m=u, v_m=v, label_u_m=lu, label_v_m=lv, speed_mps=speed, distance_m=dist,
                   stated_distance_m=dist - block.distance_m + block.stated_distance_m,
                   contact_height_m=max(0.2, h), block=block, seed=(seed, block.index, k, 17))


@dataclass(frozen=True)
class _Draws:
    """Every random number one hit's sound needs, drawn in a fixed order, so a hit can be heard again with only its
    speed or distance changed (common random numbers, checks S3 and S4)."""

    amp: np.ndarray
    freq: np.ndarray
    phase: np.ndarray
    pop: np.ndarray
    reverb: np.ndarray  # (3, SEGMENT)
    noise: np.ndarray
    wall_gap_s: float
    wall_level: float  # dB above the racket sound, in the onset detector's band, first 3 ms
    wall_seed: int


def _draws(world: World, seed: tuple[int, ...]) -> _Draws:
    rng = np.random.default_rng(list(seed))
    n_clip = int(round(CLIP_S * RATE))
    return _Draws(amp=np.exp(rng.normal(0.0, world.amp_jitter, 6)), freq=1.0 + rng.normal(0.0, world.freq_jitter, 6),
                  phase=rng.uniform(0.0, 2 * np.pi, 6), pop=rng.normal(0.0, 1.0, SEGMENT),
                  reverb=rng.normal(0.0, 1.0, (3, SEGMENT)), noise=rng.normal(0.0, 1.0, n_clip),
                  wall_gap_s=float(rng.uniform(0.100, 0.160)), wall_level=float(rng.uniform(3.0, 9.0)),
                  wall_seed=int(rng.integers(0, 2**31 - 1)))


@lru_cache(maxsize=32)
def _sos(kind: str, f: float | tuple[float, float], order: int = 2) -> np.ndarray:
    return butter(order, f, btype=kind, fs=RATE, output="sos")


def dry_sound(world: World, u: float, v: float, speed: float, string_factor: float, d: _Draws) -> np.ndarray:
    """The racket's own sound (1 m, no room), SEGMENT samples from the moment of contact."""
    t = np.arange(SEGMENT) / RATE
    a = world.head_radius_m
    rho = min(math.hypot(u, v) / a, world.rho_cap)
    s_hz = world.string_hz * string_factor
    frame_amp = abs(u) / a if world.frame_law == "linear" else world.frame_square_gain * (u / a) ** 2
    s_tau = world.string_tau_s * (1.0 - world.string_rim_drop * rho)
    modes = [  # (frequency, amplitude, decay time)
        (s_hz, abs(jv(0, BESSEL_ZEROS[0] * rho)), s_tau),
        (s_hz * BESSEL_ZEROS[1] / BESSEL_ZEROS[0], abs(jv(1, BESSEL_ZEROS[1] * rho)),
         world.mode_decay_ratios[0] * s_tau),
        (s_hz * BESSEL_ZEROS[2] / BESSEL_ZEROS[0], world.j2_gain * abs(jv(2, BESSEL_ZEROS[2] * rho)),
         world.mode_decay_ratios[1] * s_tau),
        (world.frame_bend_hz, world.frame_gain * (world.frame_floor + frame_amp), world.frame_tau_s),
        (world.frame_torsion_hz, world.torsion_gain * (world.torsion_floor + abs(v) / a) if world.torsion else 0.0,
         world.torsion_tau_s),
    ]
    contact_t = world.contact_time_s * (speed / SPEED_REF_MPS) ** world.contact_time_exp
    attack = np.clip(t / 0.0002, 0.0, 1.0)
    x = np.zeros(SEGMENT)
    loud_modes = (speed / SPEED_REF_MPS) ** world.speed_exp_modes
    for i, (f, amp, tau) in enumerate(modes):
        f = f * d.freq[i]
        weight = 1.0 / math.sqrt(1.0 + (f * contact_t) ** 2)
        x += loud_modes * amp * d.amp[i] * weight * np.exp(-t / tau) * np.sin(2 * np.pi * f * t + d.phase[i])
    corner = world.pop_corner_hz * (1.0 - world.pop_dull * rho)
    pop = sosfilt(_sos("high", 1000.0), sosfilt(_sos("low", corner, 4), d.pop))
    pop *= np.exp(-t / (world.pop_tau_s * (1.0 - world.pop_decay_rim * rho)))
    pop_amp = (world.pop_gain * (1.0 - world.pop_rim_drop * rho**2) * d.amp[5]
               * (speed / SPEED_REF_MPS) ** world.speed_exp_pop)
    x += pop_amp * pop
    return x * attack


def _reverb_ir(world: World, d: _Draws) -> np.ndarray:
    """Decaying noise in three bands; each band's total energy is 1 / r_c^2 for its own RT60 (see the docstring)."""
    t = np.arange(SEGMENT) / RATE
    bands = [_sos("low", 1000.0, 4), _sos("band", (1000.0, 4000.0), 4), _sos("high", 4000.0, 4)]
    ramp = np.clip((t - 0.002) / 0.001, 0.0, 1.0)
    h = np.zeros(SEGMENT)
    for sos, rt60, noise in zip(bands, world.rt60_s, d.reverb):
        tau = rt60 / 6.91
        r_c = 0.057 * math.sqrt(world.volume_m3 / rt60)
        c = 1.0 / (r_c * math.sqrt(RATE * tau / 2.0))
        h += c * sosfilt(sos, noise) * np.exp(-t / tau)
    return h * ramp


def at_phone(world: World, dry: np.ndarray, distance_m: float, contact_height_m: float, tilt_db_per_oct: float,
             d: _Draws) -> np.ndarray:
    """What the phone hears of the racket sound: straight, off the floor, and reverberant (SEGMENT samples)."""
    n2 = 2 * SEGMENT
    f = np.fft.rfftfreq(n2, 1.0 / RATE)
    spec = np.fft.rfft(dry, n2)
    horiz2 = max(distance_m**2 - (world.phone_height_m - contact_height_m) ** 2, 0.01)
    r_floor = math.sqrt(horiz2 + (world.phone_height_m + contact_height_m) ** 2)
    air = 10.0 ** (-air_absorption_db_per_m(f) * distance_m / 20.0)
    floor = world.floor_gain / r_floor * np.exp(-2j * np.pi * f * (r_floor - distance_m) / SOUND_SPEED_MPS)
    straight = air * (1.0 / distance_m + floor)
    reverb = np.fft.rfft(_reverb_ir(world, d), n2)
    tilt = 10.0 ** (tilt_db_per_oct * np.log2(np.maximum(f, 20.0) / 1000.0) / 20.0)
    y = np.fft.irfft(spec * (straight + reverb) * tilt, n2)[:SEGMENT]
    fade = int(0.02 * RATE)
    y[-fade:] *= np.linspace(1.0, 0.0, fade)
    return y


@lru_cache(maxsize=16)
def noise_sd(world: World) -> float:
    """The court noise's absolute level: snr_db below a centred 30 m/s hit at 5 m in the 42 ms window."""
    d = _draws(world, (424242, 0, 0, 0))
    ref = replace(d, amp=np.ones(6), freq=np.ones(6))
    y = at_phone(world, dry_sound(world, 0.0, 0.0, SPEED_REF_MPS, 1.0, ref), world.phone_distance_m,
                 world.contact_height_m, 0.0, ref)
    n = win.window_length(RATE)
    p_signal = float(np.mean(y[:n] ** 2))
    pink = _pink(ref.noise)
    return math.sqrt(p_signal / 10.0 ** (world.snr_db / 10.0)) / float(np.std(pink))


def _pink(white: np.ndarray) -> np.ndarray:
    """Noise with power falling as 1 / f from 50 Hz, cut above 8 kHz."""
    f = np.fft.rfftfreq(len(white), 1.0 / RATE)
    shape = 1.0 / np.sqrt(np.maximum(f, 50.0))
    shape[f > 8000.0] = 0.0
    return np.fft.irfft(np.fft.rfft(white) * shape, len(white))


def render(world: World, spec: HitSpec, speed_mps: float | None = None, distance_m: float | None = None) -> Audio:
    """The hit's 0.46 s MOCK clip. speed_mps or distance_m replace the hit's own (every random number stays)."""
    d = _draws(world, spec.seed)
    speed = spec.speed_mps if speed_mps is None else speed_mps
    dist = spec.distance_m if distance_m is None else distance_m
    dry = dry_sound(world, spec.u_m, spec.v_m, speed, spec.block.string_factor, d)
    y = at_phone(world, dry, dist, spec.contact_height_m, spec.block.tilt_db_per_oct, d)
    x = noise_sd(world) * _pink(d.noise)
    i = int(round(RACKET_AT_S * RATE))
    x[i : i + SEGMENT] += y[: len(x) - i]
    j = int(round((RACKET_AT_S + d.wall_gap_s) * RATE))
    wall = impact(RATE, np.random.default_rng(d.wall_seed), level=1.0)
    n3 = int(0.003 * RATE)
    racket_band = float(np.mean(bandpass(y[: 4 * n3], RATE)[:n3] ** 2))
    wall_band = float(np.mean(bandpass(wall[: 4 * n3], RATE)[:n3] ** 2))
    wall *= math.sqrt(racket_band / wall_band * 10.0 ** (d.wall_level / 10.0))
    x[j:] += wall[: len(x) - j]
    return Audio(samples=x, rate=RATE, source=f"synthetic hit {spec.seed} ({MOCK})", original_rate=RATE)


def paired_racket_window(audio: Audio, near_s: float = RACKET_AT_S, tol_s: float = 0.005) -> tuple[win.Window, Any]:
    """The repo's own sound analysis on the clip (acoustic.onsets and acoustic.events), then soundprint's window at
    the paired racket onset near `near_s`. Returns (window, the acoustic.events Hit)."""
    events = label_events(find_onsets(audio), audio=audio)
    for hit in hits_from_events(events):
        if abs(hit.racket.t - near_s) <= tol_s and hit.wall is not None:
            return win.from_hit(audio, hit), hit
    raise SoundprintError(f"acoustic.events found no racket sound paired with a wall sound near {near_s:.3f} s in "
                          f"{audio.source}")


def stated_path(world: World, spec: HitSpec, distance_m: float | None = None) -> SoundPath:
    """The sound path the estimator is told: the stated phone distance (the true one plus a tape error)."""
    dist = spec.stated_distance_m if distance_m is None else distance_m
    return SoundPath(distance_m=dist, label=MOCK)


__all__ = ["Block", "HitSpec", "MAIN", "MISMATCH", "NULL", "RATE", "World", "at_phone", "draw_block",
           "draw_contact", "draw_hit", "dry_sound", "noise_sd", "paired_racket_window", "render", "stated_path"]
