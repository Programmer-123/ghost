"""Simulated human demonstrators: an expert pushing controller bent by motor noise and planted habits. Owner: aryan.

Each MOCK person has a skill (which sets their motor noise) and one or two habits from a small fault library, each
with a severity from 0 (gone) to 1 (the worst modelled):

    off_centre    pushes to one side of the box's middle, so the box turns and ends crooked
    stops_short   stops pushing a few centimetres before the goal
    too_fast      pushes fast and does not slow down, so the box slides past the goal
    inconsistent  uses a different contact point and steering from one demo to the next
    jerky         pauses and jitters during the push

Practice slowly removes noise and every habit. A cue on a habit the person has removes a random share of it
(mean cue_mean, spread cue_sd); a cue on a habit they lack does almost nothing. Every setting is ASSUMED and lives
in params.py. The coach never sees these hidden numbers, only the measured demos (coach.measure).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from teachloop.params import Params, PopulationParams
from teachloop.task import Batch, start_states, state_array, step, to_world, to_local, wrap

CUE_TEXT = {
    "off_centre": "Push through the middle of the box's back face, not its corner.",
    "stops_short": "Keep pushing until the box sits on the goal mark, then stop.",
    "too_fast": "Slow right down for the last ten centimetres.",
    "inconsistent": "Use the same approach every time: same contact point, same line.",
    "jerky": "One smooth, continuous push; no pauses.",
}


@dataclass(frozen=True)
class Person:
    """One MOCK demonstrator. habits maps a fault to its severity (0..1). side is the off-centre side (+1 or -1)."""

    pid: str
    skill: float
    noise: float
    habits: dict[str, float] = field(default_factory=dict)
    side: float = 1.0

    def severity(self, fault: str) -> float:
        return float(self.habits.get(fault, 0.0))


@dataclass
class Demos:
    """n demonstrations: states (n, T, 5) before each action, actions (n, T, 2), final boxes (n, 3)."""

    states: np.ndarray
    actions: np.ndarray
    final_box: np.ndarray


def expert() -> Person:
    """The noiseless, habit-free demonstrator (used to check the learner and to set the coach's references)."""
    return Person(pid="expert", skill=1.0, noise=0.0)


def draw_person(pid: str, rng: np.random.Generator, pop: PopulationParams) -> Person:
    skill = float(rng.uniform())
    noise = pop.noise_low + (pop.noise_high - pop.noise_low) * (1.0 - skill)
    k = int(rng.integers(pop.habits_min, pop.habits_max + 1))
    faults = rng.choice(len(pop.faults), size=k, replace=False)
    habits = {pop.faults[int(i)]: float(rng.uniform(pop.severity_low, pop.severity_high)) for i in sorted(faults)}
    return Person(pid=pid, skill=skill, noise=noise, habits=habits, side=float(rng.choice([-1.0, 1.0])))


def practise(person: Person, demos: int, pop: PopulationParams) -> Person:
    """The person after `demos` more demonstrations with no cue."""
    f = demos / 50.0
    keep_noise = (1.0 - pop.practice_noise) ** f
    keep_habit = (1.0 - pop.practice_habit) ** f
    return replace(person, noise=person.noise * keep_noise,
                   habits={k: v * keep_habit for k, v in person.habits.items()})


def give_cue(person: Person, fault: str, rng: np.random.Generator, pop: PopulationParams,
             strength: float = 1.0) -> Person:
    """The person after hearing one cue aimed at `fault`. strength scales the cue's effect (a list dilutes it)."""
    habits = dict(person.habits)
    if fault in habits:
        share = float(np.clip(rng.normal(pop.cue_mean, pop.cue_sd), 0.0, 1.0)) * strength
        habits[fault] *= 1.0 - share
    else:
        for k in habits:
            habits[k] *= 1.0 - pop.wrong_cue * strength
    return replace(person, habits=habits)


def _controls(person: Person, n: int, rng: np.random.Generator, params: Params) -> dict[str, np.ndarray]:
    """Per-demo controller settings (each array has length n) for this person."""
    ex, pop = params.expert, params.population
    ones = np.ones(n)
    sev = person.severity
    bias = ones * person.side * pop.off_centre_bias * sev("off_centre")
    k_lat = ones * ex.k_lateral
    inc = sev("inconsistent")
    if inc > 0:
        bias = bias + rng.uniform(-1, 1, n) * pop.inconsistent_bias * inc
        k_lat = k_lat * (1.0 + rng.uniform(-1, 1, n) * pop.inconsistent_heading * inc)
    return {
        "bias": bias,
        "k_lat": k_lat,
        "k_theta": ones * ex.k_theta,
        "cruise": ones * ex.cruise * (1.0 + pop.too_fast_speed * sev("too_fast")),
        "slow_gain": ones * ex.slow_gain * (1.0 + pop.too_fast_slow * sev("too_fast")),
        "stop_short": ones * pop.stops_short_dist * sev("stops_short"),
        "pause_p": ones * pop.jerky_pause * sev("jerky"),
        "jitter": ones * pop.jerky_noise * sev("jerky"),
        "noise": ones * person.noise,
    }


def controller(b: Batch, c: dict[str, np.ndarray], params: Params) -> tuple[np.ndarray, np.ndarray]:
    """The noiseless intended action (B, 2) in world axes, and whether each episode is finished pushing."""
    task, ex = params.task, params.expert
    h, rp = task.half_size, task.pusher_radius
    gx, gy, _ = task.goal
    theta = b.box[:, 2]
    q = to_local(b.pusher - b.box[:, :2], theta)
    along = gx - b.box[:, 0]
    fade = np.clip(along / 0.15, 0.0, 1.0)
    theta_d = np.clip(-c["k_lat"] * (b.box[:, 1] - gy), -ex.max_heading, ex.max_heading) * fade
    s = np.clip(c["k_theta"] * wrap(theta - theta_d) + c["bias"], -ex.max_offset_frac * h, ex.max_offset_frac * h)
    rem = along - c["stop_short"]
    done = rem <= 0.003
    fx = -h - rp
    v = np.zeros_like(q)
    behind = q[:, 0] <= fx + 0.006
    aligned = behind & (np.abs(q[:, 1] - s) < 0.012) & (q[:, 0] > fx - 0.05)
    v_push = np.minimum(c["cruise"], c["slow_gain"] * np.maximum(rem, 0.0) + ex.slow_floor)
    v[:, 0] = np.where(aligned, v_push, 0.0)
    v[:, 1] = np.where(aligned, 3.0 * (s - q[:, 1]), 0.0)
    target = np.stack([np.full_like(s, fx - 0.02), s], 1)
    va = ex.approach_gain * (target - q)
    sp = np.linalg.norm(va, axis=1, keepdims=True)
    va = va * np.minimum(1.0, c["cruise"][:, None] / np.maximum(sp, 1e-12))
    side = np.where(q[:, 1] >= 0, 1.0, -1.0)
    beside = ~behind & (np.abs(q[:, 1]) < h + rp + 0.01)
    va[beside] = np.stack([-0.3 * c["cruise"][beside], side[beside] * c["cruise"][beside]], 1)
    ahead = ~behind & ~beside
    va[ahead] = np.stack([-c["cruise"][ahead], np.zeros(int(ahead.sum()))], 1)
    v = np.where(aligned[:, None], v, va)
    v[done] = 0.0
    return to_world(v, theta), done


def demonstrate(person: Person, n: int, rng: np.random.Generator, params: Params,
                starts: Batch | None = None, sub_block: int | None = None) -> Demos:
    """n demonstrations by this person from random (or given) start states, all simulated as one batch.
    With sub_block, the person practises after every sub_block demos (see block()); otherwise they stay as given."""
    return block(person, n, rng, params, starts, sub_block)[0]


def block(person: Person, n: int, rng: np.random.Generator, params: Params, starts: Batch | None = None,
          sub_block: int | None = None) -> tuple[Demos, Person]:
    """n demonstrations, practising after every sub_block of them: (the demos, the person afterwards)."""
    task, pop = params.task, params.population
    b = starts if starts is not None else start_states(n, rng, task)
    size = sub_block or n
    parts = []
    for lo in range(0, n, size):
        m = min(size, n - lo)
        parts.append(_controls(person, m, rng, params))
        if sub_block:
            person = practise(person, m, pop)
    c = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    T = task.steps
    states = np.zeros((n, T, 5))
    actions = np.zeros((n, T, 2))
    smooth = np.zeros((n, 2))
    paused = np.zeros(n, dtype=bool)
    rho = pop.noise_rho
    for t in range(T):
        states[:, t] = state_array(b)
        a, done = controller(b, c, params)
        smooth = rho * smooth + np.sqrt(1 - rho * rho) * rng.normal(0, 1, (n, 2)) * c["noise"][:, None]
        jitter = rng.normal(0, 1, (n, 2)) * c["jitter"][:, None]
        paused = np.where(paused, rng.uniform(size=n) < 0.7, rng.uniform(size=n) < c["pause_p"])
        a = np.where((done | paused)[:, None], 0.0, a + smooth + jitter)
        actions[:, t] = a
        b = step(b, a, task)
    return Demos(states=states, actions=actions, final_box=b.box.copy()), person


def concat(parts: list[Demos]) -> Demos:
    return Demos(states=np.concatenate([p.states for p in parts]), actions=np.concatenate([p.actions for p in parts]),
                 final_box=np.concatenate([p.final_box for p in parts]))
