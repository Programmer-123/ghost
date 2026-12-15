"""The robot: behaviour cloning from one person's demos, then a success test on held-out start states. Owner: aryan.

The policy is k-nearest-neighbour regression (scikit-learn) from a state to the demonstrator's action. Both are put
in the box's own frame so one demo teaches every heading: the features are the pusher's position relative to the
box, the goal's position relative to the box, and the heading error; the target is the pusher velocity in box
axes. The robot then runs the task from `eval_starts` held-out start states (the same ones for every robot, from
eval_seed) and its success rate is the share that end inside the goal tolerance. CPU only, a fraction of a second.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import KNeighborsRegressor

from teachloop.demonstrators import Demos
from teachloop.params import Params
from teachloop.task import Batch, start_states, step, success, to_local, to_world, wrap


def features(pusher: np.ndarray, box: np.ndarray, params: Params) -> np.ndarray:
    """(B, 5) box-frame features of states, divided by the ASSUMED feature scales."""
    g = np.asarray(params.task.goal)
    theta = box[:, 2]
    q = to_local(pusher - box[:, :2], theta)
    gl = to_local(np.broadcast_to(g[:2], box[:, :2].shape) - box[:, :2], theta)
    f = np.concatenate([q, gl, wrap(theta - g[2])[:, None]], axis=1)
    return f / np.asarray(params.learner.feature_scale)


@dataclass
class Robot:
    model: KNeighborsRegressor

    def act(self, b: Batch, params: Params) -> np.ndarray:
        local = self.model.predict(features(b.pusher, b.box, params))
        return to_world(local, b.box[:, 2])


def train(demos: Demos, params: Params) -> Robot:
    """A k-NN policy fitted on every (state, action) pair of the demos."""
    s = demos.states.reshape(-1, 5)
    a = demos.actions.reshape(-1, 2)
    x = features(s[:, :2], s[:, 2:], params)
    y = to_local(a, s[:, 4])
    model = KNeighborsRegressor(n_neighbors=params.learner.k, algorithm="kd_tree")
    model.fit(x, y)
    return Robot(model=model)


def eval_starts(params: Params) -> Batch:
    return start_states(params.learner.eval_starts, np.random.default_rng(params.learner.eval_seed), params.task)


def success_rate(robot: Robot, params: Params, starts: Batch | None = None) -> float:
    """Share of the held-out start states the robot finishes inside the goal tolerance (0..1)."""
    b = starts if starts is not None else eval_starts(params)
    for _ in range(params.task.steps):
        b = step(b, robot.act(b, params), params.task)
    return float(success(b.box, params.task).mean())
