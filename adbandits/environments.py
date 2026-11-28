"""Reward environments.

All of them expose the same two methods:

    means(t)            -> true click probability of each arm at step t, shape (K,)
    sample(arms, t, rng) -> observed 0/1 rewards for a vector of arms

Regret is always computed from means(), i.e. pseudo-regret, so the noise of
the click draws doesn't leak into the comparison between policies.
"""
from __future__ import annotations

import numpy as np


class BernoulliEnv:
    def __init__(self, mu, arm_names=None):
        self.mu = np.asarray(mu, dtype=float)
        self.n_arms = len(self.mu)
        self.arm_names = arm_names or [f"arm{i}" for i in range(self.n_arms)]

    def means(self, t):
        return self.mu

    def sample(self, arms, t, rng):
        return (rng.random(len(arms)) < self.means(t)[arms]).astype(float)


class ClickMatrixEnv(BernoulliEnv):
    """Bootstraps rows of a fully observed (users x ads) click matrix.

    The classic 'Ads CTR Optimisation' file has a click/no-click for *every*
    ad on every row, so we can replay any policy against it without needing
    a model of the user.  Each step draws a random row; the reward of an
    arm is whatever that row says.  Rewards within a row are correlated,
    which a plain Bernoulli simulation would miss.
    """

    def __init__(self, matrix, arm_names=None):
        self.matrix = np.asarray(matrix, dtype=float)
        super().__init__(self.matrix.mean(axis=0), arm_names)

    def sample(self, arms, t, rng):
        rows = rng.integers(0, len(self.matrix), len(arms))
        return self.matrix[rows, arms]


class LogDrivenEnv(BernoulliEnv):
    """Click probabilities that move over time, taken from the hourly
    ground-truth CTRs in the campaign log (shape: n_rounds x K).

    The horizon is stretched over the log, so step t uses log round
    floor(t * n_rounds / horizon).
    """

    def __init__(self, ctr_table, horizon, arm_names=None):
        self.table = np.asarray(ctr_table, dtype=float)
        self.horizon = horizon
        super().__init__(self.table.mean(axis=0), arm_names)

    def means(self, t):
        idx = min(int(t * len(self.table) / self.horizon), len(self.table) - 1)
        return self.table[idx]


class AbruptChangeEnv(BernoulliEnv):
    """Creative fatigue, simplest version: at `change_at` the CTRs switch
    from mu_before to mu_after (e.g. the winning creative wears out)."""

    def __init__(self, mu_before, mu_after, change_at, arm_names=None):
        self.before = np.asarray(mu_before, dtype=float)
        self.after = np.asarray(mu_after, dtype=float)
        self.change_at = change_at
        super().__init__(self.before, arm_names)

    def means(self, t):
        return self.before if t < self.change_at else self.after
