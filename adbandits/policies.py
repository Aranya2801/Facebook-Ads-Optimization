"""Bandit policies.

Every policy here keeps state for `n_runs` independent copies of itself, so a
single call to ``select()`` returns one arm per run.  This lets the simulator
run a few hundred seeds at once with numpy instead of looping in Python, which
is the only reason the experiments finish in minutes rather than hours.

Shapes used throughout:  counts/sums -> (n_runs, n_arms), arms -> (n_runs,)
"""
from __future__ import annotations

import numpy as np

from .bounds import bernoulli_kl


class Policy:
    name = "policy"

    def __init__(self, n_arms: int, n_runs: int = 1, seed: int | None = None):
        self.n_arms = n_arms
        self.n_runs = n_runs
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.counts = np.zeros((self.n_runs, self.n_arms))
        self.sums = np.zeros((self.n_runs, self.n_arms))
        self.t = 0

    @property
    def means(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.counts > 0, self.sums / self.counts, 0.0)

    def select(self) -> np.ndarray:
        raise NotImplementedError

    def update(self, arms: np.ndarray, rewards: np.ndarray):
        """arms, rewards: 1-D of length n_runs (one observation per run).

        np.add.at is needed because in batched mode the same (run, arm)
        pair shows up many times in one update.
        """
        runs = np.arange(len(arms)) % self.n_runs
        np.add.at(self.counts, (runs, arms), 1)
        np.add.at(self.sums, (runs, arms), rewards)
        self.t += len(arms) // self.n_runs

    # small helper: argmax with random tie-breaking, row-wise
    def _argmax(self, scores):
        noise = self.rng.random(scores.shape) * 1e-9
        return np.argmax(scores + noise, axis=1)

    def _unplayed_first(self, scores):
        # play every arm once before trusting any index
        return np.where(self.counts == 0, np.inf, scores)


class Uniform(Policy):
    """Pure random allocation - the 'split budget evenly' baseline."""
    name = "Uniform"

    def select(self):
        return self.rng.integers(0, self.n_arms, self.n_runs)


class EpsilonGreedy(Policy):
    name = "eps-greedy"

    def __init__(self, n_arms, n_runs=1, seed=None, epsilon=0.1, decay=None, min_eps=0.0):
        self.epsilon, self.decay, self.min_eps = epsilon, decay, min_eps
        super().__init__(n_arms, n_runs, seed)
        if decay is not None:
            self.name = "eps-greedy (decay)"
        else:
            self.name = f"eps-greedy ({epsilon})"

    def current_eps(self):
        if self.decay is None:
            return self.epsilon
        # eps_t = min(1, c*K / t) - the schedule from Auer et al. (2002)
        return max(self.min_eps, min(1.0, self.decay * self.n_arms / max(self.t, 1)))

    def select(self):
        greedy = self._argmax(self._unplayed_first(self.means))
        explore = self.rng.random(self.n_runs) < self.current_eps()
        rand = self.rng.integers(0, self.n_arms, self.n_runs)
        return np.where(explore, rand, greedy)


class UCB1(Policy):
    name = "UCB1"

    def __init__(self, n_arms, n_runs=1, seed=None, c=2.0):
        self.c = c
        super().__init__(n_arms, n_runs, seed)
        if c != 2.0:
            self.name = f"UCB1 (c={c})"

    def select(self):
        n = np.maximum(self.counts, 1)
        bonus = np.sqrt(self.c * np.log(max(self.t, 1)) / n)
        return self._argmax(self._unplayed_first(self.means + bonus))


class UCBTuned(Policy):
    """UCB1-Tuned (Auer et al. 2002, section 4). Uses the empirical variance,
    which matters a lot here because CTRs are small (var ~ p(1-p) << 1/4)."""
    name = "UCB-Tuned"

    def reset(self):
        super().reset()
        self.sq_sums = np.zeros((self.n_runs, self.n_arms))

    def update(self, arms, rewards):
        runs = np.arange(len(arms)) % self.n_runs
        np.add.at(self.sq_sums, (runs, arms), rewards ** 2)
        super().update(arms, rewards)

    def select(self):
        n = np.maximum(self.counts, 1)
        logt = np.log(max(self.t, 1))
        var = self.sq_sums / n - self.means ** 2 + np.sqrt(2 * logt / n)
        bonus = np.sqrt(logt / n * np.minimum(0.25, var))
        return self._argmax(self._unplayed_first(self.means + bonus))


class KLUCB(Policy):
    """KL-UCB for Bernoulli rewards (Garivier & Cappe 2011).

    The upper bound q solves n * KL(mean, q) = log(t) + c*log(log(t)).
    Solved by bisection on all (run, arm) cells at once.
    """
    name = "KL-UCB"

    def __init__(self, n_arms, n_runs=1, seed=None, c=0.0, iters=25):
        self.c, self.iters = c, iters
        super().__init__(n_arms, n_runs, seed)

    def select(self):
        t = max(self.t, 2)
        n = np.maximum(self.counts, 1)
        target = (np.log(t) + self.c * np.log(np.log(t))) / n
        p = self.means
        lo, hi = p.copy(), np.ones_like(p)
        for _ in range(self.iters):
            mid = (lo + hi) / 2
            too_far = bernoulli_kl(p, mid) > target
            hi = np.where(too_far, mid, hi)
            lo = np.where(too_far, lo, mid)
        return self._argmax(self._unplayed_first(lo))


class ThompsonSampling(Policy):
    """Beta-Bernoulli Thompson sampling."""
    name = "Thompson"

    def __init__(self, n_arms, n_runs=1, seed=None, alpha=1.0, beta=1.0):
        self.a0, self.b0 = alpha, beta
        super().__init__(n_arms, n_runs, seed)

    def select(self):
        a = self.a0 + self.sums
        b = self.b0 + self.counts - self.sums
        return np.argmax(self.rng.beta(a, b), axis=1)


class ExploreThenCommit(Policy):
    """What an A/B test actually is, written as a bandit policy:
    split traffic evenly for `m` impressions per arm, then put everything on
    the winner.  `m` would normally come from a power calculation."""
    name = "A/B test (ETC)"

    def __init__(self, n_arms, n_runs=1, seed=None, m=1000):
        self.m = m
        super().__init__(n_arms, n_runs, seed)

    def select(self):
        if self.t < self.m * self.n_arms:
            return np.full(self.n_runs, self.t % self.n_arms)
        return self._argmax(self.means)


# ---------------------------------------------------------------------------
# Non-stationary variants
# ---------------------------------------------------------------------------

class DiscountedThompson(ThompsonSampling):
    """Thompson sampling with exponentially forgotten evidence
    (Raj & Kalyani 2017).  gamma=1 recovers the normal version."""
    name = "Discounted TS"

    def __init__(self, n_arms, n_runs=1, seed=None, gamma=0.999, alpha=1.0, beta=1.0):
        self.gamma = gamma
        super().__init__(n_arms, n_runs, seed, alpha, beta)

    def update(self, arms, rewards):
        steps = len(arms) // self.n_runs
        decay = self.gamma ** steps
        self.counts *= decay
        self.sums *= decay
        super().update(arms, rewards)


class DiscountedUCB(Policy):
    """D-UCB from Garivier & Moulines (2011)."""
    name = "Discounted UCB"

    def __init__(self, n_arms, n_runs=1, seed=None, gamma=0.999, xi=0.5):
        self.gamma, self.xi = gamma, xi
        super().__init__(n_arms, n_runs, seed)

    def update(self, arms, rewards):
        steps = len(arms) // self.n_runs
        decay = self.gamma ** steps
        self.counts *= decay
        self.sums *= decay
        super().update(arms, rewards)

    def select(self):
        n_t = self.counts.sum(axis=1, keepdims=True)
        n = np.maximum(self.counts, 1e-9)
        bonus = 2 * np.sqrt(self.xi * np.log(np.maximum(n_t, 1)) / n)
        scores = np.where(self.counts < 1e-6, np.inf, self.means + bonus)
        return self._argmax(scores)


# ---------------------------------------------------------------------------
# Contextual
# ---------------------------------------------------------------------------

class LinUCB:
    """Disjoint LinUCB (Li et al. 2010), vectorised over runs.

    Not a subclass of Policy because it needs a context at select time.
    A is stored as its inverse and updated with Sherman-Morrison, otherwise
    inverting 10 x d x d matrices per step per run gets slow.
    """
    name = "LinUCB"

    def __init__(self, n_arms, dim, n_runs=1, seed=None, alpha=1.0, ridge=1.0):
        self.n_arms, self.dim, self.n_runs = n_arms, dim, n_runs
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        eye = np.eye(dim) / ridge
        self.A_inv = np.broadcast_to(eye, (n_runs, n_arms, dim, dim)).copy()
        self.b = np.zeros((n_runs, n_arms, dim))

    def select(self, x):
        # x: (n_runs, dim)
        theta = np.einsum("rkij,rkj->rki", self.A_inv, self.b)
        mean = np.einsum("rki,ri->rk", theta, x)
        Ax = np.einsum("rkij,rj->rki", self.A_inv, x)
        width = np.sqrt(np.maximum(np.einsum("rki,ri->rk", Ax, x), 0))
        scores = mean + self.alpha * width
        return np.argmax(scores + self.rng.random(scores.shape) * 1e-9, axis=1)

    def update(self, x, arms, rewards):
        r = np.arange(self.n_runs)
        Ainv = self.A_inv[r, arms]                      # (R, d, d)
        Ax = np.einsum("rij,rj->ri", Ainv, x)
        denom = 1.0 + np.einsum("ri,ri->r", x, Ax)
        self.A_inv[r, arms] = Ainv - np.einsum("ri,rj->rij", Ax, Ax) / denom[:, None, None]
        self.b[r, arms] += rewards[:, None] * x


DEFAULT_POLICIES = {
    "Uniform": lambda K, R, s: Uniform(K, R, s),
    "eps-greedy (0.1)": lambda K, R, s: EpsilonGreedy(K, R, s, epsilon=0.1),
    "eps-greedy (decay)": lambda K, R, s: EpsilonGreedy(K, R, s, decay=5.0),
    "UCB1": lambda K, R, s: UCB1(K, R, s),
    "UCB-Tuned": lambda K, R, s: UCBTuned(K, R, s),
    "KL-UCB": lambda K, R, s: KLUCB(K, R, s),
    "Thompson": lambda K, R, s: ThompsonSampling(K, R, s),
}
