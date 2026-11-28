import numpy as np
import pytest

from adbandits import (AbruptChangeEnv, BernoulliEnv, DiscountedThompson, ExploreThenCommit,
                       LinUCB, LogDrivenEnv, ThompsonSampling, DEFAULT_POLICIES, run)
from adbandits.bounds import bernoulli_kl, lai_robbins_constant

EASY = BernoulliEnv([0.05, 0.10, 0.30])


@pytest.mark.parametrize("name", [n for n in DEFAULT_POLICIES if n != "Uniform"])
def test_policy_beats_uniform_and_finds_best_arm(name):
    T, R = 3000, 20
    res = run(DEFAULT_POLICIES[name], EASY, T, R, seed=0)
    uni = run(DEFAULT_POLICIES["Uniform"], EASY, T, R, seed=0)
    assert res["regret"][:, -1].mean() < 0.5 * uni["regret"][:, -1].mean()
    assert res["best_arm_rate"][-300:].mean() > 0.8


def test_regret_is_non_decreasing():
    res = run(DEFAULT_POLICIES["Thompson"], EASY, 500, 5, seed=1)
    assert np.all(np.diff(res["regret"], axis=1) >= -1e-6)


def test_pull_counts_add_up():
    res = run(DEFAULT_POLICIES["UCB-Tuned"], EASY, 400, 7, seed=2, batch_size=25)
    assert np.all(res["pulls"].sum(axis=1) == 400)


def test_batched_update_sees_every_observation():
    pol = ThompsonSampling(3, n_runs=4, seed=0)
    arms = np.array([0, 1, 2, 0] * 10)      # 10 steps x 4 runs, step-major
    pol.update(arms, np.ones(40))
    assert pol.counts.sum() == 40
    assert pol.t == 10


def test_explore_then_commit_explores_exactly_m_each():
    m = 50
    res = run(lambda K, R, s: ExploreThenCommit(K, R, s, m=m), EASY, m * 3, 3, seed=0)
    assert np.all(res["pulls"] == m)


def test_discounted_ts_with_gamma_one_matches_plain_counts():
    a = DiscountedThompson(3, 2, 0, gamma=1.0)
    b = ThompsonSampling(3, 2, 0)
    arms, rew = np.array([0, 2, 1, 1]), np.array([1.0, 0, 1, 1])
    a.update(arms, rew); b.update(arms, rew)
    assert np.allclose(a.counts, b.counts) and np.allclose(a.sums, b.sums)


def test_linucb_sherman_morrison_matches_direct_inverse():
    rng = np.random.default_rng(0)
    d, K = 4, 3
    pol = LinUCB(K, d, n_runs=1, alpha=0.5)
    A = np.stack([np.eye(d)] * K)
    for _ in range(30):
        x = rng.normal(size=(1, d))
        a = pol.select(x)
        pol.update(x, a, rng.integers(0, 2, 1).astype(float))
        A[a[0]] += np.outer(x[0], x[0])
    for k in range(K):
        assert np.allclose(pol.A_inv[0, k], np.linalg.inv(A[k]), atol=1e-8)


def test_kl_properties():
    assert bernoulli_kl(0.3, 0.3) == pytest.approx(0, abs=1e-10)
    assert bernoulli_kl(0.1, 0.2) > 0
    # closer arms are harder -> bigger Lai-Robbins constant
    assert lai_robbins_constant([0.10, 0.11]) > lai_robbins_constant([0.10, 0.20])


def test_environments_time_dependence():
    env = AbruptChangeEnv([0.1, 0.9], [0.9, 0.1], change_at=10)
    assert env.means(9)[1] == 0.9 and env.means(10)[0] == 0.9
    table = np.array([[0.1, 0.2], [0.3, 0.4]])
    log_env = LogDrivenEnv(table, horizon=100)
    assert np.allclose(log_env.means(0), table[0]) and np.allclose(log_env.means(99), table[1])
