from __future__ import annotations

import time

import numpy as np


def run(make_policy, env, horizon, n_runs=200, seed=0, batch_size=1, record_every=1):
    """Simulate one policy for `n_runs` independent seeds.

    batch_size > 1 means rewards are only fed back every `batch_size`
    impressions.  That is how ad platforms actually behave - stats show up in
    Ads Manager with a delay, not after every single impression.

    Returns a dict with the cumulative pseudo-regret per run, the realised
    clicks, and how often each arm was played.  For long horizons set
    record_every > 1 so only every k-th step of the regret curve is kept
    (100 runs x 200k steps would otherwise be ~80MB per policy).
    """
    rng = np.random.default_rng(seed)
    policy = make_policy(env.n_arms, n_runs, seed + 1)
    K = env.n_arms

    n_rec = int(np.ceil(horizon / record_every))
    regret = np.zeros((n_runs, n_rec), dtype=np.float32)
    steps = np.zeros(n_rec, dtype=np.int64)
    cum = np.zeros(n_runs)
    best_arm_hits = np.zeros(horizon, dtype=np.float32)
    clicks = np.zeros(n_runs)
    pulls = np.zeros((n_runs, K), dtype=np.int64)
    buf_a, buf_r = [], []

    t0 = time.time()
    for t in range(horizon):
        arms = policy.select()
        mu = env.means(t)
        rewards = env.sample(arms, t, rng)

        cum += mu.max() - mu[arms]
        if t % record_every == record_every - 1 or t == horizon - 1:
            j = t // record_every
            regret[:, j] = cum
            steps[j] = t + 1
        best_arm_hits[t] = np.mean(arms == np.argmax(mu))
        clicks += rewards
        pulls[np.arange(n_runs), arms] += 1

        buf_a.append(arms)
        buf_r.append(rewards)
        if len(buf_a) == batch_size or t == horizon - 1:
            policy.update(np.concatenate(buf_a), np.concatenate(buf_r))
            buf_a, buf_r = [], []

    return {
        "name": policy.name,
        "regret": regret,
        "steps": steps,
        "best_arm_rate": best_arm_hits,
        "clicks": clicks,
        "pulls": pulls,
        "seconds": time.time() - t0,
    }


def summarise(res):
    """Final regret mean, std and a 95% CI over runs."""
    final = res["regret"][:, -1]
    n = len(final)
    se = final.std(ddof=1) / np.sqrt(n)
    tail = res["best_arm_rate"][-len(res["best_arm_rate"]) // 10:]
    return {
        "policy": res["name"],
        "regret_mean": final.mean(),
        "regret_std": final.std(ddof=1),
        "ci95_low": final.mean() - 1.96 * se,
        "ci95_high": final.mean() + 1.96 * se,
        "regret_median": np.median(final),
        "regret_p90": np.percentile(final, 90),
        "ctr_achieved": res["clicks"].mean() / len(res["best_arm_rate"]),
        "best_arm_last10pct": tail.mean(),
    }


def run_contextual(policy, sample_context, ctr_fn, n_arms, horizon, n_runs, seed=0):
    """Loop for LinUCB-style policies.

    sample_context(rng, n) -> (features (n,d), context ids (n,))
    ctr_fn(context_ids, t) -> click prob for every arm, shape (n, K)
    `policy` can be a context-free Policy too, it just ignores x.
    """
    rng = np.random.default_rng(seed)
    regret = np.zeros((n_runs, horizon), dtype=np.float32)
    r_idx = np.arange(n_runs)
    contextual = hasattr(policy, "dim")
    for t in range(horizon):
        x, cid = sample_context(rng, n_runs)
        p = ctr_fn(cid, t)
        arms = policy.select(x) if contextual else policy.select()
        rewards = (rng.random(n_runs) < p[r_idx, arms]).astype(float)
        regret[:, t] = p.max(axis=1) - p[r_idx, arms]
        if contextual:
            policy.update(x, arms, rewards)
        else:
            policy.update(arms, rewards)
    return np.cumsum(regret, axis=1)
