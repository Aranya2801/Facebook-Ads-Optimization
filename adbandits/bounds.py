import numpy as np

EPS = 1e-12


def bernoulli_kl(p, q):
    """KL(Ber(p) || Ber(q)), safe at the edges."""
    p = np.clip(p, EPS, 1 - EPS)
    q = np.clip(q, EPS, 1 - EPS)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def lai_robbins_constant(mu):
    """sum over sub-optimal arms of  gap_i / KL(mu_i, mu*).

    Any consistent policy has  E[regret(T)] >= (this constant) * log T
    asymptotically (Lai & Robbins 1985).
    """
    mu = np.asarray(mu, dtype=float)
    best = mu.max()
    sub = mu < best
    gaps = best - mu[sub]
    return float(np.sum(gaps / bernoulli_kl(mu[sub], best)))


def lai_robbins_curve(mu, horizon):
    t = np.arange(1, horizon + 1)
    return lai_robbins_constant(mu) * np.log(t)
