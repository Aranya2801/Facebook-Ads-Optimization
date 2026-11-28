"""Small stats helpers for the A/B-test side of the project."""
import numpy as np
from scipy import stats


def ab_sample_size(p1, p2, alpha=0.05, power=0.8):
    """Impressions *per arm* for a two-sided two-proportion z-test."""
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    p_bar = (p1 + p2) / 2
    num = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) +
           z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / (p1 - p2) ** 2))


def two_proportion_test(clicks_a, n_a, clicks_b, n_b):
    pa, pb = clicks_a / n_a, clicks_b / n_b
    p = (clicks_a + clicks_b) / (n_a + n_b)
    se = np.sqrt(p * (1 - p) * (1 / n_a + 1 / n_b))
    z = (pb - pa) / se
    return {"lift": pb - pa, "z": z, "p_value": 2 * stats.norm.sf(abs(z))}


def prob_b_beats_a(clicks_a, n_a, clicks_b, n_b, draws=200_000, seed=0):
    """Bayesian version: P(ctr_B > ctr_A) under Beta(1,1) priors."""
    rng = np.random.default_rng(seed)
    a = rng.beta(1 + clicks_a, 1 + n_a - clicks_a, draws)
    b = rng.beta(1 + clicks_b, 1 + n_b - clicks_b, draws)
    return float((b > a).mean())


def paired_bootstrap_ci(x, y, n_boot=5000, seed=0):
    """CI for mean(x - y) when x, y come from the same seeds."""
    rng = np.random.default_rng(seed)
    d = np.asarray(x) - np.asarray(y)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)
