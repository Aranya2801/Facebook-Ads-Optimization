import numpy as np
import pytest

from adbandits.data import POST_OUTCOME, PRE_SERVE, ctr_table, load_click_matrix, load_log
from adbandits.stats import ab_sample_size, paired_bootstrap_ci, prob_b_beats_a, two_proportion_test


@pytest.fixture(scope="module")
def log():
    return load_log()


def test_log_shape_and_checks(log):
    assert len(log) == 12_000
    assert log.ad_name.nunique() == 10
    table, names = ctr_table(log)
    assert table.shape == (1200, 10) and len(names) == 10


def test_feature_lists_dont_overlap():
    assert not set(PRE_SERVE) & set(POST_OUTCOME)


def test_click_matrix():
    m = load_click_matrix()
    assert m.shape == (15_000, 10)
    assert m.mean().idxmax() == "Ad 4"


def test_sample_size_matches_textbook_value():
    # 10% vs 12%, alpha .05 two-sided, power .8 -> ~3,841 per group
    assert abs(ab_sample_size(0.10, 0.12) - 3841) < 15


def test_two_proportion_and_bayes_agree_on_direction():
    r = two_proportion_test(100, 1000, 140, 1000)
    assert r["p_value"] < 0.01 and r["lift"] > 0
    assert prob_b_beats_a(100, 1000, 140, 1000) > 0.99


def test_paired_bootstrap_ci_contains_true_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 1, 400)
    y = x - 1 + rng.normal(0, 0.1, 400)
    d, lo, hi = paired_bootstrap_ci(x, y)
    assert lo < 1 < hi
