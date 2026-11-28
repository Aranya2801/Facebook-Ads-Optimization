"""Experiment 2 - head-to-head benchmark, many seeds.

The first version of this repo ran every algorithm once (one seed) and
ranked them by that single number.  With CTR noise that ranking flips from
run to run, so here every policy gets 200 (click matrix) / 100 (campaign log)
independent runs and I report mean, spread and a 95% CI.

Also included: an A/B test written as explore-then-commit, with the test
size taken from a proper power calculation.  That's the thing a bandit is
supposed to beat, so it should be in the table.
"""
import numpy as np
import pandas as pd

from common import COLORS, RESULTS, horizon, n_runs, plot_regret, plt, save_json, savefig
from adbandits import (ClickMatrixEnv, LogDrivenEnv, ExploreThenCommit, DEFAULT_POLICIES,
                       lai_robbins_curve, run, summarise)
from adbandits.data import ctr_table, load_click_matrix, load_log
from adbandits.stats import ab_sample_size, paired_bootstrap_ci


def benchmark(env, T, R, tag, record_every=1):
    order = np.argsort(env.mu)[::-1]
    m = ab_sample_size(env.mu[order[0]], env.mu[order[1]])
    policies = dict(DEFAULT_POLICIES)
    policies["A/B test (ETC)"] = lambda K, R_, s: ExploreThenCommit(K, R_, s, m=m)

    results, rows = {}, []
    for name, make in policies.items():
        # same seed for every policy -> same reward stream on average, and the
        # per-seed regrets can be compared pairwise
        res = run(make, env, T, R, seed=7, record_every=record_every)
        results[name] = res
        s = summarise(res)
        rows.append(s)
        print(f"  [{tag}] {name:20s} regret {s['regret_mean']:8.1f}  "
              f"[{s['ci95_low']:.1f}, {s['ci95_high']:.1f}]  ({res['seconds']:.0f}s)")
    table = pd.DataFrame(rows).sort_values("regret_mean")
    table["ab_test_size_per_arm"] = m
    table.to_csv(RESULTS / f"02_benchmark_{tag}.csv", index=False)
    return results, table, m


def plot(results, env, T, title, fname, m):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, res in results.items():
        if name == "Uniform":
            continue
        plot_regret(axes[0], res)
    lr = lai_robbins_curve(env.mu, T)
    axes[0].plot(np.arange(1, T + 1), lr, "k--", lw=1, label="Lai-Robbins bound")
    axes[0].set_xlabel("impressions")
    axes[0].set_ylabel("cumulative regret (clicks lost)")
    axes[0].set_title(title)
    axes[0].legend(fontsize=8)

    names = [n for n in results if n != "Uniform"]
    finals = [results[n]["regret"][:, -1] for n in names]
    bp = axes[1].boxplot(finals, orientation="horizontal", tick_labels=names, showfliers=True,
                         flierprops=dict(markersize=2, alpha=0.4), patch_artist=True)
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(COLORS.get(n, "#ccc"))
        patch.set_alpha(0.5)
    axes[1].set_xlabel(f"regret after {T:,} impressions")
    axes[1].set_title("Spread over seeds")
    if m * env.n_arms > T:
        axes[1].text(0.98, 0.02, f"A/B test needs {m*env.n_arms:,} impressions\n"
                     "- it never finishes in this horizon",
                     transform=axes[1].transAxes, ha="right", va="bottom", fontsize=8)
    savefig(fig, fname)


def main():
    out = {}

    # click matrix: stationary, gap 0.054
    mat = load_click_matrix()
    env = ClickMatrixEnv(mat.to_numpy(), list(mat.columns))
    T, R = horizon(10_000), n_runs(200)
    res_m, tab_m, m1 = benchmark(env, T, R, "click_matrix")
    plot(res_m, env, T, "Click matrix, 10 ads", "02_regret_click_matrix.png", m1)

    # campaign log: hourly CTRs with drift, gap only 0.011 -> much harder
    log = load_log()
    table, names = ctr_table(log)
    T2, R2 = horizon(200_000), n_runs(100)
    env2 = LogDrivenEnv(table, T2, names)
    res_l, tab_l, m2 = benchmark(env2, T2, R2, "campaign_log", record_every=100)
    plot(res_l, env2, T2, "Campaign log, 10 ads", "02_regret_campaign_log.png", m2)

    # pairwise: is Thompson really better than the runner-up?
    for tag, res, tab in [("click_matrix", res_m, tab_m), ("campaign_log", res_l, tab_l)]:
        best, second = tab.policy.iloc[0], tab.policy.iloc[1]
        d, lo, hi = paired_bootstrap_ci(res[second]["regret"][:, -1], res[best]["regret"][:, -1])
        out[tag] = {"winner": best, "runner_up": second,
                    "regret_diff": d, "diff_ci95": [lo, hi],
                    "table": tab.round(4).to_dict(orient="records")}
        print(f"  [{tag}] {second} - {best}: {d:.1f} clicks  95% CI [{lo:.1f}, {hi:.1f}]")
    save_json(out, "02_benchmark.json")


if __name__ == "__main__":
    main()
