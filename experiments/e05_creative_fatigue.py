"""Experiment 5 - creative fatigue (non-stationary rewards).

The campaign log only has a smooth seasonal drift that moves every ad by the
same factor, so the best ad never changes (checked in e01).  Standard
bandits handle that fine.  The case that actually hurts in practice is
fatigue: the winning creative wears out and some other ad becomes best.

Setup: CTRs from the click matrix; halfway through, Ad 4 (the winner) drops
to 8%.  Discounting helps after the change, but it costs something when
nothing changes, so both cases are measured.
"""
import numpy as np
import pandas as pd

from common import RESULTS, horizon, n_runs, plot_regret, plt, save_json, savefig
from adbandits import (AbruptChangeEnv, BernoulliEnv, DiscountedThompson, DiscountedUCB,
                       KLUCB, ThompsonSampling, UCBTuned, run, summarise)
from adbandits.data import load_click_matrix

POLICIES = {
    "UCB-Tuned": lambda K, R, s: UCBTuned(K, R, s),
    "KL-UCB": lambda K, R, s: KLUCB(K, R, s),
    "Thompson": lambda K, R, s: ThompsonSampling(K, R, s),
    # gamma -> effective memory of about 1/(1-gamma) impressions
    "Discounted TS (0.999)": lambda K, R, s: DiscountedThompson(K, R, s, gamma=0.999),
    "Discounted TS (0.9998)": lambda K, R, s: DiscountedThompson(K, R, s, gamma=0.9998),
    "Discounted TS (0.9999)": lambda K, R, s: DiscountedThompson(K, R, s, gamma=0.9999),
    "Discounted UCB (0.9998)": lambda K, R, s: DiscountedUCB(K, R, s, gamma=0.9998),
}


def main():
    mu = load_click_matrix().mean().to_numpy()
    after = mu.copy()
    best = int(np.argmax(mu))
    after[best] = 0.08

    T, R = horizon(20_000), n_runs(200)
    change = T // 2
    fatigue = AbruptChangeEnv(mu, after, change)
    static = BernoulliEnv(mu)

    rows, curves = [], {}
    for name, make in POLICIES.items():
        r_f = run(make, fatigue, T, R, seed=5)
        r_s = run(make, static, T, R, seed=5)
        r_f["name"] = r_s["name"] = name
        curves[name] = r_f
        before = r_f["regret"][:, change - 1].mean()
        rows.append({
            "policy": name,
            "regret_fatigue": r_f["regret"][:, -1].mean(),
            "regret_before_change": before,
            "regret_after_change": r_f["regret"][:, -1].mean() - before,
            "regret_no_change": r_s["regret"][:, -1].mean(),
            "new_best_rate_last10pct": summarise(r_f)["best_arm_last10pct"],
        })
        print(f"  {name:24s} fatigue {rows[-1]['regret_fatigue']:7.1f}   "
              f"no-change {rows[-1]['regret_no_change']:7.1f}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "05_fatigue.csv", index=False)

    colors = ["#2f6db3", "#173f73", "#2a9d55", "#c9b3e0", "#9b6fc6", "#5b2d8a", "#d35400"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for c, (name, res) in zip(colors, curves.items()):
        reg = res["regret"]
        x = np.arange(1, reg.shape[1] + 1)
        axes[0].plot(x, reg.mean(0), color=c, label=name, lw=1.5)
    axes[0].axvline(change, color="k", ls=":", lw=1)
    axes[0].text(change, axes[0].get_ylim()[1] * 0.95, "  Ad 4 wears out", fontsize=8)
    axes[0].set_xlabel("impressions")
    axes[0].set_ylabel("cumulative regret")
    axes[0].set_title("Creative fatigue at t = 10,000")
    axes[0].legend(fontsize=8)

    y = np.arange(len(df))
    axes[1].barh(y - 0.2, df.regret_no_change, 0.4, label="no change", color="#9e9e9e")
    axes[1].barh(y + 0.2, df.regret_fatigue, 0.4, label="with fatigue", color="#c0392b")
    axes[1].set_yticks(y, df.policy)
    axes[1].set_xlabel("regret after 20k impressions")
    axes[1].set_title("What discounting buys and what it costs")
    axes[1].legend(fontsize=8)
    savefig(fig, "05_creative_fatigue.png")
    save_json(df.round(2).to_dict(orient="records"), "05_fatigue.json")


if __name__ == "__main__":
    main()
