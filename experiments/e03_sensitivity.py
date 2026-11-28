"""Experiment 3 - how much do the results depend on hyper-parameters?

eps-greedy and UCB1 both have a knob.  If a method only wins after tuning
the knob on the same data you evaluate on, that's not really a win.
Thompson sampling has a knob too (the prior) so it gets the same treatment.
"""
import pandas as pd

from common import RESULTS, horizon, n_runs, plt, save_json, savefig
from adbandits import ClickMatrixEnv, EpsilonGreedy, ThompsonSampling, UCB1, run, summarise
from adbandits.data import load_click_matrix

GRID = {
    "UCB1 c": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0],
    "eps-greedy eps": [0.01, 0.02, 0.05, 0.1, 0.2],
    "eps-greedy decay const": [0.5, 1, 2, 5, 10, 20],
    "Thompson prior strength": [0.1, 1, 10, 50, 200],
}


def make(family, v):
    if family == "UCB1 c":
        return lambda K, R, s: UCB1(K, R, s, c=v)
    if family == "eps-greedy eps":
        return lambda K, R, s: EpsilonGreedy(K, R, s, epsilon=v)
    if family == "eps-greedy decay const":
        return lambda K, R, s: EpsilonGreedy(K, R, s, decay=v)
    # prior centred on a plausible CTR of 10%, v = alpha + beta
    return lambda K, R, s: ThompsonSampling(K, R, s, alpha=0.1 * v, beta=0.9 * v)


def main():
    mat = load_click_matrix()
    env = ClickMatrixEnv(mat.to_numpy())
    T, R = horizon(10_000), n_runs(200)

    rows = []
    for fam, values in GRID.items():
        for v in values:
            s = summarise(run(make(fam, v), env, T, R, seed=11))
            s.update(family=fam, value=v)
            rows.append(s)
            print(f"  {fam:24s} {v:>6}: {s['regret_mean']:7.1f} (p90 {s['regret_p90']:.0f})")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "03_sensitivity.csv", index=False)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    for ax, (fam, g) in zip(axes, df.groupby("family", sort=False)):
        ax.plot(g.value, g.regret_mean, "o-", color="#2f6db3", label="mean")
        ax.plot(g.value, g.regret_p90, "s--", color="#c0392b", ms=4, lw=1, label="90th pct")
        ax.set_xscale("log")
        ax.set_title(fam)
        ax.set_xlabel("value (log scale)")
    axes[0].set_ylabel("regret after 10k impressions")
    axes[0].legend(fontsize=8)
    savefig(fig, "03_sensitivity.png")

    best = df.loc[df.groupby("family").regret_mean.idxmin()]
    save_json(best[["family", "value", "regret_mean", "regret_p90"]].to_dict(orient="records"),
              "03_sensitivity_best.json")


if __name__ == "__main__":
    main()
