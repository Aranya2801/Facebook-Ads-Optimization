"""Experiment 4 - delayed / batched feedback.

In real Ads Manager you don't see a click the moment it happens; stats
arrive in batches (and budget changes only apply every so often).  So the
policy has to choose the next B impressions using stale numbers.

Deterministic index policies (UCB family) put the whole batch on one arm,
Thompson sampling spreads it because every draw is random.  Chapelle & Li
(2011) reported TS being robust to delay; this checks it on our data.
"""
import pandas as pd

from common import COLORS, RESULTS, horizon, n_runs, plt, save_json, savefig
from adbandits import ClickMatrixEnv, DEFAULT_POLICIES, run, summarise
from adbandits.data import load_click_matrix

BATCHES = [1, 10, 50, 100, 250, 500, 1000]
POLICIES = ["eps-greedy (decay)", "UCB-Tuned", "KL-UCB", "Thompson"]


def main():
    mat = load_click_matrix()
    env = ClickMatrixEnv(mat.to_numpy())
    T, R = horizon(10_000), n_runs(200)

    rows = []
    for name in POLICIES:
        for b in BATCHES:
            s = summarise(run(DEFAULT_POLICIES[name], env, T, R, seed=3, batch_size=b))
            s.update(batch=b)
            rows.append(s)
            print(f"  {name:20s} batch={b:5d}: {s['regret_mean']:7.1f}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "04_batched.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, g in df.groupby("policy"):
        ax.errorbar(g.batch, g.regret_mean, yerr=[g.regret_mean - g.ci95_low, g.ci95_high - g.regret_mean],
                    fmt="o-", capsize=2, color=COLORS.get(name), label=name)
    ax.set_xscale("log")
    ax.set_xlabel("impressions between feedback updates")
    ax.set_ylabel("regret after 10k impressions")
    ax.set_title("Effect of batched feedback")
    ax.legend(fontsize=8)
    savefig(fig, "04_batched_feedback.png")

    # relative slowdown going from instant to 1000-impression batches
    rel = {}
    for name, g in df.groupby("policy"):
        g = g.set_index("batch").regret_mean
        rel[name] = {"batch1": g[1], "batch1000": g[1000], "ratio": g[1000] / g[1]}
    save_json(rel, "04_batched_summary.json")


if __name__ == "__main__":
    main()
