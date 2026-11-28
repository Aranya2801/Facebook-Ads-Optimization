"""Experiment 7 - can we evaluate a policy from logged data, without running it?

Nobody gets to try 8 bandit algorithms live on a real ad account.  What you
usually have is a log of past traffic.  If that traffic was split uniformly
at random, the replay method (Li, Chu, Langford & Wang, WSDM 2011) gives an
unbiased estimate of a policy's online CTR: stream the log, ask the policy
what it would show, and only keep the events where it agrees with what was
actually shown.

The click matrix lets us check this properly, because we know every ad's
outcome for every user and can compute the true online CTR as well.
"""
import numpy as np
import pandas as pd

from common import QUICK, RESULTS, plt, save_json, savefig
from adbandits import ClickMatrixEnv, DEFAULT_POLICIES, run
from adbandits.data import load_click_matrix

POLICIES = ["Uniform", "eps-greedy (0.1)", "UCB-Tuned", "Thompson"]


def make_uniform_log(matrix, rng):
    order = rng.permutation(len(matrix))
    shown = rng.integers(0, matrix.shape[1], len(matrix))
    return shown, matrix[order, shown]


def replay(policy, shown, clicks):
    matched = []
    for a_log, r in zip(shown, clicks):
        a = policy.select()[0]
        if a == a_log:
            policy.update(np.array([a]), np.array([r]))
            matched.append(r)
    return np.mean(matched), len(matched)


def main():
    M = load_click_matrix().to_numpy().astype(float)
    K = M.shape[1]
    n_logs = 10 if QUICK else 100
    rng = np.random.default_rng(0)

    est = {p: [] for p in POLICIES}
    lengths = []
    for i in range(n_logs):
        shown, clicks = make_uniform_log(M, rng)
        for p in POLICIES:
            pol = DEFAULT_POLICIES[p](K, 1, 1000 + i)
            ctr, L = replay(pol, shown, clicks)
            est[p].append(ctr)
        lengths.append(L)
    L = int(np.mean(lengths))
    print(f"  replay keeps ~{L} of {len(M)} logged events (1/K as expected)")

    # ground truth: run the same policy online for L steps, many seeds
    env = ClickMatrixEnv(M)
    rows = []
    for p in POLICIES:
        res = run(DEFAULT_POLICIES[p], env, L, 50 if QUICK else 500, seed=9)
        truth = res["clicks"].mean() / L
        e = np.array(est[p])
        rows.append({"policy": p, "online_ctr": truth, "replay_mean": e.mean(),
                     "replay_std": e.std(ddof=1), "bias": e.mean() - truth,
                     "replay_steps": L})
        print(f"  {p:20s} online {truth:.4f}   replay {e.mean():.4f} +- {e.std(ddof=1):.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "07_offline_replay.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for i, p in enumerate(POLICIES):
        ax.scatter(np.full(n_logs, i) + rng.normal(0, 0.06, n_logs), est[p], s=8, alpha=0.4,
                   color="#2f6db3", label="replay estimate (one log)" if i == 0 else None)
        ax.plot([i - 0.3, i + 0.3], [df.online_ctr[i]] * 2, color="#c0392b", lw=2.5,
                label="true online CTR" if i == 0 else None)
    ax.set_xticks(range(len(POLICIES)), POLICIES)
    ax.set_ylabel(f"CTR over {L:,} impressions")
    ax.set_title("Replay evaluation vs. ground truth")
    ax.legend(fontsize=8, loc="upper left")
    savefig(fig, "07_offline_replay.png")
    save_json(df.round(5).to_dict(orient="records"), "07_offline_replay.json")


if __name__ == "__main__":
    main()
