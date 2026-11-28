"""Experiment 6 - is a contextual bandit worth it here?

e01 found no ad x context interaction in the campaign log (GLM LR tests,
all p > 0.3).  If that's right, LinUCB should only add regret, because it
has to learn 10 x 15 coefficients instead of 10 means.

To check that LinUCB isn't simply broken, the same experiment is repeated
with interactions injected on purpose (e.g. the video ad doing much better
on Reels).  Contexts are always sampled from real rows of the log so the
placement/device/age mix is realistic.
"""
import numpy as np
import pandas as pd

from common import RESULTS, horizon, n_runs, plt, save_json, savefig
from adbandits import LinUCB, ThompsonSampling, run_contextual
from adbandits.data import load_log

CTX = ["placement", "device", "age_group"]


def build_features(log):
    dummies = pd.get_dummies(log[CTX].astype(str), dtype=float)
    X = np.hstack([np.ones((len(log), 1)), dummies.to_numpy()])
    return X, list(dummies.columns)


def injected_effects(cols, ads):
    """Hand-picked, plausible-looking interactions.  Additive in the
    one-hot features so a linear model *can* represent them."""
    eff = np.zeros((len(ads), len(cols)))
    a = {n: i for i, n in enumerate(ads)}
    c = {n: j for j, n in enumerate(cols)}
    for pl in ["placement_Reels", "placement_In-Stream_Video", "placement_Stories"]:
        eff[a["Video_Engagement_E"], c[pl]] = 0.06
    for age in ["age_group_18-24", "age_group_25-34"]:
        eff[a["Lookalike_Audience_B"], c[age]] = 0.07
    eff[a["Catalog_Sales_J"], c["device_Desktop"]] = 0.05
    for pl in ["placement_Right_Column", "placement_Marketplace"]:
        eff[a["Lead_Gen_H"], c[pl]] = -0.06
    return eff


def main():
    log = load_log()
    X, cols = build_features(log)
    ads = sorted(log.ad_name.unique())
    base = log.groupby("ad_name").true_ctr.mean().loc[ads].to_numpy()
    eff = injected_effects(cols, ads)
    onehots = X[:, 1:]

    def sample_context(rng, n):
        idx = rng.integers(0, len(X), n)
        return X[idx], idx

    scenarios = {
        "as observed (no interaction)": lambda idx, t: np.broadcast_to(base, (len(idx), len(ads))),
        "injected interactions": lambda idx, t: np.clip(base + onehots[idx] @ eff.T, 0.005, 0.6),
    }

    T, R = horizon(20_000), n_runs(50)
    rows, curves = [], {}
    for scen, ctr_fn in scenarios.items():
        # how often does the best ad differ from the overall best?
        p_all = ctr_fn(np.arange(len(X)), 0)
        share = np.mean(p_all.argmax(1) != p_all.mean(0).argmax())
        for name, pol in [
            ("Thompson (no context)", ThompsonSampling(len(ads), R, 1)),
            ("LinUCB a=0.1", LinUCB(len(ads), X.shape[1], R, 1, alpha=0.1)),
            ("LinUCB a=0.3", LinUCB(len(ads), X.shape[1], R, 1, alpha=0.3)),
        ]:
            reg = run_contextual(pol, sample_context, ctr_fn, len(ads), T, R, seed=2)
            curves[(scen, name)] = reg.mean(0)
            rows.append({"scenario": scen, "policy": name, "regret_mean": reg[:, -1].mean(),
                         "regret_std": reg[:, -1].std(ddof=1),
                         "share_contexts_with_different_best_ad": share})
            print(f"  {scen:30s} {name:22s} {reg[:, -1].mean():8.1f}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "06_contextual.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    colors = {"Thompson (no context)": "#2a9d55", "LinUCB a=0.1": "#d35400", "LinUCB a=0.3": "#f0a46c"}
    for ax, scen in zip(axes, scenarios):
        for name, c in colors.items():
            ax.plot(np.arange(1, T + 1), curves[(scen, name)], color=c, label=name)
        ax.set_title(scen)
        ax.set_xlabel("impressions")
    axes[0].set_ylabel("cumulative regret vs. per-context best ad")
    axes[0].legend(fontsize=8)
    savefig(fig, "06_contextual.png")
    save_json(df.round(3).to_dict(orient="records"), "06_contextual.json")


if __name__ == "__main__":
    main()
