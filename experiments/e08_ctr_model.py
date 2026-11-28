"""Experiment 8 - the CTR model, done without leakage.

The old pipeline reported CV AUC 0.9986 for CTR and R^2 = 1.0000 for ROAS.
Numbers like that on ad data are a red flag.  Two problems:
  * features such as relevance_score, quality_ranking, engagement_rate,
    link_click_rate and cpc are computed from the clicks (see e01),
  * the split was random, so the model saw the future.

Here: temporal split (first 80% of hours train, last 20% test), only
pre-serve features, and the honest yardstick - the binomial noise floor.
Since every row is a finite number of impressions, even a model that knew
the true CTR exactly would have MSE = mean(p(1-p)/n).  Getting *below* that
on held-out data is impossible unless the features contain the answer.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score

from common import RESULTS, plt, save_json, savefig
from adbandits.data import ORACLE, POST_OUTCOME, PRE_SERVE, load_log


def encode(df, cols):
    X = df[cols].copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category")
    return X


def wmse(y, p, w):
    return float(np.sum(w * (y - p) ** 2) / np.sum(w))


def main():
    df = load_log()
    cut = df["round"].quantile(0.8)
    tr, te = df[df["round"] <= cut], df[df["round"] > cut]
    y_tr, y_te = tr.ctr, te.ctr
    w_tr, w_te = tr.impressions, te.impressions

    leaky_cols = PRE_SERVE + [c for c in POST_OUTCOME if c not in ("ctr", "clicks")]
    feature_sets = {"pre-serve only": PRE_SERVE, "with leaky columns": leaky_cols}

    preds = {}
    # baseline 1: per-ad CTR from the training period
    ad_ctr = tr.groupby("ad_name").apply(lambda g: g.clicks.sum() / g.impressions.sum())
    preds["per-ad mean"] = te.ad_name.map(ad_ctr).to_numpy()

    for name, cols in feature_sets.items():
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                          categorical_features="from_dtype", random_state=0)
        m.fit(encode(tr, cols), y_tr, sample_weight=w_tr)
        preds[f"GBM, {name}"] = m.predict(encode(te, cols))

    preds["oracle (true CTR)"] = te.true_ctr.to_numpy()
    noise_floor = float(np.sum(te.true_ctr * (1 - te.true_ctr)) / np.sum(w_te))
    var_total = wmse(y_te, np.average(y_te, weights=w_te), w_te)

    rows = []
    for name, p in preds.items():
        mse = wmse(y_te, p, w_te)
        rows.append({"model": name, "test_wmse": mse, "test_R2": 1 - mse / var_total,
                     "mse_over_noise_floor": mse / noise_floor})
        print(f"  {name:28s} wMSE {mse:.3e}   R2 {1 - mse/var_total:.4f}   x floor {mse/noise_floor:.3f}")
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "08_ctr_model.csv", index=False)

    # reproduce the old headline metric: "high CTR" classifier, random 5-fold CV
    y_bin = (df.ctr > df.ctr.median()).astype(int)
    auc = {}
    for name, cols in feature_sets.items():
        clf = HistGradientBoostingClassifier(max_iter=200, categorical_features="from_dtype",
                                             random_state=0)
        auc[name] = cross_val_score(clf, encode(df, cols), y_bin, cv=5, scoring="roc_auc").mean()
    # ...and how much of that is just "which ad is it"
    auc["ad_name only"] = roc_auc_score(y_bin, df.ad_name.map(df.groupby("ad_name").ctr.mean()))
    print("  'high-CTR' AUC (random CV):", {k: round(v, 4) for k, v in auc.items()})

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    colors = ["#9e9e9e", "#2a9d55", "#c0392b", "#2f6db3"]
    ax.barh(tab.model, tab.mse_over_noise_floor, color=colors)
    ax.axvline(1, color="k", ls="--", lw=1)
    ax.text(1.002, len(tab) - 0.5, "binomial noise floor", fontsize=8)
    ax.set_xlabel("held-out weighted MSE / noise floor")
    ax.set_xlim(0.8, max(1.15, tab.mse_over_noise_floor.max() * 1.03))
    ax.set_title("CTR prediction on the last 20% of hours")
    savefig(fig, "08_ctr_model.png")

    save_json({"temporal_split_round": cut, "noise_floor_wmse": noise_floor,
               "models": tab.round(6).to_dict(orient="records"),
               "high_ctr_auc_random_cv": auc}, "08_ctr_model.json")


if __name__ == "__main__":
    main()
