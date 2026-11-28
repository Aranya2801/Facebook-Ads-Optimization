"""Experiment 1 - what is actually in the data?

Before running any bandit I wanted to know three things:
  1. how far apart the ads really are (this sets how hard the problem is),
  2. whether CTR depends on targeting context (placement / device / age),
     because that decides if a contextual bandit is even worth trying,
  3. which columns are computed from the outcome (= leakage for any CTR model).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from common import FIGURES, RESULTS, plt, save_json, savefig
from adbandits.data import load_log, load_click_matrix, POST_OUTCOME
from adbandits.stats import ab_sample_size


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    log = load_log()
    mat = load_click_matrix()
    out = {}

    # --- 1. per-ad CTR ----------------------------------------------------
    per_ad = log.groupby("ad_name").agg(impr=("impressions", "sum"), clicks=("clicks", "sum"),
                                        true_ctr=("true_ctr", "mean"))
    per_ad["ctr"] = per_ad.clicks / per_ad.impr
    per_ad = per_ad.sort_values("ctr")
    lo, hi = wilson(per_ad.clicks, per_ad.impr)

    m_ctr = mat.mean().sort_values()
    m_lo, m_hi = wilson(mat.sum()[m_ctr.index], len(mat))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].errorbar(m_ctr.values, range(len(m_ctr)), xerr=[m_ctr - m_lo, m_hi - m_ctr],
                     fmt="o", color="#2f6db3", capsize=2)
    axes[0].set_yticks(range(len(m_ctr)), m_ctr.index)
    axes[0].set_title("Click matrix (15,000 users)")
    axes[0].set_xlabel("CTR (95% Wilson CI)")
    axes[1].errorbar(per_ad.ctr, range(len(per_ad)), xerr=[per_ad.ctr - lo, hi - per_ad.ctr],
                     fmt="o", color="#2a9d55", capsize=2)
    axes[1].set_yticks(range(len(per_ad)), per_ad.index)
    axes[1].set_title(f"Campaign log ({per_ad.impr.sum()/1e6:.1f}M impressions)")
    axes[1].set_xlabel("CTR (95% Wilson CI)")
    savefig(fig, "01_ctr_per_ad.png")

    def gap_info(ctrs, names):
        order = np.argsort(ctrs)[::-1]
        b, s = ctrs[order[0]], ctrs[order[1]]
        return {"best": names[order[0]], "best_ctr": b, "second": names[order[1]],
                "second_ctr": s, "gap": b - s,
                "ab_impressions_per_arm": ab_sample_size(b, s)}

    out["click_matrix"] = gap_info(mat.mean().to_numpy(), list(mat.columns))
    out["campaign_log"] = gap_info(per_ad.true_ctr.to_numpy(), list(per_ad.index))

    # --- 2. does context matter? -----------------------------------------
    # Binomial GLM on (clicks, impressions).  Compare "ad + context" with
    # "ad x context".  If the interaction model isn't better, the best ad is
    # the same for every segment and a context-free bandit is enough.
    log["nonclicks"] = log.impressions - log.clicks
    fam = sm.families.Binomial()
    base = smf.glm("clicks + nonclicks ~ C(ad_name) + C(day_index)", log, family=fam).fit()
    tests = {}
    for ctx in ["placement", "device", "age_group", "gender"]:
        add = smf.glm(f"clicks + nonclicks ~ C(ad_name) + C(day_index) + C({ctx})",
                      log, family=fam).fit()
        inter = smf.glm(f"clicks + nonclicks ~ C(ad_name) * C({ctx}) + C(day_index)",
                        log, family=fam).fit()
        lr_main = 2 * (add.llf - base.llf)
        lr_int = 2 * (inter.llf - add.llf)
        df_main = add.df_model - base.df_model
        df_int = inter.df_model - add.df_model
        tests[ctx] = {
            "main_effect_LR": lr_main, "main_df": df_main,
            "main_p": stats.chi2.sf(lr_main, df_main),
            "interaction_LR": lr_int, "interaction_df": df_int,
            "interaction_p": stats.chi2.sf(lr_int, df_int),
        }
        print(f"  {ctx:10s} main p={tests[ctx]['main_p']:.3f}  interaction p={tests[ctx]['interaction_p']:.3f}")
    out["context_tests"] = tests

    # --- 3. leakage scan ---------------------------------------------------
    # Within an ad and a day the true CTR is fixed, so the only thing left in
    # observed CTR is sampling noise.  A column that correlates with that noise
    # can only have been computed from the realised clicks.
    noise = log.ctr / log.true_ctr - 1
    num = [c for c in POST_OUTCOME if c in log and pd.api.types.is_numeric_dtype(log[c])]
    rows = []
    for c in num:
        r, p = stats.pearsonr(log[c], noise)
        rows.append({"column": c, "corr_with_click_noise": r, "p": p})
    q = log.quality_ranking.map({"Below Average": 0, "Average": 1, "Above Average": 2})
    r, p = stats.spearmanr(q, noise)
    rows.append({"column": "quality_ranking", "corr_with_click_noise": r, "p": p})
    leak = pd.DataFrame(rows).sort_values("corr_with_click_noise", key=abs, ascending=False)
    leak.to_csv(RESULTS / "01_leakage_scan.csv", index=False)
    out["leaky_columns"] = leak.query("p < 1e-6 and abs(corr_with_click_noise) > 0.05").column.tolist()
    print("  columns built from realised clicks:", out["leaky_columns"])

    # --- 4. drift ------------------------------------------------------------
    daily = log.groupby("date").true_ctr.mean()
    fig, ax = plt.subplots(figsize=(7, 3))
    piv = log.pivot_table(index="date", columns="ad_name", values="true_ctr")
    for c in piv.columns:
        ax.plot(piv.index, piv[c], lw=1, label=c)
    ax.set_ylabel("ground-truth CTR")
    ax.set_title("Seasonal drift in the log (all ads move together)")
    ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1, 1))
    savefig(fig, "01_drift.png")
    rank_changes = (piv.rank(axis=1).diff().abs().sum(axis=1) > 0).sum()
    out["drift"] = {"ctr_start": daily.iloc[0], "ctr_end": daily.iloc[-1],
                    "days_where_ad_ranking_changes": int(rank_changes)}

    save_json(out, "01_data_audit.json")


if __name__ == "__main__":
    main()
