from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

LOG_FILE = RAW / "facebook_ads_log.csv"
MATRIX_FILE = RAW / "ads_ctr_optimisation.xlsx"

# Things you know *before* an impression is served.  These are the only
# columns a CTR model is allowed to use.
PRE_SERVE = ["ad_name", "placement", "device", "age_group", "gender",
             "objective", "industry", "hour", "day_of_week", "day_index"]

# Columns that are computed from the clicks themselves (or from things that
# happen after the click).  Using any of them to predict CTR is leakage.
# quality_ranking/relevance_score look innocent, but in this log they are
# derived from realised CTR - check notebook 01 / experiments/eda.py.
POST_OUTCOME = ["clicks", "conversions", "add_to_cart", "purchases", "revenue_usd",
                "ctr", "cvr", "cpc_usd", "cpa_usd", "roas", "engagement_rate",
                "link_click_rate", "thumb_stop_rate", "video_view_rate",
                "quality_ranking", "relevance_score", "spend_usd", "cpm_usd",
                "budget_utilization", "reach", "frequency", "audience_saturation"]

# Simulation ground truth, never a feature
ORACLE = ["true_ctr", "true_cvr", "seasonal_factor"]


def load_log(path=LOG_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values(["round", "ad_id"]).reset_index(drop=True)
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_index"] = (df["date"] - df["date"].min()).dt.days
    check_log(df)
    return df


def check_log(df):
    """Cheap sanity checks - fail loudly instead of producing nonsense plots."""
    assert (df["clicks"] <= df["impressions"]).all(), "clicks > impressions"
    assert (df["conversions"] <= df["clicks"]).all(), "conversions > clicks"
    assert df.groupby("round")["ad_name"].nunique().eq(df["ad_name"].nunique()).all(), \
        "every round should have one row per ad"
    ctr = df["clicks"] / df["impressions"]
    assert np.allclose(ctr, df["ctr"], atol=1e-4), "ctr column disagrees with clicks/impressions"


def ctr_table(df) -> tuple[np.ndarray, list]:
    """Ground-truth CTR per (round, ad) -> array (n_rounds, n_ads)."""
    pivot = df.pivot_table(index="round", columns="ad_name", values="true_ctr")
    return pivot.to_numpy(), list(pivot.columns)


def load_click_matrix(path=MATRIX_FILE) -> pd.DataFrame:
    """The 'Ads CTR Optimisation' matrix: 1 row per user, 1 column per ad.
    The xlsx has the same data on two sheets (I checked, they match exactly),
    so only the first one is read."""
    m = pd.read_excel(path, sheet_name=0)
    m.columns = [f"Ad {i}" for i in range(1, m.shape[1] + 1)]
    assert set(np.unique(m.to_numpy())) <= {0, 1}
    return m
