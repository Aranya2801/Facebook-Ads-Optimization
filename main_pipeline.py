"""
Facebook Ads Optimization — Master Pipeline
Integrates: data loading → feature engineering → bandit simulation → ML models → reporting
Run: python main_pipeline.py
"""

import os
import sys
import json
import time
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.agents.bandit_agents import BanditSimulator, UCB1, ThompsonSampling, UCBTuned, EpsilonGreedy
from src.models.predictive_models import CTRPredictor, ROASPredictor, AudienceSegmenter

# ─────────────────────────────────────────
# Logging
# ─────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("pipeline.log"),
    ]
)
log = logging.getLogger(__name__)

BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "raw" / "facebook_ads_raw.csv"
OUT_PATH = BASE / "data" / "processed"
FIG_PATH = BASE / "assets"
OUT_PATH.mkdir(parents=True, exist_ok=True)
FIG_PATH.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "UCB1": "#1f77b4",
    "UCB1_c2": "#aec7e8",
    "UCB_Tuned": "#ff7f0e",
    "Thompson_Sampling": "#2ca02c",
    "Epsilon_Greedy_01": "#d62728",
    "Epsilon_Greedy_Decay": "#9467bd",
}


# ─────────────────────────────────────────
# 1. Load Data
# ─────────────────────────────────────────
def load_data() -> pd.DataFrame:
    log.info(f"Loading dataset from {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    log.info(f"Dataset: {df.shape[0]} rows × {df.shape[1]} cols")
    return df


# ─────────────────────────────────────────
# 2. EDA Summary
# ─────────────────────────────────────────
def eda_summary(df: pd.DataFrame) -> dict:
    log.info("Running EDA...")
    summary = {
        "total_records": len(df),
        "date_range": [df['date'].min(), df['date'].max()],
        "total_spend": round(df['spend_usd'].sum(), 2),
        "total_revenue": round(df['revenue_usd'].sum(), 2),
        "total_conversions": int(df['conversions'].sum()),
        "avg_roas": round(df['roas'].mean(), 4),
        "avg_ctr": round(df['ctr'].mean(), 6),
        "best_ad_by_roas": df.groupby('ad_name')['roas'].mean().idxmax(),
        "best_ad_by_ctr": df.groupby('ad_name')['ctr'].mean().idxmax(),
    }
    log.info(json.dumps(summary, indent=2, default=str))
    return summary


# ─────────────────────────────────────────
# 3. Bandit Simulation
# ─────────────────────────────────────────
def run_bandit_simulation(df: pd.DataFrame) -> tuple:
    log.info("Running multi-armed bandit simulation...")
    arm_names = sorted(df['ad_name'].unique().tolist())
    true_ctrs = df.groupby('ad_name')['true_ctr'].mean().loc[arm_names].values
    n_rounds = 2000

    simulator = BanditSimulator(true_ctrs, n_rounds, arm_names)
    results, agents = simulator.run_all()
    log.info(f"Simulation complete. True optimal arm: {arm_names[np.argmax(true_ctrs)]}")
    log.info(f"True CTRs: {dict(zip(arm_names, true_ctrs.round(4)))}")

    final_regrets = {name: res['final_regret'] for name, res in results.items()}
    log.info(f"Final regrets: {final_regrets}")
    return results, agents, arm_names, true_ctrs


# ─────────────────────────────────────────
# 4. ML Modeling
# ─────────────────────────────────────────
def run_ml_models(df: pd.DataFrame) -> dict:
    log.info("Training ML models...")
    train_df = df[df['round'] <= df['round'].quantile(0.8)]

    ctr_model = CTRPredictor()
    ctr_metrics = ctr_model.fit(train_df)
    log.info(f"CTR Model — CV AUC: {ctr_metrics['cv_auc_mean']:.4f} ± {ctr_metrics['cv_auc_std']:.4f}")

    roas_model = ROASPredictor()
    roas_metrics = roas_model.fit(train_df)
    log.info(f"ROAS Model — R²: {roas_metrics['train_r2']:.4f}, MAE: {roas_metrics['train_mae']:.4f}")

    segmenter = AudienceSegmenter(n_clusters=5)
    df_seg = segmenter.fit_predict(train_df)
    seg_profiles = segmenter.segment_profiles(df_seg)
    log.info(f"Audience Segments:\n{seg_profiles}")

    df_seg.to_csv(OUT_PATH / "ads_with_segments.csv", index=False)
    seg_profiles.to_csv(OUT_PATH / "segment_profiles.csv")

    return {
        "ctr_metrics": ctr_metrics,
        "roas_metrics": roas_metrics,
        "df_segmented": df_seg,
        "seg_profiles": seg_profiles,
    }


# ─────────────────────────────────────────
# 5. Visualizations
# ─────────────────────────────────────────
def plot_bandit_results(results: dict, arm_names: list, true_ctrs: np.ndarray):
    log.info("Generating bandit visualization...")
    fig = plt.figure(figsize=(22, 16))
    fig.patch.set_facecolor('#0d1117')
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    label_kw = dict(color='white', fontsize=11, fontweight='bold')
    tick_kw = dict(colors='#8b949e')

    # (A) Cumulative Reward
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_facecolor('#161b22')
    for name, res in results.items():
        ax1.plot(res['cumulative_reward'], label=name, color=PALETTE.get(name, 'gray'),
                 lw=1.8, alpha=0.9)
    ax1.set_title("Cumulative Reward Over Time", **label_kw)
    ax1.set_xlabel("Round", color='#8b949e')
    ax1.set_ylabel("Cumulative Reward", color='#8b949e')
    ax1.tick_params(colors='#8b949e')
    ax1.legend(loc='upper left', fontsize=8, facecolor='#1c2128', labelcolor='white', framealpha=0.8)
    ax1.spines[:].set_color('#30363d')

    # (B) Cumulative Regret
    ax2 = fig.add_subplot(gs[1, :2])
    ax2.set_facecolor('#161b22')
    for name, res in results.items():
        ax2.plot(res['regret'], label=name, color=PALETTE.get(name, 'gray'), lw=1.8, alpha=0.9)
    ax2.set_title("Cumulative Regret (Lower = Better)", **label_kw)
    ax2.set_xlabel("Round", color='#8b949e')
    ax2.set_ylabel("Regret", color='#8b949e')
    ax2.tick_params(colors='#8b949e')
    ax2.legend(fontsize=8, facecolor='#1c2128', labelcolor='white', framealpha=0.8)
    ax2.spines[:].set_color('#30363d')

    # (C) Final Regret Comparison
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor('#161b22')
    names = list(results.keys())
    regrets = [results[n]['final_regret'] for n in names]
    colors = [PALETTE.get(n, 'gray') for n in names]
    bars = ax3.barh(names, regrets, color=colors, alpha=0.85)
    ax3.set_title("Final Regret", **label_kw)
    ax3.set_xlabel("Regret", color='#8b949e')
    ax3.tick_params(colors='#8b949e')
    ax3.spines[:].set_color('#30363d')
    for bar, val in zip(bars, regrets):
        ax3.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                 f'{val:.1f}', va='center', color='white', fontsize=8)

    # (D) True CTR vs Arm
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.set_facecolor('#161b22')
    ax4.bar(range(len(arm_names)), true_ctrs, color='#58a6ff', alpha=0.85)
    ax4.set_xticks(range(len(arm_names)))
    ax4.set_xticklabels([a.split('_')[0] for a in arm_names], rotation=45, color='#8b949e', fontsize=7)
    ax4.set_title("True CTR per Ad", **label_kw)
    ax4.set_ylabel("CTR", color='#8b949e')
    ax4.tick_params(colors='#8b949e')
    ax4.spines[:].set_color('#30363d')

    # (E) Arm Pull Distribution — Thompson Sampling
    ax5 = fig.add_subplot(gs[2, :])
    ax5.set_facecolor('#161b22')
    ts_data = results['Thompson_Sampling']
    arm_pulls = [0] * len(arm_names)
    for arm_idx in ts_data['arm_selections']:
        arm_pulls[arm_idx] += 1
    ax5.bar(arm_names, arm_pulls, color='#3fb950', alpha=0.85)
    ax5.set_xticks(range(len(arm_names)))
    ax5.set_xticklabels(arm_names, rotation=30, color='#8b949e', fontsize=8)
    ax5.set_title("Thompson Sampling — Arm Pull Distribution", **label_kw)
    ax5.set_ylabel("Pull Count", color='#8b949e')
    ax5.tick_params(colors='#8b949e')
    ax5.spines[:].set_color('#30363d')
    optimal_idx = np.argmax(true_ctrs)
    ax5.patches[optimal_idx].set_facecolor('#f78166')
    ax5.text(optimal_idx, arm_pulls[optimal_idx] + 5, '★ Optimal', ha='center', color='#f78166', fontsize=9)

    fig.suptitle("Facebook Ads — Multi-Armed Bandit Optimization Dashboard",
                 fontsize=16, fontweight='bold', color='white', y=1.01)

    out = FIG_PATH / "bandit_results.png"
    fig.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close(fig)
    log.info(f"Saved bandit figure → {out}")


def plot_eda(df: pd.DataFrame):
    log.info("Generating EDA visualization...")
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.patch.set_facecolor('#0d1117')

    for ax in axes.flat:
        ax.set_facecolor('#161b22')
        ax.spines[:].set_color('#30363d')
        ax.tick_params(colors='#8b949e')

    # CTR by Ad
    ad_ctr = df.groupby('ad_name')['ctr'].mean().sort_values(ascending=True)
    axes[0, 0].barh(ad_ctr.index, ad_ctr.values, color='#58a6ff', alpha=0.85)
    axes[0, 0].set_title("Average CTR by Ad", color='white', fontweight='bold')
    axes[0, 0].set_xlabel("CTR", color='#8b949e')
    axes[0, 0].tick_params(colors='#8b949e', labelsize=7)

    # ROAS by Placement
    roas_place = df.groupby('placement')['roas'].mean().sort_values(ascending=False)
    axes[0, 1].bar(roas_place.index, roas_place.values, color='#3fb950', alpha=0.85)
    axes[0, 1].set_title("Avg ROAS by Placement", color='white', fontweight='bold')
    axes[0, 1].set_ylabel("ROAS", color='#8b949e')
    axes[0, 1].tick_params(colors='#8b949e', rotation=30, labelsize=8)

    # Spend vs Revenue scatter
    sample = df.sample(min(2000, len(df)), random_state=42)
    axes[0, 2].scatter(sample['spend_usd'], sample['revenue_usd'],
                        alpha=0.3, s=10, c=sample['roas'], cmap='viridis')
    axes[0, 2].set_title("Spend vs Revenue (color=ROAS)", color='white', fontweight='bold')
    axes[0, 2].set_xlabel("Spend (USD)", color='#8b949e')
    axes[0, 2].set_ylabel("Revenue (USD)", color='#8b949e')

    # CTR distribution
    axes[1, 0].hist(df['ctr'], bins=60, color='#f78166', alpha=0.85, edgecolor='none')
    axes[1, 0].set_title("CTR Distribution", color='white', fontweight='bold')
    axes[1, 0].set_xlabel("CTR", color='#8b949e')
    axes[1, 0].set_ylabel("Count", color='#8b949e')

    # Conversions by Age Group
    conv_age = df.groupby('age_group')['conversions'].sum()
    axes[1, 1].bar(conv_age.index, conv_age.values, color='#bc8cff', alpha=0.85)
    axes[1, 1].set_title("Conversions by Age Group", color='white', fontweight='bold')
    axes[1, 1].set_xlabel("Age Group", color='#8b949e')
    axes[1, 1].set_ylabel("Conversions", color='#8b949e')

    # Correlation heatmap
    num_cols = ['ctr', 'cvr', 'roas', 'frequency', 'relevance_score', 'spend_usd', 'revenue_usd']
    corr = df[num_cols].corr()
    im = axes[1, 2].imshow(corr.values, cmap='RdYlGn', vmin=-1, vmax=1, aspect='auto')
    axes[1, 2].set_xticks(range(len(num_cols)))
    axes[1, 2].set_yticks(range(len(num_cols)))
    axes[1, 2].set_xticklabels(num_cols, rotation=45, fontsize=7, color='#8b949e')
    axes[1, 2].set_yticklabels(num_cols, fontsize=7, color='#8b949e')
    axes[1, 2].set_title("Correlation Matrix", color='white', fontweight='bold')
    plt.colorbar(im, ax=axes[1, 2])

    fig.suptitle("Facebook Ads — Exploratory Data Analysis", fontsize=15, fontweight='bold', color='white')
    out = FIG_PATH / "eda_overview.png"
    fig.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close(fig)
    log.info(f"Saved EDA figure → {out}")


# ─────────────────────────────────────────
# 6. Export Processed Data
# ─────────────────────────────────────────
def export_processed(df: pd.DataFrame, results: dict, arm_names: list, ml_out: dict):
    log.info("Exporting processed data...")

    # Per-ad performance summary
    ad_perf = df.groupby('ad_name').agg({
        'impressions': 'sum', 'clicks': 'sum', 'conversions': 'sum',
        'spend_usd': 'sum', 'revenue_usd': 'sum',
        'ctr': 'mean', 'cvr': 'mean', 'roas': 'mean', 'cpa_usd': 'mean',
        'relevance_score': 'mean', 'true_ctr': 'mean',
    }).round(4)
    ad_perf.to_csv(OUT_PATH / "ad_performance_summary.csv")

    # Bandit simulation results
    sim_records = []
    for algo_name, res in results.items():
        sim_records.append({
            "algorithm": algo_name,
            "final_regret": round(res['final_regret'], 4),
            "total_reward": round(res['cumulative_reward'][-1], 4),
        })
    pd.DataFrame(sim_records).to_csv(OUT_PATH / "bandit_comparison.csv", index=False)

    # ML metrics
    metrics = {
        "ctr_model": ml_out['ctr_metrics'],
        "roas_model": ml_out['roas_metrics'],
    }
    with open(OUT_PATH / "ml_metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)

    log.info("All exports complete.")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def main():
    t0 = time.time()
    log.info("=" * 60)
    log.info("Facebook Ads Optimization Pipeline — START")
    log.info("=" * 60)

    df = load_data()
    eda = eda_summary(df)
    results, agents, arm_names, true_ctrs = run_bandit_simulation(df)
    ml_out = run_ml_models(df)

    plot_bandit_results(results, arm_names, true_ctrs)
    plot_eda(df)
    export_processed(df, results, arm_names, ml_out)

    elapsed = time.time() - t0
    log.info(f"Pipeline DONE in {elapsed:.1f}s")
    print("\n✅ Pipeline complete! Check assets/ and data/processed/ for outputs.")


if __name__ == "__main__":
    main()
