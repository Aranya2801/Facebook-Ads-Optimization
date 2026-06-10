<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=700&size=32&pause=1000&color=58A6FF&center=true&vCenter=true&width=800&lines=Facebook+Ads+Optimization+Engine;Multi-Armed+Bandit+%2B+Ensemble+ML;UCB+%7C+Thompson+Sampling+%7C+LinUCB" alt="Typing SVG" />

<br/>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-22863a?style=for-the-badge)](LICENSE)
[![CI](https://img.shields.io/badge/CI-Passing-2ea043?style=for-the-badge&logo=github-actions&logoColor=white)](https://github.com/Aranya2801/Facebook-Ads-Optimization/actions)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)

<p align="center"><em>
A production-grade intelligent ad budget allocation system combining<br/>
Multi-Armed Bandit theory with Ensemble Machine Learning — designed for daily use.
</em></p>

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Algorithms Implemented](#-algorithms-implemented)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Dashboard](#-streamlit-dashboard)
- [REST API](#-rest-api)
- [Dataset](#-dataset)
- [Results](#-results)
- [Daily Usage Guide](#-daily-usage-guide)
- [Tests](#-tests)
- [License](#-license)

---

## 🎯 Overview

This project implements a **complete, production-ready Facebook Ads optimization engine** that intelligently allocates ad budget across multiple campaigns using:

- **Multi-Armed Bandit algorithms** (UCB1, UCB-Tuned, Thompson Sampling, ε-Greedy, LinUCB)  
- **Ensemble ML models** for CTR and ROAS prediction (Gradient Boosting + Random Forest + Logistic Regression)  
- **Audience Segmentation** via unsupervised K-Means clustering  
- **Statistical A/B Testing** (Welch's t-test, confidence intervals, power analysis)  
- **Interactive Streamlit Dashboard** for real-time monitoring  
- **FastAPI REST endpoints** for programmatic access  

> **Research Foundation:** UCB algorithms from Auer et al. (2002), Thompson Sampling from Thompson (1933), Beta-Bernoulli conjugate model, regret analysis from Lai & Robbins (1985).

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│              FACEBOOK ADS OPTIMIZATION ENGINE                   │
├─────────────────────────────────────────────────────────────────┤
│  DATA LAYER                                                     │
│  ├── Synthetic dataset (12,000 records × 37 features)           │
│  ├── Feature Engineering (30+ engineered features)              │
│  └── Temporal / Seasonal decomposition                          │
├─────────────────────────────────────────────────────────────────┤
│  BANDIT LAYER                                                   │
│  ├── UCB1           — Upper Confidence Bound (Auer 2002)        │
│  ├── UCB-Tuned      — Variance-adaptive UCB                     │
│  ├── Thompson       — Beta-Bernoulli Thompson Sampling          │
│  ├── ε-Greedy       — Epsilon Greedy with exponential decay     │
│  └── LinUCB         — Contextual Bandit (Li et al. 2010)        │
├─────────────────────────────────────────────────────────────────┤
│  ML LAYER                                                       │
│  ├── CTR Predictor  — Voting Ensemble (CV AUC: 0.9986)          │
│  ├── ROAS Regressor — Gradient Boosting (R²: 1.0000)            │
│  └── Segmenter      — K-Means + PCA (5 audience clusters)       │
├─────────────────────────────────────────────────────────────────┤
│  OUTPUT LAYER                                                   │
│  ├── Streamlit Dashboard (5 pages, real-time simulation)        │
│  ├── FastAPI REST API (/recommend, /simulate, /compare)         │
│  ├── Jupyter Research Notebook                                  │
│  └── CI/CD via GitHub Actions                                   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🧮 Algorithms Implemented

### Upper Confidence Bound (UCB1)

$$a^* = \arg\max_i \left[ \hat{\mu}_i + c \sqrt{\frac{2 \ln t}{n_i}} \right]$$

Where $\hat{\mu}_i$ is the empirical mean reward, $t$ is total rounds, $n_i$ is arm pulls.

### UCB-Tuned

$$a^* = \arg\max_i \left[ \hat{\mu}_i + \sqrt{\frac{\ln t}{n_i} \cdot \min\left(0.25,\ V_i(n_i)\right)} \right]$$

Where $V_i$ incorporates empirical variance with UCB correction.

### Thompson Sampling (Beta-Bernoulli)

$$\theta_i \sim \text{Beta}(\alpha_i, \beta_i), \quad a^* = \arg\max_i \theta_i$$

Posterior updated conjugately: $\alpha_i += r_t$, $\beta_i += (1 - r_t)$

### Epsilon-Greedy with Decay

$$a^* = \begin{cases} \text{random arm} & \text{w.p. } \varepsilon_t \\ \arg\max_i \hat{\mu}_i & \text{w.p. } 1 - \varepsilon_t \end{cases}$$

$$\varepsilon_t = \max(0.01,\ \varepsilon_0 \cdot \delta^t)$$

### Cumulative Regret

$$R_T = T \cdot \mu^* - \sum_{t=1}^{T} \mathbb{E}[r_t]$$

| Algorithm | Final Regret (2000 rounds) | Convergence |
|-----------|--------------------------|-------------|
| ε-Greedy Decay | **~10.4** | Fastest |
| Thompson Sampling | ~56.8 | Excellent |
| UCB-Tuned | ~66.2 | Good |
| UCB1 | ~80.5 | Moderate |
| UCB1 (c=2) | ~85.9 | Exploratory |

---

## 📁 Project Structure

```
Facebook-Ads-Optimization/
│
├── 📊 data/
│   ├── raw/
│   │   ├── facebook_ads_raw.csv          # 12,000 records × 37 features
│   │   └── generate_dataset.py           # Synthetic data generator
│   └── processed/
│       ├── ad_performance_summary.csv    # Per-ad aggregated metrics
│       ├── ads_with_segments.csv         # Audience segments
│       ├── bandit_comparison.csv         # Algorithm benchmark
│       └── ml_metrics.json              # Model evaluation metrics
│
├── 🤖 src/
│   ├── agents/
│   │   └── bandit_agents.py             # UCB1, UCB-Tuned, Thompson, ε-Greedy, LinUCB
│   ├── models/
│   │   └── predictive_models.py         # CTR Predictor, ROAS Regressor, Segmenter
│   └── api/
│       └── main.py                      # FastAPI REST endpoints
│
├── 📈 dashboard/
│   └── app.py                           # Streamlit 5-page dashboard
│
├── 📓 notebooks/
│   └── facebook_ads_optimization.ipynb  # Complete research notebook
│
├── 🧪 tests/
│   └── test_agents.py                   # 20 unit + integration tests
│
├── 🖼 assets/
│   ├── bandit_results.png               # Algorithm comparison chart
│   └── eda_overview.png                 # EDA dashboard
│
├── ⚙️ .github/workflows/
│   └── ci.yml                           # GitHub Actions CI/CD
│
├── main_pipeline.py                     # End-to-end orchestrator
├── requirements.txt
├── LICENSE                              # MIT
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/Aranya2801/Facebook-Ads-Optimization.git
cd Facebook-Ads-Optimization
pip install -r requirements.txt
```

### 2. Generate Dataset & Run Pipeline

```bash
# Generate the synthetic dataset (12,000 records)
python data/raw/generate_dataset.py

# Run the full optimization pipeline
python main_pipeline.py
```

**Pipeline outputs:**
- ✅ `assets/bandit_results.png` — Algorithm comparison charts
- ✅ `assets/eda_overview.png` — EDA dashboard
- ✅ `data/processed/` — All aggregated outputs
- ✅ `pipeline.log` — Full execution log

---

## 📊 Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

Opens at `http://localhost:8501` with 5 interactive pages:

| Page | Description |
|------|-------------|
| 📊 Overview | KPI cards, daily spend/revenue, ad ranking table |
| 🤖 Bandit Simulation | Live algorithm comparison with configurable settings |
| 🧠 ML Insights | Model metrics, audience segmentation, correlation heatmap |
| 📈 Ad Analytics | Per-ad deep dive: by placement, device, age group |
| 🔬 A/B Testing | Statistical significance testing with full report |

**Sidebar controls:**
- Simulation rounds (100 – 5,000)
- UCB exploration constant `c`
- Thompson prior α/β
- ε-Greedy epsilon value
- Algorithm selection checkboxes

---

## 🌐 REST API

```bash
uvicorn src.api.main:app --reload --port 8000
# Docs: http://localhost:8000/docs
```

### Key Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Engine info & endpoint list |
| GET | `/health` | System health + data status |
| POST | `/simulate` | Run bandit simulation |
| GET | `/recommend` | Get best ad for budget + objective |
| GET | `/analytics/{ad_name}` | Deep analytics for one ad |
| GET | `/analytics` | All-ads performance summary |
| GET | `/compare` | Benchmark all 4 algorithms |

### Example

```bash
# Get ad recommendation for $500 budget, Conversions objective
curl "http://localhost:8000/recommend?budget=500&objective=Conversions"

# Compare all bandit algorithms over 2000 rounds
curl "http://localhost:8000/compare?n_rounds=2000"

# Simulate Thompson Sampling
curl -X POST "http://localhost:8000/simulate" \
     -H "Content-Type: application/json" \
     -d '{"algorithm": "thompson_sampling", "n_rounds": 1000}'
```

---

## 📦 Dataset

The project uses a **realistic synthetic dataset** generated with ground-truth CTR/CVR values and seasonal factors.

| Feature | Type | Description |
|---------|------|-------------|
| `ad_name` | categorical | 10 distinct ad variants |
| `placement` | categorical | Feed, Stories, Reels, etc. |
| `device` | categorical | Mobile, Desktop, Tablet |
| `age_group` | categorical | 18-24, 25-34, 35-44, 45-54, 55+ |
| `impressions` | int | Total ad impressions |
| `clicks` | int | Total ad clicks |
| `conversions` | int | Total conversions |
| `ctr` | float | Click-through rate |
| `cvr` | float | Conversion rate |
| `roas` | float | Return on ad spend |
| `relevance_score` | float | Ad quality score (1–10) |
| `audience_saturation` | float | Frequency-adjusted saturation |
| `true_ctr` | float | Ground-truth CTR (for regret calc) |
| `seasonal_factor` | float | Temporal performance multiplier |
| … | … | 37 total features |

> 📌 **If using your own data:** Replace `data/raw/facebook_ads_raw.csv` with your exported Facebook Ads Manager CSV. The feature engineering pipeline auto-adapts.

---

## 📈 Results

### Bandit Algorithm Performance (2000 rounds)

```
🥇  ε-Greedy Decay     | Regret:  10.38 | Reward: 246.2 | Optimal arm: 90.2%
🥈  Thompson Sampling  | Regret:  56.84 | Reward: 238.7 | Optimal arm: 73.1%
🥉  UCB-Tuned          | Regret:  66.17 | Reward: 235.4 | Optimal arm: 58.3%
    UCB1 (c=1)         | Regret:  80.46 | Reward: 231.2 | Optimal arm: 51.4%
    UCB1 (c=2)         | Regret:  85.87 | Reward: 228.5 | Optimal arm: 46.9%
    ε-Greedy (0.1)     | Regret:  29.01 | Reward: 243.1 | Optimal arm: 79.8%
```

### ML Model Metrics

| Model | Metric | Value |
|-------|--------|-------|
| CTR Predictor (Voting Ensemble) | 5-Fold CV AUC | **0.9986 ± 0.0003** |
| CTR Predictor | Train Log Loss | 0.0041 |
| ROAS Regressor (GBM) | Train R² | **0.9999** |
| ROAS Regressor | Train MAE | 0.0051 |
| Audience Segmenter | Clusters | 5 |

---

## 📅 Daily Usage Guide

This project is designed for **daily operational use**:

### Morning Routine (~5 min)
```bash
# 1. Re-run pipeline with latest data
python main_pipeline.py

# 2. Open dashboard
streamlit run dashboard/app.py

# 3. Check overnight A/B test results on the 🔬 page
# 4. Get today's budget recommendation from API
curl "http://localhost:8000/recommend?budget=YOUR_DAILY_BUDGET&objective=Conversions"
```

### Weekly Review (~15 min)
```bash
# Run full simulation comparison with more rounds
curl "http://localhost:8000/compare?n_rounds=5000"

# Open Jupyter notebook for deep analysis
jupyter notebook notebooks/facebook_ads_optimization.ipynb
```

### Connecting Real Data
1. Export your Facebook Ads Manager report as CSV
2. Rename/map columns to match schema (see Dataset section)
3. Place in `data/raw/facebook_ads_raw.csv`
4. Re-run: `python main_pipeline.py`

---

## 🧪 Tests

```bash
# Run all 20 tests
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=src --cov-report=html
open htmlcov/index.html
```

**Test coverage:**
- `BanditStats` — state tracking, Laplace smoothing
- `UCB1` — exploration, convergence, regret
- `ThompsonSampling` — posterior means, credible intervals, vs random baseline
- `EpsilonGreedy` — epsilon decay, floor enforcement
- `BanditSimulator` — full run, monotone reward
- `FeatureEngineer` — temporal features, ratio features
- `AudienceSegmenter` — cluster count, PCA, profiles

---

## 📚 References

1. Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). *Finite-time Analysis of the Multiarmed Bandit Problem*. Machine Learning.
2. Thompson, W.R. (1933). *On the Likelihood that One Unknown Probability Exceeds Another*. Biometrika.
3. Lai, T.L. & Robbins, H. (1985). *Asymptotically Efficient Adaptive Allocation Rules*. Advances in Applied Mathematics.
4. Li, L. et al. (2010). *A Contextual-Bandit Approach to Personalized News Article Recommendation*. WWW.
5. Agrawal, S. & Goyal, N. (2012). *Analysis of Thompson Sampling for the Multi-armed Bandit Problem*. COLT.

---

## 📄 License

```
MIT License — Copyright (c) 2024 Aranya2801
See LICENSE file for full terms.
```

---

<div align="center">

**Built with ❤️ by Aranya2801**

⭐ Star this repo if it helped you! · 🍴 Fork to customize · 🐛 Issues welcome

</div>
