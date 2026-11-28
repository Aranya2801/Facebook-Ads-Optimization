# Data

## `raw/ads_ctr_optimisation.xlsx`

The "Ads CTR Optimisation" dataset that circulates in ML courses for teaching UCB and
Thompson sampling. 15,000 rows (users) x 10 columns (ads). Each cell is 1 if that
user would click that ad, 0 otherwise. The workbook has two sheets with identical
content; `adbandits.data.load_click_matrix()` reads the first and renames the columns
to `Ad 1` ... `Ad 10`.

| | Ad 1 | Ad 2 | Ad 3 | Ad 4 | Ad 5 | Ad 6 | Ad 7 | Ad 8 | Ad 9 | Ad 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| CTR | .134 | .179 | .118 | **.262** | .099 | .113 | .012 | .049 | .208 | .071 |

## `raw/facebook_ads_log.csv`

Semi-synthetic campaign log: 12,000 rows = 1,200 hourly rounds x 10 ads, Jan 1 – Apr 29
2024. Each row is the aggregate for one ad in one hour. The generator draws clicks from
`true_ctr`, which is a per-ad base rate times a slowly rising `seasonal_factor`
(1.00 → 1.15).

Column groups, as used in `adbandits/data.py`:

* **Pre-serve** (fine as model features): `ad_name`, `placement`, `device`, `age_group`,
  `gender`, `objective`, `industry`, `hour`, plus `day_of_week` / `day_index` derived from `date`.
* **Post-outcome** (computed from the clicks or later events): `clicks`, `conversions`,
  `purchases`, `revenue_usd`, `ctr`, `cvr`, `cpc_usd`, `cpa_usd`, `roas`, `engagement_rate`,
  `link_click_rate`, `quality_ranking`, `relevance_score`, ... Several of these look like
  inputs but are correlated with the click *noise* (see `results/01_leakage_scan.csv`).
* **Oracle** (simulation ground truth, only used to compute regret): `true_ctr`,
  `true_cvr`, `seasonal_factor`.

`load_log()` runs a few consistency checks on load (clicks ≤ impressions, conversions ≤
clicks, one row per ad per round, `ctr` == clicks / impressions).
