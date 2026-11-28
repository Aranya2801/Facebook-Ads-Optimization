# Facebook Ads Optimization with Multi-Armed Bandits

![tests](https://github.com/Aranya2801/Facebook-Ads-Optimization/actions/workflows/tests.yml/badge.svg)

An empirical study of bandit algorithms for one practical question: **you have 10 ad
creatives and a fixed number of impressions to buy. How should the impressions be
split so that you lose as few clicks as possible while finding out which ad is best?**

The usual answer is to run an A/B test, then put the budget on the winner. This repo
compares that against eps-greedy, UCB1, UCB-Tuned, KL-UCB, Thompson sampling,
discounted variants for non-stationary rewards, and LinUCB for targeting context. It
evaluates them on two datasets, with hundreds of seeds per configuration, and checks
the conditions real ad accounts have: delayed stats, creatives wearing out, and
having only logged data to evaluate on.

> **Note on the history of this repo.** The first version was a single
> `main_pipeline.py` that imported modules that weren't in the repo, ran each algorithm
> once and ranked them by that one run, and reported a CTR model with AUC 0.9986.
> Section 8 shows that AUC came from leaked features. I rewrote everything, and the
> "results" from that version should be ignored.

---

## Main findings

| # | Question | Answer (details below) |
|---|----------|------------------------|
| 1 | Which policy loses the fewest clicks? | **Thompson sampling**, on both datasets. On the campaign log it loses 214 clicks vs 303 for KL-UCB (paired 95% CI on the difference: 72–106 clicks). |
| 2 | How bad is a proper A/B test? | Very. A power-calculated test needs 13,164 impressions *per ad* on the campaign log, and costs **27x** the regret of Thompson sampling. |
| 3 | Did eps-greedy really "win" like the old README said? | No. Its mean is mediocre and its tail is terrible: 10% of runs lose more than 4,400 clicks because it locks onto the wrong ad. |
| 4 | Does delayed feedback matter? | For UCB-type policies, yes: going from instant feedback to 1,000-impression batches makes regret **9–11x** worse. Thompson sampling only gets 1.7x worse. |
| 5 | What if the best creative wears out? | Plain Thompson recovers slowest. A discounted TS with memory ~5k impressions recovers best, but costs 2.6x more when nothing changes. UCB-Tuned is a good middle ground. |
| 6 | Should we use a contextual bandit? | Not on this data. GLM tests find no ad x placement/device/age interaction (all p > 0.35), and LinUCB doubles regret. With interactions injected on purpose, LinUCB wins by 34%, so the method works; this data just doesn't need it. |
| 7 | Can policies be compared from logs alone? | Yes, if the logging was uniform. The replay estimator lands within 0.004 CTR of ground truth for every policy, but it only uses 1/K of the log. |
| 8 | Can a CTR model do better than "which ad is it"? | Only slightly. The clean model sits at 1.06x the binomial noise floor, i.e. near-optimal. The old model's numbers were impossible: it scored *below* the noise floor. |

---

## Data

Both files are in `data/raw/` (see `data/README.md` for details).

* **`ads_ctr_optimisation.xlsx`**: the well-known "Ads CTR Optimisation" click matrix.
  It has 15,000 users x 10 ads, with a 0/1 click for **every** ad on every row. Because it's
  fully observed, any policy can be replayed against it exactly. CTRs range from 1.2% to
  26.2%, and the top two ads are 5.4 points apart. (The xlsx has two identical sheets, so
  only one is used.)
* **`facebook_ads_log.csv`**: a semi-synthetic campaign log. It covers 1,200 hourly rounds
  over 120 days for 10 ads, 65.6M impressions in total, and includes the ground-truth CTR
  used to generate each row. The top two ads are only 1.1 points apart, so this is the
  harder problem. CTRs drift upward ~13% over the period, but all ads drift together.

![CTR per ad](figures/01_ctr_per_ad.png)

**Regret** below means *expected* clicks lost compared with always showing the best ad
(pseudo-regret, computed from the true CTRs so the coin-flip noise doesn't add to it).

---

## 1–3. Benchmark (stationary setting)

There are 200 seeds per policy on the click matrix (10k impressions) and 100 seeds on the
campaign log (200k impressions). Each policy sees the same random streams, which allows
paired comparisons. Shaded bands are the 10th–90th percentile.

![regret click matrix](figures/02_regret_click_matrix.png)

| Policy | Click matrix regret (95% CI) | p90 | Campaign log regret (95% CI) | p90 |
|---|---|---|---|---|
| **Thompson** | **109** (105–114) | 140 | **214** (203–226) | 291 |
| UCB-Tuned | 123 (120–126) | 151 | 364 (355–374) | 431 |
| KL-UCB | 154 (150–158) | 193 | 303 (290–316) | 365 |
| eps-greedy, decaying | 184 (152–215) | 565 | 1,274 (943–1,605) | 4,437 |
| eps-greedy, 0.1 | 239 (219–259) | 434 | 1,286 (1,172–1,399) | 2,147 |
| UCB1 | 566 (561–571) | 617 | 2,347 (2,325–2,368) | 2,488 |
| A/B test, then commit | 1,345 | — | 5,863 | — |
| Uniform split | 1,372 | — | 9,073 | — |

Points worth noting:

* **UCB1 is surprisingly bad.** Its exploration bonus assumes rewards could be anywhere
  in [0, 1], but a click with p = 0.1 has variance 0.09, not 0.25. UCB-Tuned and KL-UCB
  use the actual variance or shape of the distribution, which is why they're 4–6x better.
* **The A/B test** uses the textbook sample size (alpha = 0.05, power = 0.8, for the gap
  between the top two ads). On the click matrix that's 981 impressions per ad, so the test
  uses 98% of the budget and is barely better than a uniform split. Of course, an A/B test
  also gives you a p-value, which a bandit doesn't.
* The **Lai–Robbins lower bound** (dashed) is asymptotic, which is why the curves sit
  below it early on. Thompson and UCB-Tuned run parallel to it late in the horizon, which
  is the log(T) behaviour they're supposed to have.

### Sensitivity to the hyper-parameter

![sensitivity](figures/03_sensitivity.png)

Every method has a knob, so I swept it (200 seeds per value). With c = 0.1 instead of the
textbook c = 2, UCB1 gets to 66, which beats default Thompson. But that value was chosen by
looking at the test results, and c = 0.05 is already worse again (p90 457). A Thompson
prior centred on 10% CTR helps a bit. eps-greedy never gets a good tail at any setting.
**Conclusion:** Thompson with a flat Beta(1, 1) prior is the safest default if you can't
tune on the real account.

---

## 4. Batched feedback

Ads Manager doesn't report a click the instant it happens. Here the policy gets feedback
only every *B* impressions, and has to choose the next *B* using stale numbers.

![batched](figures/04_batched_feedback.png)

| Batch size | 1 | 10 | 100 | 250 | 500 | 1000 |
|---|---|---|---|---|---|---|
| Thompson | 111 | 106 | 115 | 116 | 134 | 188 |
| UCB-Tuned | 123 | 136 | 199 | 371 | 696 | 1,371 |
| KL-UCB | 152 | 166 | 227 | 387 | 705 | 1,371 |
| eps-greedy (decay) | 147 | 144 | 114 | 112 | 161 | 198 |

UCB policies are deterministic, so with stale stats they put the *whole batch* on the
same ad. Thompson sampling draws a fresh posterior sample per impression, which spreads
the batch over the plausible winners automatically. This reproduces Chapelle & Li (2011).
In practice this is the strongest argument for TS, more than the 10–30% it wins by with
instant feedback.

---

## 5. Creative fatigue

The log's seasonal drift moves all ads together, so the best ad never changes (checked:
0 rank changes in 120 days), and the stationary results above still apply. The case
that hurts is a creative wearing out. Here Ad 4 (the best) drops from 26% to 8% CTR
halfway through.

![fatigue](figures/05_creative_fatigue.png)

| Policy | Regret with fatigue | Regret if nothing changes |
|---|---|---|
| Discounted TS (gamma = 0.9998, memory ~5k) | **586** | 322 |
| Discounted TS (gamma = 0.9999, memory ~10k) | 618 | 225 |
| UCB-Tuned | 621 | 145 |
| KL-UCB | 626 | 180 |
| Thompson | 797 | **125** |
| Discounted TS (gamma = 0.999, memory ~1k) | 878 | 858 |
| Discounted UCB (gamma = 0.9998) | 1,517 | 1,581 |

Thompson's posterior is so concentrated after 10k impressions that it takes a long time to
believe Ad 4 got worse. UCB-type indices keep growing with log t for unplayed arms, so they
re-explore sooner. Discounting fixes Thompson, but you pay for it every day nothing
changes, and too short a memory (0.999) is worse than none. Discounted UCB inherits
UCB1's loose bonus, which explains its poor numbers.

---

## 6. Contextual bandits

The placement / device / age-group mix is sampled from real rows of the log.
LinUCB uses an intercept plus one-hot features (d = 15).

![contextual](figures/06_contextual.png)

| Scenario | Thompson (no context) | LinUCB (alpha = 0.1) | LinUCB (alpha = 0.3) |
|---|---|---|---|
| As observed (no interactions) | **154** | 314 | 381 |
| Interactions injected (best ad differs in 67% of contexts) | 551 | **363** | 365 |

Personalising by placement only pays off when the best creative actually *differs* by
placement. In this log it doesn't (likelihood-ratio tests on a binomial GLM, ad x context
interaction: placement p = 0.86, device p = 0.36, age p = 0.71, gender p = 0.78). So the
extra 140 parameters only cost exploration. Running this test before deploying a
contextual model is cheap and worth doing.

---

## 7. Offline evaluation with the replay method

On a real account you can't try 8 algorithms live. If past traffic was split uniformly,
Li et al.'s (2011) replay estimator evaluates a policy from logs: stream the log, and keep
only the events where the policy would have shown the same ad.

![replay](figures/07_offline_replay.png)

| Policy | True online CTR | Replay estimate (100 logs) |
|---|---|---|
| Uniform | 0.1242 | 0.1233 ± 0.0090 |
| eps-greedy 0.1 | 0.2177 | 0.2144 ± 0.0334 |
| UCB-Tuned | 0.2146 | 0.2134 ± 0.0165 |
| Thompson | 0.2153 | 0.2171 ± 0.0141 |

The estimates are unbiased, as the theory says. The catch is that 15,000 logged
impressions only yield ~1,500 usable steps (1/K). The spread (±0.014 for TS) is also wider
than the gap between the three good policies, so this log can rule out "uniform" but can't
rank TS vs UCB-Tuned.

---

## 8. The CTR model, and why the old one was wrong

`experiments/e01_data_audit.py` checks every column against the *sampling noise* in CTR
(observed minus true). The true CTR is fixed within an hour, so any column correlated with
that noise must have been computed from the realised clicks. Seven columns are:
`ctr`, `link_click_rate`, `relevance_score`, `quality_ranking`, `engagement_rate`, `cpc_usd`, `roas`
(|r| = 0.05–0.19, all p < 1e-7). The old model used them.

The new model uses a temporal split (train on the first 80% of hours, test on the last
20%) and only pre-serve features (ad, placement, device, audience, objective, hour, day).
The yardstick is the **binomial noise floor**: even a model that knew the true CTR exactly
would have error mean(p(1−p)/n) on held-out rows.

![ctr model](figures/08_ctr_model.png)

| Model | Held-out weighted MSE / noise floor |
|---|---|
| Per-ad mean from training period | 1.80 (misses the drift) |
| **Gradient boosting, pre-serve features** | **1.06** |
| Oracle (true CTR) | 0.99 |
| Gradient boosting **with leaky columns** | 0.50, i.e. impossible without seeing the answer |

The "high-CTR" classifier with random 5-fold CV reproduces the old AUC of 0.9987. But
the *ad name alone* gets 0.987, so that metric was mostly measuring "ads have different
CTRs".

---

## Running it

```bash
git clone https://github.com/Aranya2801/Facebook-Ads-Optimization.git
cd Facebook-Ads-Optimization
pip install -e ".[dev]"

pytest -q                               # 20 tests, ~5s
python experiments/run_all.py           # everything, 10-15 min on a laptop
python experiments/e04_batched_feedback.py   # or one experiment at a time
QUICK=1 python experiments/run_all.py   # tiny sizes, what CI runs
```

Every number in this README is written to `results/` and every plot to `figures/`. All
seeds are fixed, so re-running gives the same numbers.

Using the library on your own numbers:

```python
from adbandits import BernoulliEnv, ThompsonSampling, run, summarise

env = BernoulliEnv([0.021, 0.034, 0.029])        # your ads' CTRs (or guesses)
res = run(lambda K, R, s: ThompsonSampling(K, R, s), env, horizon=50_000, n_runs=200)
print(summarise(res))
```

## Layout

```
adbandits/          the library
  policies.py       all policies, vectorised over seeds (one numpy op per step for 200 runs)
  environments.py   click-matrix bootstrap, log-driven drift, abrupt change
  simulate.py       simulation loop with batched feedback + summary stats
  bounds.py         Bernoulli KL, Lai-Robbins bound
  stats.py          A/B sample size, z-test, Bayesian P(B > A), paired bootstrap
  data.py           loaders + data checks + which columns are pre-serve vs leaky
experiments/        e01 ... e08, one script per section above
results/            csv/json output of every experiment
figures/            all plots
tests/              pytest
```

## Limitations

* The campaign log is semi-synthetic. The click matrix is real but small and has no
  timestamps or context. The conclusions about *relative* behaviour (batching, fatigue,
  when context helps) should transfer, but the exact regret numbers won't.
* Reward is clicks. Optimising for conversions or ROAS would mean sparser rewards and
  delayed attribution, which would make the batching problem even more important. That
  is the next thing I'd like to try.
* Fatigue is modelled as one abrupt drop. Real wear-out is gradual and depends on how
  often the ad was shown (a "rested/restless" bandit), which none of these policies
  model.
* Budget pacing (spending evenly through the day) and auction dynamics are ignored.
  Each step is one impression at fixed cost.

## References

1. Lai, T. L. & Robbins, H. (1985). Asymptotically efficient adaptive allocation rules. *Advances in Applied Mathematics*, 6(1).
2. Auer, P., Cesa-Bianchi, N. & Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine Learning*, 47.
3. Garivier, A. & Cappé, O. (2011). The KL-UCB algorithm for bounded stochastic bandits and beyond. *COLT*.
4. Garivier, A. & Moulines, E. (2011). On upper-confidence bound policies for switching bandit problems. *ALT*.
5. Chapelle, O. & Li, L. (2011). An empirical evaluation of Thompson sampling. *NeurIPS*.
6. Li, L., Chu, W., Langford, J. & Schapire, R. (2010). A contextual-bandit approach to personalized news article recommendation. *WWW*.
7. Li, L., Chu, W., Langford, J. & Wang, X. (2011). Unbiased offline evaluation of contextual-bandit-based news article recommendation algorithms. *WSDM*.
8. Agrawal, S. & Goyal, N. (2012). Analysis of Thompson sampling for the multi-armed bandit problem. *COLT*.
9. Raj, V. & Kalyani, S. (2017). Taming non-stationary bandits: a Bayesian approach. *arXiv:1707.09727*.

## License

MIT. See [LICENSE](LICENSE).
