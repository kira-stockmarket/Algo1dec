# Step 3A Supervised Ensemble & Portfolio Backtest Report
- **Runtime:** 251.5s
- **Features used:** 250
- **Target / Stop / Horizon:** +20% / -8% within 22 sessions (t+1 Open entry)
- **Friction assumed:** 0.40% round-trip | **Empirical non-target return:** -1.50%
- **Base +20% / -8% hit rate:** 7.84%
- **Selected Gate:** `p_hit >= 0.25` & `pred_mae >= -9.5%` & `Turnover >= ₹5.0 Cr`

## 1. Purged Walk-Forward Model Comparison (OOS PR-AUC)
| Fold | Validation Window | LightGBM | XGBoost | CatBoost | Blended Ensemble | Ensemble ROC-AUC |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 2015-05-14 to 2017-05-10 | 0.1349 | 0.1372 | 0.1414 | **0.1399** | 0.7474 |
| 2 | 2017-05-11 to 2019-05-08 | 0.1402 | 0.1368 | 0.1405 | **0.1443** | 0.7627 |
| 3 | 2019-05-09 to 2021-05-03 | 0.2641 | 0.2694 | 0.2867 | **0.2731** | 0.7223 |
| 4 | 2021-05-04 to 2023-04-25 | 0.1738 | 0.1709 | 0.1758 | **0.1750** | 0.7319 |
| 5 | 2023-04-26 to 2025-04-25 | 0.1701 | 0.1892 | 0.1607 | **0.1840** | 0.7368 |

## 2. Out-of-Sample Portfolio Threshold Sweep (Max 6 Slots, Max 2/Sector)
| Threshold (`p_hit`) | Trades | Win Rate | +20% Hit | -8% Stop | Avg Net Ret | Profit Factor | CAGR | Sharpe | Max DD | Nifty CAGR | Nifty Max DD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.14 | 617 | 43.9% | 23.0% | 49.3% | 1.60% | 1.37 | 17.2% | 1.91 | -39.6% | 11.6% | -38.4% |
| 0.16 | 501 | 41.9% | 23.5% | 50.1% | 1.50% | 1.34 | 13.3% | 1.63 | -39.0% | 11.6% | -38.4% |
| 0.18 | 397 | 43.6% | 22.9% | 50.1% | 1.76% | 1.40 | 12.4% | 1.67 | -28.5% | 11.6% | -38.4% |
| 0.20 | 298 | 45.6% | 27.5% | 50.0% | 2.50% | 1.58 | 13.4% | 2.02 | -27.8% | 11.6% | -38.4% |
| 0.22 | 233 | 48.5% | 30.0% | 46.4% | 3.16% | 1.78 | 13.2% | 2.10 | -27.5% | 11.6% | -38.4% |
| 0.25 ** | 150 | 53.3% | 34.0% | 43.3% | 4.44% | 2.19 | 11.9% | 2.25 | -18.8% | 11.6% | -38.4% |
| 0.28 | 90 | 44.4% | 27.8% | 53.3% | 2.36% | 1.51 | 3.6% | 1.06 | -27.2% | 11.6% | -38.4% |
| 0.32 | 36 | 47.2% | 36.1% | 50.0% | 3.86% | 1.88 | 2.4% | 1.18 | -12.3% | 11.6% | -38.4% |

## 3. Untouched Holdout Evaluation (2025-04-27 to 2026-10-27)
- **Holdout Ensemble PR-AUC:** 0.1118 (vs 4.01% holdout base rate)
- **Trades:** 0 | **Win Rate:** 0.0% (+20% Hit: 0.0%, -8% Stop: 0.0%)
- **Avg Net Return / Trade:** 0.00% | **Profit Factor:** 0.00
- **Portfolio CAGR:** 0.0% (Nifty: 0.0%) | **Sharpe:** 0.00 | **Max DD:** 0.0% (Nifty: 0.0%)