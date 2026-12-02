# Step 3A v2 Supervised Ensemble & Regime-Adaptive Backtest Report
- **Runtime:** 391.8s
- **Production Model:** Single full-window LightGBM + XGBoost + CatBoost (`iters={'lgb_clf': 108, 'xgb_clf': 61, 'cat_clf': 96, 'lgb_mae': 66, 'xgb_mae': 60}`)
- **Target / Stop / Horizon:** +20% / -8% within 22 sessions (t+1 Open entry)
- **Friction assumed:** 0.40% round-trip | **Empirical non-target return:** -1.50%
- **Base +20% / -8% hit rate:** 7.84%
- **Selected Adaptive Gate:** `cs_rank <= 3` & `rel_lift >= 1.8x` & `EV >= 0.50%` & `pred_mae >= -9.5%` & `Turnover >= ₹5.0 Cr`

## 1. Purged Walk-Forward Model Comparison (OOS PR-AUC)
| Fold | Validation Window | LightGBM | XGBoost | CatBoost | Blended Ensemble | Ensemble ROC-AUC |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 2015-05-14 to 2017-05-10 | 0.1349 | 0.1372 | 0.1414 | **0.1399** | 0.7474 |
| 2 | 2017-05-11 to 2019-05-08 | 0.1402 | 0.1368 | 0.1405 | **0.1443** | 0.7627 |
| 3 | 2019-05-09 to 2021-05-03 | 0.2641 | 0.2694 | 0.2867 | **0.2731** | 0.7223 |
| 4 | 2021-05-04 to 2023-04-25 | 0.1738 | 0.1709 | 0.1758 | **0.1750** | 0.7319 |
| 5 | 2023-04-26 to 2025-04-25 | 0.1701 | 0.1892 | 0.1607 | **0.1840** | 0.7368 |

## 2. Out-of-Sample Regime-Adaptive Lift Sweep (Top 3/Day, Max 6 Slots, Max 2/Sector)
| Lift Gate (`rel_lift`) | Trades | Win Rate | +20% Hit | -8% Stop | Avg Net Ret | Profit Factor | CAGR | Sharpe | Max DD | Nifty CAGR | Nifty Max DD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.8x ** | 380 | 39.2% | 22.1% | 55.3% | 0.73% | 1.15 | 4.7% | 0.84 | -35.4% | 11.6% | -38.4% |
| 2.0x | 351 | 37.6% | 21.9% | 56.4% | 0.39% | 1.08 | 2.2% | 0.42 | -34.5% | 11.6% | -38.4% |
| 2.2x | 314 | 38.9% | 22.9% | 55.7% | 0.73% | 1.15 | 3.8% | 0.74 | -30.2% | 11.6% | -38.4% |
| 2.5x | 258 | 39.1% | 24.4% | 56.2% | 0.91% | 1.19 | 3.9% | 0.80 | -26.3% | 11.6% | -38.4% |
| 2.8x | 203 | 37.4% | 24.1% | 58.1% | 0.60% | 1.12 | 2.0% | 0.47 | -23.7% | 11.6% | -38.4% |
| 3.0x | 172 | 36.0% | 23.3% | 58.7% | 0.29% | 1.06 | 0.8% | 0.21 | -24.0% | 11.6% | -38.4% |
| 3.2x | 144 | 34.7% | 22.9% | 57.6% | 0.28% | 1.05 | 0.6% | 0.18 | -22.6% | 11.6% | -38.4% |

## 3. Holdout Verification (2025-04-27 to 2026-10-27)
- **Holdout Ensemble PR-AUC:** 0.1298 (vs 4.01% holdout base rate)
- **Trades:** 45 | **Win Rate:** 28.9% (+20% Hit: 17.8%, -8% Stop: 57.8%)
- **Avg Net Return / Trade:** -0.85% | **Profit Factor:** 0.83
- **Portfolio CAGR:** -4.3% (Nifty: -4.4%) | **Sharpe:** -0.96 | **Max DD:** -14.6% (Nifty: -15.6%)