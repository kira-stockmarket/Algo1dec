# Final Step 3 Supervised Ensemble & Portfolio Backtest Report
- **Version:** `final_v3_full_window_absolute` | **Runtime:** 392.5s
- **Production Model:** Single full-window LightGBM + XGBoost + CatBoost (`iters={'lgb_clf': 108, 'xgb_clf': 61, 'cat_clf': 96, 'lgb_mae': 66, 'xgb_mae': 60}`)
- **Calibration (OOS check):** Platt log-odds | Brier `0.06481 -> 0.06982` | ECE `0.0538 -> 0.0772`
- **Target / Stop / Horizon:** +20% / -8% within 22 sessions (t+1 Open entry)
- **Friction assumed:** 0.40% round-trip | **Empirical non-target return:** -1.50%
- **Base +20% / -8% hit rate:** 7.84%
- **Frozen Production Gate:** `p_hit >= 0.25` & `EV > 0` & `pred_mae >= -9.5%` & `Turnover >= ₹5.0 Cr`

## 1. Purged Walk-Forward Model Comparison (OOS PR-AUC)
| Fold | Validation Window | LightGBM | XGBoost | CatBoost | Blended Ensemble | Ensemble ROC-AUC |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 2015-05-14 to 2017-05-10 | 0.1349 | 0.1372 | 0.1414 | **0.1399** | 0.7474 |
| 2 | 2017-05-11 to 2019-05-08 | 0.1402 | 0.1368 | 0.1405 | **0.1443** | 0.7627 |
| 3 | 2019-05-09 to 2021-05-03 | 0.2641 | 0.2694 | 0.2867 | **0.2731** | 0.7223 |
| 4 | 2021-05-04 to 2023-04-25 | 0.1738 | 0.1709 | 0.1758 | **0.1750** | 0.7319 |
| 5 | 2023-04-26 to 2025-04-25 | 0.1701 | 0.1892 | 0.1607 | **0.1840** | 0.7368 |

## 2. Out-of-Sample Absolute Threshold Sweep (Max 6 Slots, Max 2/Sector, 0% on Idle Cash)
| Threshold (`p_hit`) | Trades | Win Rate | +20% Hit | -8% Stop | Avg Net Ret | PF | CAGR | Sharpe | Calmar | Max DD | Avg Util | Nifty CAGR | Nifty Max DD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.16 | 501 | 41.9% | 23.5% | 50.1% | 1.50% | 1.34 | 13.3% | 1.63 | 0.34 | -39.0% | 37.9% | 11.6% | -38.4% |
| 0.18 | 397 | 43.6% | 22.9% | 50.1% | 1.76% | 1.40 | 12.4% | 1.67 | 0.43 | -28.5% | 29.7% | 11.6% | -38.4% |
| 0.20 | 298 | 45.6% | 27.5% | 50.0% | 2.50% | 1.58 | 13.4% | 2.02 | 0.48 | -27.8% | 22.0% | 11.6% | -38.4% |
| 0.22 | 233 | 48.5% | 30.0% | 46.4% | 3.16% | 1.78 | 13.2% | 2.10 | 0.48 | -27.5% | 16.2% | 11.6% | -38.4% |
| 0.24 | 175 | 51.4% | 30.9% | 43.4% | 3.89% | 2.01 | 12.2% | 2.19 | 0.58 | -21.1% | 12.2% | 11.6% | -38.4% |
| 0.25 ** | 150 | 53.3% | 34.0% | 43.3% | 4.44% | 2.19 | 11.9% | 2.25 | 0.63 | -18.8% | 10.2% | 11.6% | -38.4% |
| 0.28 | 90 | 44.4% | 27.8% | 53.3% | 2.36% | 1.51 | 3.6% | 1.06 | 0.13 | -27.2% | 5.8% | 11.6% | -38.4% |
| 0.30 | 60 | 46.7% | 36.7% | 50.0% | 3.69% | 1.84 | 3.8% | 1.24 | 0.21 | -18.3% | 3.8% | 11.6% | -38.4% |

## 3. Year-by-Year OOS Trade Stability (`p_hit >= 0.25`)
| Year | Trades | Win Rate | +20% Hit | -8% Stop | Avg Net Ret | Sum Slot Ret |
|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 4 | 50.0% | 25.0% | 50.0% | 4.63% | 3.1% |
| 2016 | 27 | 37.0% | 18.5% | 63.0% | -0.79% | -3.5% |
| 2018 | 1 | 100.0% | 100.0% | 0.0% | 19.60% | 3.3% |
| 2019 | 4 | 50.0% | 25.0% | 50.0% | 2.15% | 1.4% |
| 2020 | 56 | 48.2% | 39.3% | 51.8% | 3.87% | 36.1% |
| 2021 | 7 | 57.1% | 28.6% | 42.9% | 3.97% | 4.6% |
| 2022 | 1 | 100.0% | 0.0% | 0.0% | 9.60% | 1.6% |
| 2023 | 26 | 61.5% | 46.2% | 23.1% | 8.28% | 35.9% |
| 2024 | 9 | 55.6% | 22.2% | 44.4% | 2.17% | 3.3% |
| 2025 | 15 | 80.0% | 33.3% | 13.3% | 10.16% | 25.4% |

## 4. Holdout Verification (2025-04-27 to 2026-10-27)
- **Holdout Ensemble PR-AUC:** 0.1298 (**3.24x** lift over 4.01% base rate) | **ROC-AUC:** 0.7440
- **Trades:** 0 | **Win Rate:** 0.0% (+20% Hit: 0.0%, -8% Stop: 0.0%)
- **Avg Net Return / Trade:** 0.00% | **Profit Factor:** 0.00
- **Portfolio CAGR:** 0.0% (Nifty: -4.4%) | **Sharpe:** 0.00 | **Max DD:** 0.0% (Nifty: -15.6%) | **Avg Util:** 0.0%