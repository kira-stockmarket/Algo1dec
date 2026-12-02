# Step 3A Supervised Ensemble & Portfolio Backtest Report
- **Runtime:** 209.9s
- **Features used:** 250
- **Target / Stop / Horizon:** +20% / -8% within 22 sessions (t+1 Open entry)
- **Friction assumed:** 0.40% round-trip (STT + charges + slippage)
- **Base +20% / -8% hit rate:** 7.84%
- **Selected Probability Gate:** `p_hit >= 0.28` & `pred_mae >= -7.5%` & `Turnover >= ₹5.0 Cr`

## 1. Purged Walk-Forward Model Comparison (OOS PR-AUC)
| Fold | Validation Window | LightGBM | XGBoost | CatBoost | Blended Ensemble | Ensemble ROC-AUC |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 2015-05-14 to 2017-05-10 | 0.1349 | 0.1372 | 0.1414 | **0.1399** | 0.7474 |
| 2 | 2017-05-11 to 2019-05-08 | 0.1402 | 0.1368 | 0.1405 | **0.1443** | 0.7627 |
| 3 | 2019-05-09 to 2021-05-03 | 0.2641 | 0.2694 | 0.2867 | **0.2731** | 0.7223 |
| 4 | 2021-05-04 to 2023-04-25 | 0.1738 | 0.1709 | 0.1758 | **0.1750** | 0.7319 |
| 5 | 2023-04-26 to 2025-04-25 | 0.1701 | 0.1892 | 0.1607 | **0.1840** | 0.7368 |

## 2. Out-of-Sample Portfolio Threshold Sweep (Max 10 Slots, Max 2/Sector)
| Threshold (`p_hit`) | Trades | Win Rate | +20% Hit | -8% Stop | Avg Net Ret | Profit Factor | CAGR | Sharpe | Max DD | Nifty CAGR | Nifty Max DD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.18 | 56 | 57.1% | 25.0% | 35.7% | 3.78% | 2.19 | 2.2% | 1.66 | -5.8% | 11.6% | -38.4% |
| 0.22 | 56 | 57.1% | 25.0% | 35.7% | 3.78% | 2.19 | 2.2% | 1.66 | -5.8% | 11.6% | -38.4% |
| 0.25 | 56 | 57.1% | 25.0% | 35.7% | 3.78% | 2.19 | 2.2% | 1.66 | -5.8% | 11.6% | -38.4% |
| 0.28 ** | 46 | 58.7% | 28.3% | 32.6% | 4.63% | 2.56 | 2.2% | 1.67 | -5.9% | 11.6% | -38.4% |
| 0.30 | 46 | 58.7% | 28.3% | 32.6% | 4.63% | 2.56 | 2.2% | 1.67 | -5.9% | 11.6% | -38.4% |
| 0.33 | 10 | 60.0% | 50.0% | 40.0% | 7.23% | 3.15 | 0.7% | 1.28 | -0.8% | 11.6% | -38.4% |
| 0.36 | 0 | 0.0% | 0.0% | 0.0% | 0.00% | 0.00 | 0.0% | 0.00 | 0.0% | 0.0% | 0.0% |
| 0.40 | 0 | 0.0% | 0.0% | 0.0% | 0.00% | 0.00 | 0.0% | 0.00 | 0.0% | 0.0% | 0.0% |

## 3. Holdout Status: LOCKED (`2025-04-27` onward)
Re-run Step 3A with `evaluate_holdout: true` only after your model and threshold settings are frozen.