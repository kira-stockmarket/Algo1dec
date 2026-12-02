# Step 4A Exact Daily OHLC Mark-to-Market Portfolio Report
- **Runtime:** 24.6s | **Starting Capital:** ₹500,000 (Integer Shares)
- **Frozen Signal Gate:** `p_hit >= 0.22`, `EV > 0`, `pred_mae >= -9.5%`, `20d Med Turnover >= ₹5.0 Cr`
- **Execution & Indian Costs:** t+1 Open entry, overnight gap-down/gap-up fills, ₹0 brokerage, 0.1% STT each side, 0.015% stamp duty, exchange/SEBI/GST, ₹15.93 DP/sell, +15 bps/side opening slippage (~0.54% round-trip)

## 1. Full Signal Window MTM Comparison (2020-01-01 to 2026-12-02)
| Variant | Trades | Win% | Avg Ret | PF | Gap Stops | Avg Stop | CAGR | Sharpe | Sortino | Calmar | Max DD | Util | Nifty CAGR | Nifty DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (6 Slots, MAE >= -9.5%) | 539 | 54.7% | 5.44% | 2.41 | 17 | -8.64% | 92.3% | 2.95 | 3.87 | 5.02 | -18.4% | 59.4% | 11.6% | -38.4% |
| 8 Slots (Equal Weight) | 693 | 55.3% | 5.40% | 2.43 | 20 | -8.59% | 87.3% | 3.02 | 3.85 | 6.93 | -12.6% | 57.1% | 11.6% | -38.4% |
| 6 Slots + Breakeven Trail (+10%) | 585 | 48.2% | 5.35% | 2.49 | 22 | -6.14% | 100.3% | 3.11 | 4.13 | 5.35 | -18.7% | 58.5% | 11.6% | -38.4% |
| 6 Slots + Relaxed MAE (-11.5%) & Inv-MAE Size | 771 | 46.2% | 3.29% | 1.67 | 55 | -8.76% | 65.0% | 2.31 | 3.42 | 3.13 | -20.7% | 58.9% | 11.6% | -38.4% |
| 6 Slots + Idle Cash Liquid ETF (6%) | 539 | 54.7% | 5.44% | 2.41 | 17 | -8.64% | 96.9% | 3.05 | 4.00 | 5.28 | -18.3% | 59.3% | 11.6% | -38.4% |
| Stress Test: 6 Slots @ High Slippage (25 bps/side) | 539 | 54.2% | 5.23% | 2.32 | 17 | -8.82% | 87.3% | 2.83 | 3.71 | 4.65 | -18.8% | 59.4% | 11.6% | -38.4% |

## 2. Pre-Holdout Window (2020-01-01 to 2025-04-26)
| Variant | Trades | Win% | Avg Ret | PF | Gap Stops | Avg Stop | CAGR | Sharpe | Sortino | Calmar | Max DD | Util | Nifty CAGR | Nifty DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (6 Slots, MAE >= -9.5%) | 471 | 54.4% | 5.50% | 2.40 | 17 | -8.66% | 112.7% | 3.17 | 4.22 | 6.13 | -18.4% | 67.1% | 13.9% | -38.4% |
| 8 Slots (Equal Weight) | 618 | 55.0% | 5.41% | 2.35 | 19 | -8.60% | 107.8% | 3.26 | 4.24 | 8.56 | -12.6% | 66.0% | 13.9% | -38.4% |
| 6 Slots + Breakeven Trail (+10%) | 514 | 48.0% | 5.42% | 2.37 | 20 | -6.25% | 124.3% | 3.37 | 4.52 | 6.63 | -18.7% | 66.2% | 13.9% | -38.4% |
| 6 Slots + Relaxed MAE (-11.5%) & Inv-MAE Size | 642 | 45.5% | 3.46% | 1.78 | 44 | -8.76% | 77.9% | 2.54 | 3.72 | 3.76 | -20.7% | 62.6% | 13.9% | -38.4% |
| 6 Slots + Idle Cash Liquid ETF (6%) | 471 | 54.4% | 5.51% | 2.40 | 17 | -8.66% | 116.8% | 3.25 | 4.32 | 6.37 | -18.3% | 67.1% | 13.9% | -38.4% |
| Stress Test: 6 Slots @ High Slippage (25 bps/side) | 471 | 53.9% | 5.29% | 2.31 | 17 | -8.84% | 106.5% | 3.05 | 4.04 | 5.68 | -18.8% | 67.2% | 13.9% | -38.4% |

## 3. Holdout Window (2025-04-27 to 2026-12-02)
| Variant | Trades | Win% | Avg Ret | PF | Gap Stops | Avg Stop | CAGR | Sharpe | Sortino | Calmar | Max DD | Util | Nifty CAGR | Nifty DD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (6 Slots, MAE >= -9.5%) | 64 | 54.7% | 4.76% | 2.36 | 0 | -8.50% | 36.1% | 2.02 | 2.73 | 4.23 | -8.6% | 32.5% | 3.5% | -15.6% |
| 8 Slots (Equal Weight) | 71 | 54.9% | 5.09% | 2.51 | 1 | -8.54% | 31.4% | 2.08 | 2.69 | 3.21 | -9.8% | 26.8% | 3.5% | -15.6% |
| 6 Slots + Breakeven Trail (+10%) | 67 | 47.8% | 4.66% | 2.61 | 2 | -5.53% | 36.6% | 2.02 | 2.82 | 2.94 | -12.5% | 32.0% | 3.5% | -15.6% |
| 6 Slots + Relaxed MAE (-11.5%) & Inv-MAE Size | 126 | 46.8% | 2.25% | 1.49 | 11 | -8.78% | 27.0% | 1.38 | 2.19 | 1.85 | -14.6% | 45.3% | 3.5% | -15.6% |
| 6 Slots + Idle Cash Liquid ETF (6%) | 64 | 54.7% | 4.76% | 2.35 | 0 | -8.50% | 41.4% | 2.26 | 3.04 | 4.94 | -8.4% | 32.5% | 3.5% | -15.6% |
| Stress Test: 6 Slots @ High Slippage (25 bps/side) | 64 | 53.1% | 4.55% | 2.25 | 0 | -8.68% | 34.1% | 1.93 | 2.60 | 3.65 | -9.3% | 32.6% | 3.5% | -15.6% |

## 4. Baseline (6 Slots) Exact MTM Year-by-Year Breakdown
| Year | Trades | Win Rate | Avg Net Ret | Gap Stops | Net P&L (₹) |
|---:|---:|---:|---:|---:|---:|
| 2020 | 116 | 56.0% | 6.22% | 3 | ₹970,136 |
| 2021 | 107 | 47.7% | 3.79% | 4 | ₹1,274,784 |
| 2022 | 62 | 46.8% | 3.09% | 2 | ₹913,170 |
| 2023 | 78 | 69.2% | 9.19% | 3 | ₹7,170,180 |
| 2024 | 87 | 52.9% | 5.16% | 4 | ₹10,264,318 |
| 2025 | 65 | 53.8% | 4.35% | 1 | ₹11,823,422 |
| 2026 | 24 | 62.5% | 6.93% | 0 | ₹9,553,595 |