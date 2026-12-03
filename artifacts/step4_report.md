# Step 4A: Complete Walk-Forward ML Replacement Backtest
- **Runtime:** 27.2s | **Engine:** LightGBM (6-Month Expanding Walk-Forward, 35-day embargo) | **Slippage:** 15 bps/side
- **Candidates Tested vs Current `ML 22d`:**
  - **ML Pullback (Meta-Labeled 10d):** `>= 250d` listed, `TO >= ₹10 Cr`, `Close > 200 DMA`, `RSI(2) < 15` or `-6%` pullback from 20d high; ML filters bounce probability (`+12%` Tgt / `-6%` SL / `10d` exit).
  - **ML Rank 20d (Cross-Sectional):** Predicts risk-adjusted 20d excess return over Nifty across liquid uptrending Nifty 500 stocks; buys top-ranked slots (`+20%` Tgt / `-8%` SL / `20d` exit).

## 1A. True OOS Holdout — Standalone Sleeves (2025-04-27 to 2026-12-03)
| Sleeve (₹2.5L Standalone) | Trades | H2 '26 | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: Mom V4 Alone (₹2.5L) | 89 | 14 | 12 | 32.6% | +7.19% | 2.42 | 48.5% | 2.04 | 4.62 | **-10.5%** | 82.2% |
| 1. ML 22d (Current Baseline) | 64 | 0 | 3 | 54.7% | +4.74% | 2.38 | 36.7% | 2.07 | 4.34 | **-8.4%** | 32.2% |
| 2. ML Pullback (Meta-Labeled 10d, p>=0.52) | 132 | 53 | 8 | 50.0% | +1.01% | 1.32 | 14.0% | 0.97 | 1.17 | **-11.9%** | 31.2% |
| 3. ML Pullback (Meta-Labeled 10d, p>=0.56) | 86 | 39 | 6 | 53.5% | +1.50% | 1.53 | 13.9% | 1.18 | 1.30 | **-10.7%** | 20.9% |
| 4. ML Rank 20d (Cross-Sectional Walk-Forward) | 186 | 53 | 14 | 43.5% | +0.55% | 1.10 | 12.0% | 0.61 | 0.69 | **-17.5%** | 88.4% |
| 5. ML Rank 20d + Nifty > 50 DMA Gate | 115 | 21 | 6 | 53.0% | +1.93% | 1.56 | 24.4% | 1.42 | 1.87 | **-13.0%** | 67.5% |

## 1B. True OOS Holdout — Combined 50/50 Dual-Sleeve (2025-04-27 to 2026-12-03)
| 50/50 Dual-Sleeve (₹5.0L Combined) | Corr | Trades | Win% | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% ML 22d (Current Baseline) + 50% Mom V4 | 0.27 | 153 | 41.8% | 2.40 | 42.7% | 2.53 | 5.50 | **-7.8%** | 56.5% |
| 50% ML Pullback (Meta-Labeled 10d, p>=0.52) + 50% Mom V4 | 0.33 | 221 | 43.0% | 1.74 | 31.9% | 1.97 | 3.56 | **-9.0%** | 57.9% |
| 50% ML Pullback (Meta-Labeled 10d, p>=0.56) + 50% Mom V4 | 0.26 | 175 | 42.9% | 1.98 | 31.9% | 2.13 | 3.23 | **-9.9%** | 53.5% |
| 50% ML Rank 20d (Cross-Sectional Walk-Forward) + 50% Mom V4 | 0.59 | 275 | 40.0% | 1.40 | 31.0% | 1.49 | 2.83 | **-11.0%** | 85.1% |
| 50% ML Rank 20d + Nifty > 50 DMA Gate + 50% Mom V4 | 0.49 | 204 | 44.1% | 1.88 | 36.8% | 2.02 | 3.30 | **-11.1%** | 75.5% |

## 2A. 2026 YTD Audit — Standalone Sleeves (2026-01-01 to 2026-12-03)
| Sleeve (₹2.5L Standalone) | Trades | H2 '26 | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: Mom V4 Alone (₹2.5L) | 43 | 14 | 10 | 39.5% | +9.93% | 2.90 | 72.6% | 2.55 | 6.91 | **-10.5%** | 77.4% |
| 1. ML 22d (Current Baseline) | 24 | 0 | 3 | 62.5% | +6.90% | 3.17 | 33.1% | 1.85 | 5.19 | **-6.4%** | 19.4% |
| 2. ML Pullback (Meta-Labeled 10d, p>=0.52) | 91 | 53 | 8 | 47.2% | +0.89% | 1.25 | 14.3% | 0.88 | 1.20 | **-11.9%** | 36.7% |
| 3. ML Pullback (Meta-Labeled 10d, p>=0.56) | 59 | 39 | 4 | 55.9% | +2.05% | 1.76 | 24.9% | 1.75 | 4.02 | **-6.2%** | 26.3% |
| 4. ML Rank 20d (Cross-Sectional Walk-Forward) | 116 | 53 | 14 | 42.2% | +0.58% | 1.07 | 14.4% | 0.67 | 0.82 | **-17.6%** | 87.1% |
| 5. ML Rank 20d + Nifty > 50 DMA Gate | 53 | 21 | 7 | 56.6% | +2.73% | 1.80 | 29.8% | 1.80 | 2.47 | **-12.1%** | 55.6% |

## 2B. 2026 YTD Audit — Combined 50/50 Dual-Sleeve (2026-01-01 to 2026-12-03)
| 50/50 Dual-Sleeve (₹5.0L Combined) | Corr | Trades | Win% | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% ML 22d (Current Baseline) + 50% Mom V4 | 0.19 | 67 | 47.8% | 3.00 | 52.7% | 2.86 | 7.25 | **-7.3%** | 49.6% |
| 50% ML Pullback (Meta-Labeled 10d, p>=0.52) + 50% Mom V4 | 0.35 | 134 | 44.8% | 1.75 | 43.2% | 2.26 | 4.58 | **-9.4%** | 58.4% |
| 50% ML Pullback (Meta-Labeled 10d, p>=0.56) + 50% Mom V4 | 0.28 | 102 | 49.0% | 2.25 | 48.5% | 2.76 | 7.46 | **-6.5%** | 53.0% |
| 50% ML Rank 20d (Cross-Sectional Walk-Forward) + 50% Mom V4 | 0.60 | 159 | 41.5% | 1.40 | 43.2% | 1.81 | 3.64 | **-11.9%** | 82.1% |
| 50% ML Rank 20d + Nifty > 50 DMA Gate + 50% Mom V4 | 0.47 | 96 | 49.0% | 2.25 | 51.0% | 2.55 | 4.94 | **-10.3%** | 67.6% |

## 3A. Full 5-Year Walk-Forward OOS — Standalone Sleeves (2021-07-01 to 2026-12-03)
_100% Out-of-Sample for `Mom V4`, `ML Pullback`, and `ML Rank 20d` (note: `ML 22d` is in-sample prior to 2025-04-27)._
| Sleeve (₹2.5L Standalone) | Trades | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: Mom V4 Alone (₹2.5L) | 307 | 15 | 32.2% | +5.94% | 1.80 | 31.6% | 1.36 | 0.82 | **-38.4%** | 78.0% |
| 1. ML 22d (Current Baseline) | 361 | 7 | 56.5% | +5.70% | 2.43 | 80.2% | 2.89 | 5.96 | **-13.5%** | 54.0% |
| 2. ML Pullback (Meta-Labeled 10d, p>=0.52) | 697 | 15 | 45.3% | +0.51% | 1.14 | 9.5% | 0.58 | 0.35 | **-27.3%** | 46.8% |
| 3. ML Pullback (Meta-Labeled 10d, p>=0.56) | 495 | 11 | 47.3% | +0.59% | 1.19 | 8.2% | 0.59 | 0.26 | **-31.1%** | 34.0% |
| 4. ML Rank 20d (Cross-Sectional Walk-Forward) | 639 | 16 | 43.0% | +0.64% | 1.09 | 9.9% | 0.51 | 0.23 | **-43.3%** | 87.8% |
| 5. ML Rank 20d + Nifty > 50 DMA Gate | 405 | 13 | 46.9% | +1.32% | 1.26 | 15.0% | 0.85 | 0.38 | **-39.1%** | 63.8% |

## 3B. Full 5-Year Walk-Forward OOS — Combined 50/50 Dual-Sleeve (2021-07-01 to 2026-12-03)
| 50/50 Dual-Sleeve (₹5.0L Combined) | Corr | Trades | Win% | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% ML 22d (Current Baseline) + 50% Mom V4 | 0.44 | 668 | 45.4% | 2.32 | 63.4% | 2.71 | 3.33 | **-19.1%** | 60.0% |
| 50% ML Pullback (Meta-Labeled 10d, p>=0.52) + 50% Mom V4 | 0.37 | 1004 | 41.3% | 1.43 | 22.7% | 1.23 | 0.76 | **-29.8%** | 67.4% |
| 50% ML Pullback (Meta-Labeled 10d, p>=0.56) + 50% Mom V4 | 0.27 | 802 | 41.5% | 1.53 | 22.3% | 1.26 | 0.82 | **-27.3%** | 64.0% |
| 50% ML Rank 20d (Cross-Sectional Walk-Forward) + 50% Mom V4 | 0.56 | 946 | 39.5% | 1.34 | 22.8% | 1.11 | 0.62 | **-36.6%** | 81.8% |
| 50% ML Rank 20d + Nifty > 50 DMA Gate + 50% Mom V4 | 0.54 | 712 | 40.6% | 1.50 | 24.5% | 1.29 | 0.75 | **-32.8%** | 72.5% |