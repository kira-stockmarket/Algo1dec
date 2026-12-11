# Step 4A: High-CAGR Upward-Trend Quick-Gain Backtest
- **Runtime:** 18.8s | **Universe:** Nifty 500 (`>= 250d` listed, `TO >= ₹10 Cr`, `Nifty > 50 DMA` gate) | **Slippage:** 15 bps/side + full delivery costs
- **Concentrated 5-Slot Upward-Trend Quick-Gain Strategies (100% Rule-Based OOS across 7 Years):**
  - **QG-1 (`Trend Thrust`):** Stage-2 uptrend (`C > 20 > 50 > 200 DMA`, `>= 90%` 52W high, `1M > 5%`, `3M > 10%`, `6M > 15%`), `+15%` target / `-6%` stop / `15d` exit + breakeven lock at `+8%`.
  - **QG-2 (`60d High Breakout + Vol`):** Breaks 60-day high on `>= 1.5x` volume with strong close, `+18%` target / `-7%` stop / `15d` exit + breakeven lock at `+8%`.
  - **QG-3 (`Fast 15 DMA Trend Rider`):** Same top-5 accelerating uptrends, rides fast surges with a `15 DMA` close trail + breakeven lock at `+8%` (no target cap).
  - **QG-4 (`Institutional Thrust Bar`):** Single-day `+4%` to `+15%` thrust on `>= 2.0x` volume in Stage-2 uptrend, `+20%` target / `-7%` stop / `15d` exit + breakeven lock at `+8%`.
  - **QG-5 (`Top-5 Fast Leaders`):** Top 5 fastest leaders near 52W high, books quick `+20%` target or exits on 2-day/`-2%` break of `20 DMA`.

## 1A. Holdout — Standalone Sleeves (2025-04-27 to 2026-12-11)
| Strategy (₹2.5L Standalone) | Trades | H2 '26 | Avg Hold | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: Mom V4 Alone (₹2.5L) | 90 | 15 | 34.4d | 12 | 32.2% | +7.08% | 2.41 | 49.7% | 2.08 | 4.73 | **-10.5%** | 82.4% |
| Baseline: ML 22d (Current) | 64 | 0 | 13.0d | 3 | 54.7% | +4.74% | 2.38 | 35.3% | 2.01 | 4.18 | **-8.4%** | 32.0% |
| QG-1: Trend Thrust (5 Slots, +15%/-6%, 15d) | 147 | 31 | 9.3d | 11 | 40.1% | +0.34% | 1.08 | 4.8% | 0.37 | 0.19 | **-25.3%** | 60.3% |
| QG-2: 60d High Breakout + Vol (5 Slots, +18%/-7%, 15d) | 121 | 23 | 10.9d | 12 | 45.5% | +0.51% | 1.15 | 7.5% | 0.56 | 0.41 | **-18.2%** | 60.8% |
| QG-3: Fast 15 DMA Trend Rider (5 Slots, BE @ +8%) | 116 | 24 | 12.0d | 6 | 36.2% | +2.89% | 1.99 | 45.4% | 1.93 | 3.53 | **-12.9%** | 64.7% |
| QG-4: Institutional Thrust Bar (5 Slots, +20%/-7%, 15d) | 113 | 23 | 11.2d | 6 | 41.6% | -0.13% | 0.95 | -2.3% | -0.06 | -0.08 | **-30.2%** | 58.7% |
| QG-5: Top-5 Fast Leaders (+20% Quick Lock, 20 DMA Trail) | 118 | 22 | 12.0d | 9 | 46.6% | +2.99% | 1.98 | 57.5% | 2.49 | 4.60 | **-12.5%** | 66.7% |

## 1B. Holdout — Combined 50/50 Dual-Sleeve (2025-04-27 to 2026-12-11)
| 50/50 Dual-Sleeve (₹5.0L Combined) | Corr | Trades | Win% | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% Baseline: ML 22d (Current) + 50% Mom V4 | 0.27 | 154 | 41.6% | 2.39 | 42.6% | 2.54 | 5.48 | **-7.8%** | 56.5% |
| 50% QG-1: Trend Thrust (5 Slots, +15%/-6%, 15d) + 50% Mom V4 | 0.50 | 237 | 37.1% | 1.51 | 28.4% | 1.61 | 2.55 | **-11.2%** | 73.1% |
| 50% QG-2: 60d High Breakout + Vol (5 Slots, +18%/-7%, 15d) + 50% Mom V4 | 0.33 | 211 | 39.8% | 1.57 | 29.6% | 1.81 | 3.60 | **-8.2%** | 72.4% |
| 50% QG-3: Fast 15 DMA Trend Rider (5 Slots, BE @ +8%) + 50% Mom V4 | 0.65 | 206 | 34.5% | 2.15 | 47.5% | 2.19 | 4.52 | **-10.5%** | 73.4% |
| 50% QG-4: Institutional Thrust Bar (5 Slots, +20%/-7%, 15d) + 50% Mom V4 | 0.27 | 203 | 37.4% | 1.45 | 25.3% | 1.55 | 2.44 | **-10.4%** | 71.7% |
| 50% QG-5: Top-5 Fast Leaders (+20% Quick Lock, 20 DMA Trail) + 50% Mom V4 | 0.63 | 208 | 40.4% | 2.11 | 53.6% | 2.51 | 5.48 | **-9.8%** | 74.3% |

## 2A. 2026 YTD — Standalone Sleeves (2026-01-01 to 2026-12-11)
| Strategy (₹2.5L Standalone) | Trades | H2 '26 | Avg Hold | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: Mom V4 Alone (₹2.5L) | 44 | 15 | 34.2d | 10 | 38.6% | +9.63% | 2.86 | 74.1% | 2.61 | 7.05 | **-10.5%** | 77.8% |
| Baseline: ML 22d (Current) | 24 | 0 | 11.7d | 3 | 62.5% | +6.90% | 3.17 | 30.9% | 1.77 | 4.84 | **-6.4%** | 19.3% |
| QG-1: Trend Thrust (5 Slots, +15%/-6%, 15d) | 69 | 31 | 8.9d | 5 | 43.5% | +1.44% | 1.46 | 22.1% | 1.30 | 2.14 | **-10.3%** | 48.3% |
| QG-2: 60d High Breakout + Vol (5 Slots, +18%/-7%, 15d) | 53 | 23 | 11.2d | 12 | 39.6% | -0.56% | 0.83 | -6.6% | -0.43 | -0.37 | **-18.1%** | 50.3% |
| QG-3: Fast 15 DMA Trend Rider (5 Slots, BE @ +8%) | 51 | 24 | 12.4d | 6 | 35.3% | +5.03% | 2.42 | 66.5% | 2.52 | 6.38 | **-10.4%** | 53.9% |
| QG-4: Institutional Thrust Bar (5 Slots, +20%/-7%, 15d) | 56 | 23 | 10.3d | 9 | 30.4% | -2.17% | 0.43 | -23.2% | -1.76 | -0.80 | **-28.9%** | 47.9% |
| QG-5: Top-5 Fast Leaders (+20% Quick Lock, 20 DMA Trail) | 56 | 22 | 11.3d | 9 | 48.2% | +4.14% | 2.23 | 68.1% | 2.79 | 5.43 | **-12.5%** | 54.3% |

## 2B. 2026 YTD — Combined 50/50 Dual-Sleeve (2026-01-01 to 2026-12-11)
| 50/50 Dual-Sleeve (₹5.0L Combined) | Corr | Trades | Win% | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% Baseline: ML 22d (Current) + 50% Mom V4 | 0.19 | 68 | 47.1% | 2.98 | 52.4% | 2.87 | 7.19 | **-7.3%** | 49.9% |
| 50% QG-1: Trend Thrust (5 Slots, +15%/-6%, 15d) + 50% Mom V4 | 0.50 | 113 | 41.6% | 1.92 | 47.9% | 2.39 | 5.59 | **-8.6%** | 64.0% |
| 50% QG-2: 60d High Breakout + Vol (5 Slots, +18%/-7%, 15d) + 50% Mom V4 | 0.32 | 97 | 39.2% | 1.60 | 33.2% | 1.92 | 4.71 | **-7.0%** | 66.1% |
| 50% QG-3: Fast 15 DMA Trend Rider (5 Slots, BE @ +8%) + 50% Mom V4 | 0.70 | 95 | 36.8% | 2.59 | 70.3% | 2.76 | 7.62 | **-9.2%** | 65.7% |
| 50% QG-4: Institutional Thrust Bar (5 Slots, +20%/-7%, 15d) + 50% Mom V4 | 0.24 | 100 | 34.0% | 1.30 | 24.7% | 1.48 | 2.71 | **-9.1%** | 65.7% |
| 50% QG-5: Top-5 Fast Leaders (+20% Quick Lock, 20 DMA Trail) + 50% Mom V4 | 0.59 | 100 | 44.0% | 2.44 | 71.1% | 3.00 | 7.26 | **-9.8%** | 66.3% |

## 3A. Full 7-Year OOS — Standalone Sleeves (2020-01-01 to 2026-12-11)
_100% Out-of-Sample for `Mom V4` and `QG-1` through `QG-5` (`ML 22d` is in-sample prior to 2025-04-27)._
| Strategy (₹2.5L Standalone) | Trades | Avg Hold | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: Mom V4 Alone (₹2.5L) | 387 | 34.9d | 15 | 33.1% | +8.33% | 1.90 | 40.7% | 1.62 | 1.06 | **-38.5%** | 79.9% |
| Baseline: ML 22d (Current) | 539 | 12.5d | 7 | 54.7% | +5.44% | 2.41 | 91.5% | 2.94 | 4.97 | **-18.4%** | 59.2% |
| QG-1: Trend Thrust (5 Slots, +15%/-6%, 15d) | 789 | 7.7d | 23 | 36.9% | +0.24% | 1.02 | 2.3% | 0.21 | 0.05 | **-48.1%** | 60.8% |
| QG-2: 60d High Breakout + Vol (5 Slots, +18%/-7%, 15d) | 623 | 9.4d | 15 | 40.6% | +0.63% | 1.11 | 9.5% | 0.56 | 0.26 | **-36.3%** | 60.9% |
| QG-3: Fast 15 DMA Trend Rider (5 Slots, BE @ +8%) | 567 | 10.9d | 15 | 32.8% | +1.52% | 1.34 | 23.2% | 1.05 | 0.57 | **-40.5%** | 66.3% |
| QG-4: Institutional Thrust Bar (5 Slots, +20%/-7%, 15d) | 605 | 9.6d | 13 | 38.0% | +0.39% | 1.07 | 5.2% | 0.35 | 0.16 | **-32.7%** | 60.5% |
| QG-5: Top-5 Fast Leaders (+20% Quick Lock, 20 DMA Trail) | 592 | 10.5d | 13 | 37.5% | +1.29% | 1.26 | 21.1% | 0.97 | 0.45 | **-47.0%** | 64.9% |

## 3B. Full 7-Year OOS — Combined 50/50 Dual-Sleeve (2020-01-01 to 2026-12-11)
| 50/50 Dual-Sleeve (₹5.0L Combined) | Corr | Trades | Win% | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% Baseline: ML 22d (Current) + 50% Mom V4 | 0.42 | 926 | 45.7% | 2.34 | 75.9% | 2.92 | 4.71 | **-16.1%** | 63.4% |
| 50% QG-1: Trend Thrust (5 Slots, +15%/-6%, 15d) + 50% Mom V4 | 0.60 | 1176 | 35.6% | 1.49 | 29.1% | 1.33 | 0.78 | **-37.5%** | 75.1% |
| 50% QG-2: 60d High Breakout + Vol (5 Slots, +18%/-7%, 15d) + 50% Mom V4 | 0.47 | 1010 | 37.7% | 1.53 | 30.2% | 1.45 | 0.86 | **-35.2%** | 73.8% |
| 50% QG-3: Fast 15 DMA Trend Rider (5 Slots, BE @ +8%) + 50% Mom V4 | 0.66 | 954 | 32.9% | 1.62 | 33.6% | 1.50 | 0.93 | **-36.2%** | 74.8% |
| 50% QG-4: Institutional Thrust Bar (5 Slots, +20%/-7%, 15d) + 50% Mom V4 | 0.49 | 992 | 36.1% | 1.55 | 29.5% | 1.39 | 0.81 | **-36.5%** | 74.6% |
| 50% QG-5: Top-5 Fast Leaders (+20% Quick Lock, 20 DMA Trail) + 50% Mom V4 | 0.70 | 979 | 35.8% | 1.57 | 33.0% | 1.45 | 0.84 | **-39.3%** | 75.0% |