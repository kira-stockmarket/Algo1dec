# Step 4A: High-CAGR Upward-Trend Quick-Gain Backtest
- **Runtime:** 27.1s | **Universe:** Nifty 500 (`>= 250d` listed, `TO >= ₹10 Cr`, `Nifty > 50 DMA` gate) | **Slippage:** 15 bps/side + full delivery costs
- **Concentrated 5-Slot Upward-Trend Quick-Gain Strategies (100% Rule-Based OOS across 7 Years):**
  - **QG-1 (`Trend Thrust`):** Stage-2 uptrend (`C > 20 > 50 > 200 DMA`, `>= 90%` 52W high, `1M > 5%`, `3M > 10%`, `6M > 15%`), `+15%` target / `-6%` stop / `15d` exit + breakeven lock at `+8%`.
  - **QG-2 (`60d High Breakout + Vol`):** Breaks 60-day high on `>= 1.5x` volume with strong close, `+18%` target / `-7%` stop / `15d` exit + breakeven lock at `+8%`.
  - **QG-3 (`Fast 15 DMA Trend Rider`):** Same top-5 accelerating uptrends, rides fast surges with a `15 DMA` close trail + breakeven lock at `+8%` (no target cap).
  - **QG-4 (`Institutional Thrust Bar`):** Single-day `+4%` to `+15%` thrust on `>= 2.0x` volume in Stage-2 uptrend, `+20%` target / `-7%` stop / `15d` exit + breakeven lock at `+8%`.
  - **QG-5 (`Top-5 Fast Leaders`):** Top 5 fastest leaders near 52W high, books quick `+20%` target or exits on 2-day/`-2%` break of `20 DMA`.

## 1A. Holdout — Standalone Sleeves (2025-04-27 to 2026-12-03)
| Strategy (₹2.5L Standalone) | Trades | H2 '26 | Avg Hold | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: Mom V4 Alone (₹2.5L) | 89 | 14 | 34.4d | 12 | 32.6% | +7.19% | 2.42 | 48.5% | 2.04 | 4.62 | **-10.5%** | 82.2% |
| Baseline: ML 22d (Current) | 64 | 0 | 13.0d | 3 | 54.7% | +4.74% | 2.38 | 36.7% | 2.07 | 4.34 | **-8.4%** | 32.2% |
| QG-1: Trend Thrust (5 Slots, +15%/-6%, 15d) | 144 | 28 | 9.1d | 11 | 38.9% | +0.27% | 1.06 | 5.1% | 0.38 | 0.20 | **-25.3%** | 59.9% |
| QG-2: 60d High Breakout + Vol (5 Slots, +18%/-7%, 15d) | 121 | 23 | 10.9d | 12 | 45.5% | +0.51% | 1.15 | 8.2% | 0.59 | 0.45 | **-18.2%** | 60.2% |
| QG-3: Fast 15 DMA Trend Rider (5 Slots, BE @ +8%) | 113 | 21 | 12.0d | 6 | 36.3% | +2.99% | 2.03 | 46.9% | 1.97 | 3.65 | **-12.9%** | 64.3% |
| QG-4: Institutional Thrust Bar (5 Slots, +20%/-7%, 15d) | 113 | 23 | 11.2d | 6 | 41.6% | -0.13% | 0.95 | -1.8% | -0.02 | -0.06 | **-30.2%** | 58.1% |
| QG-5: Top-5 Fast Leaders (+20% Quick Lock, 20 DMA Trail) | 117 | 21 | 11.9d | 9 | 46.2% | +2.85% | 1.91 | 56.0% | 2.43 | 4.48 | **-12.5%** | 66.3% |

## 1B. Holdout — Combined 50/50 Dual-Sleeve (2025-04-27 to 2026-12-03)
| 50/50 Dual-Sleeve (₹5.0L Combined) | Corr | Trades | Win% | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% Baseline: ML 22d (Current) + 50% Mom V4 | 0.27 | 153 | 41.8% | 2.40 | 42.7% | 2.53 | 5.50 | **-7.8%** | 56.5% |
| 50% QG-1: Trend Thrust (5 Slots, +15%/-6%, 15d) + 50% Mom V4 | 0.50 | 233 | 36.5% | 1.49 | 27.9% | 1.57 | 2.50 | **-11.2%** | 72.8% |
| 50% QG-2: 60d High Breakout + Vol (5 Slots, +18%/-7%, 15d) + 50% Mom V4 | 0.34 | 210 | 40.0% | 1.57 | 29.3% | 1.78 | 3.55 | **-8.2%** | 72.1% |
| 50% QG-3: Fast 15 DMA Trend Rider (5 Slots, BE @ +8%) + 50% Mom V4 | 0.65 | 202 | 34.6% | 2.18 | 47.8% | 2.18 | 4.54 | **-10.5%** | 73.2% |
| 50% QG-4: Institutional Thrust Bar (5 Slots, +20%/-7%, 15d) + 50% Mom V4 | 0.27 | 202 | 37.6% | 1.45 | 24.9% | 1.52 | 2.40 | **-10.4%** | 71.3% |
| 50% QG-5: Top-5 Fast Leaders (+20% Quick Lock, 20 DMA Trail) + 50% Mom V4 | 0.62 | 206 | 40.3% | 2.07 | 52.3% | 2.46 | 5.34 | **-9.8%** | 74.0% |

## 2A. 2026 YTD — Standalone Sleeves (2026-01-01 to 2026-12-03)
| Strategy (₹2.5L Standalone) | Trades | H2 '26 | Avg Hold | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: Mom V4 Alone (₹2.5L) | 43 | 14 | 34.4d | 10 | 39.5% | +9.93% | 2.90 | 72.6% | 2.55 | 6.91 | **-10.5%** | 77.4% |
| Baseline: ML 22d (Current) | 24 | 0 | 11.7d | 3 | 62.5% | +6.90% | 3.17 | 33.1% | 1.85 | 5.19 | **-6.4%** | 19.4% |
| QG-1: Trend Thrust (5 Slots, +15%/-6%, 15d) | 66 | 28 | 8.6d | 5 | 40.9% | +1.32% | 1.39 | 23.0% | 1.34 | 2.23 | **-10.3%** | 47.3% |
| QG-2: 60d High Breakout + Vol (5 Slots, +18%/-7%, 15d) | 53 | 23 | 11.2d | 12 | 39.6% | -0.56% | 0.83 | -6.1% | -0.39 | -0.34 | **-18.1%** | 49.1% |
| QG-3: Fast 15 DMA Trend Rider (5 Slots, BE @ +8%) | 48 | 21 | 12.4d | 6 | 35.4% | +5.40% | 2.52 | 70.3% | 2.60 | 6.74 | **-10.4%** | 52.9% |
| QG-4: Institutional Thrust Bar (5 Slots, +20%/-7%, 15d) | 56 | 23 | 10.3d | 9 | 30.4% | -2.17% | 0.43 | -23.0% | -1.73 | -0.79 | **-28.9%** | 46.6% |
| QG-5: Top-5 Fast Leaders (+20% Quick Lock, 20 DMA Trail) | 55 | 21 | 11.0d | 9 | 47.3% | +3.86% | 2.10 | 65.5% | 2.71 | 5.22 | **-12.5%** | 53.3% |

## 2B. 2026 YTD — Combined 50/50 Dual-Sleeve (2026-01-01 to 2026-12-03)
| 50/50 Dual-Sleeve (₹5.0L Combined) | Corr | Trades | Win% | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% Baseline: ML 22d (Current) + 50% Mom V4 | 0.19 | 67 | 47.8% | 3.00 | 52.7% | 2.86 | 7.25 | **-7.3%** | 49.6% |
| 50% QG-1: Trend Thrust (5 Slots, +15%/-6%, 15d) + 50% Mom V4 | 0.50 | 109 | 40.4% | 1.89 | 47.6% | 2.36 | 5.56 | **-8.6%** | 63.3% |
| 50% QG-2: 60d High Breakout + Vol (5 Slots, +18%/-7%, 15d) + 50% Mom V4 | 0.33 | 96 | 39.6% | 1.61 | 32.7% | 1.87 | 4.63 | **-7.0%** | 65.4% |
| 50% QG-3: Fast 15 DMA Trend Rider (5 Slots, BE @ +8%) + 50% Mom V4 | 0.71 | 91 | 37.4% | 2.66 | 71.5% | 2.76 | 7.75 | **-9.2%** | 65.0% |
| 50% QG-4: Institutional Thrust Bar (5 Slots, +20%/-7%, 15d) + 50% Mom V4 | 0.24 | 99 | 34.3% | 1.30 | 23.9% | 1.43 | 2.62 | **-9.1%** | 64.9% |
| 50% QG-5: Top-5 Fast Leaders (+20% Quick Lock, 20 DMA Trail) + 50% Mom V4 | 0.59 | 98 | 43.9% | 2.37 | 69.0% | 2.92 | 7.05 | **-9.8%** | 65.6% |

## 3A. Full 7-Year OOS — Standalone Sleeves (2020-01-01 to 2026-12-03)
_100% Out-of-Sample for `Mom V4` and `QG-1` through `QG-5` (`ML 22d` is in-sample prior to 2025-04-27)._
| Strategy (₹2.5L Standalone) | Trades | Avg Hold | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: Mom V4 Alone (₹2.5L) | 386 | 35.0d | 15 | 33.2% | +8.36% | 1.90 | 40.5% | 1.61 | 1.05 | **-38.5%** | 79.8% |
| Baseline: ML 22d (Current) | 539 | 12.5d | 7 | 54.7% | +5.44% | 2.41 | 92.2% | 2.95 | 5.01 | **-18.4%** | 59.3% |
| QG-1: Trend Thrust (5 Slots, +15%/-6%, 15d) | 786 | 7.7d | 23 | 36.6% | +0.22% | 1.02 | 2.3% | 0.22 | 0.05 | **-48.1%** | 60.7% |
| QG-2: 60d High Breakout + Vol (5 Slots, +18%/-7%, 15d) | 623 | 9.4d | 15 | 40.6% | +0.63% | 1.11 | 9.6% | 0.56 | 0.26 | **-36.3%** | 60.8% |
| QG-3: Fast 15 DMA Trend Rider (5 Slots, BE @ +8%) | 564 | 10.9d | 15 | 32.8% | +1.53% | 1.35 | 23.4% | 1.06 | 0.58 | **-40.5%** | 66.2% |
| QG-4: Institutional Thrust Bar (5 Slots, +20%/-7%, 15d) | 605 | 9.6d | 13 | 38.0% | +0.39% | 1.07 | 5.4% | 0.36 | 0.17 | **-32.7%** | 60.4% |
| QG-5: Top-5 Fast Leaders (+20% Quick Lock, 20 DMA Trail) | 591 | 10.4d | 13 | 37.4% | +1.25% | 1.25 | 20.7% | 0.95 | 0.44 | **-47.0%** | 64.8% |

## 3B. Full 7-Year OOS — Combined 50/50 Dual-Sleeve (2020-01-01 to 2026-12-03)
| 50/50 Dual-Sleeve (₹5.0L Combined) | Corr | Trades | Win% | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% Baseline: ML 22d (Current) + 50% Mom V4 | 0.42 | 925 | 45.7% | 2.34 | 76.4% | 2.93 | 4.75 | **-16.1%** | 63.5% |
| 50% QG-1: Trend Thrust (5 Slots, +15%/-6%, 15d) + 50% Mom V4 | 0.60 | 1172 | 35.5% | 1.49 | 29.0% | 1.32 | 0.77 | **-37.5%** | 75.0% |
| 50% QG-2: 60d High Breakout + Vol (5 Slots, +18%/-7%, 15d) + 50% Mom V4 | 0.48 | 1009 | 37.8% | 1.53 | 30.1% | 1.44 | 0.85 | **-35.2%** | 73.7% |
| 50% QG-3: Fast 15 DMA Trend Rider (5 Slots, BE @ +8%) + 50% Mom V4 | 0.66 | 950 | 33.0% | 1.63 | 33.5% | 1.49 | 0.93 | **-36.2%** | 74.7% |
| 50% QG-4: Institutional Thrust Bar (5 Slots, +20%/-7%, 15d) + 50% Mom V4 | 0.49 | 991 | 36.1% | 1.55 | 29.4% | 1.38 | 0.81 | **-36.5%** | 74.5% |
| 50% QG-5: Top-5 Fast Leaders (+20% Quick Lock, 20 DMA Trail) + 50% Mom V4 | 0.70 | 977 | 35.7% | 1.56 | 32.7% | 1.44 | 0.83 | **-39.3%** | 74.9% |