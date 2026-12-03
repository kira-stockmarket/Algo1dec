# Step 4A: Short-Term Swing (5–12 Days) Backtest
- **Runtime:** 13.6s | **Universe:** Nifty 500 (`>= 250d` listed, `TO >= ₹10 Cr`, `Nifty > 50 DMA` gate) | **Slippage:** 15 bps/side + full Indian delivery charges
- **Short-Term Strategies Tested (Zero ML Overfitting — 100% Rule-Based OOS across 7 Years):**
  - **ST-1 / ST-2 (`VCP 20d Breakout`):** Tight volatility contraction (`ATR5 <= 1.05x ATR20`) + breakout above 20d high on `>= 1.5x` volume; exits at `+12%/-6%/10d` or `10 DMA trail / max 12d`.
  - **ST-3 (`Confirmed Pullback Bounce`):** Uptrend stock (`>50 & >200 DMA`) with `RSI(5) < 35` dip in last 3d that reclaims prior day's high; exits at `+10%/-5%/8d`.
  - **ST-4 / ST-5 (`Short-Term RS Burst`):** Top-ranked 10d/20d risk-adjusted strength (`+4%` to `+18%` in 10d, `>= 1.2x` volume, near 52W high); exits at `+15%/-6%/10d` or `10 DMA trail / max 12d`.

## 1A. Holdout — Standalone Sleeves (2025-04-27 to 2026-12-03)
| Strategy (₹2.5L Standalone) | Trades | H2 '26 | Avg Hold | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: Mom V4 Alone (₹2.5L) | 89 | 14 | 34.4d | 12 | 32.6% | +7.19% | 2.42 | 48.5% | 2.04 | 4.62 | **-10.5%** | 82.2% |
| Baseline: ML 22d (Current) | 64 | 0 | 13.0d | 3 | 54.7% | +4.74% | 2.38 | 36.7% | 2.07 | 4.34 | **-8.4%** | 32.2% |
| ST-1: VCP 20d Breakout (+12%/-6%, 10d Exit) | 170 | 43 | 7.8d | 5 | 47.6% | +0.07% | 1.02 | -0.0% | 0.06 | -0.00 | **-12.5%** | 48.4% |
| ST-2: VCP 20d Breakout (10 DMA Trail, Max 12d) | 167 | 38 | 8.2d | 8 | 39.5% | -0.02% | 0.98 | 1.8% | 0.20 | 0.14 | **-12.8%** | 50.9% |
| ST-3: Confirmed Pullback Bounce (+10%/-5%, 8d Exit) | 225 | 54 | 6.1d | 10 | 37.3% | -0.64% | 0.75 | -14.7% | -1.14 | -0.45 | **-32.8%** | 48.1% |
| ST-4: Short-Term RS Burst (+15%/-6%, 10d Exit) | 195 | 47 | 8.2d | 8 | 43.6% | -0.07% | 0.96 | -3.0% | -0.16 | -0.16 | **-19.4%** | 57.9% |
| ST-5: Short-Term RS Burst (10 DMA Trail, Max 12d) | 206 | 45 | 7.5d | 9 | 33.5% | -0.46% | 0.80 | -9.7% | -0.64 | -0.42 | **-23.2%** | 56.5% |

## 1B. Holdout — Combined 50/50 Dual-Sleeve (2025-04-27 to 2026-12-03)
| 50/50 Dual-Sleeve (₹5.0L Combined) | Corr | Trades | Win% | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% Baseline: ML 22d (Current) + 50% Mom V4 | 0.27 | 153 | 41.8% | 2.40 | 42.7% | 2.53 | 5.50 | **-7.8%** | 56.5% |
| 50% ST-1: VCP 20d Breakout (+12%/-6%, 10d Exit) + 50% Mom V4 | 0.34 | 259 | 42.5% | 1.54 | 25.6% | 1.65 | 3.84 | **-6.7%** | 67.0% |
| 50% ST-2: VCP 20d Breakout (10 DMA Trail, Max 12d) + 50% Mom V4 | 0.39 | 256 | 37.1% | 1.51 | 26.4% | 1.68 | 3.33 | **-7.9%** | 68.1% |
| 50% ST-3: Confirmed Pullback Bounce (+10%/-5%, 8d Exit) + 50% Mom V4 | 0.31 | 314 | 36.0% | 1.28 | 19.4% | 1.26 | 1.81 | **-10.7%** | 68.2% |
| 50% ST-4: Short-Term RS Burst (+15%/-6%, 10d Exit) + 50% Mom V4 | 0.37 | 284 | 40.1% | 1.47 | 24.3% | 1.54 | 2.96 | **-8.2%** | 71.8% |
| 50% ST-5: Short-Term RS Burst (10 DMA Trail, Max 12d) + 50% Mom V4 | 0.38 | 295 | 33.2% | 1.36 | 21.5% | 1.35 | 2.17 | **-9.9%** | 71.6% |

## 2A. 2026 YTD — Standalone Sleeves (2026-01-01 to 2026-12-03)
| Strategy (₹2.5L Standalone) | Trades | H2 '26 | Avg Hold | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: Mom V4 Alone (₹2.5L) | 43 | 14 | 34.4d | 10 | 39.5% | +9.93% | 2.90 | 72.6% | 2.55 | 6.91 | **-10.5%** | 77.4% |
| Baseline: ML 22d (Current) | 24 | 0 | 11.7d | 3 | 62.5% | +6.90% | 3.17 | 33.1% | 1.85 | 5.19 | **-6.4%** | 19.4% |
| ST-1: VCP 20d Breakout (+12%/-6%, 10d Exit) | 83 | 43 | 7.5d | 5 | 45.8% | -0.20% | 0.91 | -5.3% | -0.38 | -0.57 | **-9.3%** | 40.3% |
| ST-2: VCP 20d Breakout (10 DMA Trail, Max 12d) | 79 | 38 | 8.0d | 6 | 36.7% | -0.36% | 0.85 | -0.8% | 0.00 | -0.08 | **-10.2%** | 42.5% |
| ST-3: Confirmed Pullback Bounce (+10%/-5%, 8d Exit) | 100 | 54 | 5.8d | 10 | 36.0% | -1.08% | 0.64 | -17.3% | -1.48 | -0.77 | **-22.5%** | 36.1% |
| ST-4: Short-Term RS Burst (+15%/-6%, 10d Exit) | 88 | 47 | 7.9d | 8 | 39.8% | -0.48% | 0.79 | -10.4% | -0.77 | -0.71 | **-14.7%** | 44.3% |
| ST-5: Short-Term RS Burst (10 DMA Trail, Max 12d) | 91 | 45 | 7.4d | 10 | 30.8% | -0.63% | 0.75 | -9.3% | -0.64 | -0.58 | **-16.1%** | 43.6% |

## 2B. 2026 YTD — Combined 50/50 Dual-Sleeve (2026-01-01 to 2026-12-03)
| 50/50 Dual-Sleeve (₹5.0L Combined) | Corr | Trades | Win% | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% Baseline: ML 22d (Current) + 50% Mom V4 | 0.19 | 67 | 47.8% | 3.00 | 52.7% | 2.86 | 7.25 | **-7.3%** | 49.6% |
| 50% ST-1: VCP 20d Breakout (+12%/-6%, 10d Exit) + 50% Mom V4 | 0.30 | 126 | 43.6% | 1.64 | 33.1% | 1.96 | 5.40 | **-6.1%** | 61.3% |
| 50% ST-2: VCP 20d Breakout (10 DMA Trail, Max 12d) + 50% Mom V4 | 0.42 | 122 | 37.7% | 1.64 | 35.4% | 2.00 | 5.81 | **-6.1%** | 62.0% |
| 50% ST-3: Confirmed Pullback Bounce (+10%/-5%, 8d Exit) + 50% Mom V4 | 0.27 | 143 | 37.1% | 1.36 | 26.8% | 1.64 | 2.76 | **-9.7%** | 60.1% |
| 50% ST-4: Short-Term RS Burst (+15%/-6%, 10d Exit) + 50% Mom V4 | 0.37 | 131 | 39.7% | 1.53 | 30.4% | 1.77 | 3.58 | **-8.5%** | 63.3% |
| 50% ST-5: Short-Term RS Burst (10 DMA Trail, Max 12d) + 50% Mom V4 | 0.42 | 134 | 33.6% | 1.52 | 31.0% | 1.76 | 3.47 | **-8.9%** | 62.8% |

## 3A. Full 7-Year OOS — Standalone Sleeves (2020-01-01 to 2026-12-03)
_100% Out-of-Sample for `Mom V4` and `ST-1` through `ST-5` (`ML 22d` is in-sample prior to 2025-04-27)._
| Strategy (₹2.5L Standalone) | Trades | Avg Hold | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark: Mom V4 Alone (₹2.5L) | 386 | 35.0d | 15 | 33.2% | +8.36% | 1.90 | 40.5% | 1.61 | 1.05 | **-38.5%** | 79.8% |
| Baseline: ML 22d (Current) | 539 | 12.5d | 7 | 54.7% | +5.44% | 2.41 | 92.2% | 2.95 | 5.01 | **-18.4%** | 59.3% |
| ST-1: VCP 20d Breakout (+12%/-6%, 10d Exit) | 896 | 7.0d | 11 | 43.3% | -0.10% | 0.96 | -3.0% | -0.13 | -0.09 | **-34.3%** | 51.1% |
| ST-2: VCP 20d Breakout (10 DMA Trail, Max 12d) | 804 | 7.8d | 15 | 37.3% | +0.23% | 1.05 | 4.1% | 0.32 | 0.15 | **-27.9%** | 53.1% |
| ST-3: Confirmed Pullback Bounce (+10%/-5%, 8d Exit) | 1060 | 5.7d | 16 | 40.4% | -0.59% | 0.78 | -14.8% | -1.08 | -0.21 | **-70.0%** | 47.1% |
| ST-4: Short-Term RS Burst (+15%/-6%, 10d Exit) | 927 | 7.7d | 14 | 44.3% | +0.03% | 0.99 | -0.8% | 0.03 | -0.02 | **-43.0%** | 59.5% |
| ST-5: Short-Term RS Burst (10 DMA Trail, Max 12d) | 933 | 7.6d | 21 | 36.5% | +0.09% | 1.00 | 0.2% | 0.10 | 0.00 | **-55.4%** | 59.7% |

## 3B. Full 7-Year OOS — Combined 50/50 Dual-Sleeve (2020-01-01 to 2026-12-03)
| 50/50 Dual-Sleeve (₹5.0L Combined) | Corr | Trades | Win% | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% Baseline: ML 22d (Current) + 50% Mom V4 | 0.42 | 925 | 45.7% | 2.34 | 76.4% | 2.93 | 4.75 | **-16.1%** | 63.5% |
| 50% ST-1: VCP 20d Breakout (+12%/-6%, 10d Exit) + 50% Mom V4 | 0.46 | 1282 | 40.2% | 1.59 | 28.3% | 1.36 | 0.78 | **-36.5%** | 73.5% |
| 50% ST-2: VCP 20d Breakout (10 DMA Trail, Max 12d) + 50% Mom V4 | 0.48 | 1190 | 36.0% | 1.58 | 29.2% | 1.42 | 0.81 | **-36.1%** | 72.5% |
| 50% ST-3: Confirmed Pullback Bounce (+10%/-5%, 8d Exit) + 50% Mom V4 | 0.46 | 1446 | 38.5% | 1.61 | 27.5% | 1.29 | 0.72 | **-38.0%** | 74.4% |
| 50% ST-4: Short-Term RS Burst (+15%/-6%, 10d Exit) + 50% Mom V4 | 0.50 | 1313 | 41.0% | 1.55 | 28.6% | 1.38 | 0.76 | **-37.6%** | 74.8% |
| 50% ST-5: Short-Term RS Burst (10 DMA Trail, Max 12d) + 50% Mom V4 | 0.48 | 1319 | 35.6% | 1.54 | 28.7% | 1.39 | 0.76 | **-38.0%** | 74.5% |