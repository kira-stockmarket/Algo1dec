# Step 4A Final Anti-Churn A/B Test (50/50 Dual-Sleeve)
- **Runtime:** 10.2s | **Capital:** ₹500,000 (₹2.5L ML 22d + ₹2.5L Mom V3) | **Slippage:** 15 bps/side
- **Filters Tested on Sleeve B (Mom V3):**
  - **15d Loss Cooldown:** Skip re-entering any symbol for 15 trading sessions after a losing exit.
  - **50 DMA Extension Band (`1.03x–1.22x`):** Avoid buying stocks hugging the 50 DMA (`<3%` above) or parabolic spikes (`>22%` above).
  - **2-Day / -2% 50 DMA Exit:** Exit only after 2 consecutive closes `< 50 DMA` OR a single close `<= -2%` below 50 DMA (hard `-8%` stop unchanged).

## 1. True Out-of-Sample Holdout — Combined 50/50 Dual-Sleeve (2025-04-27 to 2026-12-02)
| Variant | Trades | Losses | Win% | Avg Win | Avg Loss | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Current Baseline (No Filters) | 155 | 89 | 42.6% | +23.41% | -6.72% | 2.59 | 44.5% | 2.58 | 5.55 | **-8.0%** | 56.5% |
| 2. + 15d Loss Cooldown | 164 | 94 | 42.7% | +22.70% | -6.83% | 2.35 | 42.9% | 2.50 | 5.10 | **-8.4%** | 56.4% |
| 3. + 50DMA Band (1.03x–1.22x) | 155 | 87 | 43.9% | +17.65% | -6.68% | 2.10 | 31.6% | 2.25 | 4.22 | **-7.5%** | 54.4% |
| 4. + 2-Day / -2% 50DMA Exit | 153 | 89 | 41.8% | +24.46% | -6.99% | 2.40 | 42.4% | 2.51 | 5.46 | **-7.8%** | 56.5% |
| 5. Cooldown + 50DMA Band | 156 | 86 | 44.9% | +17.37% | -6.85% | 2.09 | 31.4% | 2.24 | 4.13 | **-7.6%** | 54.4% |
| 6. Cooldown + 2-Day 50DMA Exit | 155 | 92 | 40.6% | +24.39% | -7.01% | 2.27 | 40.9% | 2.45 | 4.88 | **-8.4%** | 56.0% |
| 7. 50DMA Band + 2-Day 50DMA Exit | 151 | 88 | 41.7% | +19.13% | -7.03% | 2.04 | 31.1% | 2.16 | 3.99 | **-7.8%** | 55.0% |
| 8. All 3 Combined | 143 | 79 | 44.8% | +19.66% | -6.94% | 2.28 | 34.6% | 2.34 | 4.31 | **-8.0%** | 55.6% |

## 2. Full 7-Year 100% Out-of-Sample — Mom V3 Sleeve Alone (2020-01-01 to 2026-12-02)
_Primary anti-overfitting check: a filter should improve or hold 7-year OOS Calmar/Sharpe, not just 2026._
| Variant | Trades | Losses | Win% | Avg Win | Avg Loss | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Current Baseline (No Filters) | 440 | 295 | 33.0% | +33.34% | -7.33% | 1.69 | 31.5% | 1.36 | 0.68 | **-46.5%** | 77.1% |
| 2. + 15d Loss Cooldown | 428 | 283 | 33.9% | +30.25% | -7.25% | 1.62 | 28.6% | 1.26 | 0.67 | **-42.7%** | 77.3% |
| 3. + 50DMA Band (1.03x–1.22x) | 415 | 276 | 33.5% | +30.83% | -6.88% | 1.65 | 28.5% | 1.36 | 0.77 | **-36.9%** | 76.1% |
| 4. + 2-Day / -2% 50DMA Exit | 386 | 258 | 33.2% | +40.19% | -7.44% | 1.90 | 40.4% | 1.61 | 1.05 | **-38.5%** | 79.8% |
| 5. Cooldown + 50DMA Band | 408 | 265 | 35.0% | +28.26% | -6.71% | 1.69 | 27.9% | 1.33 | 0.84 | **-33.3%** | 76.2% |
| 6. Cooldown + 2-Day 50DMA Exit | 370 | 239 | 35.4% | +37.05% | -7.42% | 1.97 | 38.7% | 1.59 | 1.09 | **-35.6%** | 79.3% |
| 7. 50DMA Band + 2-Day 50DMA Exit | 370 | 246 | 33.5% | +36.58% | -7.01% | 1.77 | 32.3% | 1.51 | 0.98 | **-33.0%** | 77.5% |
| 8. All 3 Combined | 361 | 231 | 36.0% | +35.01% | -7.28% | 1.90 | 32.7% | 1.52 | 0.96 | **-34.2%** | 78.1% |

## 3. 2026 YTD Audit — Mom V3 Sleeve Alone (2026-01-01 to 2026-12-02)
| Variant | Trades | Losses | Win% | Avg Win | Avg Loss | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Current Baseline (No Filters) | 45 | 29 | 35.6% | +37.67% | -6.49% | 3.10 | 69.3% | 2.49 | 6.91 | **-10.0%** | 74.4% |
| 2. + 15d Loss Cooldown | 49 | 33 | 32.6% | +37.89% | -7.16% | 2.58 | 67.8% | 2.43 | 6.51 | **-10.4%** | 75.7% |
| 3. + 50DMA Band (1.03x–1.22x) | 49 | 34 | 30.6% | +23.40% | -6.82% | 1.38 | 25.2% | 1.38 | 2.03 | **-12.4%** | 73.1% |
| 4. + 2-Day / -2% 50DMA Exit | 43 | 26 | 39.5% | +36.64% | -7.54% | 2.90 | 72.2% | 2.53 | 6.87 | **-10.5%** | 77.3% |
| 5. Cooldown + 50DMA Band | 48 | 31 | 35.4% | +21.57% | -6.98% | 1.51 | 28.8% | 1.56 | 2.57 | **-11.2%** | 74.1% |
| 6. Cooldown + 2-Day 50DMA Exit | 45 | 29 | 35.6% | +38.52% | -8.10% | 2.38 | 66.4% | 2.37 | 6.42 | **-10.3%** | 77.7% |
| 7. 50DMA Band + 2-Day 50DMA Exit | 46 | 32 | 30.4% | +26.59% | -7.93% | 1.37 | 27.3% | 1.43 | 2.53 | **-10.8%** | 76.2% |
| 8. All 3 Combined | 43 | 28 | 34.9% | +23.86% | -7.73% | 1.53 | 28.8% | 1.57 | 2.69 | **-10.7%** | 75.5% |