# Step 4A Variant 6 Drawdown Stress Test (100% Out-of-Sample Rules)
- **Runtime:** 13.2s | **Capital:** ₹500,000 | **Slippage:** 15 bps/side (~0.54% RT)
- **Entry Gate:** `Nifty > 50 DMA`, `>= 250d` listed, `Close > 50 & 200 DMA`, `within 20% of 52W High`, `6M Ret > 0`, `20d Med TO >= ₹10 Cr`, `Max 2/Sector`
- **Normal Exit:** Initial hard stop (`-10%` or `-8%`) or `Close < 50 DMA` (executed next-day Open). Crash modes tighten or liquidate on Nifty breakdown.

## 1. Full 7-Year Out-of-Sample Stress Test (2020-01-01 to 2026-12-02)
| Variant | Closed | Win% | Avg Ret | PF | Gap SL | CAGR | Sharpe | Sortino | Calmar | Max DD | DD Trough | Util | Nifty CAGR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1. V6 Reference (6 Slots, -10% SL, No Crash Exit) | 239 | 36.0% | 8.41% | 1.91 | 14 | 48.6% | 1.67 | 2.24 | 0.98 | **-49.4%** | 2025-05-20 | 78.4% | 11.6% |
| 2. 10 Slots (-10% SL, No Crash Exit) | 405 | 34.3% | 6.68% | 1.71 | 18 | 35.1% | 1.45 | 1.74 | 0.75 | **-46.5%** | 2025-05-09 | 78.6% | 11.6% |
| 3. 10 Slots + -8% SL (No Crash Exit) | 444 | 32.0% | 5.84% | 1.64 | 21 | 30.7% | 1.33 | 1.60 | 0.66 | **-46.7%** | 2025-05-08 | 77.1% | 11.6% |
| 4. 10 Slots + -8% SL + Nifty<200DMA -> Exit <20DMA | 400 | 34.5% | 5.97% | 1.65 | 13 | 28.9% | 1.38 | 1.54 | 0.80 | **-36.0%** | 2025-05-09 | 64.7% | 11.6% |
| 5. 10 Slots + -8% SL + Nifty<200DMA -> Exit ALL to Cash | 437 | 34.5% | 5.53% | 1.64 | 11 | 29.6% | 1.42 | 1.51 | 0.83 | **-35.8%** | 2025-05-09 | 62.9% | 11.6% |
| 6. 10 Slots + -8% SL + Nifty<50DMA -> Exit <20DMA | 564 | 34.2% | 4.22% | 1.62 | 20 | 32.6% | 1.48 | 1.71 | 0.76 | **-43.1%** | 2025-05-08 | 71.0% | 11.6% |
| 7. 6 Slots + -8% SL + Nifty<50DMA -> Exit <20DMA | 340 | 34.4% | 5.31% | 1.65 | 15 | 42.7% | 1.62 | 2.03 | 0.86 | **-49.7%** | 2025-05-20 | 71.7% | 11.6% |
| 8. 10 Slots + -8% SL + Nifty<50DMA -> Exit <20DMA (+6% Liquid) | 564 | 34.2% | 4.22% | 1.61 | 20 | 34.7% | 1.55 | 1.79 | 0.83 | **-41.7%** | 2025-05-08 | 71.0% | 11.6% |

## 2. Recent Holdout Window (2025-04-27 to 2026-12-02)
| Variant | Closed | Win% | Avg Ret | PF | Gap SL | CAGR | Sharpe | Sortino | Calmar | Max DD | DD Trough | Util | Nifty CAGR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1. V6 Reference (6 Slots, -10% SL, No Crash Exit) | 58 | 32.8% | 7.29% | 2.65 | 1 | 66.7% | 2.05 | 2.97 | 3.85 | **-17.3%** | 2026-07-30 | 82.6% | 3.5% |
| 2. 10 Slots (-10% SL, No Crash Exit) | 88 | 39.8% | 7.14% | 2.63 | 2 | 49.6% | 2.01 | 3.00 | 4.28 | **-11.6%** | 2026-03-23 | 83.5% | 3.5% |
| 3. 10 Slots + -8% SL (No Crash Exit) | 92 | 37.0% | 7.10% | 2.97 | 1 | 54.9% | 2.24 | 3.43 | 4.64 | **-11.8%** | 2026-03-23 | 82.0% | 3.5% |
| 4. 10 Slots + -8% SL + Nifty<200DMA -> Exit <20DMA | 66 | 40.9% | 3.50% | 2.11 | 0 | 21.6% | 1.42 | 1.63 | 2.56 | **-8.5%** | 2026-03-23 | 51.8% | 3.5% |
| 5. 10 Slots + -8% SL + Nifty<200DMA -> Exit ALL to Cash | 79 | 40.5% | 2.47% | 1.79 | 2 | 20.3% | 1.36 | 1.41 | 2.38 | **-8.5%** | 2026-11-06 | 50.5% | 3.5% |
| 6. 10 Slots + -8% SL + Nifty<50DMA -> Exit <20DMA | 139 | 38.9% | 3.34% | 2.08 | 0 | 41.4% | 2.02 | 2.80 | 4.12 | **-10.1%** | 2026-07-30 | 70.7% | 3.5% |
| 7. 6 Slots + -8% SL + Nifty<50DMA -> Exit <20DMA | 79 | 34.2% | 4.64% | 2.15 | 0 | 48.9% | 1.86 | 2.40 | 3.39 | **-14.4%** | 2026-07-30 | 71.1% | 3.5% |
| 8. 10 Slots + -8% SL + Nifty<50DMA -> Exit <20DMA (+6% Liquid) | 140 | 37.1% | 3.12% | 2.02 | 0 | 42.4% | 2.06 | 2.83 | 4.23 | **-10.0%** | 2026-07-30 | 70.6% | 3.5% |

## 3. Year-by-Year MTM Performance — Best 7Y Calmar (1. V6 Reference (6 Slots, -10% SL, No Crash Exit))
| Year | Start NAV (₹) | End NAV (₹) | Yearly Return | Intra-Year Max DD | Avg Util |
|---:|---:|---:|---:|---:|---:|
| 2020 | ₹500,000 | ₹777,420 | +55.5% | -15.8% | 80.2% |
| 2021 | ₹778,372 | ₹2,128,826 | +173.5% | -22.4% | 90.9% |
| 2022 | ₹2,180,207 | ₹2,166,413 | -0.6% | -35.4% | 71.7% |
| 2023 | ₹2,158,278 | ₹4,538,263 | +110.3% | -8.6% | 72.1% |
| 2024 | ₹4,612,778 | ₹4,308,463 | -6.6% | -31.6% | 82.0% |
| 2025 | ₹4,351,426 | ₹4,779,700 | +9.8% | -29.1% | 74.8% |
| 2026 | ₹4,818,505 | ₹7,358,636 | +52.7% | -17.1% | 76.7% |

## 4. Currently Open Leaders in 1. V6 Reference (6 Slots, -10% SL, No Crash Exit) (as of 2026-12-02)
| Entry Date | Symbol | Sector | Days | Entry (₹) | CMP (₹) | Stop (₹) | Unrealized |
|---|---|---|---:|---:|---:|---:|---:|
| 2026-07-29 | **LAURUSLABS** | Healthcare | 86 | 1761.25 | 2571.40 | 1585.12 | +46.00% |
| 2026-11-03 | **CUPID** | Fast Moving Consumer Goods | 20 | 344.90 | 431.15 | 310.41 | +25.01% |
| 2026-11-03 | **WELSPUNLIV** | Textiles | 20 | 245.00 | 288.75 | 220.50 | +17.86% |
| 2026-11-03 | **DIVISLAB** | Healthcare | 20 | 9965.00 | 12450.00 | 8968.50 | +24.94% |
| 2026-11-03 | **ATHERENERG** | Automobile and Auto Components | 20 | 1774.60 | 1950.00 | 1597.14 | +9.88% |
| 2026-11-03 | **COFORGE** | Information Technology | 20 | 2104.90 | 2063.00 | 1894.41 | -1.99% |