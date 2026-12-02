# Step 4A Dual-Sleeve Backtest: 22d ML Baseline + V3 Momentum Leaders
- **Runtime:** 19.1s | **Capital:** ₹500,000 | **Slippage:** 15 bps/side (~0.54% RT)
- **Sleeve A (ML 22d):** 6 slots, `p_hit >= 0.22`, `EV > 0`, `pred_mae >= -9.5%`, `TO >= ₹5 Cr`, `+20%` target / `-8%` stop / `22d` exit
- **Sleeve B (Momentum V3):** 10 slots, `Nifty > 50 DMA`, `>= 250d` listed, `Close > 50 & 200 DMA`, `within 20% of 52W High`, `TO >= ₹10 Cr`, `-8%` stop / `50 DMA` trail

## 1. True Out-of-Sample Holdout (2025-04-27 to 2026-12-02)
| Allocation | Trades | Win% | Avg Ret | PF | Gap SL | CAGR | Sharpe | Sortino | Calmar | Max DD | DD Trough | Util | Nifty CAGR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1. 100% ML Baseline (22d, 6 Slots, -8% SL) | 64 | 54.7% | 4.76% | 2.36 | 0 | 36.1% | 2.02 | 2.73 | 4.23 | **-8.6%** | 2026-03-30 | 32.5% | 3.5% |
| 2. 70% ML Baseline / 30% Momentum V3 | 157 | 42.7% | 6.10% | 2.51 | 1 | 41.5% | 2.52 | 3.94 | 5.68 | **-7.3%** | 2026-03-30 | 46.7% | 3.5% |
| 3. 50% ML Baseline / 50% Momentum V3 (Dual-Sleeve) | 155 | 42.6% | 6.11% | 2.59 | 1 | 44.5% | 2.58 | 4.10 | 5.55 | **-8.0%** | 2026-03-30 | 56.5% | 3.5% |
| 4. 30% ML Baseline / 70% Momentum V3 | 154 | 44.8% | 6.41% | 2.70 | 0 | 49.7% | 2.52 | 3.96 | 5.57 | **-8.9%** | 2026-03-23 | 67.3% | 3.5% |
| 5. 0% ML / 100% Momentum V3 (10 Slots, -8% SL, 50DMA) | 92 | 37.0% | 7.10% | 2.97 | 1 | 54.9% | 2.24 | 3.43 | 4.64 | **-11.8%** | 2026-03-23 | 82.0% | 3.5% |
| 6. 50/50 Dual-Sleeve + 6% Liquid ETF on Cash | 156 | 42.3% | 6.04% | 2.60 | 1 | 48.0% | 2.75 | 4.38 | 6.63 | **-7.2%** | 2026-03-30 | 56.2% | 3.5% |

## 2. Full 7-Year Window (2020-01-01 to 2026-12-02)
_Note: Sleeve A (ML 22d) is in-sample before 2025-04-27; Sleeve B (Momentum V3) is 100% out-of-sample across all 7 years._
| Allocation | Trades | Win% | Avg Ret | PF | Gap SL | CAGR | Sharpe | Sortino | Calmar | Max DD | DD Trough | Util | Nifty CAGR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 1. 100% ML Baseline (22d, 6 Slots, -8% SL) | 539 | 54.7% | 5.44% | 2.41 | 17 | 92.3% | 2.95 | 3.87 | 5.02 | **-18.4%** | 2020-05-22 | 59.4% | 11.6% |
| 2. 70% ML Baseline / 30% Momentum V3 | 980 | 44.9% | 5.69% | 2.37 | 38 | 83.3% | 2.96 | 3.94 | 5.92 | **-14.1%** | 2020-05-22 | 60.9% | 11.6% |
| 3. 50% ML Baseline / 50% Momentum V3 (Dual-Sleeve) | 979 | 44.9% | 5.72% | 2.33 | 38 | 75.4% | 2.90 | 3.81 | 4.90 | **-15.4%** | 2022-02-24 | 62.3% | 11.6% |
| 4. 30% ML Baseline / 70% Momentum V3 | 981 | 44.9% | 5.69% | 2.25 | 38 | 64.7% | 2.69 | 3.45 | 3.14 | **-20.6%** | 2022-02-24 | 64.4% | 11.6% |
| 5. 0% ML / 100% Momentum V3 (10 Slots, -8% SL, 50DMA) | 444 | 32.0% | 5.84% | 1.64 | 21 | 30.7% | 1.33 | 1.60 | 0.66 | **-46.7%** | 2025-05-08 | 77.1% | 11.6% |
| 6. 50/50 Dual-Sleeve + 6% Liquid ETF on Cash | 979 | 44.9% | 5.73% | 2.34 | 37 | 79.5% | 3.01 | 3.92 | 5.32 | **-14.9%** | 2022-02-24 | 62.2% | 11.6% |

## 3. Year-by-Year MTM Performance — 50/50 Dual-Sleeve
| Year | Start NAV (₹) | End NAV (₹) | Yearly Return | Intra-Year Max DD | Avg Util |
|---:|---:|---:|---:|---:|---:|
| 2020 | ₹500,000 | ₹1,038,024 | +107.6% | -11.1% | 76.2% |
| 2021 | ₹1,067,302 | ₹2,170,616 | +103.4% | -11.7% | 85.4% |
| 2022 | ₹2,184,957 | ₹2,548,233 | +16.6% | -15.4% | 56.9% |
| 2023 | ₹2,545,946 | ₹5,916,579 | +132.4% | -6.5% | 63.8% |
| 2024 | ₹6,000,573 | ₹11,475,557 | +91.2% | -13.1% | 70.3% |
| 2025 | ₹11,482,101 | ₹17,440,908 | +51.9% | -8.4% | 56.5% |
| 2026 | ₹17,451,170 | ₹22,665,571 | +29.9% | -6.6% | 23.0% |

## 4. Open Positions in 50/50 Dual-Sleeve (as of 2026-12-02)
| Sleeve | Entry Date | Symbol | Sector | Days | Entry (₹) | CMP (₹) | Stop (₹) | Unrealized |
|---|---|---|---|---:|---:|---:|---:|---:|
| ML 22d | 2026-11-19 | **VISL** | Metals & Mining | 9 | 24.20 | 23.86 | 22.26 | -1.40% |
| Mom V3 | 2026-07-28 | **LAURUSLABS** | Healthcare | 87 | 1712.27 | 2571.40 | 1575.29 | +50.17% |
| Mom V3 | 2026-11-03 | **CUPID** | Fast Moving Consumer Goods | 20 | 344.90 | 431.15 | 317.31 | +25.01% |
| Mom V3 | 2026-11-03 | **WELSPUNLIV** | Textiles | 20 | 245.00 | 288.75 | 225.40 | +17.86% |
| Mom V3 | 2026-11-03 | **DIVISLAB** | Healthcare | 20 | 9965.00 | 12450.00 | 9167.80 | +24.94% |
| Mom V3 | 2026-11-03 | **ATHERENERG** | Automobile and Auto Components | 20 | 1774.60 | 1950.00 | 1632.63 | +9.88% |
| Mom V3 | 2026-11-03 | **COFORGE** | Information Technology | 20 | 2104.90 | 2063.00 | 1936.51 | -1.99% |
| Mom V3 | 2026-11-03 | **PVRINOX** | Media Entertainment & Publication | 20 | 1520.00 | 1669.90 | 1398.40 | +9.86% |
| Mom V3 | 2026-11-03 | **PTCIL** | Capital Goods | 20 | 24500.00 | 26465.00 | 22540.00 | +8.02% |
| Mom V3 | 2026-11-03 | **SANSERA** | Automobile and Auto Components | 20 | 4167.00 | 5003.20 | 3833.64 | +20.07% |
| Mom V3 | 2026-11-11 | **SHYAMMETL** | Capital Goods | 15 | 1324.70 | 1360.40 | 1218.72 | +2.69% |