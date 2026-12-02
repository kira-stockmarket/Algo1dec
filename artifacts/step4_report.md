# Step 4A Master Comparison: ML 22d vs 55d Stretch vs Pure Momentum Leaders
- **Runtime:** 16.8s | **Capital:** ₹500,000 | **Slippage:** 15 bps/side (~0.54% RT)
- **Quality Leader Filter:** `>= 250 trading days` (no fresh IPOs), `Close > 50 & 200 DMA`, `within 20% of 52W High`, `6M Return > 0`
- **Momentum Ranking:** `(0.5 * 6M_Ret + 0.5 * 3M_Ret) / (6M_Ann_Vol + 0.05)` | **50 DMA Exit:** Triggered on `Close < 50 DMA`, executed realistically at next-day Open.

## 1. True Out-of-Sample Holdout (2025-04-27 to 2026-12-02)
| Variant | Closed | Open | Sep-Nov '26 | Win% | Avg Ret | PF | Gap SL | CAGR | Sharpe | Calmar | Max DD | Util | Nifty CAGR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. ML Baseline (22d, +20%/-8%, p>=0.22) | 64 | 1 | 1 | 54.7% | 4.76% | 2.36 | 0 | 36.1% | 2.02 | 4.23 | -8.6% | 32.5% | 3.5% |
| 2. ML 55d Stretch (55d, +20%/-10%, Leader, p>=0.18) | 84 | 2 | 6 | 47.6% | 3.21% | 1.56 | 4 | 30.6% | 1.41 | 2.26 | -13.6% | 65.2% | 3.5% |
| 3. ML 55d Stretch + Nifty>50DMA (p>=0.16 in Uptrend) | 90 | 5 | 6 | 38.9% | 0.50% | 1.05 | 7 | 5.4% | 0.38 | 0.19 | -29.2% | 65.3% | 3.5% |
| 4. Momentum Leaders (55d, +20%/-10%, TO>=10Cr) | 133 | 6 | 22 | 39.9% | 0.54% | 1.07 | 12 | 12.1% | 0.56 | 0.42 | -29.0% | 91.3% | 3.5% |
| 5. Momentum Leaders (50 DMA Trail, -10% SL, Uncapped) | 80 | 6 | 13 | 25.0% | 5.05% | 1.57 | 1 | 58.4% | 1.70 | 2.49 | -23.4% | 94.9% | 3.5% |
| 6. Momentum Leaders + Nifty>50DMA (50 DMA Trail) | 58 | 6 | 5 | 32.8% | 7.29% | 2.65 | 1 | 66.7% | 2.05 | 3.85 | -17.3% | 82.6% | 3.5% |
| 7. Momentum Leaders + Nifty>50DMA (50 DMA + 6% Liquid) | 58 | 6 | 5 | 32.8% | 7.29% | 2.67 | 1 | 68.6% | 2.09 | 3.97 | -17.3% | 82.6% | 3.5% |

## 2. Full 7-Year Window (2020-01-01 to 2026-12-02)
_Note: Variants 1–3 (ML) are in-sample before 2025-04-27. **Variants 4–7 (Pure Momentum Leaders) are 100% Out-of-Sample across all 7 years.**_
| Variant | Closed | Open | Sep-Nov '26 | Win% | Avg Ret | PF | Gap SL | CAGR | Sharpe | Calmar | Max DD | Util | Nifty CAGR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. ML Baseline (22d, +20%/-8%, p>=0.22) | 539 | 1 | 1 | 54.7% | 5.44% | 2.41 | 17 | 92.3% | 2.95 | 5.02 | -18.4% | 59.4% | 11.6% |
| 2. ML 55d Stretch (55d, +20%/-10%, Leader, p>=0.18) | 465 | 2 | 6 | 55.3% | 5.84% | 1.81 | 25 | 82.5% | 2.59 | 4.00 | -20.6% | 74.8% | 11.6% |
| 3. ML 55d Stretch + Nifty>50DMA (p>=0.16 in Uptrend) | 442 | 5 | 6 | 53.4% | 5.28% | 1.58 | 27 | 67.4% | 2.36 | 2.23 | -30.3% | 69.5% | 11.6% |
| 4. Momentum Leaders (55d, +20%/-10%, TO>=10Cr) | 634 | 6 | 22 | 42.3% | 1.52% | 1.17 | 70 | 21.5% | 0.85 | 0.43 | -49.6% | 91.1% | 11.6% |
| 5. Momentum Leaders (50 DMA Trail, -10% SL, Uncapped) | 362 | 6 | 13 | 33.4% | 5.71% | 1.48 | 16 | 41.1% | 1.32 | 0.82 | -50.1% | 95.0% | 11.6% |
| 6. Momentum Leaders + Nifty>50DMA (50 DMA Trail) | 239 | 6 | 5 | 36.0% | 8.41% | 1.91 | 14 | 48.6% | 1.67 | 0.98 | -49.4% | 78.4% | 11.6% |
| 7. Momentum Leaders + Nifty>50DMA (50 DMA + 6% Liquid) | 239 | 6 | 5 | 36.0% | 8.41% | 1.90 | 14 | 50.4% | 1.72 | 1.05 | -48.3% | 78.4% | 11.6% |

## 3. Sample Institutional Leader Trades (Variant 6: Jul–Dec 2026)
### Closed Trades (Entered Jul–Dec 2026)
| Entry Date | Exit Date | Symbol | Sector | Days | Entry (₹) | Exit (₹) | Reason | Net Ret | Net P&L (₹) |
|---|---|---|---|---:|---:|---:|---|---:|---:|
| 2026-07-07 | 2026-07-08 | **AEGISLOG** | Oil Gas & Consumable Fuels | 2 | 1396.66 | 1256.99 | stop | -10.48% | ₹-16,877 |
| 2026-07-15 | 2026-07-24 | **SYRMA** | Capital Goods | 8 | 1419.55 | 1277.59 | stop | -10.48% | ₹-16,110 |
| 2026-07-09 | 2026-07-28 | **CEMPRO** | Construction | 14 | 1500.00 | 1328.10 | stop_gap | -11.93% | ₹-18,126 |
| 2026-07-28 | 2026-07-29 | **STLTECH** | Telecommunication | 2 | 538.00 | 511.00 | sma50_exit | -5.53% | ₹-7,958 |
| 2026-07-29 | 2026-08-06 | **CEMPRO** | Construction | 7 | 1352.00 | 1290.00 | sma50_exit | -5.10% | ₹-7,252 |
| 2026-07-30 | 2026-09-01 | **AEGISLOG** | Oil Gas & Consumable Fuels | 24 | 1289.20 | 1265.10 | sma50_exit | -2.39% | ₹-3,402 |
| 2026-08-12 | 2026-09-17 | **HFCL** | Telecommunication | 26 | 215.20 | 208.71 | sma50_exit | -3.54% | ₹-5,224 |
| 2026-07-14 | 2026-09-22 | **CUPID** | Fast Moving Consumer Goods | 50 | 207.90 | 251.00 | sma50_exit | +20.09% | ₹22,737 |
| 2026-07-03 | 2026-10-23 | **WELCORP** | Capital Goods | 78 | 1498.80 | 2408.00 | sma50_exit | +59.81% | ₹61,119 |
| 2026-08-07 | 2026-10-23 | **STLTECH** | Telecommunication | 53 | 629.70 | 770.00 | sma50_exit | +21.63% | ₹32,233 |

### Currently Open Positions (as of 2026-12-02)
| Entry Date | Symbol | Sector | Days | Entry (₹) | CMP (₹) | Stop (₹) | Unrealized |
|---|---|---|---:|---:|---:|---:|---:|
| 2026-07-29 | **LAURUSLABS** | Healthcare | 86 | 1761.25 | 2571.40 | 1585.12 | +46.00% |
| 2026-11-03 | **CUPID** | Fast Moving Consumer Goods | 20 | 344.90 | 431.15 | 310.41 | +25.01% |
| 2026-11-03 | **WELSPUNLIV** | Textiles | 20 | 245.00 | 288.75 | 220.50 | +17.86% |
| 2026-11-03 | **DIVISLAB** | Healthcare | 20 | 9965.00 | 12450.00 | 8968.50 | +24.94% |
| 2026-11-03 | **ATHERENERG** | Automobile and Auto Components | 20 | 1774.60 | 1950.00 | 1597.14 | +9.88% |
| 2026-11-03 | **COFORGE** | Information Technology | 20 | 2104.90 | 2063.00 | 1894.41 | -1.99% |