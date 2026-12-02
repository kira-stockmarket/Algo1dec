# Step 4A Quality Leader & Uptrend Gate MTM Report (Option 1 Test)
- **Runtime:** 11.2s | **Capital:** ₹500,000 | **Slippage:** 15 bps/side (~0.54% RT)
- **Quality Leader Rule:** `>= 250 trading days` (no fresh IPOs) & `Close > 50 DMA` & `Close > 200 DMA` & `within 20% of 52W High`
- **Market Uptrend Rule:** `Nifty 50 Close > Nifty 50 DMA`

## 1. True Out-of-Sample Holdout (2025-04-27 to 2026-12-02)
| Variant | Trades | Sep-Nov '26 | Win% | Avg Ret | PF | Gap Stops | CAGR | Sharpe | Calmar | Max DD | Util | Nifty CAGR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Current Baseline (p>=0.22, No Leader Filter) | 64 | 0 | 54.7% | 4.76% | 2.36 | 0 | 36.1% | 2.02 | 4.23 | -8.6% | 32.5% | 3.5% |
| 2. Leader Filter Only (p>=0.22) | 49 | 0 | 53.1% | 4.46% | 2.08 | 0 | 23.6% | 1.73 | 2.17 | -10.9% | 20.6% | 3.5% |
| 3. Leader + Nifty>50DMA (p>=0.18 in Uptrend) | 102 | 0 | 45.1% | 2.34% | 1.45 | 7 | 26.4% | 1.43 | 1.83 | -14.5% | 45.1% | 3.5% |
| 4. Leader + Nifty>50DMA (p>=0.16 in Uptrend) | 123 | 2 | 37.4% | 0.87% | 1.12 | 8 | 12.5% | 0.72 | 0.54 | -23.3% | 56.6% | 3.5% |
| 5. Leader + Nifty>50DMA (p>=0.16, MAE>=-11.0%) | 158 | 5 | 41.1% | 1.42% | 1.24 | 8 | 25.2% | 1.12 | 1.14 | -22.2% | 72.1% | 3.5% |
| 6. Leader + Nifty>50DMA (p>=0.16 + 6% Liquid ETF) | 123 | 2 | 37.4% | 0.87% | 1.12 | 8 | 14.9% | 0.83 | 0.66 | -22.6% | 56.7% | 3.5% |

## 2. Full Signal Window Reference (2020-01-01 to 2026-12-02) — Note: Pre-Holdout is In-Sample
| Variant | Trades | Sep-Nov '26 | Win% | Avg Ret | PF | Gap Stops | CAGR | Sharpe | Calmar | Max DD | Util | Nifty CAGR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Current Baseline (p>=0.22, No Leader Filter) | 539 | 0 | 54.7% | 5.44% | 2.41 | 17 | 92.3% | 2.95 | 5.02 | -18.4% | 59.4% | 11.6% |
| 2. Leader Filter Only (p>=0.22) | 485 | 0 | 54.9% | 5.41% | 2.36 | 20 | 80.6% | 3.01 | 6.59 | -12.2% | 51.7% | 11.6% |
| 3. Leader + Nifty>50DMA (p>=0.18 in Uptrend) | 579 | 0 | 53.4% | 4.92% | 1.86 | 25 | 89.4% | 2.95 | 5.96 | -15.0% | 63.2% | 11.6% |
| 4. Leader + Nifty>50DMA (p>=0.16 in Uptrend) | 606 | 2 | 51.2% | 4.45% | 1.61 | 28 | 83.0% | 2.75 | 3.53 | -23.5% | 66.6% | 11.6% |
| 5. Leader + Nifty>50DMA (p>=0.16, MAE>=-11.0%) | 757 | 5 | 47.0% | 3.45% | 1.48 | 58 | 77.8% | 2.42 | 3.14 | -24.8% | 73.3% | 11.6% |
| 6. Leader + Nifty>50DMA (p>=0.16 + 6% Liquid ETF) | 606 | 2 | 51.2% | 4.45% | 1.60 | 28 | 86.5% | 2.84 | 3.85 | -22.5% | 66.6% | 11.6% |

## 3. Sample Quality Leader Trades (Variant 4: Jul–Dec 2026)
| Entry Date | Exit Date | Symbol | Sector | Days | Entry (₹) | Exit (₹) | Reason | `p_hit` | Net Ret | Net P&L (₹) |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| 2026-07-07 | 2026-07-10 | **ABDL** | Fast Moving Consumer Goods | 4 | 708.70 | 652.00 | stop | 17.7% | -8.50% | ₹-8,693 |
| 2026-07-14 | 2026-07-17 | **WELSPUNLIV** | Textiles | 4 | 174.14 | 160.21 | stop | 16.7% | -8.50% | ₹-8,589 |
| 2026-07-17 | 2026-07-22 | **ACMESOLAR** | Power | 4 | 397.00 | 365.24 | stop | 16.5% | -8.50% | ₹-8,523 |
| 2026-07-07 | 2026-07-24 | **NIACL** | Financial Services | 14 | 186.17 | 171.27 | stop | 17.7% | -8.50% | ₹-8,722 |
| 2026-07-15 | 2026-08-12 | **GODREJIND** | Diversified | 21 | 1334.80 | 1228.02 | stop | 17.2% | -8.50% | ₹-8,074 |
| 2026-08-14 | 2026-08-18 | **CPPLUS** | Capital Goods | 3 | 3575.00 | 3260.10 | stop_gap | 18.4% | -9.30% | ₹-8,669 |
| 2026-08-14 | 2026-08-28 | **GABRIEL** | Automobile and Auto Components | 11 | 1437.80 | 1322.77 | stop | 17.3% | -8.50% | ₹-7,962 |
| 2026-08-12 | 2026-09-01 | **AEGISLOG** | Oil Gas & Consumable Fuels | 15 | 1297.10 | 1193.33 | stop | 17.8% | -8.50% | ₹-8,067 |
| 2026-08-07 | 2026-09-07 | **INOXINDIA** | Capital Goods | 22 | 1947.90 | 2231.40 | time | 18.2% | +13.94% | ₹13,341 |
| 2026-11-13 | 2026-11-16 | **CPPLUS** | Capital Goods | 2 | 4248.00 | 3908.16 | stop | 17.1% | -8.50% | ₹-7,962 |
| 2026-11-25 | 2026-12-02 | **CUPID** | Fast Moving Consumer Goods | 6 | 362.00 | 434.40 | target | 16.1% | +19.36% | ₹17,775 |