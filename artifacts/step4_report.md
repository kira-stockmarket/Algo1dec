# Step 4A: ML 22d Upgrade A/B Backtest
- **Runtime:** 26.6s | **Sleeve Capital:** ₹500,000 (6 Slots, +20% Tgt / -8% SL / 22d Exit) | **Slippage:** 15 bps/side
- **Upgrades Tested:** `Nifty > 50 DMA` gate, `Max 2 entries/day` stagger, `>= 250d` listed + `TO >= ₹10 Cr` (+ optional `Close > 50 DMA`) quality floor, and `p_hit` thresholds (`0.22 / 0.20 / 0.18`).
- **Key Columns:** `H2 '26` = trades entered from July 1, 2026 onward (checks the 5-month dry spell); `Max Streak` = longest consecutive losing streak.

## 1. True Out-of-Sample Holdout (2025-04-27 to 2026-12-02)
| Variant | Trades | H2 '26 | Losses | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Current ML 22d Baseline (p>=0.22, TO>=5Cr) | 64 | 0 | 29 | 3 | 54.7% | +4.76% | 2.36 | 36.1% | 2.02 | 4.23 | **-8.6%** | 32.5% |
| 2. + Nifty > 50 DMA Gate | 41 | 0 | 20 | 3 | 51.2% | +4.55% | 2.27 | 20.8% | 1.95 | 2.15 | **-9.7%** | 22.7% |
| 3. + Max 2 Entries/Day Stagger | 61 | 0 | 29 | 4 | 52.5% | +4.31% | 2.17 | 29.6% | 1.72 | 2.89 | **-10.2%** | 30.7% |
| 4. + Quality Floor (>=250d, TO>=10Cr, C>50D) | 52 | 0 | 23 | 3 | 55.8% | +4.48% | 2.21 | 25.7% | 1.79 | 2.65 | **-9.7%** | 23.4% |
| 5. Gate + Stagger + Quality (p>=0.22) | 29 | 0 | 18 | 5 | 37.9% | +0.09% | 1.02 | 0.2% | 0.07 | 0.02 | **-11.3%** | 14.6% |
| 6. Gate + Stagger + Quality (p>=0.20) | 51 | 0 | 27 | 5 | 47.1% | +2.77% | 1.69 | 15.7% | 1.35 | 1.36 | **-11.5%** | 26.9% |
| 7. Gate + Stagger + Quality (p>=0.18) | 84 | 2 | 49 | 7 | 41.7% | +1.24% | 1.25 | 12.4% | 0.86 | 0.98 | **-12.7%** | 42.4% |
| 8. Gate + Stagger + Age>=250d, TO>=10Cr (p>=0.20, no C>50D) | 61 | 1 | 31 | 7 | 49.2% | +3.43% | 1.83 | 23.6% | 1.66 | 1.96 | **-12.1%** | 30.7% |
| 9. Gate + Stagger + Age>=250d, TO>=10Cr (p>=0.18, no C>50D) | 89 | 4 | 55 | 7 | 38.2% | +1.02% | 1.17 | 9.6% | 0.65 | 0.54 | **-17.6%** | 45.6% |

## 2. 2026 YTD Audit (2026-01-01 to 2026-12-02)
| Variant | Trades | H2 '26 | Losses | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Current ML 22d Baseline (p>=0.22, TO>=5Cr) | 24 | 0 | 9 | 3 | 62.5% | +6.92% | 3.17 | 32.6% | 1.82 | 5.11 | **-6.4%** | 19.5% |
| 2. + Nifty > 50 DMA Gate | 10 | 0 | 4 | 1 | 60.0% | +7.22% | 3.61 | 13.5% | 1.89 | 6.06 | **-2.2%** | 8.0% |
| 3. + Max 2 Entries/Day Stagger | 24 | 0 | 9 | 3 | 62.5% | +7.09% | 3.18 | 33.4% | 1.86 | 5.00 | **-6.7%** | 18.9% |
| 4. + Quality Floor (>=250d, TO>=10Cr, C>50D) | 19 | 0 | 7 | 3 | 63.2% | +7.26% | 3.17 | 26.8% | 1.94 | 5.13 | **-5.2%** | 11.9% |
| 5. Gate + Stagger + Quality (p>=0.22) | 3 | 0 | 2 | 2 | 33.3% | +0.78% | 1.11 | 0.4% | 0.18 | 0.13 | **-2.8%** | 0.8% |
| 6. Gate + Stagger + Quality (p>=0.20) | 12 | 0 | 6 | 3 | 50.0% | +3.09% | 1.78 | 7.0% | 1.03 | 2.57 | **-2.7%** | 10.4% |
| 7. Gate + Stagger + Quality (p>=0.18) | 28 | 2 | 17 | 4 | 39.3% | +0.80% | 1.18 | 6.5% | 0.59 | 0.88 | **-7.4%** | 24.2% |
| 8. Gate + Stagger + Age>=250d, TO>=10Cr (p>=0.20, no C>50D) | 17 | 1 | 9 | 3 | 47.1% | +3.73% | 1.78 | 11.6% | 1.23 | 2.78 | **-4.2%** | 10.1% |
| 9. Gate + Stagger + Age>=250d, TO>=10Cr (p>=0.18, no C>50D) | 34 | 4 | 22 | 6 | 35.3% | +0.67% | 1.09 | 4.6% | 0.41 | 0.50 | **-9.1%** | 25.8% |

## 3. Full 7-Year Window (2020-01-01 to 2026-12-02)
_Note: ML 22d is in-sample before 2025-04-27; use Section 1 (Holdout) as the primary decision table._
| Variant | Trades | Losses | Max Streak | Win% | Avg Ret | PF | CAGR | Sharpe | Calmar | Max DD | Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Current ML 22d Baseline (p>=0.22, TO>=5Cr) | 539 | 244 | 7 | 54.7% | +5.44% | 2.41 | 92.3% | 2.95 | 5.02 | **-18.4%** | 59.4% |
| 2. + Nifty > 50 DMA Gate | 442 | 211 | 9 | 52.3% | +4.90% | 2.13 | 60.9% | 2.49 | 3.67 | **-16.6%** | 48.4% |
| 3. + Max 2 Entries/Day Stagger | 526 | 237 | 7 | 54.9% | +5.51% | 2.36 | 91.1% | 2.93 | 5.36 | **-17.0%** | 57.9% |
| 4. + Quality Floor (>=250d, TO>=10Cr, C>50D) | 501 | 236 | 11 | 52.9% | +4.76% | 2.24 | 69.5% | 2.62 | 3.84 | **-18.1%** | 51.8% |
| 5. Gate + Stagger + Quality (p>=0.22) | 404 | 193 | 7 | 52.2% | +4.79% | 1.99 | 53.7% | 2.40 | 3.12 | **-17.2%** | 42.3% |
| 6. Gate + Stagger + Quality (p>=0.20) | 468 | 223 | 9 | 52.3% | +4.56% | 1.96 | 60.8% | 2.44 | 4.29 | **-14.2%** | 50.5% |
| 7. Gate + Stagger + Quality (p>=0.18) | 515 | 252 | 11 | 51.1% | +4.17% | 1.71 | 61.4% | 2.34 | 3.51 | **-17.5%** | 55.8% |
| 8. Gate + Stagger + Age>=250d, TO>=10Cr (p>=0.20, no C>50D) | 481 | 227 | 12 | 52.8% | +5.03% | 2.04 | 71.0% | 2.61 | 3.81 | **-18.6%** | 51.7% |
| 9. Gate + Stagger + Age>=250d, TO>=10Cr (p>=0.18, no C>50D) | 523 | 263 | 12 | 49.7% | +4.32% | 1.65 | 64.9% | 2.37 | 3.27 | **-19.9%** | 56.7% |