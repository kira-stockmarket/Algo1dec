# Step 2A Feature Selection Report
- **Scope:** All 100 stocks
- **Runtime:** 227.7s
- **Initial candidates:** 1459
- **Stage 1 (Quality):** 1441
- **Stage 2 (Redundancy |r|<0.85):** 683
- **Stage 3 (Purged OOS):** 375
- **Stage 4 (Final Selected):** 250
- **Base +20% / -8% hit rate (22d):** 7.84%
- **Untouched Holdout Start:** 2025-04-27

## Purged Walk-Forward Ensemble Metrics
| Fold | PR-AUC | Precision@5% | Median MFE (Top 5%) | Median MAE (Top 5%) |
|---:|---:|---:|---:|---:|
| 1 | 0.1536 | 17.00% | 9.67% | -5.42% |
| 2 | 0.2498 | 36.61% | 18.93% | -7.55% |
| 3 | 0.2463 | 31.56% | 14.97% | -6.23% |
| 4 | 0.1774 | 24.64% | 11.43% | -7.72% |

## Selected Features by Family
| Family | Count |
|---|---:|
| 1. Returns and price transformations | 6 |
| 2. Candle anatomy and price action | 9 |
| 3. Trend and moving-average structure | 13 |
| 4. Momentum and acceleration | 6 |
| 5. Volatility and volatility regimes | 12 |
| 6. Volume and turnover | 6 |
| 7. Price-volume relationships | 7 |
| 8. Breakout, resistance and support | 6 |
| 9. Base formation and consolidation | 15 |
| 10. Gap and opening behaviour | 12 |
| 11. Drawdown and downside risk | 21 |
| 12. Liquidity and tradability | 17 |
| 13. Statistical and distributional features | 23 |
| 14. Autocorrelation and time-series structure | 15 |
| 15. Benchmark-relative strength | 23 |
| 16. Sector-relative strength | 19 |
| 17. Market breadth and regime | 9 |
| 18. Accumulation and distribution proxies | 4 |
| 19. Feature interactions and composites | 4 |
| 20. Regime-conditioned and adaptive features | 23 |