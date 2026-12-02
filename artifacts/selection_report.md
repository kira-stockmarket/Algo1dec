# Step 2A Feature Selection Report
- **Scope:** RELIANCE
- **Runtime:** 10.8s
- **Initial candidates:** 1459
- **Stage 1 (Quality):** 1441
- **Stage 2 (Redundancy |r|<0.85):** 693
- **Stage 3 (Purged OOS):** 375
- **Stage 4 (Final Selected):** 250
- **Base +20% / -8% hit rate (22d):** 2.81%
- **Untouched Holdout Start:** 2025-04-27

## Purged Walk-Forward Ensemble Metrics
| Fold | PR-AUC | Precision@5% | Median MFE (Top 5%) | Median MAE (Top 5%) |
|---:|---:|---:|---:|---:|
| 1 | 0.0600 | 0.00% | 1.89% | -6.50% |
| 2 | 0.5409 | 71.43% | 34.51% | -3.74% |
| 3 | 0.0067 | 0.00% | 2.26% | -7.68% |
| 4 | 0.0370 | 0.00% | 3.51% | -3.45% |

## Selected Features by Family
| Family | Count |
|---|---:|
| 1. Returns and price transformations | 11 |
| 2. Candle anatomy and price action | 10 |
| 3. Trend and moving-average structure | 10 |
| 4. Momentum and acceleration | 7 |
| 5. Volatility and volatility regimes | 13 |
| 6. Volume and turnover | 6 |
| 7. Price-volume relationships | 9 |
| 8. Breakout, resistance and support | 6 |
| 9. Base formation and consolidation | 24 |
| 10. Gap and opening behaviour | 15 |
| 11. Drawdown and downside risk | 15 |
| 12. Liquidity and tradability | 8 |
| 13. Statistical and distributional features | 12 |
| 14. Autocorrelation and time-series structure | 19 |
| 15. Benchmark-relative strength | 18 |
| 16. Sector-relative strength | 17 |
| 17. Market breadth and regime | 26 |
| 18. Accumulation and distribution proxies | 3 |
| 19. Feature interactions and composites | 13 |
| 20. Regime-conditioned and adaptive features | 8 |