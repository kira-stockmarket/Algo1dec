"""
Step 4Q — ML 22d 2026 Signal Drought Diagnostic

Inspects `data/signals/daily_signals.parquet` directly (2021–2026) to pinpoint
EXACTLY why ML 22d stopped finding trades in H2 2026 (only 1 trade from Jul–Dec 2026):
  1. Checks row counts & unique symbols per month (missing data / pipeline staleness?).
  2. Checks each of the 4 ML 22d entry gates independently and sequentially:
       - Gate A: p_hit >= 0.22
       - Gate B: ev_score > 0.0
       - Gate C: pred_mae >= -0.095
       - Gate D: med_to_20_cr >= 5.0 Cr
  3. Tracks monthly distribution (median, 95th percentile, max) of `p_hit`, `ev_score`,
     `pred_mae`, and `med_to_20_cr` to detect model probability drift / calibration decay.
  4. Tests what happens if `p_hit` threshold is relaxed slightly (0.20, 0.18)
     to see if signals are sitting just below 0.22 or completely dead.

Outputs (in artifacts/):
  - step4q_ml22_monthly_funnel.csv
  - step4q_ml22_yearly_funnel.csv
  - step4q_ml22_2026_top_near_misses.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
ARTIFACTS_DIR = Path("artifacts")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4Q: ML 22d 2026 Signal Drought Diagnostic.")
    parser.add_argument("--signals", default=str(SIGNALS_PARQUET))
    parser.add_argument("--prob-threshold", type=float, default=0.22)
    parser.add_argument("--max-mae", type=float, default=-0.095)
    parser.add_argument("--min-to-cr", type=float, default=5.0)
    args = parser.parse_args()

    df = pd.read_parquet(args.signals)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values(["date", "symbol"]).reset_index(drop=True)
    df["year"] = df["date"].dt.year
    df["ym"] = df["date"].dt.to_period("M").astype(str)

    # Individual gate pass flags
    df["pass_p22"] = df["p_hit"] >= args.prob_threshold
    df["pass_p20"] = df["p_hit"] >= 0.20
    df["pass_p18"] = df["p_hit"] >= 0.18
    df["pass_ev"] = df["ev_score"] > 0.0
    df["pass_mae"] = df["pred_mae"] >= args.max_mae
    df["pass_liq"] = df["med_to_20_cr"].fillna(0.0) >= args.min_to_cr

    # Combined passes
    df["pass_all_22"] = df["pass_p22"] & df["pass_ev"] & df["pass_mae"] & df["pass_liq"]
    df["pass_all_20"] = df["pass_p20"] & df["pass_ev"] & df["pass_mae"] & df["pass_liq"]
    df["pass_all_18"] = df["pass_p18"] & df["pass_ev"] & df["pass_mae"] & df["pass_liq"]

    # Single-gate bottleneck flags (when the other 3 gates pass)
    df["blocked_only_by_p22"] = (~df["pass_p22"]) & df["pass_ev"] & df["pass_mae"] & df["pass_liq"]
    df["blocked_only_by_ev"] = df["pass_p22"] & (~df["pass_ev"]) & df["pass_mae"] & df["pass_liq"]
    df["blocked_only_by_mae"] = df["pass_p22"] & df["pass_ev"] & (~df["pass_mae"]) & df["pass_liq"]
    df["blocked_only_by_liq"] = df["pass_p22"] & df["pass_ev"] & df["pass_mae"] & (~df["pass_liq"])

    def summarize(grp_col: str) -> pd.DataFrame:
        rows = []
        for k, g in df.groupby(grp_col):
            days = g["date"].nunique()
            days_with_sig = g.loc[g["pass_all_22"], "date"].nunique()
            rows.append(
                {
                    grp_col: k,
                    "sessions": days,
                    "avg_syms_day": round(len(g) / max(days, 1), 1),
                    "p_hit_p50": round(float(g["p_hit"].median()), 4),
                    "p_hit_p95": round(float(g["p_hit"].quantile(0.95)), 4),
                    "p_hit_max": round(float(g["p_hit"].max()), 4),
                    "ev_p95": round(float(g["ev_score"].quantile(0.95)), 4),
                    "mae_p50": round(float(g["pred_mae"].median()), 4),
                    "pass_p22": int(g["pass_p22"].sum()),
                    "pass_ev": int(g["pass_ev"].sum()),
                    "pass_mae": int(g["pass_mae"].sum()),
                    "pass_liq": int(g["pass_liq"].sum()),
                    "PASS_ALL_22": int(g["pass_all_22"].sum()),
                    "days_with_sig22": days_with_sig,
                    "PASS_ALL_20": int(g["pass_all_20"].sum()),
                    "PASS_ALL_18": int(g["pass_all_18"].sum()),
                    "blk_only_p22": int(g["blocked_only_by_p22"].sum()),
                    "blk_only_ev": int(g["blocked_only_by_ev"].sum()),
                    "blk_only_mae": int(g["blocked_only_by_mae"].sum()),
                    "blk_only_liq": int(g["blocked_only_by_liq"].sum()),
                }
            )
        return pd.DataFrame(rows)

    yr_df = summarize("year")
    mo_df = summarize("ym")

    # Near misses in H2 2026 (Jul–Dec 2026): top 30 rows by p_hit where liq passes
    h2_26 = df[(df["date"] >= pd.Timestamp("2026-07-01")) & df["pass_liq"]].copy()
    near_cols = [
        c for c in ["date", "symbol", "sector", "p_hit", "ev_score", "pred_mae", "med_to_20_cr", "pass_p22", "pass_ev", "pass_mae", "pass_all_22"]
        if c in h2_26.columns
    ]
    near_df = h2_26.sort_values("p_hit", ascending=False).head(30)[near_cols]

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    yr_df.to_csv(ARTIFACTS_DIR / "step4q_ml22_yearly_funnel.csv", index=False)
    mo_df.to_csv(ARTIFACTS_DIR / "step4q_ml22_monthly_funnel.csv", index=False)
    near_df.to_csv(ARTIFACTS_DIR / "step4q_ml22_2026_top_near_misses.csv", index=False)

    print("=== YEARLY ML 22d SIGNAL FUNNEL (2021–2026) ===")
    print(yr_df.to_string(index=False))

    print("\n=== MONTHLY ML 22d SIGNAL FUNNEL (2025–2026) ===")
    print(mo_df[mo_df["ym"] >= "2025-01"].to_string(index=False))

    print("\n=== H2 2026 TOP 15 NEAR MISSES (BY p_hit) ===")
    print(near_df.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
