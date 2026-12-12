"""
Step 4O — Stage-0 Exit Counterfactual Audit (`sma50_v4_exit` & `score_fade_45`)

Replays every Stage-0 technical exit (`sma50_v4_exit` and `score_fade_45`) from
`artifacts/final_backtest_trades.csv` against `data/raw/stocks/*.parquet` to answer
the counterfactual:
  "If we had NOT exited on 50 DMA (or ScoreFade 45%) and instead held with the
   exact -8% hard stop + 2-Stage Donchian cushion (+20% -> Low25, +50% -> Low50),
   how many would have hit the -8% stop vs. recovered to graduate into Stage 1/2?"

Outputs (in artifacts/):
  - step4o_counterfactual_trades.csv
  - step4o_counterfactual_summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RAW_STOCKS_DIR = Path("data/raw/stocks")
DEFAULT_TRADES_CSV = Path("artifacts/final_backtest_trades.csv")
ARTIFACTS_DIR = Path("artifacts")


def calc_buy_cost(notional: float, slippage: float) -> float:
    stt = 0.0010 * notional
    stamp = 0.00015 * notional
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return stt + stamp + exch_sebi + gst + (slippage * notional)


def calc_sell_cost(notional: float, slippage: float, dp_charge: float = 15.93) -> float:
    stt = 0.0010 * notional
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return stt + exch_sebi + gst + (slippage * notional) + dp_charge


def load_stock_df(sym: str) -> pd.DataFrame | None:
    p = RAW_STOCKS_DIR / f"{sym}.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    cols_lower = {c.lower(): c for c in df.columns}
    req = ("date", "open", "high", "low", "close")
    if any(k not in cols_lower for k in req):
        return None
    df = df[[cols_lower[k] for k in req]].rename(columns={cols_lower[k]: k for k in req})
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    low = df["low"].astype(float)
    df["low25"] = low.rolling(25, min_periods=25).min().shift(1)
    df["low50"] = low.rolling(50, min_periods=50).min().shift(1)
    return df


def replay_trade_counterfactual(
    row: pd.Series,
    stock_df: pd.DataFrame,
    slip: float = 0.0015,
    dp_charge: float = 15.93,
) -> dict:
    entry_px = float(row["entry_px"])
    qty = int(row["qty"])
    exit_dt = pd.Timestamp(row["exit_date"]).normalize()
    stop_px = round(entry_px * 0.92, 2)
    buy_cost = calc_buy_cost(qty * entry_px, slip)
    cost_basis = qty * entry_px + buy_cost

    # Start walking from the actual exit_date onward (assuming we did NOT exit at exit_date open)
    sub = stock_df[stock_df["date"] >= exit_dt].reset_index(drop=True)
    if sub.empty:
        return {"cf_outcome": "NO_DATA"}

    stage = 0
    max_stage = 0
    pending_exit = False
    cf_exit_px = None
    cf_exit_dt = None
    cf_reason = "STILL_OPEN"
    extra_days = 0

    for idx, bar in enumerate(sub.itertuples(index=False)):
        o, h, l, c = float(bar.open), float(bar.high), float(bar.low), float(bar.close)
        if not (np.isfinite(o) and np.isfinite(l) and np.isfinite(c)):
            continue

        # 1. Next-open Donchian exit triggered on prior close
        if pending_exit:
            cf_exit_px = o
            cf_exit_dt = bar.date
            extra_days = idx
            break

        # 2. Hard -8% stop (gap or intraday)
        if o <= stop_px:
            cf_exit_px = o
            cf_exit_dt = bar.date
            cf_reason = "CF_STOP_GAP"
            extra_days = idx
            break
        if l <= stop_px:
            cf_exit_px = stop_px
            cf_exit_dt = bar.date
            cf_reason = "CF_HARD_STOP"
            extra_days = idx
            break

        # 3. EOD net return check for Stage 1 (+20%) & Stage 2 (+50%) graduation
        est_sn = qty * c
        est_sc = calc_sell_cost(est_sn, slip, dp_charge)
        net_r = (est_sn - est_sc - cost_basis) / cost_basis if cost_basis > 0 else 0.0

        if stage == 0 and net_r >= 0.20:
            stage = 1
            max_stage = max(max_stage, 1)
        if stage == 1 and net_r >= 0.50:
            stage = 2
            max_stage = max(max_stage, 2)

        # 4. Stage 1 / Stage 2 Donchian exit check
        if stage == 1:
            l25 = float(bar.low25) if np.isfinite(bar.low25) else np.nan
            if np.isfinite(l25) and c < l25:
                pending_exit = True
                cf_reason = "CF_CUSH1_DONCH25"
        elif stage == 2:
            l50 = float(bar.low50) if np.isfinite(bar.low50) else np.nan
            if np.isfinite(l50) and c < l50:
                pending_exit = True
                cf_reason = "CF_CUSH2_DONCH50"

    if cf_exit_px is None:
        cf_exit_px = float(sub["close"].iloc[-1])
        cf_exit_dt = sub["date"].iloc[-1]
        extra_days = len(sub) - 1

    sn = qty * cf_exit_px
    sc = calc_sell_cost(sn, slip, dp_charge)
    cf_net_pnl = (sn - sc) - cost_basis
    cf_net_ret = (cf_net_pnl / cost_basis) * 100.0 if cost_basis > 0 else 0.0

    # Forward close checks at +20d and +60d after actual exit_px
    actual_exit_px = float(row["exit_px"])
    fwd20 = ((float(sub["close"].iloc[min(20, len(sub) - 1)]) / actual_exit_px) - 1.0) * 100.0
    fwd60 = ((float(sub["close"].iloc[min(60, len(sub) - 1)]) / actual_exit_px) - 1.0) * 100.0

    if max_stage == 2:
        outcome = "GRADUATED_STAGE2"
    elif max_stage == 1:
        outcome = "GRADUATED_STAGE1"
    elif cf_reason in ("CF_HARD_STOP", "CF_STOP_GAP"):
        outcome = "HIT_STOP"
    else:
        outcome = "STILL_OPEN_STAGE0"

    actual_pnl = float(row["net_pnl"])
    return {
        "trade_id": int(row["trade_id"]),
        "symbol": str(row["symbol"]),
        "exit_reason": str(row["exit_reason"]),
        "entry_date": str(row["entry_date"]),
        "actual_exit_date": str(row["exit_date"]),
        "entry_px": round(entry_px, 2),
        "actual_exit_px": round(actual_exit_px, 2),
        "actual_net_ret_pct": round(float(row["net_ret"]) * 100.0, 2),
        "actual_net_pnl": round(actual_pnl, 2),
        "cf_outcome": outcome,
        "cf_exit_reason": cf_reason,
        "cf_exit_date": str(pd.Timestamp(cf_exit_dt).date()),
        "cf_extra_days": int(extra_days),
        "cf_exit_px": round(cf_exit_px, 2),
        "cf_net_ret_pct": round(cf_net_ret, 2),
        "cf_net_pnl": round(cf_net_pnl, 2),
        "rule_saved_pnl": round(actual_pnl - cf_net_pnl, 2),
        "fwd20d_vs_exit_pct": round(fwd20, 2),
        "fwd60d_vs_exit_pct": round(fwd60, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4O: Stage-0 Exit Counterfactual Audit.")
    parser.add_argument("--trades-csv", default=str(DEFAULT_TRADES_CSV))
    parser.add_argument("--slippage", type=float, default=0.0015)
    parser.add_argument("--dp-charge", type=float, default=15.93)
    args = parser.parse_args()

    tr = pd.read_csv(args.trades_csv)
    target = tr[
        (tr["sleeve"] == "Mom V4")
        & (tr["exit_reason"].isin(["sma50_v4_exit", "score_fade_45"]))
    ].copy()
    if target.empty:
        raise ValueError("No Mom V4 sma50_v4_exit / score_fade_45 rows found.")

    cache: dict[str, pd.DataFrame | None] = {}
    rows = []
    for _, r in target.iterrows():
        sym = str(r["symbol"])
        if sym not in cache:
            cache[sym] = load_stock_df(sym)
        sdf = cache[sym]
        if sdf is None:
            continue
        rows.append(replay_trade_counterfactual(r, sdf, slip=args.slippage, dp_charge=args.dp_charge))

    res_df = pd.DataFrame(rows)
    summary_rows = []
    for rsn, grp in res_df.groupby("exit_reason"):
        n = len(grp)
        n_stop = int((grp["cf_outcome"] == "HIT_STOP").sum())
        n_s1 = int((grp["cf_outcome"] == "GRADUATED_STAGE1").sum())
        n_s2 = int((grp["cf_outcome"] == "GRADUATED_STAGE2").sum())
        n_open = int((grp["cf_outcome"] == "STILL_OPEN_STAGE0").sum())
        n_up20 = int((grp["fwd20d_vs_exit_pct"] > 0).sum())
        n_up60 = int((grp["fwd60d_vs_exit_pct"] > 0).sum())
        act_pnl = grp["actual_net_pnl"].sum()
        cf_pnl = grp["cf_net_pnl"].sum()
        summary_rows.append(
            {
                "exit_reason": rsn,
                "trades": n,
                "cf_hit_stop": n_stop,
                "cf_hit_stop_pct": round(n_stop / n * 100.0, 1),
                "cf_grad_stage1": n_s1,
                "cf_grad_stage2": n_s2,
                "cf_grad_total_pct": round((n_s1 + n_s2) / n * 100.0, 1),
                "cf_still_open": n_open,
                "fwd20d_higher": n_up20,
                "fwd60d_higher": n_up60,
                "actual_pnl_L": round(act_pnl / 1e5, 2),
                "cf_pnl_L": round(cf_pnl / 1e5, 2),
                "rule_saved_pnl_L": round((act_pnl - cf_pnl) / 1e5, 2),
                "avg_actual_ret_pct": round(grp["actual_net_ret_pct"].mean(), 2),
                "avg_cf_ret_pct": round(grp["cf_net_ret_pct"].mean(), 2),
            }
        )

    sum_df = pd.DataFrame(summary_rows)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_tr = ARTIFACTS_DIR / "step4o_counterfactual_trades.csv"
    out_sum = ARTIFACTS_DIR / "step4o_counterfactual_summary.csv"
    res_df.to_csv(out_tr, index=False)
    sum_df.to_csv(out_sum, index=False)

    print("\n=== STEP 4O: STAGE-0 EXIT COUNTERFACTUAL SUMMARY ===")
    print(sum_df.to_string(index=False))
    print("\nTop 10 Trades Where Rule Hurt Most (Missed Winners):")
    print(
        res_df.sort_values("rule_saved_pnl").head(10)[
            ["symbol", "exit_reason", "actual_exit_date", "actual_net_ret_pct", "cf_outcome", "cf_net_ret_pct", "rule_saved_pnl"]
        ].to_string(index=False)
    )
    print(f"\nSaved: {out_tr}, {out_sum}")


if __name__ == "__main__":
    main()
