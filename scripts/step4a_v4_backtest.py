"""
Step 4A — Final Dual-Sleeve V4 Backtest (1:1 Parity with Live Step 4B + Cushion Toggle)

Exact Live Rules (matches scripts/step4b_portfolio_tracker.py):
  - Capital Split: 50% ML 22d / 50% Mom V4 (default ₹5,00,000).
  - Sleeve A (ML 22d):
      * 6 slots, max 2/sector, p_hit >= 0.22, ev_score > 0, pred_mae >= -0.095,
        med_to_20_cr >= 5 Cr, ranked by ev_score descending.
      * Exits: -8% Hard SL, +20% Target, Day-22 Close ("time").
  - Sleeve B (Mom V4):
      * 10 slots, max 2/sector, Nifty > 50 DMA for entries, sessions >= 250,
        Close > 50 & 200 DMA, Close >= 80% of 52W High, 6M ret > 0, med_to_20_cr >= 10 Cr,
        ranked by (0.5*ret_6m + 0.5*ret_3m) / (vol_6m + 0.05).
      * Exits (Baseline, --mom-cushion-pct 0):
          -8% Hard SL, 2d / -2% below 50 DMA (next open), ScoreFade 45% vs #1
          unheld eligible leader after >= 5 sessions held (next open, same-morning swap).
      * Optional Cushion Graduation (--mom-cushion-pct 0.25 --mom-cushion-sma 125):
          Once EOD close net return (after exact Zerodha costs) >= +X%, the position
          graduates: ignores ScoreFade 45% and switches its trend exit from 50 DMA
          to the slower SMA (100 / 125 / 150 / 200 DMA, 2d / -2% confirmation).
  - Annual 50/50 Rebalance (default ON; disable with --no-rebalance):
      * 1st trading session of each new calendar year if |ML_wt - 50%| >= 5%.
      * Transfers idle cash first (0 cost), trims open positions pro-rata only if needed.
  - Exact Zerodha Delivery Costs:
      * Buy:  0.10% STT + 0.015% Stamp + 0.0035% Exch/SEBI + 18% GST + 15 bps slippage.
      * Sell: 0.10% STT + 0.0035% Exch/SEBI + 18% GST + 15 bps slippage + ₹15.93 DP.

Modes:
  1. Standard single run (selected config):
       python scripts/step4a_v4_backtest.py --start-date 2021-01-01 --mom-cushion-pct 0.25 --mom-cushion-sma 125
  2. Side-by-side Dual-Sleeve comparison (Baseline vs Cush25_125DMA vs Cush30_200DMA):
       python scripts/step4a_v4_backtest.py --start-date 2021-01-01 --compare-cushion

Outputs (in artifacts/):
  - final_backtest_summary.csv
  - final_backtest_yearly.csv
  - final_backtest_trades.csv
  - final_backtest_open_positions.csv
  - final_backtest_rebalances.csv
  - final_backtest_equity_curve.csv
  - final_backtest_chart.png
  - (with --compare-cushion) final_backtest_cushion_comparison.csv & .png
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
STEP4_CONFIG = Path("artifacts/step4_config.json")
STEP3_CONFIG = Path("artifacts/step3_config.json")
ARTIFACTS_DIR = Path("artifacts")

SLEEVE_ML = "ML 22d"
SLEEVE_MOM = "Mom V4"
SUPPORTED_CUSHION_SMAS = (75, 100, 125, 150, 200)


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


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


def load_config(
    capital_override: float | None = None,
    slippage_override: float | None = None,
    mom_cushion_pct: float = 0.0,
    mom_cushion_sma: int = 125,
) -> dict:
    s3 = json.loads(STEP3_CONFIG.read_text()) if STEP3_CONFIG.exists() else {}
    s4 = json.loads(STEP4_CONFIG.read_text()) if STEP4_CONFIG.exists() else {}

    cfg = {
        "strategy": "dual_sleeve_50_50_v4",
        "initial_capital": float(s4.get("initial_capital", 500_000.0)),
        "ml_weight": 0.50,
        "mom_weight": 0.50,
        # Sleeve A: ML 22d
        "ml_max_positions": 6,
        "ml_max_per_sector": 2,
        "prob_threshold": float(s4.get("prob_threshold", s3.get("selected_threshold", 0.22))),
        "max_mae_limit": float(s4.get("max_mae_limit", s3.get("max_mae_limit", -0.095))),
        "min_turnover_cr_ml": float(
            s4.get("min_turnover_cr_ml", s4.get("min_turnover_cr", s3.get("min_turnover_cr", 5.0)))
        ),
        "target_pct": float(s4.get("target_pct", s3.get("target_pct", 0.20))),
        "stop_pct_ml": float(s4.get("stop_pct_ml", s4.get("stop_pct", s3.get("stop_pct", 0.08)))),
        "horizon_sessions": int(s4.get("horizon_sessions", s3.get("horizon_sessions", 22))),
        # Sleeve B: Mom V4
        "mom_max_positions": 10,
        "mom_max_per_sector": 2,
        "stop_pct_mom": 0.08,
        "min_turnover_cr_mom": 10.0,
        "sma50_exit_days": 2,
        "sma50_exit_buffer_pct": 0.02,
        "mom_score_fade_ratio": 0.45,
        "mom_min_hold_days": 5,
        # Optional Cushion Graduation for Mom V4 (0.0 = disabled / live baseline)
        "mom_cushion_pct": float(mom_cushion_pct),
        "mom_cushion_sma": int(mom_cushion_sma),
        # Execution costs
        "slippage_one_way": float(s4.get("slippage_one_way", 0.0015)),
        "dp_charge": float(s4.get("dp_charge", 15.93)),
    }
    if capital_override is not None:
        cfg["initial_capital"] = float(capital_override)
    if slippage_override is not None:
        cfg["slippage_one_way"] = float(slippage_override)
    return cfg


def load_market_data(
    symbols: list[str],
    sector_map: dict[str, str],
    dates_needed: set[pd.Timestamp],
) -> tuple[
    dict[str, dict[pd.Timestamp, tuple[float, ...]]],
    dict[pd.Timestamp, pd.DataFrame],
]:
    """
    Identical data loader & feature computation to scripts/step4b_portfolio_tracker.py.
    Each ohlc_map[sym][dt] tuple stores:
      (0: open, 1: high, 2: low, 3: close, 4: sma50, 5: mom_score,
       6: sma75, 7: sma100, 8: sma125, 9: sma150, 10: sma200)
    """
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, ...]]] = {}
    mom_chunks: list[pd.DataFrame] = []
    min_dt = min(dates_needed)

    for sym in symbols:
        p = RAW_STOCKS_DIR / f"{sym}.parquet"
        if not p.exists():
            continue

        df = pd.read_parquet(p)
        cols_lower = {c.lower(): c for c in df.columns}
        req = ["date", "open", "high", "low", "close"]
        if any(k not in cols_lower for k in req):
            continue

        rename_map = {cols_lower[k]: k for k in req}
        has_vol = "volume" in cols_lower
        if has_vol:
            rename_map[cols_lower["volume"]] = "volume"

        df = df[list(rename_map.keys())].rename(columns=rename_map)
        df = normalize_dates(df).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        if df.empty:
            continue

        close = df["close"].astype(float)
        high = df["high"].astype(float)

        sma50 = close.rolling(50, min_periods=50).mean()
        sma75 = close.rolling(75, min_periods=75).mean()
        sma100 = close.rolling(100, min_periods=100).mean()
        sma125 = close.rolling(125, min_periods=125).mean()
        sma150 = close.rolling(150, min_periods=150).mean()
        sma200 = close.rolling(200, min_periods=200).mean()
        high252 = high.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        ret_3m = close.pct_change(63)
        ret_6m = close.pct_change(126)
        vol_6m = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        mom_score = (0.5 * ret_6m + 0.5 * ret_3m) / (vol_6m + 0.05)

        if has_vol:
            med_to_20_cr = (close * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7
        else:
            med_to_20_cr = pd.Series(np.nan, index=df.index)

        is_leader = (
            (sessions >= 250)
            & (close > sma50)
            & (close > sma200)
            & (close >= 0.80 * high252)
            & (ret_6m > 0.0)
        )

        df["sma50"] = sma50
        df["sma75"] = sma75
        df["sma100"] = sma100
        df["sma125"] = sma125
        df["sma150"] = sma150
        df["sma200"] = sma200
        df["is_leader"] = is_leader.fillna(False)
        df["mom_score"] = mom_score
        df["med_to_20_cr"] = med_to_20_cr

        sub = df.loc[df["date"] >= min_dt]
        if sub.empty:
            continue

        ohlc_map[sym] = {
            row.date: (
                float(row.open),
                float(row.high),
                float(row.low),
                float(row.close),
                float(row.sma50) if np.isfinite(row.sma50) else np.nan,
                float(row.mom_score) if np.isfinite(row.mom_score) else np.nan,
                float(row.sma75) if np.isfinite(row.sma75) else np.nan,
                float(row.sma100) if np.isfinite(row.sma100) else np.nan,
                float(row.sma125) if np.isfinite(row.sma125) else np.nan,
                float(row.sma150) if np.isfinite(row.sma150) else np.nan,
                float(row.sma200) if np.isfinite(row.sma200) else np.nan,
            )
            for row in sub.itertuples(index=False)
            if np.isfinite(row.open) and row.open > 0 and np.isfinite(row.close) and row.close > 0
        }

        lead_sub = sub.loc[
            sub["date"].isin(dates_needed) & sub["is_leader"] & np.isfinite(sub["mom_score"]),
            ["date", "close", "sma50", "mom_score", "med_to_20_cr"],
        ].copy()
        if not lead_sub.empty:
            lead_sub["symbol"] = sym
            lead_sub["sector"] = sector_map.get(sym, "Unknown")
            mom_chunks.append(lead_sub)

    if mom_chunks:
        all_mom = pd.concat(mom_chunks, ignore_index=True)
        mom_by_date = {
            dt: grp.sort_values("mom_score", ascending=False)
            for dt, grp in all_mom.groupby("date")
        }
    else:
        mom_by_date = {}

    return ohlc_map, mom_by_date


def open_sleeve_equity(
    cash: float,
    positions: list[dict],
    sleeve: str,
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, ...]]],
    dt: pd.Timestamp,
) -> float:
    eq = cash
    for p in positions:
        if p["sleeve"] != sleeve:
            continue
        bar = ohlc_map.get(p["symbol"], {}).get(dt)
        px = bar[0] if bar is not None else p["last_close"]
        eq += p["qty"] * px
    return eq


def rebalance_overweight_sleeve(
    over_sleeve: str,
    state: dict,
    amount_needed: float,
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, ...]]],
    dt: pd.Timestamp,
    dt_str: str,
    slip: float,
    dp_charge: float,
    closed_trades: list[dict],
) -> tuple[float, int]:
    over_cash_key = "cash_ml" if over_sleeve == SLEEVE_ML else "cash_mom"
    under_cash_key = "cash_mom" if over_sleeve == SLEEVE_ML else "cash_ml"

    cash_move = min(state[over_cash_key], amount_needed)
    state[over_cash_key] -= cash_move
    state[under_cash_key] += cash_move
    rem = amount_needed - cash_move
    trimmed_proceeds = 0.0
    trim_count = 0

    if rem > 1000.0:
        over_positions = [p for p in state["open_positions"] if p["sleeve"] == over_sleeve and p["qty"] > 0]
        pos_vals: list[tuple[dict, float, float]] = []
        tot_val = 0.0
        for p in over_positions:
            bar = ohlc_map.get(p["symbol"], {}).get(dt)
            if bar is None:
                continue
            px = bar[0]
            val = p["qty"] * px
            pos_vals.append((p, px, val))
            tot_val += val

        if tot_val > 0:
            trim_frac = min(1.0, rem / tot_val)
            for p, px, _ in pos_vals:
                sell_qty = min(p["qty"], int(round(p["qty"] * trim_frac)))
                if sell_qty <= 0:
                    continue

                orig_qty = p["qty"]
                sell_notional = sell_qty * px
                sell_cost = calc_sell_cost(sell_notional, slip, dp_charge)
                net_proceeds = max(0.0, sell_notional - sell_cost)
                state[under_cash_key] += net_proceeds
                trimmed_proceeds += net_proceeds

                alloc_buy_cost = p["buy_cost"] * (sell_qty / orig_qty)
                p["buy_cost"] = round(p["buy_cost"] - alloc_buy_cost, 2)
                p["qty"] -= sell_qty
                trim_count += 1

                entry_notional = sell_qty * p["entry_px"]
                cost_basis = entry_notional + alloc_buy_cost
                gross_pnl = sell_notional - entry_notional
                net_pnl = net_proceeds - cost_basis
                closed_trades.append(
                    {
                        "sleeve": over_sleeve,
                        "entry_date": p["entry_date"],
                        "exit_date": dt_str,
                        "symbol": p["symbol"],
                        "sector": p["sector"],
                        "qty": sell_qty,
                        "entry_px": p["entry_px"],
                        "exit_px": round(px, 2),
                        "days_held": p["days_held"] + 1,
                        "cushioned": bool(p.get("cushioned", False)),
                        "exit_reason": "annual_rebal_trim",
                        "entry_score": p.get("score"),
                        "gross_pnl": round(gross_pnl, 2),
                        "total_cost": round(alloc_buy_cost + sell_cost, 2),
                        "net_pnl": round(net_pnl, 2),
                        "net_ret": round(net_pnl / cost_basis, 5) if cost_basis > 0 else 0.0,
                    }
                )
            state["open_positions"] = [p for p in state["open_positions"] if p["qty"] > 0]

    return cash_move + trimmed_proceeds, trim_count


def run_backtest(
    cfg: dict,
    dates_to_process: list[pd.Timestamp],
    nifty_above_50: set[pd.Timestamp],
    sig_by_date: dict[pd.Timestamp, pd.DataFrame],
    ohlc_map: dict[str, dict[pd.Timestamp, tuple[float, ...]]],
    mom_by_date: dict[pd.Timestamp, pd.DataFrame],
    annual_rebalance: bool = True,
    rebal_drift_band: float = 0.05,
    cash_yield_pa: float = 0.0,
) -> dict:
    init_cap = float(cfg["initial_capital"])
    ml_cap = round(init_cap * float(cfg["ml_weight"]), 2)
    mom_cap = round(init_cap - ml_cap, 2)

    state = {
        "cash_ml": ml_cap,
        "cash_mom": mom_cap,
        "open_positions": [],
        "pending_buys": [],
    }

    slip = float(cfg["slippage_one_way"])
    dp_charge = float(cfg["dp_charge"])
    target_pct = float(cfg["target_pct"])
    stop_pct_ml = float(cfg["stop_pct_ml"])
    stop_pct_mom = float(cfg["stop_pct_mom"])
    horizon = int(cfg["horizon_sessions"])
    sma50_exit_days = int(cfg["sma50_exit_days"])
    sma50_exit_buffer = float(cfg["sma50_exit_buffer_pct"])
    mom_score_fade_ratio = float(cfg["mom_score_fade_ratio"])
    mom_min_hold_days = int(cfg["mom_min_hold_days"])

    cush_pct = float(cfg.get("mom_cushion_pct", 0.0))
    cush_sma = int(cfg.get("mom_cushion_sma", 125))
    cush_bar_idx = {75: 6, 100: 7, 125: 8, 150: 9, 200: 10}.get(cush_sma, 8)
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0 if cash_yield_pa > 0 else 0.0

    closed_trades: list[dict] = []
    equity_rows: list[dict] = []
    rebal_rows: list[dict] = []

    prev_dt: pd.Timestamp | None = None

    for idx, dt in enumerate(dates_to_process):
        dt_str = str(dt.date())

        if idx > 0 and daily_cash_rate > 0.0:
            if state["cash_ml"] > 0:
                state["cash_ml"] *= 1.0 + daily_cash_rate
            if state["cash_mom"] > 0:
                state["cash_mom"] *= 1.0 + daily_cash_rate

        # 1A. Execute pending next-open SELL orders FIRST (identical to Step 4B)
        remaining_open = []
        for pos in state["open_positions"]:
            if not pos.get("exit_next_open"):
                remaining_open.append(pos)
                continue
            sleeve = SLEEVE_ML if pos["sleeve"] == SLEEVE_ML else SLEEVE_MOM
            cash_key = "cash_ml" if sleeve == SLEEVE_ML else "cash_mom"
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                remaining_open.append(pos)
                continue

            open_px = bar[0]
            pos["days_held"] += 1
            sell_notional = pos["qty"] * open_px
            sell_cost = calc_sell_cost(sell_notional, slip, dp_charge)
            state[cash_key] += sell_notional - sell_cost

            entry_notional = pos["qty"] * pos["entry_px"]
            cost_basis = entry_notional + pos["buy_cost"]
            gross_pnl = sell_notional - entry_notional
            net_pnl = (sell_notional - sell_cost) - cost_basis
            reason = pos.get("exit_reason") or "sma50_v4_exit"
            closed_trades.append(
                {
                    "sleeve": sleeve,
                    "entry_date": pos["entry_date"],
                    "exit_date": dt_str,
                    "symbol": pos["symbol"],
                    "sector": pos["sector"],
                    "qty": pos["qty"],
                    "entry_px": pos["entry_px"],
                    "exit_px": round(open_px, 2),
                    "days_held": pos["days_held"],
                    "cushioned": bool(pos.get("cushioned", False)),
                    "exit_reason": reason,
                    "entry_score": pos.get("score"),
                    "gross_pnl": round(gross_pnl, 2),
                    "total_cost": round(pos["buy_cost"] + sell_cost, 2),
                    "net_pnl": round(net_pnl, 2),
                    "net_ret": round(net_pnl / cost_basis, 5) if cost_basis > 0 else 0.0,
                }
            )
        state["open_positions"] = remaining_open

        # 1A-bis. Annual 50/50 Rebalance (1st session of each new calendar year if drift >= 5%)
        if annual_rebalance and prev_dt is not None and dt.year != prev_dt.year:
            ml_eq_o = open_sleeve_equity(state["cash_ml"], state["open_positions"], SLEEVE_ML, ohlc_map, dt)
            mom_eq_o = open_sleeve_equity(state["cash_mom"], state["open_positions"], SLEEVE_MOM, ohlc_map, dt)
            tot_eq_o = ml_eq_o + mom_eq_o
            if tot_eq_o > 0:
                ml_wt = ml_eq_o / tot_eq_o
                if abs(ml_wt - 0.50) >= rebal_drift_band:
                    target_eq = tot_eq_o / 2.0
                    if ml_eq_o > target_eq:
                        over_slv, direction, need = SLEEVE_ML, f"{SLEEVE_ML} -> {SLEEVE_MOM}", ml_eq_o - target_eq
                    else:
                        over_slv, direction, need = SLEEVE_MOM, f"{SLEEVE_MOM} -> {SLEEVE_ML}", mom_eq_o - target_eq
                    moved, trims = rebalance_overweight_sleeve(
                        over_slv, state, need, ohlc_map, dt, dt_str, slip, dp_charge, closed_trades
                    )
                    rebal_rows.append(
                        {
                            "date": dt_str,
                            "total_equity": round(tot_eq_o, 2),
                            "ml_wt_before_pct": round(ml_wt * 100.0, 2),
                            "direction": direction,
                            "amount_moved": round(moved, 2),
                            "stock_trims": trims,
                        }
                    )

        # 1B. Execute pending BUY orders from prior close at today's Open (identical to Step 4B)
        for order in state["pending_buys"]:
            sleeve = SLEEVE_ML if order["sleeve"] == SLEEVE_ML else SLEEVE_MOM
            cash_key = "cash_ml" if sleeve == SLEEVE_ML else "cash_mom"
            bar = ohlc_map.get(order["symbol"], {}).get(dt)
            if bar is None:
                continue

            open_px, _, _, _, sma50, mom_sc = bar[0], bar[1], bar[2], bar[3], bar[4], bar[5]
            alloc = min(float(order["alloc_cash"]), state[cash_key] * 0.995)
            qty = int(alloc // (open_px * (1.0 + 0.0012 + slip)))
            if qty <= 0:
                continue

            notional = qty * open_px
            buy_cost = calc_buy_cost(notional, slip)
            if notional + buy_cost > state[cash_key]:
                continue

            state[cash_key] -= notional + buy_cost
            stop_pct = stop_pct_ml if sleeve == SLEEVE_ML else stop_pct_mom
            target_px = round(open_px * (1.0 + target_pct), 2) if sleeve == SLEEVE_ML else None

            state["open_positions"].append(
                {
                    "sleeve": sleeve,
                    "symbol": order["symbol"],
                    "sector": order["sector"],
                    "signal_date": order["signal_date"],
                    "entry_date": dt_str,
                    "entry_px": round(open_px, 2),
                    "qty": qty,
                    "buy_cost": round(buy_cost, 2),
                    "stop_px": round(open_px * (1.0 - stop_pct), 2),
                    "target_px": target_px,
                    "days_held": 0,
                    "last_close": round(open_px, 2),
                    "last_sma50": round(sma50, 2) if np.isfinite(sma50) else None,
                    "last_mom_score": round(mom_sc, 2) if np.isfinite(mom_sc) else None,
                    "score": order.get("score"),
                    "cushioned": False,
                    "below_sma50_streak": 0,
                    "exit_next_open": False,
                    "exit_reason": None,
                }
            )
        state["pending_buys"] = []

        # 2. Mark open positions against today's OHLC and process intraday / EOD exits (identical to Step 4B)
        still_open = []
        for pos in state["open_positions"]:
            sleeve = SLEEVE_ML if pos["sleeve"] == SLEEVE_ML else SLEEVE_MOM
            cash_key = "cash_ml" if sleeve == SLEEVE_ML else "cash_mom"
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                still_open.append(pos)
                continue

            o, h, l, c, sma50, mom_sc = bar[0], bar[1], bar[2], bar[3], bar[4], bar[5]
            pos["days_held"] += 1
            pos["last_close"] = round(c, 2)
            pos["last_sma50"] = round(sma50, 2) if np.isfinite(sma50) else None
            pos["last_mom_score"] = round(mom_sc, 2) if np.isfinite(mom_sc) else None
            exit_px, reason = None, None

            if pos["days_held"] == 1:
                if l <= pos["stop_px"]:
                    exit_px, reason = pos["stop_px"], "stop"
                elif pos["target_px"] is not None and h >= pos["target_px"]:
                    exit_px, reason = pos["target_px"], "target"
            else:
                if o <= pos["stop_px"]:
                    exit_px, reason = o, "stop_gap"
                elif pos["target_px"] is not None and o >= pos["target_px"]:
                    exit_px, reason = o, "target_gap"
                elif l <= pos["stop_px"]:
                    exit_px, reason = pos["stop_px"], "stop"
                elif pos["target_px"] is not None and h >= pos["target_px"]:
                    exit_px, reason = pos["target_px"], "target"

            if exit_px is None and sleeve == SLEEVE_ML and pos["days_held"] >= horizon:
                exit_px, reason = c, "time"

            if exit_px is not None:
                sell_notional = pos["qty"] * exit_px
                sell_cost = calc_sell_cost(sell_notional, slip, dp_charge)
                state[cash_key] += sell_notional - sell_cost

                entry_notional = pos["qty"] * pos["entry_px"]
                cost_basis = entry_notional + pos["buy_cost"]
                gross_pnl = sell_notional - entry_notional
                net_pnl = (sell_notional - sell_cost) - cost_basis
                closed_trades.append(
                    {
                        "sleeve": sleeve,
                        "entry_date": pos["entry_date"],
                        "exit_date": dt_str,
                        "symbol": pos["symbol"],
                        "sector": pos["sector"],
                        "qty": pos["qty"],
                        "entry_px": pos["entry_px"],
                        "exit_px": round(exit_px, 2),
                        "days_held": pos["days_held"],
                        "cushioned": bool(pos.get("cushioned", False)),
                        "exit_reason": reason,
                        "entry_score": pos.get("score"),
                        "gross_pnl": round(gross_pnl, 2),
                        "total_cost": round(pos["buy_cost"] + sell_cost, 2),
                        "net_pnl": round(net_pnl, 2),
                        "net_ret": round(net_pnl / cost_basis, 5) if cost_basis > 0 else 0.0,
                    }
                )
            else:
                if sleeve == SLEEVE_MOM:
                    # Optional Cushion Graduation check on EOD close net return
                    if cush_pct > 0.0 and not pos["cushioned"]:
                        est_sn = pos["qty"] * c
                        est_sc = calc_sell_cost(est_sn, slip, dp_charge)
                        cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                        if cb > 0 and ((est_sn - est_sc - cb) / cb) >= cush_pct:
                            pos["cushioned"] = True
                            pos["below_sma50_streak"] = 0

                    active_ma = bar[cush_bar_idx] if pos["cushioned"] else sma50
                    exit_lbl = f"cush_sma{cush_sma}_exit" if pos["cushioned"] else "sma50_v4_exit"
                    if np.isfinite(active_ma):
                        if c < active_ma:
                            pos["below_sma50_streak"] = int(pos.get("below_sma50_streak", 0)) + 1
                            if pos["below_sma50_streak"] >= sma50_exit_days or c <= active_ma * (1.0 - sma50_exit_buffer):
                                pos["exit_next_open"] = True
                                pos["exit_reason"] = exit_lbl
                        else:
                            pos["below_sma50_streak"] = 0
                still_open.append(pos)

        state["open_positions"] = still_open

        # 2B. Mom V4 Relative ScoreFade 45% (skipped for cushioned winners)
        mom_open_all = [p for p in state["open_positions"] if p["sleeve"] == SLEEVE_MOM]
        held_mom_syms = {p["symbol"] for p in mom_open_all}

        top_repl_score = 0.0
        if dt in mom_by_date:
            day_mom_elig = mom_by_date[dt]
            day_mom_elig = day_mom_elig[
                day_mom_elig["med_to_20_cr"].fillna(float(cfg["min_turnover_cr_mom"])) >= float(cfg["min_turnover_cr_mom"])
            ]
            for row in day_mom_elig.itertuples(index=False):
                if row.symbol not in held_mom_syms:
                    top_repl_score = float(row.mom_score)
                    break

        for pos in mom_open_all:
            if pos.get("exit_next_open") or pos.get("cushioned") or int(pos.get("days_held", 0)) < mom_min_hold_days:
                continue
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            cur_score = bar[5] if bar is not None else np.nan
            if (not np.isfinite(cur_score)) or (cur_score <= 0.0) or (
                top_repl_score > 0.0 and cur_score < mom_score_fade_ratio * top_repl_score
            ):
                pos["exit_next_open"] = True
                pos["exit_reason"] = "score_fade_45"

        # 3. Record end-of-day NAV per sleeve and combined
        inv_ml = sum(p["qty"] * p["last_close"] for p in state["open_positions"] if p["sleeve"] == SLEEVE_ML)
        inv_mom = sum(p["qty"] * p["last_close"] for p in state["open_positions"] if p["sleeve"] == SLEEVE_MOM)
        nav_ml = state["cash_ml"] + inv_ml
        nav_mom = state["cash_mom"] + inv_mom
        nav = nav_ml + nav_mom
        invested = inv_ml + inv_mom
        cash_tot = state["cash_ml"] + state["cash_mom"]

        equity_rows.append(
            {
                "date": dt_str,
                "nav": round(nav, 2),
                "nav_ml": round(nav_ml, 2),
                "nav_mom": round(nav_mom, 2),
                "cash": round(cash_tot, 2),
                "invested": round(invested, 2),
                "open_slots": len(state["open_positions"]),
                "utilization": round(invested / nav, 4) if nav > 0 else 0.0,
                "ml_weight_pct": round((nav_ml / nav) * 100.0, 2) if nav > 0 else 50.0,
            }
        )

        # 4A. Queue next-morning BUY orders for Sleeve A (ML 22d)
        ml_open = [p for p in state["open_positions"] if p["sleeve"] == SLEEVE_ML]
        ml_slots_free = int(cfg["ml_max_positions"]) - len(ml_open)
        if ml_slots_free > 0 and dt in sig_by_date:
            day_sig = sig_by_date[dt]
            eligible = day_sig[
                (day_sig["p_hit"] >= float(cfg["prob_threshold"]))
                & (day_sig["ev_score"] > 0.0)
                & (day_sig["pred_mae"] >= float(cfg["max_mae_limit"]))
                & (day_sig["med_to_20_cr"].fillna(0.0) >= float(cfg["min_turnover_cr_ml"]))
            ]
            held_ml = {p["symbol"] for p in ml_open}
            sec_ml: dict[str, int] = {}
            for p in ml_open:
                sec_ml[p["sector"]] = sec_ml.get(p["sector"], 0) + 1

            base_slot = nav_ml / int(cfg["ml_max_positions"])
            avail_cash = state["cash_ml"]
            for row in eligible.itertuples(index=False):
                if ml_slots_free <= 0 or avail_cash < base_slot * 0.25:
                    break
                if row.symbol in held_ml or sec_ml.get(row.sector, 0) >= int(cfg["ml_max_per_sector"]):
                    continue
                alloc = min(base_slot, avail_cash)
                ref_c = float(row.ref_close)
                est_qty = int(alloc // (ref_c * (1.0 + 0.0012 + slip)))
                if est_qty <= 0:
                    continue

                state["pending_buys"].append(
                    {
                        "sleeve": SLEEVE_ML,
                        "symbol": row.symbol,
                        "sector": row.sector,
                        "signal_date": dt_str,
                        "ref_close": round(ref_c, 2),
                        "est_qty": est_qty,
                        "alloc_cash": round(alloc, 2),
                        "score": round(float(row.p_hit), 4),
                    }
                )
                held_ml.add(row.symbol)
                sec_ml[row.sector] = sec_ml.get(row.sector, 0) + 1
                avail_cash -= alloc
                ml_slots_free -= 1

        # 4B. Queue next-morning BUY orders for Sleeve B (Mom V4)
        mom_staying = [p for p in mom_open_all if not p.get("exit_next_open")]
        mom_exiting = [p for p in mom_open_all if p.get("exit_next_open")]
        mom_slots_free = int(cfg["mom_max_positions"]) - len(mom_staying)

        if mom_slots_free > 0 and dt in nifty_above_50 and dt in mom_by_date:
            day_mom = mom_by_date[dt]
            eligible = day_mom[
                day_mom["med_to_20_cr"].fillna(float(cfg["min_turnover_cr_mom"])) >= float(cfg["min_turnover_cr_mom"])
            ]
            blocked_mom = {p["symbol"] for p in mom_open_all}
            sec_mom: dict[str, int] = {}
            for p in mom_staying:
                sec_mom[p["sector"]] = sec_mom.get(p["sector"], 0) + 1

            est_exit_proceeds = sum(
                max(0.0, (p["qty"] * p["last_close"]) - calc_sell_cost(p["qty"] * p["last_close"], slip, dp_charge))
                for p in mom_exiting
            )
            base_slot = nav_mom / int(cfg["mom_max_positions"])
            avail_cash = state["cash_mom"] + est_exit_proceeds
            for row in eligible.itertuples(index=False):
                if mom_slots_free <= 0 or avail_cash < base_slot * 0.25:
                    break
                if row.symbol in blocked_mom or sec_mom.get(row.sector, 0) >= int(cfg["mom_max_per_sector"]):
                    continue
                alloc = min(base_slot, avail_cash)
                ref_c = float(row.close)
                est_qty = int(alloc // (ref_c * (1.0 + 0.0012 + slip)))
                if est_qty <= 0:
                    continue

                state["pending_buys"].append(
                    {
                        "sleeve": SLEEVE_MOM,
                        "symbol": row.symbol,
                        "sector": row.sector,
                        "signal_date": dt_str,
                        "ref_close": round(ref_c, 2),
                        "est_qty": est_qty,
                        "alloc_cash": round(alloc, 2),
                        "score": round(float(row.mom_score), 2),
                    }
                )
                blocked_mom.add(row.symbol)
                sec_mom[row.sector] = sec_mom.get(row.sector, 0) + 1
                avail_cash -= alloc
                mom_slots_free -= 1

        prev_dt = dt

    return {
        "equity_df": pd.DataFrame(equity_rows),
        "trades_df": pd.DataFrame(closed_trades),
        "rebal_df": pd.DataFrame(rebal_rows),
        "open_df": pd.DataFrame(state["open_positions"]),
    }


def count_reentries_60d(tr: pd.DataFrame, sleeve_filter: str | None = None) -> int:
    if tr is None or tr.empty:
        return 0
    sub = tr[tr["exit_reason"] != "annual_rebal_trim"].copy()
    if sleeve_filter:
        sub = sub[sub["sleeve"] == sleeve_filter]
    if len(sub) < 2:
        return 0
    sub["ed"] = pd.to_datetime(sub["entry_date"])
    sub["xd"] = pd.to_datetime(sub["exit_date"])
    cnt = 0
    for _, g in sub.sort_values(["symbol", "ed"]).groupby("symbol"):
        if len(g) < 2:
            continue
        ed, xd = g["ed"].to_numpy(), g["xd"].to_numpy()
        for k in range(len(g) - 1):
            if 0 <= int((ed[k + 1] - xd[k]) / np.timedelta64(1, "D")) <= 60:
                cnt += 1
    return cnt


def summarize_series(name: str, nav: pd.Series, trades_df: pd.DataFrame | None = None) -> dict:
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1.0 / years) - 1.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1.0).min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    n_tr, wr, avg_w, avg_l, avg_h, tot_cost, re60 = "", "", "", "", "", "", ""
    if trades_df is not None and not trades_df.empty:
        tr = trades_df[trades_df["exit_reason"] != "annual_rebal_trim"]
        n_tr = len(tr)
        if n_tr > 0:
            wins = tr[tr["net_pnl"] > 0]["net_ret"] * 100.0
            losses = tr[tr["net_pnl"] <= 0]["net_ret"] * 100.0
            wr = round(len(wins) / n_tr * 100.0, 1)
            avg_w = round(float(wins.mean()), 2) if len(wins) else 0.0
            avg_l = round(float(losses.mean()), 2) if len(losses) else 0.0
            avg_h = round(float(tr["days_held"].mean()), 1)
            tot_cost = round(float(tr["total_cost"].sum()) / 1e5, 2)
            re60 = count_reentries_60d(tr)

    return {
        "portfolio": name,
        "start_lakhs": round(float(nav.iloc[0]) / 1e5, 2),
        "final_lakhs": round(float(nav.iloc[-1]) / 1e5, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "trades": n_tr,
        "win_rate_pct": wr,
        "avg_win_pct": avg_w,
        "avg_loss_pct": avg_l,
        "avg_hold_days": avg_h,
        "reentries_60d": re60,
        "total_cost_lakhs": tot_cost,
    }


def calendar_returns_table(series_map: dict[str, pd.Series]) -> pd.DataFrame:
    df = pd.DataFrame(series_map)
    rows = []
    for yr in sorted(df.index.year.unique()):
        sub = df[df.index.year == yr]
        prev = df[df.index.year < yr]
        row = {"year": int(yr)}
        for col in df.columns:
            start_val = prev[col].iloc[-1] if len(prev) > 0 else sub[col].iloc[0]
            end_val = sub[col].iloc[-1]
            row[col] = round((end_val / start_val - 1.0) * 100.0, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_final_chart(
    comb_nav: pd.Series,
    ml_wt: pd.Series,
    nifty_nav: pd.Series,
    yearly_df: pd.DataFrame,
    rebal_df: pd.DataFrame,
    title_suffix: str,
    out_path: Path,
) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(4, 1, figsize=(14, 14), gridspec_kw={"height_ratios": [2.2, 1.0, 0.9, 1.1]})

    dd_comb = (comb_nav / comb_nav.cummax() - 1.0) * 100.0
    dd_nif = (nifty_nav / nifty_nav.cummax() - 1.0) * 100.0

    ax1 = axes[0]
    ax1.plot(comb_nav.index, comb_nav / 1e5, label=f"Dual-Sleeve V4 ({title_suffix}) -> ₹{comb_nav.iloc[-1]/1e5:.2f}L", color="#00e676", linewidth=2.3)
    ax1.plot(nifty_nav.index, nifty_nav / 1e5, label=f"Nifty 50 -> ₹{nifty_nav.iloc[-1]/1e5:.2f}L", color="#888888", linestyle="--", linewidth=1.3)
    if not rebal_df.empty:
        for d_str in rebal_df["date"]:
            ax1.axvline(pd.Timestamp(d_str), color="#ffd54f", linestyle=":", linewidth=1.0, alpha=0.7)
    ax1.set_yscale("log")
    ax1.set_ylabel("NAV (₹ Lakhs, Log)")
    ax1.set_title(f"Final Dual-Sleeve V4 Backtest — {title_suffix} (1:1 Live Step 4B Parity)")
    ax1.grid(alpha=0.2)
    ax1.legend(loc="upper left", fontsize=9)

    ax2 = axes[1]
    ax2.fill_between(dd_comb.index, dd_comb, 0, color="#00e676", alpha=0.22)
    ax2.plot(dd_comb.index, dd_comb, label=f"V4 Dual DD (Max {dd_comb.min():.1f}%)", color="#00e676", linewidth=1.6)
    ax2.plot(dd_nif.index, dd_nif, label=f"Nifty 50 DD (Max {dd_nif.min():.1f}%)", color="#888888", linestyle="--", linewidth=1.0)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.2)
    ax2.legend(loc="lower left", fontsize=8.5)

    ax3 = axes[2]
    ax3.plot(ml_wt.index, ml_wt, color="#29b6f6", linewidth=1.5, label="ML 22d Weight (%)")
    ax3.axhline(50.0, color="#ffffff", linestyle=":", linewidth=1.0, alpha=0.6)
    ax3.axhspan(45.0, 55.0, color="#ffd54f", alpha=0.08, label="45%–55% Band")
    ax3.set_ylabel("ML Wt (%)")
    ax3.set_ylim(20, 80)
    ax3.grid(alpha=0.2)
    ax3.legend(loc="upper left", ncol=2, fontsize=8.5)

    ax4 = axes[3]
    x = np.arange(len(yearly_df))
    w = 0.35
    ax4.bar(x - w / 2, yearly_df["Dual_V4"], width=w, label="Dual-Sleeve V4", color="#00e676")
    ax4.bar(x + w / 2, yearly_df["Nifty_50"], width=w, label="Nifty 50", color="#757575")
    ax4.axhline(0, color="#ffffff", linewidth=0.8, alpha=0.5)
    ax4.set_xticks(x)
    ax4.set_xticklabels(yearly_df["year"].astype(str), fontsize=9)
    ax4.set_ylabel("Return (%)")
    ax4.grid(axis="y", alpha=0.2)
    ax4.legend(loc="upper left", ncol=2, fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cushion_comparison(
    nav_map: dict[str, pd.Series],
    nifty_nav: pd.Series,
    comp_df: pd.DataFrame,
    out_path: Path,
) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), gridspec_kw={"height_ratios": [2.2, 1.1, 1.1]})

    colors = {
        "Baseline_Live": "#ffd54f",
        "Cush25_125DMA": "#00e676",
        "Cush30_200DMA": "#29b6f6",
    }

    ax1 = axes[0]
    for lbl, s in nav_map.items():
        ax1.plot(s.index, s / 1e5, label=f"{lbl} -> ₹{s.iloc[-1]/1e5:.2f}L", color=colors.get(lbl, "#ffffff"), linewidth=2.2)
    ax1.plot(nifty_nav.index, nifty_nav / 1e5, label=f"Nifty 50 -> ₹{nifty_nav.iloc[-1]/1e5:.2f}L", color="#888888", linestyle="--", linewidth=1.2)
    ax1.set_yscale("log")
    ax1.set_ylabel("NAV (₹ Lakhs, Log)")
    ax1.set_title("Dual-Sleeve V4 Comparison: Live Baseline vs Cushion Graduation (50% ML 22d + 50% Mom V4)")
    ax1.grid(alpha=0.2)
    ax1.legend(loc="upper left", fontsize=9)

    ax2 = axes[1]
    for lbl, s in nav_map.items():
        dd = (s / s.cummax() - 1.0) * 100.0
        ax2.plot(dd.index, dd, label=f"{lbl} (Max {dd.min():.1f}%)", color=colors.get(lbl, "#ffffff"), linewidth=1.6)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.2)
    ax2.legend(loc="lower left", fontsize=8.5)

    ax3 = axes[2]
    yr_df = calendar_returns_table({**nav_map, "Nifty_50": nifty_nav})
    x = np.arange(len(yr_df))
    w = 0.25
    for idx_k, lbl in enumerate(nav_map.keys()):
        ax3.bar(x + (idx_k - 1) * w, yr_df[lbl], width=w, label=lbl, color=colors.get(lbl, "#ffffff"))
    ax3.axhline(0, color="#ffffff", linewidth=0.8, alpha=0.5)
    ax3.set_xticks(x)
    ax3.set_xticklabels(yr_df["year"].astype(str), fontsize=9)
    ax3.set_ylabel("Annual Return (%)")
    ax3.grid(axis="y", alpha=0.2)
    ax3.legend(loc="upper right", ncol=3, fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4A: Final Dual-Sleeve V4 Backtest (1:1 Live Parity + Cushion Toggle).")
    parser.add_argument("--start-date", default="2021-01-01", help="Backtest start date (YYYY-MM-DD)")
    parser.add_argument("--capital", type=float, default=None, help="Initial capital in INR (default 500000)")
    parser.add_argument("--slippage", type=float, default=None, help="One-way slippage (default 0.0015)")
    parser.add_argument("--cash-yield", type=float, default=0.0, help="Idle cash yield p.a. (0.0 matches live Step 4B; 0.06 for Liquid Bees)")
    parser.add_argument("--no-rebalance", action="store_true", help="Disable annual Jan-1 50/50 rebalance")
    parser.add_argument("--mom-cushion-pct", type=float, default=0.0, help="Mom V4 cushion graduation threshold (e.g. 0.25 for +25%, 0.0 = live baseline)")
    parser.add_argument("--mom-cushion-sma", type=int, default=125, choices=list(SUPPORTED_CUSHION_SMAS), help="Slow SMA once cushioned (default 125)")
    parser.add_argument("--compare-cushion", action="store_true", help="Also run side-by-side comparison: Baseline vs Cush25_125DMA vs Cush30_200DMA")
    args = parser.parse_args()

    cfg = load_config(args.capital, args.slippage, args.mom_cushion_pct, args.mom_cushion_sma)
    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
    benchmark_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET))

    benchmark_df = benchmark_df.sort_values("date").reset_index(drop=True)
    benchmark_df["sma50"] = benchmark_df["close"].rolling(50, min_periods=50).mean()
    nifty_above_50 = set(benchmark_df.loc[benchmark_df["close"] > benchmark_df["sma50"], "date"])

    all_sig_dates = sorted(signals_df["date"].unique())
    start_ts = pd.Timestamp(args.start_date).normalize()
    dates_to_process = [d for d in all_sig_dates if d >= start_ts]
    if not dates_to_process:
        raise ValueError("No signal dates available on or after --start-date.")

    sector_map = (
        signals_df.drop_duplicates("symbol", keep="last")
        .set_index("symbol")["sector"]
        .to_dict()
    )
    symbols = sorted(signals_df["symbol"].unique())
    ohlc_map, mom_by_date = load_market_data(symbols, sector_map, set(dates_to_process))
    sig_by_date = {
        dt: grp.sort_values("ev_score", ascending=False)
        for dt, grp in signals_df.loc[signals_df["date"].isin(dates_to_process)].groupby("date")
    }

    # Primary Backtest Run
    res = run_backtest(
        cfg=cfg,
        dates_to_process=dates_to_process,
        nifty_above_50=nifty_above_50,
        sig_by_date=sig_by_date,
        ohlc_map=ohlc_map,
        mom_by_date=mom_by_date,
        annual_rebalance=not args.no_rebalance,
        cash_yield_pa=args.cash_yield,
    )

    eq_df = res["equity_df"]
    tr_df = res["trades_df"]
    rb_df = res["rebal_df"]
    open_df = res["open_df"]

    dt_idx = pd.to_datetime(eq_df["date"])
    comb_nav = pd.Series(eq_df["nav"].to_numpy(), index=dt_idx, name="Dual_V4")
    ml_nav = pd.Series(eq_df["nav_ml"].to_numpy(), index=dt_idx, name="ML_22d")
    mom_nav = pd.Series(eq_df["nav_mom"].to_numpy(), index=dt_idx, name="Mom_V4")
    ml_wt = pd.Series(eq_df["ml_weight_pct"].to_numpy(), index=dt_idx, name="ML_Weight")

    b_sub = benchmark_df.set_index("date")["close"].reindex(dt_idx).ffill().bfill()
    nifty_nav = pd.Series((b_sub.to_numpy() / b_sub.iloc[0]) * float(cfg["initial_capital"]), index=dt_idx, name="Nifty_50")

    ml_tr = tr_df[tr_df["sleeve"] == SLEEVE_ML] if not tr_df.empty else tr_df
    mom_tr = tr_df[tr_df["sleeve"] == SLEEVE_MOM] if not tr_df.empty else tr_df

    mode_lbl = (
        f"Cush{int(round(cfg['mom_cushion_pct']*100))}_{cfg['mom_cushion_sma']}DMA"
        if cfg["mom_cushion_pct"] > 0
        else "Live_Baseline_SF45"
    )

    summary_df = pd.DataFrame(
        [
            summarize_series(f"Dual_Sleeve_V4 ({mode_lbl})", comb_nav, tr_df),
            summarize_series("ML_22d (Sleeve A)", ml_nav, ml_tr),
            summarize_series(f"Mom_V4 ({mode_lbl})", mom_nav, mom_tr),
            summarize_series("Nifty_50", nifty_nav, None),
        ]
    )
    yearly_df = calendar_returns_table({"Dual_V4": comb_nav, "ML_22d": ml_nav, "Mom_V4": mom_nav, "Nifty_50": nifty_nav})

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(ARTIFACTS_DIR / "final_backtest_summary.csv", index=False)
    yearly_df.to_csv(ARTIFACTS_DIR / "final_backtest_yearly.csv", index=False)
    tr_df.to_csv(ARTIFACTS_DIR / "final_backtest_trades.csv", index=False)
    open_df.to_csv(ARTIFACTS_DIR / "final_backtest_open_positions.csv", index=False)
    rb_df.to_csv(ARTIFACTS_DIR / "final_backtest_rebalances.csv", index=False)
    eq_df.to_csv(ARTIFACTS_DIR / "final_backtest_equity_curve.csv", index=False)
    plot_final_chart(comb_nav, ml_wt, nifty_nav, yearly_df, rb_df, mode_lbl, ARTIFACTS_DIR / "final_backtest_chart.png")

    print(f"\n=== FINAL DUAL-SLEEVE V4 BACKTEST [{mode_lbl}] ({dt_idx.iloc[0].date()} -> {dt_idx.iloc[-1].date()}) ===")
    print(summary_df.to_string(index=False))
    print("\n=== CALENDAR YEAR RETURNS (%) ===")
    print(yearly_df.to_string(index=False))
    if not rb_df.empty:
        print("\n=== ANNUAL REBALANCE EVENTS ===")
        print(rb_df.to_string(index=False))

    # Optional Side-by-Side Comparison: Baseline vs Cush25_125DMA vs Cush30_200DMA
    if args.compare_cushion:
        comp_specs = [
            ("Baseline_Live", 0.0, 125),
            ("Cush25_125DMA", 0.25, 125),
            ("Cush30_200DMA", 0.30, 200),
        ]
        comp_rows = []
        nav_map: dict[str, pd.Series] = {}
        for lbl, cp, cs in comp_specs:
            c_cfg = {**cfg, "mom_cushion_pct": cp, "mom_cushion_sma": cs}
            r_c = run_backtest(
                cfg=c_cfg,
                dates_to_process=dates_to_process,
                nifty_above_50=nifty_above_50,
                sig_by_date=sig_by_date,
                ohlc_map=ohlc_map,
                mom_by_date=mom_by_date,
                annual_rebalance=not args.no_rebalance,
                cash_yield_pa=args.cash_yield,
            )
            e_c = r_c["equity_df"]
            t_c = r_c["trades_df"]
            s_c = pd.Series(e_c["nav"].to_numpy(), index=pd.to_datetime(e_c["date"]), name=lbl)
            nav_map[lbl] = s_c
            row_m = summarize_series(lbl, s_c, t_c)
            # Add Mom-only 60d re-entries & 2024-26 OOS CAGR/DD for quick audit
            row_m["mom_reentries_60d"] = count_reentries_60d(t_c, SLEEVE_MOM)
            sub_oos = s_c[s_c.index >= pd.Timestamp("2024-01-01")]
            if len(sub_oos) > 20:
                yrs_oos = (sub_oos.index[-1] - sub_oos.index[0]).days / 365.25
                row_m["oos_24_26_cagr"] = round(((sub_oos.iloc[-1] / sub_oos.iloc[0]) ** (1.0 / yrs_oos) - 1.0) * 100.0, 2)
                row_m["oos_24_26_dd"] = round(float((sub_oos / sub_oos.cummax() - 1.0).min()) * 100.0, 2)
            comp_rows.append(row_m)

        comp_df = pd.DataFrame(comp_rows)
        comp_df.to_csv(ARTIFACTS_DIR / "final_backtest_cushion_comparison.csv", index=False)
        plot_cushion_comparison(nav_map, nifty_nav, comp_df, ARTIFACTS_DIR / "final_backtest_cushion_comparison.png")
        print("\n=== DUAL-SLEEVE SIDE-BY-SIDE COMPARISON (BASELINE VS CUSHION) ===")
        print(comp_df.to_string(index=False))

    print(f"\nClosed trades: {len(tr_df)} | Open positions: {len(open_df)} | Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
