"""
Step 4A — Final Dual-Sleeve V4 Backtest (Finalized Mom V4: 2Stg_20D25_50D50_Cap20)

Default Production Strategy (50% ML 22d / 50% Mom V4, ₹5,00,000 initial):
  - Sleeve A (ML 22d):
      * 6 slots, max 2/sector, p_hit >= 0.22, ev_score > 0, pred_mae >= -0.095,
        med_to_20_cr >= 5 Cr, ranked by ev_score descending.
      * Exits: -8% Hard SL, +20% Target, Day-22 Close ("time").
  - Sleeve B (Mom V4 — Finalized 2Stg_10s_Cap20):
      * 10 slots, max 2/sector, Nifty > 50 DMA for new entries, sessions >= 250,
        Close > 50 & 200 DMA, Close >= 80% of 52W High, 6M ret > 0, med_to_20_cr >= 10 Cr,
        ranked by (0.5*ret_6m + 0.5*ret_3m) / (vol_6m + 0.05).
      * 3-Stage Exit Lifecycle (pass --baseline-mom to revert to legacy Stage-0 only):
          - Hard SL: -8% GTT intraday stop from entry price.
          - Stage 0 (EOD net return < +20%):
              2 consecutive closes below 50 DMA or >=2% below 50 DMA (next open);
              ScoreFade 45% vs #1 unheld eligible leader after >=5 sessions held (next open).
          - Stage 1 (EOD net return >= +20% after costs):
              Disable ScoreFade 45%; trail on prior 25-day Lowest Low (Close < Low25 -> next open).
          - Stage 2 (EOD net return >= +50% after costs):
              Widen trail to prior 50-day Lowest Low (Close < Low50 -> next open).
      * Mandatory Single-Position Cap (20% of Mom V4 Sleeve NAV = ~10% Total Portfolio):
          If EOD weight > 20.4% (2% deadband), excess shares are trimmed at next open
          with exact Zerodha sell costs + ₹15.93 DP and recycled into new leaders.
  - Annual 50/50 Rebalance (default ON; disable with --no-rebalance):
      * 1st trading session of each new calendar year if |ML_wt - 50%| >= 5%.
      * Transfers idle cash first (0 cost), trims open positions pro-rata only if needed.
  - Exact Zerodha Delivery Costs:
      * Buy:  0.10% STT + 0.015% Stamp + 0.0035% Exch/SEBI + 18% GST + 15 bps slippage.
      * Sell: 0.10% STT + 0.0035% Exch/SEBI + 18% GST + 15 bps slippage + ₹15.93 DP.

Outputs (in artifacts/):
  - final_backtest_summary.csv
  - final_backtest_yearly.csv         (includes True TWR per sleeve adjusted for Jan-1 rebalances)
  - final_backtest_trades.csv
  - final_backtest_open_positions.csv
  - final_backtest_rebalances.csv
  - final_backtest_equity_curve.csv
  - final_backtest_chart.png
  - (with --compare-baseline) final_backtest_v4_vs_baseline.csv & .png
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
SUPPORTED_CUSHION_DONCH = (20, 25, 30, 40, 50)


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
    mom_cushion_pct: float = 0.20,
    mom_cushion_type: str = "donch",
    mom_cushion_sma: int = 125,
    mom_cushion_donch: int = 25,
    mom_cushion_hw: float = 0.22,
    mom_stage2_pct: float = 0.50,
    mom_stage2_type: str = "donch",
    mom_stage2_sma: int = 200,
    mom_stage2_donch: int = 50,
    mom_pos_cap: float = 0.20,
) -> dict:
    s3 = json.loads(STEP3_CONFIG.read_text()) if STEP3_CONFIG.exists() else {}
    s4 = json.loads(STEP4_CONFIG.read_text()) if STEP4_CONFIG.exists() else {}

    cfg = {
        "strategy": "dual_sleeve_50_50_v4_2stg_cap20",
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
        # Sleeve B: Mom V4 (Finalized 2Stg_10s_Cap20)
        "mom_max_positions": 10,
        "mom_max_per_sector": 2,
        "stop_pct_mom": 0.08,
        "min_turnover_cr_mom": 10.0,
        "sma50_exit_days": 2,
        "sma50_exit_buffer_pct": 0.02,
        "mom_score_fade_ratio": 0.45,
        "mom_min_hold_days": 5,
        # Finalized 2-Stage Donchian Cushion & 20% Sleeve Cap
        "mom_cushion_pct": float(mom_cushion_pct),
        "mom_cushion_type": str(mom_cushion_type),
        "mom_cushion_sma": int(mom_cushion_sma),
        "mom_cushion_donch": int(mom_cushion_donch),
        "mom_cushion_hw": float(mom_cushion_hw),
        "mom_stage2_pct": float(mom_stage2_pct),
        "mom_stage2_type": str(mom_stage2_type),
        "mom_stage2_sma": int(mom_stage2_sma),
        "mom_stage2_donch": int(mom_stage2_donch),
        "mom_pos_cap": float(mom_pos_cap),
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
    Each ohlc_map[sym][dt] tuple stores:
      (0: open, 1: high, 2: low, 3: close, 4: sma50, 5: mom_score,
       6: sma75, 7: sma100, 8: sma125, 9: sma150, 10: sma200,
       11: low20, 12: low25, 13: low30, 14: low40, 15: low50)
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
        low = df["low"].astype(float)

        sma50 = close.rolling(50, min_periods=50).mean()
        sma75 = close.rolling(75, min_periods=75).mean()
        sma100 = close.rolling(100, min_periods=100).mean()
        sma125 = close.rolling(125, min_periods=125).mean()
        sma150 = close.rolling(150, min_periods=150).mean()
        sma200 = close.rolling(200, min_periods=200).mean()

        low20 = low.rolling(20, min_periods=20).min().shift(1)
        low25 = low.rolling(25, min_periods=25).min().shift(1)
        low30 = low.rolling(30, min_periods=30).min().shift(1)
        low40 = low.rolling(40, min_periods=40).min().shift(1)
        low50 = low.rolling(50, min_periods=50).min().shift(1)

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
        df["low20"] = low20
        df["low25"] = low25
        df["low30"] = low30
        df["low40"] = low40
        df["low50"] = low50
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
                float(row.low20) if np.isfinite(row.low20) else np.nan,
                float(row.low25) if np.isfinite(row.low25) else np.nan,
                float(row.low30) if np.isfinite(row.low30) else np.nan,
                float(row.low40) if np.isfinite(row.low40) else np.nan,
                float(row.low50) if np.isfinite(row.low50) else np.nan,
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
    open_eq_pre: float,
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
                base_eq = max(open_eq_pre - net_pnl, 1.0)
                closed_trades.append(
                    {
                        "trade_id": p["trade_id"],
                        "sleeve": over_sleeve,
                        "entry_date": p["entry_date"],
                        "exit_date": dt_str,
                        "symbol": p["symbol"],
                        "sector": p["sector"],
                        "qty": sell_qty,
                        "entry_px": p["entry_px"],
                        "exit_px": round(px, 2),
                        "days_held": p["days_held"] + 1,
                        "cushion_stage": int(p.get("cushion_stage", 0)),
                        "exit_reason": "annual_rebal_trim",
                        "entry_score": p.get("score"),
                        "gross_pnl": round(gross_pnl, 2),
                        "total_cost": round(alloc_buy_cost + sell_cost, 2),
                        "net_pnl": round(net_pnl, 2),
                        "net_ret": round(net_pnl / cost_basis, 5) if cost_basis > 0 else 0.0,
                        "port_mult": (base_eq + net_pnl) / base_eq,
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
    cash_yield_pa: float = 0.06,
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

    cush_pct = float(cfg.get("mom_cushion_pct", 0.20))
    cush_type = str(cfg.get("mom_cushion_type", "donch"))
    cush_sma = int(cfg.get("mom_cushion_sma", 125))
    cush_donch = int(cfg.get("mom_cushion_donch", 25))
    cush_hw = float(cfg.get("mom_cushion_hw", 0.22))

    s2_pct = float(cfg.get("mom_stage2_pct", 0.50))
    s2_type = str(cfg.get("mom_stage2_type", "donch"))
    s2_sma = int(cfg.get("mom_stage2_sma", 200))
    s2_donch = int(cfg.get("mom_stage2_donch", 50))
    mom_pos_cap = float(cfg.get("mom_pos_cap", 0.20))

    sma_idx_map = {75: 6, 100: 7, 125: 8, 150: 9, 200: 10}
    donch_idx_map = {20: 11, 25: 12, 30: 13, 40: 14, 50: 15}
    s1_sma_idx = sma_idx_map.get(cush_sma, 8)
    s1_donch_idx = donch_idx_map.get(cush_donch, 12)
    s2_sma_idx = sma_idx_map.get(s2_sma, 10)
    s2_donch_idx = donch_idx_map.get(s2_donch, 15)

    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0 if cash_yield_pa > 0 else 0.0

    closed_trades: list[dict] = []
    equity_rows: list[dict] = []
    rebal_rows: list[dict] = []
    total_cash_yield_earned = 0.0
    max_mom_pos_wt_pct = 0.0
    cap_trims_count = 0
    next_tid = 1
    prev_dt: pd.Timestamp | None = None

    for idx, dt in enumerate(dates_to_process):
        dt_str = str(dt.date())

        if idx > 0 and daily_cash_rate > 0.0:
            if state["cash_ml"] > 0:
                inc = state["cash_ml"] * daily_cash_rate
                state["cash_ml"] += inc
                total_cash_yield_earned += inc
            if state["cash_mom"] > 0:
                inc = state["cash_mom"] * daily_cash_rate
                state["cash_mom"] += inc
                total_cash_yield_earned += inc

        open_eq_pre = (
            open_sleeve_equity(state["cash_ml"], state["open_positions"], SLEEVE_ML, ohlc_map, dt)
            + open_sleeve_equity(state["cash_mom"], state["open_positions"], SLEEVE_MOM, ohlc_map, dt)
        )

        # 1A. Execute pending next-open SELL orders & Mom V4 Position-Cap Trims FIRST
        remaining_open = []
        for pos in state["open_positions"]:
            if not pos.get("exit_next_open") and int(pos.get("pending_trim_qty", 0)) <= 0:
                remaining_open.append(pos)
                continue
            sleeve = SLEEVE_ML if pos["sleeve"] == SLEEVE_ML else SLEEVE_MOM
            cash_key = "cash_ml" if sleeve == SLEEVE_ML else "cash_mom"
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                remaining_open.append(pos)
                continue

            open_px = bar[0]
            if pos.get("exit_next_open"):
                pos["days_held"] += 1
                sell_qty = pos["qty"]
                sell_notional = sell_qty * open_px
                sell_cost = calc_sell_cost(sell_notional, slip, dp_charge)
                state[cash_key] += sell_notional - sell_cost

                entry_notional = sell_qty * pos["entry_px"]
                cost_basis = entry_notional + pos["buy_cost"]
                gross_pnl = sell_notional - entry_notional
                net_pnl = (sell_notional - sell_cost) - cost_basis
                base_eq = max(open_eq_pre - net_pnl, 1.0)
                reason = pos.get("exit_reason") or "sma50_v4_exit"
                closed_trades.append(
                    {
                        "trade_id": pos["trade_id"],
                        "sleeve": sleeve,
                        "entry_date": pos["entry_date"],
                        "exit_date": dt_str,
                        "symbol": pos["symbol"],
                        "sector": pos["sector"],
                        "qty": sell_qty,
                        "entry_px": pos["entry_px"],
                        "exit_px": round(open_px, 2),
                        "days_held": pos["days_held"],
                        "cushion_stage": int(pos.get("cushion_stage", 0)),
                        "exit_reason": reason,
                        "entry_score": pos.get("score"),
                        "gross_pnl": round(gross_pnl, 2),
                        "total_cost": round(pos["buy_cost"] + sell_cost, 2),
                        "net_pnl": round(net_pnl, 2),
                        "net_ret": round(net_pnl / cost_basis, 5) if cost_basis > 0 else 0.0,
                        "port_mult": (base_eq + net_pnl) / base_eq,
                    }
                )
            else:
                sell_qty = min(pos["qty"] - 1, int(pos.get("pending_trim_qty", 0)))
                pos["pending_trim_qty"] = 0
                if sell_qty > 0:
                    orig_qty = pos["qty"]
                    sell_notional = sell_qty * open_px
                    sell_cost = calc_sell_cost(sell_notional, slip, dp_charge)
                    state[cash_key] += sell_notional - sell_cost

                    alloc_buy_cost = pos["buy_cost"] * (sell_qty / orig_qty)
                    pos["buy_cost"] = round(pos["buy_cost"] - alloc_buy_cost, 2)
                    pos["qty"] -= sell_qty
                    cap_trims_count += 1

                    entry_notional = sell_qty * pos["entry_px"]
                    cost_basis = entry_notional + alloc_buy_cost
                    gross_pnl = sell_notional - entry_notional
                    net_pnl = (sell_notional - sell_cost) - cost_basis
                    base_eq = max(open_eq_pre - net_pnl, 1.0)
                    closed_trades.append(
                        {
                            "trade_id": pos["trade_id"],
                            "sleeve": sleeve,
                            "entry_date": pos["entry_date"],
                            "exit_date": dt_str,
                            "symbol": pos["symbol"],
                            "sector": pos["sector"],
                            "qty": sell_qty,
                            "entry_px": pos["entry_px"],
                            "exit_px": round(open_px, 2),
                            "days_held": pos["days_held"] + 1,
                            "cushion_stage": int(pos.get("cushion_stage", 0)),
                            "exit_reason": "pos_cap_trim",
                            "entry_score": pos.get("score"),
                            "gross_pnl": round(gross_pnl, 2),
                            "total_cost": round(alloc_buy_cost + sell_cost, 2),
                            "net_pnl": round(net_pnl, 2),
                            "net_ret": round(net_pnl / cost_basis, 5) if cost_basis > 0 else 0.0,
                            "port_mult": (base_eq + net_pnl) / base_eq,
                        }
                    )
                remaining_open.append(pos)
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
                        over_slv, state, need, ohlc_map, dt, dt_str, slip, dp_charge, closed_trades, tot_eq_o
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

        # 1B. Execute pending BUY orders from prior close at today's Open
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
                    "trade_id": next_tid,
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
                    "highest_close": round(open_px, 2),
                    "last_sma50": round(sma50, 2) if np.isfinite(sma50) else None,
                    "last_mom_score": round(mom_sc, 2) if np.isfinite(mom_sc) else None,
                    "score": order.get("score"),
                    "cushion_stage": 0,
                    "below_sma50_streak": 0,
                    "exit_next_open": False,
                    "exit_reason": None,
                    "pending_trim_qty": 0,
                }
            )
            next_tid += 1
        state["pending_buys"] = []

        # 2. Mark open positions against today's OHLC and process intraday / EOD exits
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
            if c > pos["highest_close"]:
                pos["highest_close"] = round(c, 2)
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
                base_eq = max(open_eq_pre - net_pnl, 1.0)
                closed_trades.append(
                    {
                        "trade_id": pos["trade_id"],
                        "sleeve": sleeve,
                        "entry_date": pos["entry_date"],
                        "exit_date": dt_str,
                        "symbol": pos["symbol"],
                        "sector": pos["sector"],
                        "qty": pos["qty"],
                        "entry_px": pos["entry_px"],
                        "exit_px": round(exit_px, 2),
                        "days_held": pos["days_held"],
                        "cushion_stage": int(pos.get("cushion_stage", 0)),
                        "exit_reason": reason,
                        "entry_score": pos.get("score"),
                        "gross_pnl": round(gross_pnl, 2),
                        "total_cost": round(pos["buy_cost"] + sell_cost, 2),
                        "net_pnl": round(net_pnl, 2),
                        "net_ret": round(net_pnl / cost_basis, 5) if cost_basis > 0 else 0.0,
                        "port_mult": (base_eq + net_pnl) / base_eq,
                    }
                )
            else:
                if sleeve == SLEEVE_MOM:
                    # Check Stage 1 & Stage 2 Cushion Graduation on EOD close net return
                    if cush_pct > 0.0 and (pos["cushion_stage"] == 0 or (s2_pct > 0.0 and pos["cushion_stage"] < 2)):
                        est_sn = pos["qty"] * c
                        est_sc = calc_sell_cost(est_sn, slip, dp_charge)
                        cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                        net_r = (est_sn - est_sc - cb) / cb if cb > 0 else 0.0
                        if pos["cushion_stage"] == 0 and net_r >= cush_pct:
                            pos["cushion_stage"] = 1
                            pos["below_sma50_streak"] = 0
                        if s2_pct > 0.0 and pos["cushion_stage"] == 1 and net_r >= s2_pct:
                            pos["cushion_stage"] = 2
                            pos["below_sma50_streak"] = 0

                    # Active Trend Exit based on cushion_stage
                    stg = pos["cushion_stage"]
                    if stg == 0:
                        if np.isfinite(sma50):
                            if c < sma50:
                                pos["below_sma50_streak"] = int(pos.get("below_sma50_streak", 0)) + 1
                                if pos["below_sma50_streak"] >= sma50_exit_days or c <= sma50 * (1.0 - sma50_exit_buffer):
                                    pos["exit_next_open"] = True
                                    pos["exit_reason"] = "sma50_v4_exit"
                            else:
                                pos["below_sma50_streak"] = 0
                    elif stg == 1:
                        if cush_type == "donch":
                            d_low = bar[s1_donch_idx]
                            if np.isfinite(d_low) and c < d_low:
                                pos["exit_next_open"] = True
                                pos["exit_reason"] = f"cush1_donch{cush_donch}_exit"
                        elif cush_type == "hw_trail":
                            if c <= pos["highest_close"] * (1.0 - cush_hw):
                                pos["exit_next_open"] = True
                                pos["exit_reason"] = f"cush1_hw{int(round(cush_hw*100))}_exit"
                        else:
                            active_ma = bar[s1_sma_idx]
                            if np.isfinite(active_ma):
                                if c < active_ma:
                                    pos["below_sma50_streak"] = int(pos.get("below_sma50_streak", 0)) + 1
                                    if pos["below_sma50_streak"] >= sma50_exit_days or c <= active_ma * (1.0 - sma50_exit_buffer):
                                        pos["exit_next_open"] = True
                                        pos["exit_reason"] = f"cush1_sma{cush_sma}_exit"
                                else:
                                    pos["below_sma50_streak"] = 0
                    else:  # stg == 2
                        if s2_type == "donch":
                            d_low = bar[s2_donch_idx]
                            if np.isfinite(d_low) and c < d_low:
                                pos["exit_next_open"] = True
                                pos["exit_reason"] = f"cush2_donch{s2_donch}_exit"
                        else:
                            active_ma = bar[s2_sma_idx]
                            if np.isfinite(active_ma):
                                if c < active_ma:
                                    pos["below_sma50_streak"] = int(pos.get("below_sma50_streak", 0)) + 1
                                    if pos["below_sma50_streak"] >= sma50_exit_days or c <= active_ma * (1.0 - sma50_exit_buffer):
                                        pos["exit_next_open"] = True
                                        pos["exit_reason"] = f"cush2_sma{s2_sma}_exit"
                                else:
                                    pos["below_sma50_streak"] = 0
                still_open.append(pos)

        state["open_positions"] = still_open

        # 2B. Mom V4 Relative ScoreFade 45% (Stage 0 only — disabled once cushion_stage >= 1)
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
            if pos.get("exit_next_open") or int(pos.get("cushion_stage", 0)) > 0 or int(pos.get("days_held", 0)) < mom_min_hold_days:
                continue
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            cur_score = bar[5] if bar is not None else np.nan
            if (not np.isfinite(cur_score)) or (cur_score <= 0.0) or (
                top_repl_score > 0.0 and cur_score < mom_score_fade_ratio * top_repl_score
            ):
                pos["exit_next_open"] = True
                pos["exit_reason"] = "score_fade_45"

        # 3. Record end-of-day NAV & enforce Mom V4 20% Single-Position Sleeve Cap
        inv_ml = sum(p["qty"] * p["last_close"] for p in state["open_positions"] if p["sleeve"] == SLEEVE_ML)
        inv_mom = sum(p["qty"] * p["last_close"] for p in mom_open_all)
        nav_ml = state["cash_ml"] + inv_ml
        nav_mom = state["cash_mom"] + inv_mom
        nav = nav_ml + nav_mom
        invested = inv_ml + inv_mom
        cash_tot = state["cash_ml"] + state["cash_mom"]

        if nav_mom > 0 and mom_open_all:
            cur_max_wt = max((p["qty"] * p["last_close"]) / nav_mom * 100.0 for p in mom_open_all)
            if cur_max_wt > max_mom_pos_wt_pct:
                max_mom_pos_wt_pct = cur_max_wt

        if mom_pos_cap > 0.0 and idx < len(dates_to_process) - 1 and nav_mom > 0:
            cap_rupees = mom_pos_cap * nav_mom
            for pos in mom_open_all:
                if pos.get("exit_next_open") or pos["last_close"] <= 0:
                    continue
                pos_val = pos["qty"] * pos["last_close"]
                if pos_val > cap_rupees * 1.02:
                    trim_q = int((pos_val - cap_rupees) // pos["last_close"])
                    if 0 < trim_q < pos["qty"]:
                        pos["pending_trim_qty"] = trim_q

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
            ) + sum(
                max(0.0, (p["pending_trim_qty"] * p["last_close"]) - calc_sell_cost(p["pending_trim_qty"] * p["last_close"], slip, dp_charge))
                for p in mom_staying
                if int(p.get("pending_trim_qty", 0)) > 0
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
        "cash_yield_earned": round(total_cash_yield_earned, 2),
        "max_mom_pos_wt_pct": round(max_mom_pos_wt_pct, 1),
        "cap_trims": cap_trims_count,
    }


def count_reentries_60d(tr: pd.DataFrame, sleeve_filter: str | None = None) -> int:
    if tr is None or tr.empty:
        return 0
    sub = tr[~tr["exit_reason"].isin(["annual_rebal_trim", "pos_cap_trim"])].copy()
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


def calc_honest_ex_top(nav: pd.Series, trades_df: pd.DataFrame, open_df: pd.DataFrame, slip: float, dp_charge: float) -> tuple[float, float]:
    """Computes Ex-Top-1 and Ex-Top-3 CAGR including BOTH closed trades (aggregated by trade_id) AND open MTM positions."""
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    tot_m = float(nav.iloc[-1] / nav.iloc[0])
    cagr = (tot_m ** (1.0 / years) - 1.0) * 100.0

    mult_by_tid: dict[int, float] = {}
    if trades_df is not None and not trades_df.empty and "trade_id" in trades_df.columns:
        for tid, grp in trades_df.groupby("trade_id"):
            mult_by_tid[int(tid)] = float(np.prod(grp["port_mult"].to_numpy()))

    final_eq = float(nav.iloc[-1])
    if open_df is not None and not open_df.empty:
        for r in open_df.itertuples(index=False):
            sn = r.qty * r.last_close
            sc = calc_sell_cost(sn, slip, dp_charge)
            cb = r.qty * r.entry_px + r.buy_cost
            pnl = (sn - sc) - cb
            beq = max(final_eq - pnl, 1.0)
            om = (beq + pnl) / beq
            tid = int(r.trade_id)
            mult_by_tid[tid] = mult_by_tid.get(tid, 1.0) * om

    if len(mult_by_tid) <= 3:
        return round(cagr, 2), round(cagr, 2)

    sorted_m = sorted(mult_by_tid.values(), reverse=True)
    t1m = max(sorted_m[0], 1.0)
    t3m = float(np.prod([max(x, 1.0) for x in sorted_m[:3]]))
    ex1 = (max(tot_m / t1m, 1e-6) ** (1.0 / years) - 1.0) * 100.0
    ex3 = (max(tot_m / t3m, 1e-6) ** (1.0 / years) - 1.0) * 100.0
    return round(ex1, 2), round(ex3, 2)


def calc_quarterly_stats(nav: pd.Series, trades_df: pd.DataFrame | None = None) -> tuple[int, float, int]:
    q_end = nav.groupby(nav.index.to_period("Q")).last().dropna()
    q_rets = q_end.pct_change().dropna() * 100.0
    neg_q_nav = int((q_rets < 0.0).sum())
    worst_q_nav = round(float(q_rets.min()), 2) if len(q_rets) else 0.0
    neg_q_real = 0
    if trades_df is not None and not trades_df.empty:
        t_tmp = trades_df.copy()
        t_tmp["qtr"] = pd.to_datetime(t_tmp["exit_date"]).dt.to_period("Q")
        neg_q_real = int((t_tmp.groupby("qtr")["net_pnl"].sum() < 0.0).sum())
    return neg_q_nav, worst_q_nav, neg_q_real


def summarize_series(name: str, nav: pd.Series, trades_df: pd.DataFrame | None = None) -> dict:
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1.0 / years) - 1.0
    rets = nav.pct_change().fillna(0.0)
    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = (float(rets.mean()) * 252.0) / vol if vol > 0 else 0.0
    max_dd = float((nav / nav.cummax() - 1.0).min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0
    neg_q_nav, worst_q_nav, neg_q_real = calc_quarterly_stats(nav, trades_df)

    n_tr, wr, avg_w, avg_l, avg_h, tot_cost, re60 = "", "", "", "", "", "", ""
    if trades_df is not None and not trades_df.empty:
        tr = trades_df[~trades_df["exit_reason"].isin(["annual_rebal_trim", "pos_cap_trim"])]
        n_tr = len(tr)
        if n_tr > 0:
            wins = tr[tr["net_pnl"] > 0]["net_ret"] * 100.0
            losses = tr[tr["net_pnl"] <= 0]["net_ret"] * 100.0
            wr = round(len(wins) / n_tr * 100.0, 1)
            avg_w = round(float(wins.mean()), 2) if len(wins) else 0.0
            avg_l = round(float(losses.mean()), 2) if len(losses) else 0.0
            avg_h = round(float(tr["days_held"].mean()), 1)
            tot_cost = round(float(trades_df["total_cost"].sum()) / 1e5, 2)
            re60 = count_reentries_60d(trades_df)

    return {
        "portfolio": name,
        "start_lakhs": round(float(nav.iloc[0]) / 1e5, 2),
        "final_lakhs": round(float(nav.iloc[-1]) / 1e5, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "neg_q_nav": neg_q_nav,
        "worst_q_nav": worst_q_nav,
        "neg_q_real": neg_q_real if trades_df is not None else "",
        "trades": n_tr,
        "win_rate_pct": wr,
        "avg_win_pct": avg_w,
        "avg_loss_pct": avg_l,
        "avg_hold_days": avg_h,
        "reentries_60d": re60,
        "total_cost_lakhs": tot_cost,
    }


def calendar_returns_table(
    series_map: dict[str, pd.Series],
    rebal_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Computes calendar-year returns AND True Time-Weighted Returns (TWR) for ML_22d & Mom_V4 adjusted for Jan-1 rebalances."""
    df = pd.DataFrame(series_map)
    rb_map: dict[int, tuple[str, float]] = {}
    if rebal_df is not None and not rebal_df.empty:
        for r in rebal_df.itertuples(index=False):
            rb_map[pd.Timestamp(r.date).year] = (str(r.direction), float(r.amount_moved))

    rows = []
    for yr in sorted(df.index.year.unique()):
        sub = df[df.index.year == yr]
        prev = df[df.index.year < yr]
        row: dict = {"year": int(yr)}
        for col in df.columns:
            start_val = prev[col].iloc[-1] if len(prev) > 0 else sub[col].iloc[0]
            end_val = sub[col].iloc[-1]
            row[col] = round((end_val / start_val - 1.0) * 100.0, 2)

        if "ML_22d" in df.columns and "Mom_V4" in df.columns:
            s_ml = prev["ML_22d"].iloc[-1] if len(prev) > 0 else sub["ML_22d"].iloc[0]
            s_mom = prev["Mom_V4"].iloc[-1] if len(prev) > 0 else sub["Mom_V4"].iloc[0]
            if yr in rb_map:
                direction, amt = rb_map[yr]
                if direction.startswith(SLEEVE_ML):
                    s_ml = max(s_ml - amt, 1.0)
                    s_mom = s_mom + amt
                else:
                    s_ml = s_ml + amt
                    s_mom = max(s_mom - amt, 1.0)
            row["ML_22d_TWR"] = round((sub["ML_22d"].iloc[-1] / s_ml - 1.0) * 100.0, 2)
            row["Mom_V4_TWR"] = round((sub["Mom_V4"].iloc[-1] / s_mom - 1.0) * 100.0, 2)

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
    ax1.set_title(f"Final Dual-Sleeve V4 Backtest — {title_suffix}")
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


def plot_v4_vs_baseline(
    nav_map: dict[str, pd.Series],
    nifty_nav: pd.Series,
    out_path: Path,
) -> None:
    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), gridspec_kw={"height_ratios": [2.2, 1.1, 1.1]})
    colors = {"Final_V4_2Stg_Cap20": "#00e676", "Legacy_Baseline_Live": "#ffd54f"}

    for lbl, s in nav_map.items():
        c = colors.get(lbl, "#29b6f6")
        axes[0].plot(s.index, s / 1e5, label=f"{lbl} -> ₹{s.iloc[-1]/1e5:.2f}L", color=c, linewidth=2.2)
        dd = (s / s.cummax() - 1.0) * 100.0
        axes[1].plot(dd.index, dd, label=f"{lbl} (Max {dd.min():.1f}%)", color=c, linewidth=1.6)

    axes[0].plot(nifty_nav.index, nifty_nav / 1e5, label=f"Nifty 50 -> ₹{nifty_nav.iloc[-1]/1e5:.2f}L", color="#888888", linestyle="--", linewidth=1.2)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("NAV (₹ Lakhs, Log)")
    axes[0].set_title("Dual-Sleeve V4: Finalized 2Stg_10s_Cap20 vs Legacy Baseline")
    axes[0].grid(alpha=0.2)
    axes[0].legend(loc="upper left", fontsize=9)

    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.2)
    axes[1].legend(loc="lower left", fontsize=8.5)

    yr_df = calendar_returns_table({**nav_map, "Nifty_50": nifty_nav})
    x = np.arange(len(yr_df))
    w = 0.35
    labels = list(nav_map.keys())
    for idx_k, lbl in enumerate(labels):
        offset = (idx_k - (len(labels) - 1) / 2.0) * w
        axes[2].bar(x + offset, yr_df[lbl], width=w, label=lbl, color=colors.get(lbl, "#29b6f6"))
    axes[2].axhline(0, color="#ffffff", linewidth=0.8, alpha=0.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(yr_df["year"].astype(str), fontsize=9)
    axes[2].set_ylabel("Annual Return (%)")
    axes[2].grid(axis="y", alpha=0.2)
    axes[2].legend(loc="upper right", ncol=2, fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 4A: Final Dual-Sleeve V4 Backtest (Finalized Mom V4: 2Stg_20D25_50D50_Cap20).")
    parser.add_argument("--start-date", default="2021-01-01", help="Backtest start date (YYYY-MM-DD)")
    parser.add_argument("--capital", type=float, default=None, help="Initial capital in INR (default 500000)")
    parser.add_argument("--slippage", type=float, default=None, help="One-way slippage (default 0.0015)")
    parser.add_argument("--cash-yield", type=float, default=0.06, help="Idle cash yield p.a. (default 0.06 Liquid Bees; 0.0 for uninvested cash)")
    parser.add_argument("--no-rebalance", action="store_true", help="Disable annual Jan-1 50/50 rebalance")
    # Finalized Mom V4 Defaults (2Stg_20D25_50D50_Cap20)
    parser.add_argument("--baseline-mom", action="store_true", help="Override to legacy Baseline Mom V4 (no cushion, uncapped)")
    parser.add_argument("--mom-cushion-pct", type=float, default=0.20, help="Stage 1 cushion threshold (default 0.20 = +20%)")
    parser.add_argument("--mom-cushion-type", choices=["donch", "sma", "hw_trail"], default="donch", help="Stage 1 exit type (default donch)")
    parser.add_argument("--mom-cushion-donch", type=int, default=25, choices=list(SUPPORTED_CUSHION_DONCH), help="Stage 1 Donchian lookback (default 25)")
    parser.add_argument("--mom-cushion-sma", type=int, default=125, choices=list(SUPPORTED_CUSHION_SMAS), help="Stage 1 Slow SMA (default 125)")
    parser.add_argument("--mom-cushion-hw", type=float, default=0.22, help="Stage 1 High-Water trail drop (default 0.22)")
    parser.add_argument("--mom-stage2-pct", type=float, default=0.50, help="Stage 2 cushion threshold (default 0.50 = +50%)")
    parser.add_argument("--mom-stage2-type", choices=["donch", "sma"], default="donch", help="Stage 2 exit type (default donch)")
    parser.add_argument("--mom-stage2-donch", type=int, default=50, choices=list(SUPPORTED_CUSHION_DONCH), help="Stage 2 Donchian lookback (default 50)")
    parser.add_argument("--mom-stage2-sma", type=int, default=200, choices=list(SUPPORTED_CUSHION_SMAS), help="Stage 2 Slow SMA (default 200)")
    parser.add_argument("--mom-pos-cap", type=float, default=0.20, help="Max Mom V4 sleeve single-position weight (default 0.20 = 20% sleeve / ~10% portfolio)")
    parser.add_argument("--exclude-symbols", default="", help="Comma-separated symbols to exclude (e.g. CUPID)")
    parser.add_argument("--compare-baseline", action="store_true", help="Also run Legacy Baseline side-by-side and export comparison CSV/PNG")
    args = parser.parse_args()

    if args.baseline_mom:
        args.mom_cushion_pct = 0.0
        args.mom_stage2_pct = 0.0
        args.mom_pos_cap = 0.0

    cfg = load_config(
        args.capital, args.slippage,
        args.mom_cushion_pct, args.mom_cushion_type, args.mom_cushion_sma, args.mom_cushion_donch, args.mom_cushion_hw,
        args.mom_stage2_pct, args.mom_stage2_type, args.mom_stage2_sma, args.mom_stage2_donch,
        args.mom_pos_cap,
    )
    excl_set = {s.strip().upper() for s in args.exclude_symbols.split(",") if s.strip()}

    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
    if excl_set:
        signals_df = signals_df[~signals_df["symbol"].isin(excl_set)].copy()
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
    symbols = [s for s in sorted(signals_df["symbol"].unique()) if s not in excl_set]
    ohlc_map, mom_by_date = load_market_data(symbols, sector_map, set(dates_to_process))
    sig_by_date = {
        dt: grp.sort_values("ev_score", ascending=False)
        for dt, grp in signals_df.loc[signals_df["date"].isin(dates_to_process)].groupby("date")
    }

    # Primary Backtest Run (Finalized 2Stg_20D25_50D50_Cap20 by default)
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

    if cfg["mom_cushion_pct"] > 0:
        c1 = f"D{cfg['mom_cushion_donch']}" if cfg["mom_cushion_type"] == "donch" else (
            f"HW{int(round(cfg['mom_cushion_hw']*100))}" if cfg["mom_cushion_type"] == "hw_trail" else f"S{cfg['mom_cushion_sma']}"
        )
        if cfg["mom_stage2_pct"] > 0:
            c2 = f"D{cfg['mom_stage2_donch']}" if cfg["mom_stage2_type"] == "donch" else f"S{cfg['mom_stage2_sma']}"
            mode_lbl = f"2Stg_{int(round(cfg['mom_cushion_pct']*100))}{c1}_{int(round(cfg['mom_stage2_pct']*100))}{c2}"
        else:
            mode_lbl = f"Cush{int(round(cfg['mom_cushion_pct']*100))}_{c1}"
    else:
        mode_lbl = "Legacy_Baseline_SF45"
    if cfg["mom_pos_cap"] > 0:
        mode_lbl += f"_Cap{int(round(cfg['mom_pos_cap']*100))}"
    if excl_set:
        mode_lbl += f"_Ex{'_'.join(sorted(excl_set))}"

    summary_df = pd.DataFrame(
        [
            summarize_series(f"Dual_Sleeve_V4 ({mode_lbl})", comb_nav, tr_df),
            summarize_series("ML_22d (Sleeve A)", ml_nav, ml_tr),
            summarize_series(f"Mom_V4 ({mode_lbl})", mom_nav, mom_tr),
            summarize_series("Nifty_50", nifty_nav, None),
        ]
    )
    yearly_df = calendar_returns_table(
        {"Dual_V4": comb_nav, "ML_22d": ml_nav, "Mom_V4": mom_nav, "Nifty_50": nifty_nav},
        rebal_df=rb_df,
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(ARTIFACTS_DIR / "final_backtest_summary.csv", index=False)
    yearly_df.to_csv(ARTIFACTS_DIR / "final_backtest_yearly.csv", index=False)
    tr_df.to_csv(ARTIFACTS_DIR / "final_backtest_trades.csv", index=False)
    open_df.to_csv(ARTIFACTS_DIR / "final_backtest_open_positions.csv", index=False)
    rb_df.to_csv(ARTIFACTS_DIR / "final_backtest_rebalances.csv", index=False)
    eq_df.to_csv(ARTIFACTS_DIR / "final_backtest_equity_curve.csv", index=False)
    plot_final_chart(comb_nav, ml_wt, nifty_nav, yearly_df, rb_df, mode_lbl, ARTIFACTS_DIR / "final_backtest_chart.png")

    realised_pnl = float(tr_df["net_pnl"].sum()) if not tr_df.empty else 0.0
    unrealised_pnl = (
        float(((open_df["last_close"] - open_df["entry_px"]) * open_df["qty"] - open_df["buy_cost"]).sum())
        if not open_df.empty else 0.0
    )
    reconciled_nav = float(cfg["initial_capital"]) + realised_pnl + unrealised_pnl + float(res["cash_yield_earned"])
    ex1, ex3 = calc_honest_ex_top(comb_nav, tr_df, open_df, float(cfg["slippage_one_way"]), float(cfg["dp_charge"]))

    print(f"\n=== FINAL DUAL-SLEEVE V4 BACKTEST [{mode_lbl}] ({dt_idx.iloc[0].date()} -> {dt_idx.iloc[-1].date()}) ===")
    print(summary_df.to_string(index=False))
    print(f"\nHonest Ex-Top-1 / Ex-Top-3 CAGR (Closed + Open): {ex1:.2f}% / {ex3:.2f}% | Max Mom Pos Wt: {res['max_mom_pos_wt_pct']:.1f}% | Cap Trims: {res['cap_trims']}")
    print(
        f"Accounting Check: Init ₹{cfg['initial_capital']:,.2f} + Realised ₹{realised_pnl:,.2f} "
        f"+ Unrealised ₹{unrealised_pnl:,.2f} + CashYield ₹{res['cash_yield_earned']:,.2f} "
        f"= ₹{reconciled_nav:,.2f} (Final NAV: ₹{comb_nav.iloc[-1]:,.2f})"
    )
    print("\n=== CALENDAR YEAR RETURNS (%) — WITH TRUE SLEEVE TWR ===")
    print(yearly_df.to_string(index=False))
    if not rb_df.empty:
        print("\n=== ANNUAL REBALANCE EVENTS ===")
        print(rb_df.to_string(index=False))

    # Optional 2-Way Comparison: Finalized 2Stg_10s_Cap20 vs Legacy Baseline
    if args.compare_baseline:
        base_cfg = {**cfg, "mom_cushion_pct": 0.0, "mom_stage2_pct": 0.0, "mom_pos_cap": 0.0}
        res_b = run_backtest(
            cfg=base_cfg,
            dates_to_process=dates_to_process,
            nifty_above_50=nifty_above_50,
            sig_by_date=sig_by_date,
            ohlc_map=ohlc_map,
            mom_by_date=mom_by_date,
            annual_rebalance=not args.no_rebalance,
            cash_yield_pa=args.cash_yield,
        )
        eb, tb, ob = res_b["equity_df"], res_b["trades_df"], res_b["open_df"]
        nav_b = pd.Series(eb["nav"].to_numpy(), index=pd.to_datetime(eb["date"]), name="Legacy_Baseline_Live")

        comp_rows = []
        for lbl, s_c, t_c, o_c, r_c in [
            ("Final_V4_2Stg_Cap20", comb_nav, tr_df, open_df, res),
            ("Legacy_Baseline_Live", nav_b, tb, ob, res_b),
        ]:
            row_m = summarize_series(lbl, s_c, t_c)
            ex1_c, ex3_c = calc_honest_ex_top(s_c, t_c, o_c, float(cfg["slippage_one_way"]), float(cfg["dp_charge"]))
            row_m["ex_top1_cagr"] = ex1_c
            row_m["ex_top3_cagr"] = ex3_c
            row_m["max_mom_wt_pct"] = r_c["max_mom_pos_wt_pct"]
            row_m["cap_trims"] = r_c["cap_trims"]
            row_m["mom_reentries_60d"] = count_reentries_60d(t_c, SLEEVE_MOM)
            sub_oos = s_c[s_c.index >= pd.Timestamp("2024-01-01")]
            if len(sub_oos) > 20:
                yrs_oos = (sub_oos.index[-1] - sub_oos.index[0]).days / 365.25
                row_m["oos_24_26_cagr"] = round(((sub_oos.iloc[-1] / sub_oos.iloc[0]) ** (1.0 / yrs_oos) - 1.0) * 100.0, 2)
                row_m["oos_24_26_dd"] = round(float((sub_oos / sub_oos.cummax() - 1.0).min()) * 100.0, 2)
            comp_rows.append(row_m)

        comp_df = pd.DataFrame(comp_rows)
        comp_df.to_csv(ARTIFACTS_DIR / "final_backtest_v4_vs_baseline.csv", index=False)
        plot_v4_vs_baseline({"Final_V4_2Stg_Cap20": comb_nav, "Legacy_Baseline_Live": nav_b}, nifty_nav, ARTIFACTS_DIR / "final_backtest_v4_vs_baseline.png")
        print("\n=== FINALIZED V4 (2STG_10S_CAP20) VS LEGACY BASELINE ===")
        print(comp_df.to_string(index=False))

    print(f"\nClosed trades: {len(tr_df)} | Open positions: {len(open_df)} | Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
