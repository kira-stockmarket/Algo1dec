"""
Step 4B (Shadow) — Parallel Shadow Paper-Trading Tracker for Finalized Dual-Sleeve V4
Strategy: 50% ML 22d (6 slots) + 50% Mom V4 (2Stg_20D25_50D50_Cap20, 10 slots, 20% sleeve cap)

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/` and any existing live tracker files.
  - Writes ONLY inside `artifacts/shadow_v4/` (never touches current live trades,
    `artifacts/portfolio_state.json`, or live Supabase tables).
  - Idempotent: re-running on an already-processed date is a safe no-op.

Outputs (in artifacts/shadow_v4/):
  - shadow_state.json
  - shadow_open_positions.csv
  - shadow_trades.csv
  - shadow_equity_curve.csv
  - shadow_rebalances.csv
  - shadow_daily_actions.json   (tomorrow's 9:15 AM BUY / SELL / CAP-TRIM queue)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
SHADOW_DIR = Path("artifacts/shadow_v4")

SLEEVE_ML = "ML 22d"
SLEEVE_MOM = "Mom V4"

DEFAULT_CFG = {
    "strategy": "dual_sleeve_50_50_v4_2stg_cap20_shadow",
    "initial_capital": 500_000.0,
    "ml_weight": 0.50,
    "mom_weight": 0.50,
    # Sleeve A: ML 22d
    "ml_max_positions": 6,
    "ml_max_per_sector": 2,
    "prob_threshold": 0.22,
    "max_mae_limit": -0.095,
    "min_turnover_cr_ml": 5.0,
    "target_pct": 0.20,
    "stop_pct_ml": 0.08,
    "horizon_sessions": 22,
    # Sleeve B: Mom V4 (2Stg_20D25_50D50_Cap20)
    "mom_max_positions": 10,
    "mom_max_per_sector": 2,
    "stop_pct_mom": 0.08,
    "min_turnover_cr_mom": 10.0,
    "sma50_exit_days": 2,
    "sma50_exit_buffer_pct": 0.02,
    "mom_score_fade_ratio": 0.45,
    "mom_min_hold_days": 5,
    "mom_cushion_pct": 0.20,
    "mom_cushion_donch": 25,
    "mom_stage2_pct": 0.50,
    "mom_stage2_donch": 50,
    "mom_pos_cap": 0.20,
    "mom_pos_cap_deadband": 1.02,
    # Rebalance & Execution Costs
    "annual_rebalance": True,
    "rebal_drift_band": 0.05,
    "cash_yield_pa": 0.06,
    "slippage_one_way": 0.0015,
    "dp_charge": 15.93,
}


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


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


def load_or_init_state(state_path: Path, cfg: dict, start_date: str | None = None) -> dict:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))

    init_cap = float(cfg["initial_capital"])
    ml_cap = round(init_cap * float(cfg["ml_weight"]), 2)
    mom_cap = round(init_cap - ml_cap, 2)
    return {
        "strategy": cfg["strategy"],
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "start_date": start_date,
        "last_processed_date": None,
        "initial_capital": init_cap,
        "cash_ml": ml_cap,
        "cash_mom": mom_cap,
        "cash_yield_earned": 0.0,
        "next_trade_id": 1,
        "open_positions": [],
        "pending_buys": [],
        "closed_trades": [],
        "rebalances": [],
        "equity_curve": [],
    }


def load_market_snapshot(
    symbols: list[str],
    sector_map: dict[str, str],
    dates_needed: set[pd.Timestamp],
) -> tuple[dict[str, dict[pd.Timestamp, dict]], dict[pd.Timestamp, pd.DataFrame]]:
    ohlc_map: dict[str, dict[pd.Timestamp, dict]] = {}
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

        df["sma50"] = close.rolling(50, min_periods=50).mean()
        df["sma200"] = close.rolling(200, min_periods=200).mean()
        df["low25"] = low.rolling(25, min_periods=25).min().shift(1)
        df["low50"] = low.rolling(50, min_periods=50).min().shift(1)
        high252 = high.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        ret_3m = close.pct_change(63)
        ret_6m = close.pct_change(126)
        vol_6m = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        df["mom_score"] = (0.5 * ret_6m + 0.5 * ret_3m) / (vol_6m + 0.05)

        if has_vol:
            df["med_to_20_cr"] = (close * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7
        else:
            df["med_to_20_cr"] = np.nan

        df["is_leader"] = (
            (sessions >= 250)
            & (close > df["sma50"])
            & (close > df["sma200"])
            & (close >= 0.80 * high252)
            & (ret_6m > 0.0)
        ).fillna(False)

        sub = df.loc[df["date"] >= min_dt]
        if sub.empty:
            continue

        ohlc_map[sym] = {
            row.date: {
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "sma50": float(row.sma50) if np.isfinite(row.sma50) else np.nan,
                "mom_score": float(row.mom_score) if np.isfinite(row.mom_score) else np.nan,
                "low25": float(row.low25) if np.isfinite(row.low25) else np.nan,
                "low50": float(row.low50) if np.isfinite(row.low50) else np.nan,
            }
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


def sleeve_open_equity(
    state: dict,
    sleeve: str,
    ohlc_map: dict[str, dict[pd.Timestamp, dict]],
    dt: pd.Timestamp,
) -> float:
    cash = float(state["cash_ml"] if sleeve == SLEEVE_ML else state["cash_mom"])
    inv = 0.0
    for p in state["open_positions"]:
        if p["sleeve"] != sleeve:
            continue
        bar = ohlc_map.get(p["symbol"], {}).get(dt)
        px = bar["open"] if bar is not None else float(p["last_close"])
        inv += int(p["qty"]) * px
    return cash + inv


def process_session(
    state: dict,
    cfg: dict,
    dt: pd.Timestamp,
    nifty_above_50: set[pd.Timestamp],
    sig_by_date: dict[pd.Timestamp, pd.DataFrame],
    ohlc_map: dict[str, dict[pd.Timestamp, dict]],
    mom_by_date: dict[pd.Timestamp, pd.DataFrame],
) -> None:
    dt_str = str(dt.date())
    prev_dt_str = state.get("last_processed_date")
    prev_dt = pd.Timestamp(prev_dt_str) if prev_dt_str else None

    slip = float(cfg["slippage_one_way"])
    dp_charge = float(cfg["dp_charge"])
    daily_cash_rate = (1.0 + float(cfg["cash_yield_pa"])) ** (1.0 / 252.0) - 1.0

    # 0. Idle cash yield (Liquid Bees) on days after initial day
    if prev_dt is not None and daily_cash_rate > 0.0:
        for ck in ("cash_ml", "cash_mom"):
            if state[ck] > 0:
                inc = state[ck] * daily_cash_rate
                state[ck] += inc
                state["cash_yield_earned"] = round(float(state["cash_yield_earned"]) + inc, 2)

    # 1A. Execute pending next-open SELLs and Mom V4 20% Cap Trims FIRST
    remaining_open = []
    for pos in state["open_positions"]:
        if not pos.get("exit_next_open") and int(pos.get("pending_trim_qty", 0)) <= 0:
            remaining_open.append(pos)
            continue
        sleeve = pos["sleeve"]
        cash_key = "cash_ml" if sleeve == SLEEVE_ML else "cash_mom"
        bar = ohlc_map.get(pos["symbol"], {}).get(dt)
        if bar is None:
            remaining_open.append(pos)
            continue

        open_px = bar["open"]
        if pos.get("exit_next_open"):
            pos["days_held"] = int(pos["days_held"]) + 1
            sell_qty = int(pos["qty"])
            sell_notional = sell_qty * open_px
            sell_cost = calc_sell_cost(sell_notional, slip, dp_charge)
            state[cash_key] += sell_notional - sell_cost

            entry_notional = sell_qty * float(pos["entry_px"])
            cost_basis = entry_notional + float(pos["buy_cost"])
            net_pnl = (sell_notional - sell_cost) - cost_basis
            state["closed_trades"].append(
                {
                    "trade_id": pos["trade_id"],
                    "sleeve": sleeve,
                    "symbol": pos["symbol"],
                    "sector": pos["sector"],
                    "entry_date": pos["entry_date"],
                    "exit_date": dt_str,
                    "qty": sell_qty,
                    "entry_px": pos["entry_px"],
                    "exit_px": round(open_px, 2),
                    "days_held": pos["days_held"],
                    "cushion_stage": int(pos.get("cushion_stage", 0)),
                    "exit_reason": pos.get("exit_reason") or "sma50_v4_exit",
                    "total_cost": round(float(pos["buy_cost"]) + sell_cost, 2),
                    "net_pnl": round(net_pnl, 2),
                    "net_ret_pct": round((net_pnl / cost_basis) * 100.0, 2) if cost_basis > 0 else 0.0,
                }
            )
        else:
            sell_qty = min(int(pos["qty"]) - 1, int(pos.get("pending_trim_qty", 0)))
            pos["pending_trim_qty"] = 0
            if sell_qty > 0:
                orig_qty = int(pos["qty"])
                sell_notional = sell_qty * open_px
                sell_cost = calc_sell_cost(sell_notional, slip, dp_charge)
                state[cash_key] += sell_notional - sell_cost

                alloc_buy_cost = float(pos["buy_cost"]) * (sell_qty / orig_qty)
                pos["buy_cost"] = round(float(pos["buy_cost"]) - alloc_buy_cost, 2)
                pos["qty"] = orig_qty - sell_qty

                entry_notional = sell_qty * float(pos["entry_px"])
                cost_basis = entry_notional + alloc_buy_cost
                net_pnl = (sell_notional - sell_cost) - cost_basis
                state["closed_trades"].append(
                    {
                        "trade_id": pos["trade_id"],
                        "sleeve": sleeve,
                        "symbol": pos["symbol"],
                        "sector": pos["sector"],
                        "entry_date": pos["entry_date"],
                        "exit_date": dt_str,
                        "qty": sell_qty,
                        "entry_px": pos["entry_px"],
                        "exit_px": round(open_px, 2),
                        "days_held": int(pos["days_held"]) + 1,
                        "cushion_stage": int(pos.get("cushion_stage", 0)),
                        "exit_reason": "pos_cap_trim",
                        "total_cost": round(alloc_buy_cost + sell_cost, 2),
                        "net_pnl": round(net_pnl, 2),
                        "net_ret_pct": round((net_pnl / cost_basis) * 100.0, 2) if cost_basis > 0 else 0.0,
                    }
                )
            remaining_open.append(pos)
    state["open_positions"] = remaining_open

    # 1A-bis. Annual Jan-1 50/50 Rebalance (if drift >= 5%)
    if cfg["annual_rebalance"] and prev_dt is not None and dt.year != prev_dt.year:
        ml_eq = sleeve_open_equity(state, SLEEVE_ML, ohlc_map, dt)
        mom_eq = sleeve_open_equity(state, SLEEVE_MOM, ohlc_map, dt)
        tot_eq = ml_eq + mom_eq
        if tot_eq > 0 and abs((ml_eq / tot_eq) - 0.50) >= float(cfg["rebal_drift_band"]):
            target_eq = tot_eq / 2.0
            over_slv = SLEEVE_ML if ml_eq > target_eq else SLEEVE_MOM
            over_ck = "cash_ml" if over_slv == SLEEVE_ML else "cash_mom"
            under_ck = "cash_mom" if over_slv == SLEEVE_ML else "cash_ml"
            need = abs(ml_eq - target_eq)

            cash_move = min(float(state[over_ck]), need)
            state[over_ck] -= cash_move
            state[under_ck] += cash_move
            rem = need - cash_move
            trims = 0
            trimmed_proceeds = 0.0

            if rem > 1000.0:
                over_pos = [p for p in state["open_positions"] if p["sleeve"] == over_slv and int(p["qty"]) > 0]
                vals = []
                tot_v = 0.0
                for p in over_pos:
                    b = ohlc_map.get(p["symbol"], {}).get(dt)
                    if b is None:
                        continue
                    v = int(p["qty"]) * b["open"]
                    vals.append((p, b["open"], v))
                    tot_v += v
                if tot_v > 0:
                    frac = min(1.0, rem / tot_v)
                    for p, px, _ in vals:
                        sq = min(int(p["qty"]), int(round(int(p["qty"]) * frac)))
                        if sq <= 0:
                            continue
                        oq = int(p["qty"])
                        sn = sq * px
                        sc = calc_sell_cost(sn, slip, dp_charge)
                        np_ = max(0.0, sn - sc)
                        state[under_ck] += np_
                        trimmed_proceeds += np_
                        abc = float(p["buy_cost"]) * (sq / oq)
                        p["buy_cost"] = round(float(p["buy_cost"]) - abc, 2)
                        p["qty"] = oq - sq
                        trims += 1
                        cb = sq * float(p["entry_px"]) + abc
                        net_pnl = np_ - cb
                        state["closed_trades"].append(
                            {
                                "trade_id": p["trade_id"],
                                "sleeve": over_slv,
                                "symbol": p["symbol"],
                                "sector": p["sector"],
                                "entry_date": p["entry_date"],
                                "exit_date": dt_str,
                                "qty": sq,
                                "entry_px": p["entry_px"],
                                "exit_px": round(px, 2),
                                "days_held": int(p["days_held"]) + 1,
                                "cushion_stage": int(p.get("cushion_stage", 0)),
                                "exit_reason": "annual_rebal_trim",
                                "total_cost": round(abc + sc, 2),
                                "net_pnl": round(net_pnl, 2),
                                "net_ret_pct": round((net_pnl / cb) * 100.0, 2) if cb > 0 else 0.0,
                            }
                        )
                    state["open_positions"] = [p for p in state["open_positions"] if int(p["qty"]) > 0]

            state["rebalances"].append(
                {
                    "date": dt_str,
                    "total_equity": round(tot_eq, 2),
                    "ml_wt_before_pct": round((ml_eq / tot_eq) * 100.0, 2),
                    "direction": f"{over_slv} -> {SLEEVE_MOM if over_slv == SLEEVE_ML else SLEEVE_ML}",
                    "amount_moved": round(cash_move + trimmed_proceeds, 2),
                    "stock_trims": trims,
                }
            )

    # 1B. Execute pending next-open BUYs
    for order in state["pending_buys"]:
        sleeve = order["sleeve"]
        cash_key = "cash_ml" if sleeve == SLEEVE_ML else "cash_mom"
        bar = ohlc_map.get(order["symbol"], {}).get(dt)
        if bar is None:
            continue

        open_px = bar["open"]
        alloc = min(float(order["alloc_cash"]), float(state[cash_key]) * 0.995)
        qty = int(alloc // (open_px * (1.0 + 0.0012 + slip)))
        if qty <= 0:
            continue
        notional = qty * open_px
        buy_cost = calc_buy_cost(notional, slip)
        if notional + buy_cost > float(state[cash_key]):
            continue

        state[cash_key] -= notional + buy_cost
        stop_pct = float(cfg["stop_pct_ml"] if sleeve == SLEEVE_ML else cfg["stop_pct_mom"])
        target_px = round(open_px * (1.0 + float(cfg["target_pct"])), 2) if sleeve == SLEEVE_ML else None

        state["open_positions"].append(
            {
                "trade_id": int(state["next_trade_id"]),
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
                "last_sma50": round(bar["sma50"], 2) if np.isfinite(bar["sma50"]) else None,
                "last_low25": round(bar["low25"], 2) if np.isfinite(bar["low25"]) else None,
                "last_low50": round(bar["low50"], 2) if np.isfinite(bar["low50"]) else None,
                "last_mom_score": round(bar["mom_score"], 2) if np.isfinite(bar["mom_score"]) else None,
                "score": order.get("score"),
                "cushion_stage": 0,
                "below_sma50_streak": 0,
                "exit_next_open": False,
                "exit_reason": None,
                "pending_trim_qty": 0,
            }
        )
        state["next_trade_id"] = int(state["next_trade_id"]) + 1
    state["pending_buys"] = []

    # 2. Intraday Stops, ML Targets/Time, and Mom V4 3-Stage EOD Rules
    still_open = []
    for pos in state["open_positions"]:
        sleeve = pos["sleeve"]
        cash_key = "cash_ml" if sleeve == SLEEVE_ML else "cash_mom"
        bar = ohlc_map.get(pos["symbol"], {}).get(dt)
        if bar is None:
            still_open.append(pos)
            continue

        o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
        pos["days_held"] = int(pos["days_held"]) + 1
        pos["last_close"] = round(c, 2)
        pos["last_sma50"] = round(bar["sma50"], 2) if np.isfinite(bar["sma50"]) else None
        pos["last_low25"] = round(bar["low25"], 2) if np.isfinite(bar["low25"]) else None
        pos["last_low50"] = round(bar["low50"], 2) if np.isfinite(bar["low50"]) else None
        pos["last_mom_score"] = round(bar["mom_score"], 2) if np.isfinite(bar["mom_score"]) else None

        exit_px, reason = None, None
        stop_px = float(pos["stop_px"])
        target_px = float(pos["target_px"]) if pos.get("target_px") is not None else None

        if pos["days_held"] == 1:
            if l <= stop_px:
                exit_px, reason = stop_px, "stop"
            elif target_px is not None and h >= target_px:
                exit_px, reason = target_px, "target"
        else:
            if o <= stop_px:
                exit_px, reason = o, "stop_gap"
            elif target_px is not None and o >= target_px:
                exit_px, reason = o, "target_gap"
            elif l <= stop_px:
                exit_px, reason = stop_px, "stop"
            elif target_px is not None and h >= target_px:
                exit_px, reason = target_px, "target"

        if exit_px is None and sleeve == SLEEVE_ML and pos["days_held"] >= int(cfg["horizon_sessions"]):
            exit_px, reason = c, "time"

        if exit_px is not None:
            sell_notional = int(pos["qty"]) * exit_px
            sell_cost = calc_sell_cost(sell_notional, slip, dp_charge)
            state[cash_key] += sell_notional - sell_cost

            cost_basis = int(pos["qty"]) * float(pos["entry_px"]) + float(pos["buy_cost"])
            net_pnl = (sell_notional - sell_cost) - cost_basis
            state["closed_trades"].append(
                {
                    "trade_id": pos["trade_id"],
                    "sleeve": sleeve,
                    "symbol": pos["symbol"],
                    "sector": pos["sector"],
                    "entry_date": pos["entry_date"],
                    "exit_date": dt_str,
                    "qty": int(pos["qty"]),
                    "entry_px": pos["entry_px"],
                    "exit_px": round(exit_px, 2),
                    "days_held": pos["days_held"],
                    "cushion_stage": int(pos.get("cushion_stage", 0)),
                    "exit_reason": reason,
                    "total_cost": round(float(pos["buy_cost"]) + sell_cost, 2),
                    "net_pnl": round(net_pnl, 2),
                    "net_ret_pct": round((net_pnl / cost_basis) * 100.0, 2) if cost_basis > 0 else 0.0,
                }
            )
            continue

        # Mom V4 EOD Cushion Graduation & Active Stage Trail
        if sleeve == SLEEVE_MOM:
            est_sn = int(pos["qty"]) * c
            est_sc = calc_sell_cost(est_sn, slip, dp_charge)
            cb = int(pos["qty"]) * float(pos["entry_px"]) + float(pos["buy_cost"])
            net_r = (est_sn - est_sc - cb) / cb if cb > 0 else 0.0

            if int(pos["cushion_stage"]) == 0 and net_r >= float(cfg["mom_cushion_pct"]):
                pos["cushion_stage"] = 1
                pos["below_sma50_streak"] = 0
            if int(pos["cushion_stage"]) == 1 and net_r >= float(cfg["mom_stage2_pct"]):
                pos["cushion_stage"] = 2
                pos["below_sma50_streak"] = 0

            stg = int(pos["cushion_stage"])
            if stg == 0:
                sma50 = bar["sma50"]
                if np.isfinite(sma50):
                    if c < sma50:
                        pos["below_sma50_streak"] = int(pos.get("below_sma50_streak", 0)) + 1
                        if (
                            pos["below_sma50_streak"] >= int(cfg["sma50_exit_days"])
                            or c <= sma50 * (1.0 - float(cfg["sma50_exit_buffer_pct"]))
                        ):
                            pos["exit_next_open"] = True
                            pos["exit_reason"] = "sma50_v4_exit"
                    else:
                        pos["below_sma50_streak"] = 0
            elif stg == 1:
                l25 = bar["low25"]
                if np.isfinite(l25) and c < l25:
                    pos["exit_next_open"] = True
                    pos["exit_reason"] = "cush1_donch25_exit"
            else:
                l50 = bar["low50"]
                if np.isfinite(l50) and c < l50:
                    pos["exit_next_open"] = True
                    pos["exit_reason"] = "cush2_donch50_exit"

        still_open.append(pos)
    state["open_positions"] = still_open

    # 2B. Mom V4 Stage-0 ScoreFade 45% (disabled once cushion_stage >= 1)
    mom_open_all = [p for p in state["open_positions"] if p["sleeve"] == SLEEVE_MOM]
    held_mom = {p["symbol"] for p in mom_open_all}
    top_repl_score = 0.0
    if dt in mom_by_date:
        day_m = mom_by_date[dt]
        day_m = day_m[day_m["med_to_20_cr"].fillna(float(cfg["min_turnover_cr_mom"])) >= float(cfg["min_turnover_cr_mom"])]
        for row in day_m.itertuples(index=False):
            if row.symbol not in held_mom:
                top_repl_score = float(row.mom_score)
                break

    for pos in mom_open_all:
        if pos.get("exit_next_open") or int(pos["cushion_stage"]) > 0 or int(pos["days_held"]) < int(cfg["mom_min_hold_days"]):
            continue
        bar = ohlc_map.get(pos["symbol"], {}).get(dt)
        cur_sc = bar["mom_score"] if bar is not None else np.nan
        if (not np.isfinite(cur_sc)) or (cur_sc <= 0.0) or (
            top_repl_score > 0.0 and cur_sc < float(cfg["mom_score_fade_ratio"]) * top_repl_score
        ):
            pos["exit_next_open"] = True
            pos["exit_reason"] = "score_fade_45"

    # 3. Record EOD NAV & queue Mom V4 20% Sleeve Cap Trims
    inv_ml = sum(int(p["qty"]) * float(p["last_close"]) for p in state["open_positions"] if p["sleeve"] == SLEEVE_ML)
    inv_mom = sum(int(p["qty"]) * float(p["last_close"]) for p in mom_open_all)
    nav_ml = float(state["cash_ml"]) + inv_ml
    nav_mom = float(state["cash_mom"]) + inv_mom
    nav = nav_ml + nav_mom
    invested = inv_ml + inv_mom

    if nav_mom > 0:
        cap_rupees = float(cfg["mom_pos_cap"]) * nav_mom
        for pos in mom_open_all:
            if pos.get("exit_next_open") or float(pos["last_close"]) <= 0:
                continue
            pos_val = int(pos["qty"]) * float(pos["last_close"])
            if pos_val > cap_rupees * float(cfg["mom_pos_cap_deadband"]):
                trim_q = int((pos_val - cap_rupees) // float(pos["last_close"]))
                if 0 < trim_q < int(pos["qty"]):
                    pos["pending_trim_qty"] = trim_q

    state["equity_curve"].append(
        {
            "date": dt_str,
            "nav": round(nav, 2),
            "nav_ml": round(nav_ml, 2),
            "nav_mom": round(nav_mom, 2),
            "cash": round(float(state["cash_ml"]) + float(state["cash_mom"]), 2),
            "invested": round(invested, 2),
            "open_slots": len(state["open_positions"]),
            "utilization_pct": round((invested / nav) * 100.0, 2) if nav > 0 else 0.0,
            "ml_weight_pct": round((nav_ml / nav) * 100.0, 2) if nav > 0 else 50.0,
        }
    )

    # 4A. Queue next-open BUYs for Sleeve A (ML 22d)
    ml_open = [p for p in state["open_positions"] if p["sleeve"] == SLEEVE_ML]
    ml_free = int(cfg["ml_max_positions"]) - len(ml_open)
    if ml_free > 0 and dt in sig_by_date:
        day_sig = sig_by_date[dt]
        elig = day_sig[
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
        avail_cash = float(state["cash_ml"])
        for row in elig.itertuples(index=False):
            if ml_free <= 0 or avail_cash < base_slot * 0.25:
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
            ml_free -= 1

    # 4B. Queue next-open BUYs for Sleeve B (Mom V4)
    mom_staying = [p for p in mom_open_all if not p.get("exit_next_open")]
    mom_exiting = [p for p in mom_open_all if p.get("exit_next_open")]
    mom_free = int(cfg["mom_max_positions"]) - len(mom_staying)
    if mom_free > 0 and dt in nifty_above_50 and dt in mom_by_date:
        day_m = mom_by_date[dt]
        elig = day_m[day_m["med_to_20_cr"].fillna(float(cfg["min_turnover_cr_mom"])) >= float(cfg["min_turnover_cr_mom"])]
        blocked = {p["symbol"] for p in mom_open_all}
        sec_m: dict[str, int] = {}
        for p in mom_staying:
            sec_m[p["sector"]] = sec_m.get(p["sector"], 0) + 1
        est_proceeds = sum(
            max(0.0, (int(p["qty"]) * float(p["last_close"])) - calc_sell_cost(int(p["qty"]) * float(p["last_close"]), slip, dp_charge))
            for p in mom_exiting
        ) + sum(
            max(0.0, (int(p["pending_trim_qty"]) * float(p["last_close"])) - calc_sell_cost(int(p["pending_trim_qty"]) * float(p["last_close"]), slip, dp_charge))
            for p in mom_staying
            if int(p.get("pending_trim_qty", 0)) > 0
        )
        base_slot = nav_mom / int(cfg["mom_max_positions"])
        avail_cash = float(state["cash_mom"]) + est_proceeds
        for row in elig.itertuples(index=False):
            if mom_free <= 0 or avail_cash < base_slot * 0.25:
                break
            if row.symbol in blocked or sec_m.get(row.sector, 0) >= int(cfg["mom_max_per_sector"]):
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
            blocked.add(row.symbol)
            sec_m[row.sector] = sec_m.get(row.sector, 0) + 1
            avail_cash -= alloc
            mom_free -= 1

    state["cash_ml"] = round(float(state["cash_ml"]), 2)
    state["cash_mom"] = round(float(state["cash_mom"]), 2)
    state["last_processed_date"] = dt_str


def save_outputs(state: dict, shadow_dir: Path) -> None:
    shadow_dir.mkdir(parents=True, exist_ok=True)
    (shadow_dir / "shadow_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    pd.DataFrame(state["open_positions"]).to_csv(shadow_dir / "shadow_open_positions.csv", index=False)
    pd.DataFrame(state["closed_trades"]).to_csv(shadow_dir / "shadow_trades.csv", index=False)
    pd.DataFrame(state["equity_curve"]).to_csv(shadow_dir / "shadow_equity_curve.csv", index=False)
    pd.DataFrame(state["rebalances"]).to_csv(shadow_dir / "shadow_rebalances.csv", index=False)

    pending_sells = [
        {
            "sleeve": p["sleeve"],
            "symbol": p["symbol"],
            "qty": p["qty"],
            "reason": p.get("exit_reason"),
            "last_close": p.get("last_close"),
            "cushion_stage": p.get("cushion_stage", 0),
        }
        for p in state["open_positions"]
        if p.get("exit_next_open")
    ]
    pending_trims = [
        {
            "sleeve": p["sleeve"],
            "symbol": p["symbol"],
            "trim_qty": p["pending_trim_qty"],
            "keep_qty": int(p["qty"]) - int(p["pending_trim_qty"]),
            "reason": "pos_cap_trim (20% sleeve cap)",
            "last_close": p.get("last_close"),
        }
        for p in state["open_positions"]
        if not p.get("exit_next_open") and int(p.get("pending_trim_qty", 0)) > 0
    ]
    actions = {
        "as_of_date": state["last_processed_date"],
        "strategy": state["strategy"],
        "pending_sells_next_open": pending_sells,
        "pending_cap_trims_next_open": pending_trims,
        "pending_buys_next_open": state["pending_buys"],
    }
    (shadow_dir / "shadow_daily_actions.json").write_text(json.dumps(actions, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel Shadow Paper-Tracker (Finalized V4: 2Stg_20D25_50D50_Cap20).")
    parser.add_argument("--shadow-dir", default=str(SHADOW_DIR), help="Isolated output folder (default artifacts/shadow_v4)")
    parser.add_argument("--start-date", default=None, help="Initial shadow start date (YYYY-MM-DD; defaults to latest signal date)")
    parser.add_argument("--capital", type=float, default=500_000.0, help="Initial paper capital in INR")
    parser.add_argument("--reset-shadow", action="store_true", help="Reset ONLY shadow_v4 state (never affects live trades)")
    args = parser.parse_args()

    shadow_dir = Path(args.shadow_dir)
    state_path = shadow_dir / "shadow_state.json"
    if args.reset_shadow and state_path.exists():
        state_path.unlink()

    cfg = {**DEFAULT_CFG, "initial_capital": float(args.capital)}

    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    nifty_above_50 = set(bench_df.loc[bench_df["close"] > bench_df["sma50"], "date"])

    all_dates = sorted(signals_df["date"].unique())
    if not all_dates:
        raise ValueError("No dates found in daily_signals.parquet")

    default_start = str(pd.Timestamp(all_dates[-1]).date())
    state = load_or_init_state(state_path, cfg, start_date=args.start_date or default_start)

    last_done = pd.Timestamp(state["last_processed_date"]) if state.get("last_processed_date") else None
    if last_done is not None:
        dates_to_run = [d for d in all_dates if d > last_done]
    else:
        st = pd.Timestamp(state["start_date"]).normalize()
        dates_to_run = [d for d in all_dates if d >= st]

    if not dates_to_run:
        print(f"Shadow V4 already up to date through {state.get('last_processed_date')}. No changes made.")
        save_outputs(state, shadow_dir)
        return

    sector_map = signals_df.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
    symbols = sorted(set(signals_df["symbol"].unique()) | {p["symbol"] for p in state["open_positions"]})
    ohlc_map, mom_by_date = load_market_snapshot(symbols, sector_map, set(dates_to_run))
    sig_by_date = {
        dt: grp.sort_values("ev_score", ascending=False)
        for dt, grp in signals_df.loc[signals_df["date"].isin(dates_to_run)].groupby("date")
    }

    for dt in dates_to_run:
        process_session(state, cfg, dt, nifty_above_50, sig_by_date, ohlc_map, mom_by_date)

    save_outputs(state, shadow_dir)
    last_eq = state["equity_curve"][-1]
    print(
        f"Shadow V4 updated through {last_eq['date']} (+{len(dates_to_run)} sessions) | "
        f"NAV: ₹{last_eq['nav']:,.2f} | Open: {last_eq['open_slots']} | "
        f"Pending BUYs: {len(state['pending_buys'])}"
    )


if __name__ == "__main__":
    main()
