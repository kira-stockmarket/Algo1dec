"""
Step 4R — Rebalancing & Drift-Guardrail Backtest Ablation (2021–2026)

Compares 7 rebalancing & guardrail rules on identical signals, OHLCV, and Zerodha delivery costs:
  1. No_Rebalance            : Sleeves drift freely (current live tracker behavior)
  2. Jan1_Full_5pct          : Jan 1st session, reset to 50/50 if overweight sleeve >= 55%
  3. Jan1_Guardrail_65_50    : Jan 1st session, reset to 50/50 only if overweight sleeve >= 65%
  4. Guardrail_65_to_50      : Anytime overweight sleeve >= 65%, reset to 50/50
  5. Guardrail_65_to_60      : Anytime overweight sleeve >= 65%, trim gently back to 60/40
  6. Guardrail_70_to_50      : Anytime overweight sleeve >= 70%, reset to 50/50
  7. Guardrail_70_to_60      : Anytime overweight sleeve >= 70%, trim gently back to 60/40

Supports both:
  - `legacy` : Current live rules (50-DMA + ScoreFade 45% always ON, uncapped)
  - `v4`     : Finalized Shadow V4 (2Stg_20D25_50D50_Cap20)

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/`.
  - Writes ONLY `artifacts/step4r_rebalance_ablation.csv`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

SIGNALS_PARQUET = Path("data/signals/daily_signals.parquet")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
OUT_CSV = Path("artifacts/step4r_rebalance_ablation.csv")

SLEEVE_ML = "ML 22d"
SLEEVE_MOM = "Mom V4"

BASE_CFG = {
    "initial_capital": 500_000.0,
    "ml_weight": 0.50,
    "ml_max_positions": 6,
    "ml_max_per_sector": 2,
    "prob_threshold": 0.22,
    "max_mae_limit": -0.095,
    "min_turnover_cr_ml": 5.0,
    "target_pct": 0.20,
    "stop_pct_ml": 0.08,
    "horizon_sessions": 22,
    "mom_max_positions": 10,
    "mom_max_per_sector": 2,
    "stop_pct_mom": 0.08,
    "min_turnover_cr_mom": 10.0,
    "sma50_exit_days": 2,
    "sma50_exit_buffer_pct": 0.02,
    "mom_score_fade_ratio": 0.45,
    "mom_min_hold_days": 5,
    "mom_cushion_pct": 0.20,
    "mom_stage2_pct": 0.50,
    "mom_pos_cap": 0.20,
    "mom_pos_cap_deadband": 1.02,
    "cash_yield_pa": 0.06,
    "slippage_one_way": 0.0015,
    "dp_charge": 15.93,
}

# Each mode specifies:
#   jan1_only       : True = check only on 1st trading day of each new year; False = check every day
#   trigger_over_wt : trigger when max(ml_wt, mom_wt) >= this threshold (None = disabled)
#   target_over_wt  : bring the overweight sleeve down to this weight (e.g., 0.50 for 50/50, 0.60 for 60/40)
REBAL_MODES = [
    ("No_Rebalance",         {"jan1_only": False, "trigger_over_wt": None, "target_over_wt": 0.50}),
    ("Jan1_Full_5pct",       {"jan1_only": True,  "trigger_over_wt": 0.55, "target_over_wt": 0.50}),
    ("Jan1_Guardrail_65_50", {"jan1_only": True,  "trigger_over_wt": 0.65, "target_over_wt": 0.50}),
    ("Guardrail_65_to_50",   {"jan1_only": False, "trigger_over_wt": 0.65, "target_over_wt": 0.50}),
    ("Guardrail_65_to_60",   {"jan1_only": False, "trigger_over_wt": 0.65, "target_over_wt": 0.60}),
    ("Guardrail_70_to_50",   {"jan1_only": False, "trigger_over_wt": 0.70, "target_over_wt": 0.50}),
    ("Guardrail_70_to_60",   {"jan1_only": False, "trigger_over_wt": 0.70, "target_over_wt": 0.60}),
]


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


def load_market_data(symbols: list[str], sector_map: dict[str, str], dates_needed: set[pd.Timestamp]):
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

    mom_by_date = (
        {dt: grp.sort_values("mom_score", ascending=False) for dt, grp in pd.concat(mom_chunks, ignore_index=True).groupby("date")}
        if mom_chunks
        else {}
    )
    return ohlc_map, mom_by_date


def execute_rebalance(
    cash: dict[str, float],
    open_positions: list[dict],
    closed_trades: list[dict],
    ohlc_map: dict,
    dt: pd.Timestamp,
    dt_str: str,
    slip: float,
    dp_charge: float,
    target_over_wt: float,
    reason_label: str,
) -> tuple[bool, int, float]:
    def sleeve_eq(slv: str) -> float:
        inv = 0.0
        for p in open_positions:
            if p["sleeve"] != slv:
                continue
            b = ohlc_map.get(p["symbol"], {}).get(dt)
            px = b["open"] if b is not None else p["last_close"]
            inv += p["qty"] * px
        return cash[slv] + inv

    ml_eq = sleeve_eq(SLEEVE_ML)
    mom_eq = sleeve_eq(SLEEVE_MOM)
    tot_eq = ml_eq + mom_eq
    if tot_eq <= 0:
        return False, 0, 0.0

    over_slv = SLEEVE_ML if ml_eq >= mom_eq else SLEEVE_MOM
    under_slv = SLEEVE_MOM if over_slv == SLEEVE_ML else SLEEVE_ML
    over_eq = max(ml_eq, mom_eq)
    target_eq = tot_eq * target_over_wt
    need = over_eq - target_eq
    if need < 1000.0:
        return False, 0, 0.0

    cash_move = min(cash[over_slv], need)
    cash[over_slv] -= cash_move
    cash[under_slv] += cash_move
    rem = need - cash_move
    trims = 0
    trimmed_proceeds = 0.0

    if rem > 1000.0:
        over_pos = [p for p in open_positions if p["sleeve"] == over_slv and p["qty"] > 0]
        vals = []
        tot_v = 0.0
        for p in over_pos:
            b = ohlc_map.get(p["symbol"], {}).get(dt)
            if b is None:
                continue
            v = p["qty"] * b["open"]
            vals.append((p, b["open"], v))
            tot_v += v
        if tot_v > 0:
            frac = min(1.0, rem / tot_v)
            for p, px, _ in vals:
                sq = min(p["qty"], int(round(p["qty"] * frac)))
                if sq <= 0:
                    continue
                oq = p["qty"]
                sn = sq * px
                sc = calc_sell_cost(sn, slip, dp_charge)
                net_p = max(0.0, sn - sc)
                cash[under_slv] += net_p
                trimmed_proceeds += net_p
                abc = p["buy_cost"] * (sq / oq)
                p["buy_cost"] -= abc
                p["qty"] = oq - sq
                trims += 1
                cb = sq * p["entry_px"] + abc
                net_pnl = net_p - cb
                closed_trades.append(
                    {
                        "sleeve": over_slv,
                        "symbol": p["symbol"],
                        "exit_date": dt_str,
                        "exit_reason": reason_label,
                        "total_cost": abc + sc,
                        "net_pnl": net_pnl,
                    }
                )
            open_positions[:] = [p for p in open_positions if p["qty"] > 0]

    moved = cash_move + trimmed_proceeds
    return moved >= 1000.0, trims, moved


def run_backtest(
    strategy_name: str,
    rebal_name: str,
    rebal_cfg: dict,
    all_dates: list[pd.Timestamp],
    nifty_above_50: set[pd.Timestamp],
    sig_by_date: dict[pd.Timestamp, pd.DataFrame],
    ohlc_map: dict,
    mom_by_date: dict[pd.Timestamp, pd.DataFrame],
    cash_yield_pa: float,
) -> dict:
    is_v4 = strategy_name == "v4"
    cfg = BASE_CFG
    slip = float(cfg["slippage_one_way"])
    dp_charge = float(cfg["dp_charge"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0

    init_cap = float(cfg["initial_capital"])
    cash = {SLEEVE_ML: init_cap * 0.5, SLEEVE_MOM: init_cap * 0.5}
    open_positions: list[dict] = []
    pending_buys: list[dict] = []
    closed_trades: list[dict] = []
    eq_rows: list[dict] = []

    rebal_events = 0
    rebal_stock_trims = 0
    total_moved = 0.0
    prev_dt: pd.Timestamp | None = None

    for dt in all_dates:
        dt_str = str(dt.date())

        # 0. Idle cash yield
        if prev_dt is not None and daily_cash_rate > 0.0:
            for slv in (SLEEVE_ML, SLEEVE_MOM):
                if cash[slv] > 0:
                    cash[slv] += cash[slv] * daily_cash_rate

        # 1A. Pending SELLs & V4 20% Cap Trims
        rem_open = []
        for pos in open_positions:
            if not pos.get("exit_next_open") and pos.get("pending_trim_qty", 0) <= 0:
                rem_open.append(pos)
                continue
            slv = pos["sleeve"]
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                rem_open.append(pos)
                continue
            open_px = bar["open"]
            if pos.get("exit_next_open"):
                pos["days_held"] += 1
                sq = pos["qty"]
                sn = sq * open_px
                sc = calc_sell_cost(sn, slip, dp_charge)
                cash[slv] += sn - sc
                cb = sq * pos["entry_px"] + pos["buy_cost"]
                closed_trades.append(
                    {
                        "sleeve": slv,
                        "symbol": pos["symbol"],
                        "exit_date": dt_str,
                        "exit_reason": pos.get("exit_reason") or "sma50_v4_exit",
                        "total_cost": pos["buy_cost"] + sc,
                        "net_pnl": (sn - sc) - cb,
                    }
                )
            else:
                sq = min(pos["qty"] - 1, pos["pending_trim_qty"])
                pos["pending_trim_qty"] = 0
                if sq > 0:
                    oq = pos["qty"]
                    sn = sq * open_px
                    sc = calc_sell_cost(sn, slip, dp_charge)
                    cash[slv] += sn - sc
                    abc = pos["buy_cost"] * (sq / oq)
                    pos["buy_cost"] -= abc
                    pos["qty"] = oq - sq
                    cb = sq * pos["entry_px"] + abc
                    closed_trades.append(
                        {
                            "sleeve": slv,
                            "symbol": pos["symbol"],
                            "exit_date": dt_str,
                            "exit_reason": "pos_cap_trim",
                            "total_cost": abc + sc,
                            "net_pnl": (sn - sc) - cb,
                        }
                    )
                rem_open.append(pos)
        open_positions = rem_open

        # 1A-bis. Rebalancing & Guardrail Logic
        trig = rebal_cfg["trigger_over_wt"]
        if prev_dt is not None and trig is not None:
            is_new_year = dt.year != prev_dt.year
            should_check = is_new_year if rebal_cfg["jan1_only"] else True
            if should_check:
                ml_inv = sum(
                    p["qty"] * (ohlc_map.get(p["symbol"], {}).get(dt, {}).get("open", p["last_close"]))
                    for p in open_positions
                    if p["sleeve"] == SLEEVE_ML
                )
                mom_inv = sum(
                    p["qty"] * (ohlc_map.get(p["symbol"], {}).get(dt, {}).get("open", p["last_close"]))
                    for p in open_positions
                    if p["sleeve"] == SLEEVE_MOM
                )
                ml_eq = cash[SLEEVE_ML] + ml_inv
                mom_eq = cash[SLEEVE_MOM] + mom_inv
                tot_eq = ml_eq + mom_eq
                max_wt = (max(ml_eq, mom_eq) / tot_eq) if tot_eq > 0 else 0.50

                if max_wt >= trig:
                    did, trm, mv = execute_rebalance(
                        cash, open_positions, closed_trades, ohlc_map, dt, dt_str, slip, dp_charge,
                        target_over_wt=float(rebal_cfg["target_over_wt"]),
                        reason_label=f"rebal_{rebal_name.lower()}",
                    )
                    if did:
                        rebal_events += 1
                        rebal_stock_trims += trm
                        total_moved += mv

        # 1B. Execute pending BUYs
        for order in pending_buys:
            slv = order["sleeve"]
            bar = ohlc_map.get(order["symbol"], {}).get(dt)
            if bar is None:
                continue
            open_px = bar["open"]
            alloc = min(order["alloc_cash"], cash[slv] * 0.995)
            qty = int(alloc // (open_px * (1.0 + 0.0012 + slip)))
            if qty <= 0:
                continue
            notional = qty * open_px
            bc = calc_buy_cost(notional, slip)
            if notional + bc > cash[slv]:
                continue
            cash[slv] -= notional + bc
            stop_pct = cfg["stop_pct_ml"] if slv == SLEEVE_ML else cfg["stop_pct_mom"]
            open_positions.append(
                {
                    "sleeve": slv,
                    "symbol": order["symbol"],
                    "sector": order["sector"],
                    "entry_px": open_px,
                    "qty": qty,
                    "buy_cost": bc,
                    "stop_px": open_px * (1.0 - stop_pct),
                    "target_px": open_px * (1.0 + cfg["target_pct"]) if slv == SLEEVE_ML else None,
                    "days_held": 0,
                    "last_close": open_px,
                    "cushion_stage": 0,
                    "below_sma50_streak": 0,
                    "exit_next_open": False,
                    "exit_reason": None,
                    "pending_trim_qty": 0,
                }
            )
        pending_buys = []

        # 2. Intraday Stops, ML Targets/Time, and Mom EOD Exit Rules
        still_open = []
        for pos in open_positions:
            slv = pos["sleeve"]
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                still_open.append(pos)
                continue
            o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
            pos["days_held"] += 1
            pos["last_close"] = c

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

            if exit_px is None and slv == SLEEVE_ML and pos["days_held"] >= cfg["horizon_sessions"]:
                exit_px, reason = c, "time"

            if exit_px is not None:
                sn = pos["qty"] * exit_px
                sc = calc_sell_cost(sn, slip, dp_charge)
                cash[slv] += sn - sc
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                closed_trades.append(
                    {
                        "sleeve": slv,
                        "symbol": pos["symbol"],
                        "exit_date": dt_str,
                        "exit_reason": reason,
                        "total_cost": pos["buy_cost"] + sc,
                        "net_pnl": (sn - sc) - cb,
                    }
                )
                continue

            if slv == SLEEVE_MOM:
                if is_v4:
                    est_sn = pos["qty"] * c
                    est_sc = calc_sell_cost(est_sn, slip, dp_charge)
                    cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                    net_r = (est_sn - est_sc - cb) / cb if cb > 0 else 0.0
                    if pos["cushion_stage"] == 0 and net_r >= cfg["mom_cushion_pct"]:
                        pos["cushion_stage"] = 1
                        pos["below_sma50_streak"] = 0
                    if pos["cushion_stage"] == 1 and net_r >= cfg["mom_stage2_pct"]:
                        pos["cushion_stage"] = 2
                        pos["below_sma50_streak"] = 0

                    stg = pos["cushion_stage"]
                    if stg == 0:
                        sma50 = bar["sma50"]
                        if np.isfinite(sma50):
                            if c < sma50:
                                pos["below_sma50_streak"] += 1
                                if pos["below_sma50_streak"] >= cfg["sma50_exit_days"] or c <= sma50 * (1.0 - cfg["sma50_exit_buffer_pct"]):
                                    pos["exit_next_open"] = True
                                    pos["exit_reason"] = "sma50_v4_exit"
                            else:
                                pos["below_sma50_streak"] = 0
                    elif stg == 1:
                        if np.isfinite(bar["low25"]) and c < bar["low25"]:
                            pos["exit_next_open"] = True
                            pos["exit_reason"] = "cush1_donch25_exit"
                    else:
                        if np.isfinite(bar["low50"]) and c < bar["low50"]:
                            pos["exit_next_open"] = True
                            pos["exit_reason"] = "cush2_donch50_exit"
                else:
                    sma50 = bar["sma50"]
                    if np.isfinite(sma50):
                        if c < sma50:
                            pos["below_sma50_streak"] += 1
                            if pos["below_sma50_streak"] >= cfg["sma50_exit_days"] or c <= sma50 * (1.0 - cfg["sma50_exit_buffer_pct"]):
                                pos["exit_next_open"] = True
                                pos["exit_reason"] = "sma50_v4_exit"
                        else:
                            pos["below_sma50_streak"] = 0
            still_open.append(pos)
        open_positions = still_open

        # 2B. ScoreFade 45%
        mom_open = [p for p in open_positions if p["sleeve"] == SLEEVE_MOM]
        held_mom = {p["symbol"] for p in mom_open}
        top_repl = 0.0
        if dt in mom_by_date:
            dm = mom_by_date[dt]
            dm = dm[dm["med_to_20_cr"].fillna(cfg["min_turnover_cr_mom"]) >= cfg["min_turnover_cr_mom"]]
            for row in dm.itertuples(index=False):
                if row.symbol not in held_mom:
                    top_repl = float(row.mom_score)
                    break

        for pos in mom_open:
            if pos["exit_next_open"] or pos["days_held"] < cfg["mom_min_hold_days"]:
                continue
            if is_v4 and pos["cushion_stage"] > 0:
                continue
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            cur_sc = bar["mom_score"] if bar is not None else np.nan
            if (not np.isfinite(cur_sc)) or (cur_sc <= 0.0) or (top_repl > 0.0 and cur_sc < cfg["mom_score_fade_ratio"] * top_repl):
                pos["exit_next_open"] = True
                pos["exit_reason"] = "score_fade_45"

        # 3. EOD NAV & V4 20% Sleeve Cap
        inv_ml = sum(p["qty"] * p["last_close"] for p in open_positions if p["sleeve"] == SLEEVE_ML)
        inv_mom = sum(p["qty"] * p["last_close"] for p in mom_open)
        nav_ml = cash[SLEEVE_ML] + inv_ml
        nav_mom = cash[SLEEVE_MOM] + inv_mom
        nav = nav_ml + nav_mom

        if is_v4 and nav_mom > 0:
            cap_rs = cfg["mom_pos_cap"] * nav_mom
            for pos in mom_open:
                if pos["exit_next_open"] or pos["last_close"] <= 0:
                    continue
                pv = pos["qty"] * pos["last_close"]
                if pv > cap_rs * cfg["mom_pos_cap_deadband"]:
                    tq = int((pv - cap_rs) // pos["last_close"])
                    if 0 < tq < pos["qty"]:
                        pos["pending_trim_qty"] = tq

        eq_rows.append({"date": dt, "nav": nav, "max_slv_wt": max(nav_ml, nav_mom) / nav if nav > 0 else 0.5})

        # 4A. Queue ML BUYs
        ml_open = [p for p in open_positions if p["sleeve"] == SLEEVE_ML]
        ml_free = cfg["ml_max_positions"] - len(ml_open)
        if ml_free > 0 and dt in sig_by_date:
            ds = sig_by_date[dt]
            elig = ds[
                (ds["p_hit"] >= cfg["prob_threshold"])
                & (ds["ev_score"] > 0.0)
                & (ds["pred_mae"] >= cfg["max_mae_limit"])
                & (ds["med_to_20_cr"].fillna(0.0) >= cfg["min_turnover_cr_ml"])
            ]
            held_ml = {p["symbol"] for p in ml_open}
            sec_ml: dict[str, int] = {}
            for p in ml_open:
                sec_ml[p["sector"]] = sec_ml.get(p["sector"], 0) + 1
            base_slot = nav_ml / cfg["ml_max_positions"]
            avail = cash[SLEEVE_ML]
            for row in elig.itertuples(index=False):
                if ml_free <= 0 or avail < base_slot * 0.25:
                    break
                if row.symbol in held_ml or sec_ml.get(row.sector, 0) >= cfg["ml_max_per_sector"]:
                    continue
                alloc = min(base_slot, avail)
                if int(alloc // (float(row.ref_close) * (1.0 + 0.0012 + slip))) <= 0:
                    continue
                pending_buys.append({"sleeve": SLEEVE_ML, "symbol": row.symbol, "sector": row.sector, "alloc_cash": alloc})
                held_ml.add(row.symbol)
                sec_ml[row.sector] = sec_ml.get(row.sector, 0) + 1
                avail -= alloc
                ml_free -= 1

        # 4B. Queue Mom BUYs
        mom_stay = [p for p in mom_open if not p["exit_next_open"]]
        mom_exit = [p for p in mom_open if p["exit_next_open"]]
        mom_free = cfg["mom_max_positions"] - len(mom_stay)
        if mom_free > 0 and dt in nifty_above_50 and dt in mom_by_date:
            dm = mom_by_date[dt]
            elig = dm[dm["med_to_20_cr"].fillna(cfg["min_turnover_cr_mom"]) >= cfg["min_turnover_cr_mom"]]
            blocked = {p["symbol"] for p in mom_open}
            sec_m: dict[str, int] = {}
            for p in mom_stay:
                sec_m[p["sector"]] = sec_m.get(p["sector"], 0) + 1
            est_proc = sum(
                max(0.0, p["qty"] * p["last_close"] - calc_sell_cost(p["qty"] * p["last_close"], slip, dp_charge))
                for p in mom_exit
            )
            if is_v4:
                est_proc += sum(
                    max(0.0, p["pending_trim_qty"] * p["last_close"] - calc_sell_cost(p["pending_trim_qty"] * p["last_close"], slip, dp_charge))
                    for p in mom_stay
                    if p.get("pending_trim_qty", 0) > 0
                )
            base_slot = nav_mom / cfg["mom_max_positions"]
            avail = cash[SLEEVE_MOM] + est_proc
            for row in elig.itertuples(index=False):
                if mom_free <= 0 or avail < base_slot * 0.25:
                    break
                if row.symbol in blocked or sec_m.get(row.sector, 0) >= cfg["mom_max_per_sector"]:
                    continue
                alloc = min(base_slot, avail)
                if int(alloc // (float(row.close) * (1.0 + 0.0012 + slip))) <= 0:
                    continue
                pending_buys.append({"sleeve": SLEEVE_MOM, "symbol": row.symbol, "sector": row.sector, "alloc_cash": alloc})
                blocked.add(row.symbol)
                sec_m[row.sector] = sec_m.get(row.sector, 0) + 1
                avail -= alloc
                mom_free -= 1

        prev_dt = dt

    # Compute metrics
    eq = pd.DataFrame(eq_rows).set_index("date")
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.01)
    final_nav = float(eq["nav"].iloc[-1])
    cagr = ((final_nav / init_cap) ** (1.0 / years) - 1.0) * 100.0
    max_dd = float((eq["nav"] / eq["nav"].cummax() - 1.0).min() * 100.0)
    rets = eq["nav"].pct_change().dropna()
    sharpe = float((rets.mean() / rets.std()) * np.sqrt(252.0)) if rets.std() > 0 else 0.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else 0.0
    max_slv_wt = float(eq["max_slv_wt"].max() * 100.0)

    q_nav = eq["nav"].groupby(eq.index.to_period("Q")).last().pct_change().dropna()
    neg_q_nav = int((q_nav < 0).sum())

    tr_df = pd.DataFrame(closed_trades)
    if not tr_df.empty:
        tr_df["exit_dt"] = pd.to_datetime(tr_df["exit_date"])
        q_real = tr_df.groupby(tr_df["exit_dt"].dt.to_period("Q"))["net_pnl"].sum()
        neg_q_real = int((q_real < 0).sum())
        tot_cost_L = float(tr_df["total_cost"].sum() / 1e5)
        q1_2026 = float(q_real.get(pd.Period("2026Q1", freq="Q"), 0.0) / 1e5)
    else:
        neg_q_real, tot_cost_L, q1_2026 = 0, 0.0, 0.0

    return {
        "strategy": strategy_name,
        "rebal_mode": rebal_name,
        "final_lakhs": round(final_nav / 1e5, 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "neg_q_real": neg_q_real,
        "neg_q_nav": neg_q_nav,
        "q1_2026_real_L": round(q1_2026, 2),
        "max_slv_wt_pct": round(max_slv_wt, 1),
        "rebal_events": rebal_events,
        "rebal_trims": rebal_stock_trims,
        "moved_lakhs": round(total_moved / 1e5, 2),
        "cost_lakhs": round(tot_cost_L, 2),
    }


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Backtest Rebalancing & Guardrail Ablation (2021–2026).")
    parser.add_argument("--strategy", choices=["legacy", "v4", "both"], default="both")
    parser.add_argument("--cash-yield", type=float, default=0.0, help="Idle cash yield p.a. (default 0.0 to match live; 0.06 for Liquid Bees)")
    args = parser.parse_args()

    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    nifty_above_50 = set(bench_df.loc[bench_df["close"] > bench_df["sma50"], "date"])

    all_dates = sorted(signals_df["date"].unique())
    sector_map = signals_df.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
    symbols = sorted(signals_df["symbol"].unique())

    ohlc_map, mom_by_date = load_market_data(symbols, sector_map, set(all_dates))
    sig_by_date = {dt: grp.sort_values("ev_score", ascending=False) for dt, grp in signals_df.groupby("date")}

    strategies = ["legacy", "v4"] if args.strategy == "both" else [args.strategy]
    results = []
    for st in strategies:
        for rname, rcfg in REBAL_MODES:
            res = run_backtest(st, rname, rcfg, all_dates, nifty_above_50, sig_by_date, ohlc_map, mom_by_date, args.cash_yield)
            results.append(res)

    out_df = pd.DataFrame(results)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\n=== Rebalancing & Guardrail Ablation ({time.time() - t0:.1f}s | cash_yield={args.cash_yield:.0%}) ===")
    print(out_df.to_string(index=False))
    print(f"\nSaved to {OUT_CSV}")


if __name__ == "__main__":
    main()
