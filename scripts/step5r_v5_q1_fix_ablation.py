"""
Step 5R-3 — V5 Q1-2026 Forensic & Anti-Overfit Drawdown-Protection Ablation

1. Prints a forensic breakdown of Q1 2026 on BASE_30d_T25_S08 (ML vs Mom V4 P&L,
   exit reasons, avg breadth) so we see what actually caused the -₹15.20L loss.
2. Tests 15 surgical, non-overfit defense levers on top of PLAT_30d_T25_S08:
   - Group A (Adaptive MAE Gate)   : Tighten pred_mae to -0.085 ONLY when Nifty < 50DMA or Breadth < X%
   - Group B (Universe Breadth)    : Use % of Nifty 500 stocks > 50DMA (internal breadth) instead of Nifty 50
   - Group C (Drawdown Brake)      : Half-size or tighten MAE when portfolio DD <= -6% / -8%
   - Group D (ML Profit-Lock Trail): Move ML stop to breakeven (0%) once EOD close >= +12% or +15%
   - Group E (Clean Combos)        : Pair the best orthogonal defenses (Adaptive MAE + Profit-Lock)

Strict Anti-Overfit Rule:
   A fix only wins if it slashes Q1 2026 loss / neg_q WITHOUT sacrificing 2021–23 & 2024–26 CAGR.

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/`.
  - Writes ONLY `artifacts/step5r_v5_q1_fix_ablation.csv`.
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
OUT_CSV = Path("artifacts/step5r_v5_q1_fix_ablation.csv")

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
    "horizon_sessions": 30,
    "target_pct": 0.25,
    "stop_pct_ml": 0.08,
    # Mom V4 locked to finalized V4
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
    "rebal_trigger_over_wt": 0.65,
    "rebal_target_over_wt": 0.60,
    # Execution costs
    "slippage_one_way": 0.0015,
    "dp_charge": 15.93,
    # Q1-fix levers (all OFF by default = PLAT_30d_T25_S08)
    "adaptive_mae_nifty": None,     # e.g. -0.085 when Nifty < 50DMA
    "adaptive_mae_breadth": None,   # tuple (breadth_thresh, mae_limit), e.g. (0.40, -0.085)
    "breadth_half_thresh": None,    # half-size ML when universe breadth < thresh
    "breadth_pause_thresh": None,   # pause ML when universe breadth < thresh (e.g. 0.25)
    "mom_breadth_min": None,        # also require universe breadth >= thresh for Mom V4 buys
    "dd_brake_thresh": None,        # portfolio DD threshold (e.g. -0.06) to trigger brake
    "dd_brake_mode": None,          # "half" or "mae085"
    "ml_be_trigger": None,          # e.g. 0.12 -> once EOD close >= entry*(1+0.12), raise stop to entry*(1+be_lock)
    "ml_be_lock": 0.0,              # 0.0 = breakeven
    "ml_global_mae": None,          # override global max_mae_limit (e.g. -0.088)
}

EXPERIMENTS = [
    ("0_Base",    "BASE_30d_T25_S08",         {}),
    # A. Adaptive MAE Gate (keep -9.5% in bull, tighten to -8.5% in stress)
    ("A_AdapMAE", "AMAE_Nifty50_085",         {"adaptive_mae_nifty": -0.085}),
    ("A_AdapMAE", "AMAE_Breadth40_085",       {"adaptive_mae_breadth": (0.40, -0.085)}),
    ("A_AdapMAE", "AMAE_Breadth35_085",       {"adaptive_mae_breadth": (0.35, -0.085)}),
    ("A_AdapMAE", "AMAE_Global_088",          {"ml_global_mae": -0.088}),
    # B. Internal Universe Breadth (% of Nifty 500 > 50 DMA)
    ("B_Breadth", "BR_ML_Half_lt35",          {"breadth_half_thresh": 0.35}),
    ("B_Breadth", "BR_ML_Pause_lt25",         {"breadth_pause_thresh": 0.25}),
    ("B_Breadth", "BR_Mom_Gate_gt35",         {"mom_breadth_min": 0.35}),
    # C. Portfolio Drawdown Brake (self-healing when NAV drops from peak)
    ("C_DDBrake", "DD_lt6pct_HalfML",         {"dd_brake_thresh": -0.06, "dd_brake_mode": "half"}),
    ("C_DDBrake", "DD_lt6pct_MAE085",         {"dd_brake_thresh": -0.06, "dd_brake_mode": "mae085"}),
    ("C_DDBrake", "DD_lt8pct_MAE085",         {"dd_brake_thresh": -0.08, "dd_brake_mode": "mae085"}),
    # D. ML Breakeven / Profit-Lock Stop (stops +12%/+15% winners turning into -8% losers)
    ("D_ProfLck", "ML_BE_at_12pct",           {"ml_be_trigger": 0.12, "ml_be_lock": 0.00}),
    ("D_ProfLck", "ML_BE_at_15pct",           {"ml_be_trigger": 0.15, "ml_be_lock": 0.00}),
    # E. Orthogonal Combos (Adaptive MAE + Breakeven / DD Brake)
    ("E_Combo",   "CMB_AMAE_Br40_BE12",       {"adaptive_mae_breadth": (0.40, -0.085), "ml_be_trigger": 0.12, "ml_be_lock": 0.00}),
    ("E_Combo",   "CMB_AMAE_N50_BE15",        {"adaptive_mae_nifty": -0.085, "ml_be_trigger": 0.15, "ml_be_lock": 0.00}),
    ("E_Combo",   "CMB_DD6_MAE085_BE15",      {"dd_brake_thresh": -0.06, "dd_brake_mode": "mae085", "ml_be_trigger": 0.15, "ml_be_lock": 0.00}),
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
    breadth_above: dict[pd.Timestamp, int] = {}
    breadth_total: dict[pd.Timestamp, int] = {}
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

        sym_bars = {}
        for row in sub.itertuples(index=False):
            if not (np.isfinite(row.open) and row.open > 0 and np.isfinite(row.close) and row.close > 0):
                continue
            s50 = float(row.sma50) if np.isfinite(row.sma50) else np.nan
            sym_bars[row.date] = {
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "sma50": s50,
                "mom_score": float(row.mom_score) if np.isfinite(row.mom_score) else np.nan,
                "low25": float(row.low25) if np.isfinite(row.low25) else np.nan,
                "low50": float(row.low50) if np.isfinite(row.low50) else np.nan,
            }
            if row.date in dates_needed and np.isfinite(s50):
                breadth_total[row.date] = breadth_total.get(row.date, 0) + 1
                if float(row.close) > s50:
                    breadth_above[row.date] = breadth_above.get(row.date, 0) + 1
        ohlc_map[sym] = sym_bars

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
    breadth_map = {
        dt: (breadth_above.get(dt, 0) / breadth_total[dt]) if breadth_total.get(dt, 0) > 0 else 0.50
        for dt in dates_needed
    }
    return ohlc_map, mom_by_date, breadth_map


def execute_guardrail(
    cash: dict[str, float],
    open_positions: list[dict],
    closed_trades: list[dict],
    ohlc_map: dict,
    dt: pd.Timestamp,
    dt_str: str,
    slip: float,
    dp_charge: float,
    trigger_over_wt: float,
    target_over_wt: float,
) -> None:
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
    if tot_eq <= 0 or (max(ml_eq, mom_eq) / tot_eq) < trigger_over_wt:
        return

    over_slv = SLEEVE_ML if ml_eq >= mom_eq else SLEEVE_MOM
    under_slv = SLEEVE_MOM if over_slv == SLEEVE_ML else SLEEVE_ML
    need = max(ml_eq, mom_eq) - (tot_eq * target_over_wt)
    if need < 1000.0:
        return

    cash_move = min(cash[over_slv], need)
    cash[over_slv] -= cash_move
    cash[under_slv] += cash_move
    rem = need - cash_move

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
                abc = p["buy_cost"] * (sq / oq)
                p["buy_cost"] -= abc
                p["qty"] = oq - sq
                cb = sq * p["entry_px"] + abc
                net_pnl = net_p - cb
                closed_trades.append(
                    {
                        "sleeve": over_slv,
                        "symbol": p["symbol"],
                        "exit_date": dt_str,
                        "exit_reason": "rebal_guardrail_65_to_60",
                        "total_cost": abc + sc,
                        "net_pnl": net_pnl,
                        "net_ret": (net_pnl / cb) if cb > 0 else 0.0,
                    }
                )
            open_positions[:] = [p for p in open_positions if p["qty"] > 0]


def subperiod_stats(series: pd.Series, start_dt: str, end_dt: str | None = None) -> tuple[float, float]:
    s = series.loc[series.index >= pd.Timestamp(start_dt)]
    if end_dt is not None:
        s = s.loc[s.index <= pd.Timestamp(end_dt)]
    if len(s) < 15 or float(s.iloc[0]) <= 0:
        return np.nan, np.nan
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 0.01)
    cagr = ((float(s.iloc[-1]) / float(s.iloc[0])) ** (1.0 / yrs) - 1.0) * 100.0
    dd = float((s / s.cummax() - 1.0).min() * 100.0)
    return round(cagr, 2), round(dd, 2)


def run_experiment(
    group: str,
    label: str,
    overrides: dict,
    all_dates: list[pd.Timestamp],
    nifty_above_50: set[pd.Timestamp],
    breadth_map: dict[pd.Timestamp, float],
    sig_by_date: dict[pd.Timestamp, pd.DataFrame],
    ohlc_map: dict,
    mom_by_date: dict[pd.Timestamp, pd.DataFrame],
    cash_yield_pa: float,
    return_trades: bool = False,
):
    cfg = {**BASE_CFG, **overrides}
    slip = float(cfg["slippage_one_way"])
    dp_charge = float(cfg["dp_charge"])
    daily_cash_rate = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0
    horizon = int(cfg["horizon_sessions"])
    target_pct = float(cfg["target_pct"])
    stop_pct_ml = float(cfg["stop_pct_ml"])

    init_cap = float(cfg["initial_capital"])
    cash = {SLEEVE_ML: init_cap * 0.5, SLEEVE_MOM: init_cap * 0.5}
    open_positions: list[dict] = []
    pending_buys: list[dict] = []
    closed_trades: list[dict] = []
    eq_rows: list[dict] = []
    prev_dt: pd.Timestamp | None = None
    peak_nav = init_cap

    for dt in all_dates:
        dt_str = str(dt.date())
        is_bull = dt in nifty_above_50
        breadth = breadth_map.get(dt, 0.50)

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
                net_pnl = (sn - sc) - cb
                closed_trades.append(
                    {
                        "sleeve": slv,
                        "symbol": pos["symbol"],
                        "exit_date": dt_str,
                        "exit_reason": pos.get("exit_reason") or "sma50_v4_exit",
                        "total_cost": pos["buy_cost"] + sc,
                        "net_pnl": net_pnl,
                        "net_ret": (net_pnl / cb) if cb > 0 else 0.0,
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
                    net_pnl = (sn - sc) - cb
                    closed_trades.append(
                        {
                            "sleeve": slv,
                            "symbol": pos["symbol"],
                            "exit_date": dt_str,
                            "exit_reason": "pos_cap_trim",
                            "total_cost": abc + sc,
                            "net_pnl": net_pnl,
                            "net_ret": (net_pnl / cb) if cb > 0 else 0.0,
                        }
                    )
                rem_open.append(pos)
        open_positions = rem_open

        # 1A-bis. Guardrail_65_to_60
        if prev_dt is not None:
            execute_guardrail(
                cash, open_positions, closed_trades, ohlc_map, dt, dt_str, slip, dp_charge,
                trigger_over_wt=float(cfg["rebal_trigger_over_wt"]),
                target_over_wt=float(cfg["rebal_target_over_wt"]),
            )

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
            stop_pct = stop_pct_ml if slv == SLEEVE_ML else float(cfg["stop_pct_mom"])
            tgt_px = (open_px * (1.0 + target_pct)) if slv == SLEEVE_ML else None
            open_positions.append(
                {
                    "sleeve": slv,
                    "symbol": order["symbol"],
                    "sector": order["sector"],
                    "entry_px": open_px,
                    "qty": qty,
                    "buy_cost": bc,
                    "stop_px": open_px * (1.0 - stop_pct),
                    "target_px": tgt_px,
                    "be_armed": False,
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

        # 2. Intraday Stops, ML Targets/Horizon, and Mom V4 EOD Exits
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
                    exit_px, reason = o, ("be_stop_gap" if pos.get("be_armed") else "stop_gap")
                elif pos["target_px"] is not None and o >= pos["target_px"]:
                    exit_px, reason = o, "target_gap"
                elif l <= pos["stop_px"]:
                    exit_px, reason = pos["stop_px"], ("be_stop" if pos.get("be_armed") else "stop")
                elif pos["target_px"] is not None and h >= pos["target_px"]:
                    exit_px, reason = pos["target_px"], "target"

            if exit_px is None and slv == SLEEVE_ML and pos["days_held"] >= horizon:
                exit_px, reason = c, "time"

            if exit_px is not None:
                sn = pos["qty"] * exit_px
                sc = calc_sell_cost(sn, slip, dp_charge)
                cash[slv] += sn - sc
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_pnl = (sn - sc) - cb
                closed_trades.append(
                    {
                        "sleeve": slv,
                        "symbol": pos["symbol"],
                        "exit_date": dt_str,
                        "exit_reason": reason,
                        "total_cost": pos["buy_cost"] + sc,
                        "net_pnl": net_pnl,
                        "net_ret": (net_pnl / cb) if cb > 0 else 0.0,
                    }
                )
                continue

            # EOD breakeven arming for ML (applies from NEXT session onward -> zero look-ahead)
            if slv == SLEEVE_ML and cfg["ml_be_trigger"] is not None and not pos["be_armed"]:
                if c >= pos["entry_px"] * (1.0 + float(cfg["ml_be_trigger"])):
                    pos["stop_px"] = max(pos["stop_px"], pos["entry_px"] * (1.0 + float(cfg["ml_be_lock"])))
                    pos["be_armed"] = True

            if slv == SLEEVE_MOM:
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
            if pos["exit_next_open"] or pos["days_held"] < cfg["mom_min_hold_days"] or pos["cushion_stage"] > 0:
                continue
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            cur_sc = bar["mom_score"] if bar is not None else np.nan
            if (not np.isfinite(cur_sc)) or (cur_sc <= 0.0) or (top_repl > 0.0 and cur_sc < cfg["mom_score_fade_ratio"] * top_repl):
                pos["exit_next_open"] = True
                pos["exit_reason"] = "score_fade_45"

        # 3. EOD NAV, DD tracking & V4 20% Sleeve Cap
        inv_ml = sum(p["qty"] * p["last_close"] for p in open_positions if p["sleeve"] == SLEEVE_ML)
        inv_mom = sum(p["qty"] * p["last_close"] for p in mom_open)
        nav_ml = cash[SLEEVE_ML] + inv_ml
        nav_mom = cash[SLEEVE_MOM] + inv_mom
        nav = nav_ml + nav_mom
        peak_nav = max(peak_nav, nav)
        cur_dd = (nav / peak_nav) - 1.0 if peak_nav > 0 else 0.0

        if nav_mom > 0:
            cap_rs = cfg["mom_pos_cap"] * nav_mom
            for pos in mom_open:
                if pos["exit_next_open"] or pos["last_close"] <= 0:
                    continue
                pv = pos["qty"] * pos["last_close"]
                if pv > cap_rs * cfg["mom_pos_cap_deadband"]:
                    tq = int((pv - cap_rs) // pos["last_close"])
                    if 0 < tq < pos["qty"]:
                        pos["pending_trim_qty"] = tq

        eq_rows.append({"date": dt, "nav": nav, "nav_ml": nav_ml, "breadth": breadth})

        # 4A. Queue ML BUYs with Q1-defense levers
        ml_open = [p for p in open_positions if p["sleeve"] == SLEEVE_ML]
        ml_free = int(cfg["ml_max_positions"]) - len(ml_open)
        allow_ml = True
        if cfg["breadth_pause_thresh"] is not None and breadth < float(cfg["breadth_pause_thresh"]):
            allow_ml = False

        if allow_ml and ml_free > 0 and dt in sig_by_date:
            p_thr = float(cfg["prob_threshold"])
            mae_lim = float(cfg["ml_global_mae"]) if cfg["ml_global_mae"] is not None else float(cfg["max_mae_limit"])
            slot_mult = 1.0

            if cfg["adaptive_mae_nifty"] is not None and not is_bull:
                mae_lim = max(mae_lim, float(cfg["adaptive_mae_nifty"]))
            if cfg["adaptive_mae_breadth"] is not None:
                b_th, b_mae = cfg["adaptive_mae_breadth"]
                if breadth < float(b_th):
                    mae_lim = max(mae_lim, float(b_mae))
            if cfg["breadth_half_thresh"] is not None and breadth < float(cfg["breadth_half_thresh"]):
                slot_mult *= 0.50
            if cfg["dd_brake_thresh"] is not None and cur_dd <= float(cfg["dd_brake_thresh"]):
                if cfg["dd_brake_mode"] == "half":
                    slot_mult *= 0.50
                elif cfg["dd_brake_mode"] == "mae085":
                    mae_lim = max(mae_lim, -0.085)

            ds = sig_by_date[dt]
            elig = ds[
                (ds["p_hit"] >= p_thr)
                & (ds["ev_score"] > 0.0)
                & (ds["pred_mae"] >= mae_lim)
                & (ds["med_to_20_cr"].fillna(0.0) >= float(cfg["min_turnover_cr_ml"]))
            ]
            held_ml = {p["symbol"] for p in ml_open}
            sec_ml: dict[str, int] = {}
            for p in ml_open:
                sec_ml[p["sector"]] = sec_ml.get(p["sector"], 0) + 1
            base_slot = (nav_ml / int(cfg["ml_max_positions"])) * slot_mult
            avail = cash[SLEEVE_ML]
            for row in elig.itertuples(index=False):
                if ml_free <= 0 or avail < base_slot * 0.25:
                    break
                if row.symbol in held_ml or sec_ml.get(row.sector, 0) >= int(cfg["ml_max_per_sector"]):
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
        mom_free = int(cfg["mom_max_positions"]) - len(mom_stay)
        mom_ok = is_bull and (cfg["mom_breadth_min"] is None or breadth >= float(cfg["mom_breadth_min"]))
        if mom_free > 0 and mom_ok and dt in mom_by_date:
            dm = mom_by_date[dt]
            elig = dm[dm["med_to_20_cr"].fillna(cfg["min_turnover_cr_mom"]) >= cfg["min_turnover_cr_mom"]]
            blocked = {p["symbol"] for p in mom_open}
            sec_m: dict[str, int] = {}
            for p in mom_stay:
                sec_m[p["sector"]] = sec_m.get(p["sector"], 0) + 1
            est_proc = sum(
                max(0.0, p["qty"] * p["last_close"] - calc_sell_cost(p["qty"] * p["last_close"], slip, dp_charge))
                for p in mom_exit
            ) + sum(
                max(0.0, p["pending_trim_qty"] * p["last_close"] - calc_sell_cost(p["pending_trim_qty"] * p["last_close"], slip, dp_charge))
                for p in mom_stay
                if p.get("pending_trim_qty", 0) > 0
            )
            base_slot = nav_mom / int(cfg["mom_max_positions"])
            avail = cash[SLEEVE_MOM] + est_proc
            for row in elig.itertuples(index=False):
                if mom_free <= 0 or avail < base_slot * 0.25:
                    break
                if row.symbol in blocked or sec_m.get(row.sector, 0) >= int(cfg["mom_max_per_sector"]):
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

    # Metrics
    eq = pd.DataFrame(eq_rows).set_index("date")
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.01)
    final_nav = float(eq["nav"].iloc[-1])
    cagr = ((final_nav / init_cap) ** (1.0 / years) - 1.0) * 100.0
    max_dd = float((eq["nav"] / eq["nav"].cummax() - 1.0).min() * 100.0)
    rets = eq["nav"].pct_change().dropna()
    sharpe = float((rets.mean() / rets.std()) * np.sqrt(252.0)) if rets.std() > 0 else 0.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else 0.0

    cagr_21_23, _ = subperiod_stats(eq["nav"], "2021-01-01", "2023-12-31")
    cagr_24_26, dd_24_26 = subperiod_stats(eq["nav"], "2024-01-01", None)

    q_nav = eq["nav"].groupby(eq.index.to_period("Q")).last().pct_change().dropna()
    neg_q_nav = int((q_nav < 0).sum())

    tr_df = pd.DataFrame(closed_trades)
    if not tr_df.empty:
        tr_df["exit_dt"] = pd.to_datetime(tr_df["exit_date"])
        q_real = tr_df.groupby(tr_df["exit_dt"].dt.to_period("Q"))["net_pnl"].sum()
        neg_q_real = int((q_real < 0).sum())
        q1_2026 = float(q_real.get(pd.Period("2026Q1", freq="Q"), 0.0) / 1e5)

        q1_tr = tr_df[tr_df["exit_dt"].dt.to_period("Q") == pd.Period("2026Q1", freq="Q")]
        q1_ml = float(q1_tr.loc[q1_tr["sleeve"] == SLEEVE_ML, "net_pnl"].sum() / 1e5)
        q1_mom = float(q1_tr.loc[q1_tr["sleeve"] == SLEEVE_MOM, "net_pnl"].sum() / 1e5)

        ml_tr = tr_df[(tr_df["sleeve"] == SLEEVE_ML) & (~tr_df["exit_reason"].str.startswith("rebal_"))]
        ml_n = int(len(ml_tr))
        ml_win = float((ml_tr["net_pnl"] > 0).mean() * 100.0) if ml_n > 0 else 0.0
        gp = float(ml_tr.loc[ml_tr["net_pnl"] > 0, "net_pnl"].sum())
        gl = abs(float(ml_tr.loc[ml_tr["net_pnl"] < 0, "net_pnl"].sum()))
        ml_pf = (gp / gl) if gl > 0 else 0.0
    else:
        neg_q_real, q1_2026, q1_ml, q1_mom, ml_n, ml_win, ml_pf = 0, 0.0, 0.0, 0.0, 0, 0.0, 0.0

    row = {
        "group": group,
        "variant": label,
        "final_L": round(final_nav / 1e5, 2),
        "cagr": round(cagr, 2),
        "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "cagr_21_23": cagr_21_23,
        "cagr_24_26": cagr_24_26,
        "dd_24_26": dd_24_26,
        "neg_q_real": neg_q_real,
        "neg_q_nav": neg_q_nav,
        "q1_26_L": round(q1_2026, 2),
        "q1_ml_L": round(q1_ml, 2),
        "q1_mom_L": round(q1_mom, 2),
        "ml_n": ml_n,
        "ml_win": round(ml_win, 1),
        "ml_pf": round(ml_pf, 2),
    }
    if return_trades:
        return row, tr_df, eq
    return row


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 5R-3: V5 Q1-2026 Forensic & Drawdown-Protection Ablation.")
    parser.add_argument("--cash-yield", type=float, default=0.0, help="Idle cash yield p.a. (default 0.0)")
    args = parser.parse_args()

    signals_df = normalize_dates(pd.read_parquet(SIGNALS_PARQUET))
    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    nifty_above_50 = set(bench_df.loc[bench_df["close"] > bench_df["sma50"], "date"])

    all_dates = sorted(signals_df["date"].unique())
    sector_map = signals_df.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
    symbols = sorted(signals_df["symbol"].unique())

    ohlc_map, mom_by_date, breadth_map = load_market_data(symbols, sector_map, set(all_dates))
    sig_by_date = {dt: grp.sort_values("ev_score", ascending=False) for dt, grp in signals_df.groupby("date")}

    rows = []
    for idx, (grp, lbl, ov) in enumerate(EXPERIMENTS):
        if idx == 0:
            r, base_tr, base_eq = run_experiment(
                grp, lbl, ov, all_dates, nifty_above_50, breadth_map, sig_by_date, ohlc_map, mom_by_date, args.cash_yield, return_trades=True
            )
            rows.append(r)
            q1_eq = base_eq.loc[(base_eq.index >= "2026-01-01") & (base_eq.index <= "2026-03-31")]
            if not q1_eq.empty and not base_tr.empty:
                q1_tr = base_tr[pd.to_datetime(base_tr["exit_date"]).dt.to_period("Q") == pd.Period("2026Q1", freq="Q")]
                print("\n=== Q1 2026 FORENSIC BREAKDOWN (BASE_30d_T25_S08) ===")
                print(f"Avg Universe Breadth (>50DMA): {q1_eq['breadth'].mean()*100:.1f}% | Min: {q1_eq['breadth'].min()*100:.1f}%")
                if not q1_tr.empty:
                    by_slv_rsn = q1_tr.groupby(["sleeve", "exit_reason"]).agg(
                        n=("net_pnl", "count"),
                        pnl_L=("net_pnl", lambda x: round(x.sum() / 1e5, 2)),
                    ).reset_index()
                    print(by_slv_rsn.to_string(index=False))
        else:
            r = run_experiment(
                grp, lbl, ov, all_dates, nifty_above_50, breadth_map, sig_by_date, ohlc_map, mom_by_date, args.cash_yield
            )
            rows.append(r)

    out_df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\n=== Step 5R-3 V5 Q1-Fix Ablation ({time.time() - t0:.1f}s) ===")
    print(out_df.to_string(index=False))
    print(f"\nSaved to {OUT_CSV}")


if __name__ == "__main__":
    main()
