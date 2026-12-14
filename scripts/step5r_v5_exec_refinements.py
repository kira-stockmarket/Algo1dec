"""
Step 5R-7 — V5 Execution Refinements Ablation (Cross-Sleeve Overlap Cap + Pos-Cap Trim Deadband)

Holds fixed:
  - Sleeve A (ML 30d): Native V5 (`data/signals_v5/daily_signals_v5.parquet`, 30d / +25% / -8%,
    p_hit >= step3_config_v5 threshold, pred_mae >= -0.095, DD <= -7% -> -0.085)
  - Sleeve B (Mom V4): 10 slots, Nifty > 50 DMA & Breadth >= 35%, 20D25 / 50D50, ScoreFade 45%, 20% cap
  - Sleeve C (Treasury): T1_LiquidOnly (`LIQUIDCASE`, ~6.2% p.a., dynamic deadband max(₹50k, 3% sleeve NAV))
  - Guardrail: 65% -> 60% drift rebalance

Tests 2 execution refinements (7 variants vs V5_BASE):
  1. Mom Pos-Cap Deadband:
     - `1.02` (20.4% trigger -> baseline)
     - `1.05` (21.0% trigger)
     - `1.10` (22.0% trigger)
  2. Cross-Sleeve Single-Stock Overlap Control:
     - `None`   (baseline: ML and Mom independent)
     - `cap20`  (combined ML + Mom exposure to any single stock capped at 20% of total portfolio NAV on entry)
     - `block`  (strictly no simultaneous holding of the same symbol across ML and Mom)

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/`.
  - Writes ONLY `artifacts/v5/step5r_v5_exec_refinements.csv`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

V5_SIGNALS = Path("data/signals_v5/daily_signals_v5.parquet")
V5_CONFIG = Path("artifacts/v5/step3_config_v5.json")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
OUT_CSV = Path("artifacts/v5/step5r_v5_exec_refinements.csv")

SLEEVE_ML = "ML 30d"
SLEEVE_MOM = "Mom V4"
HOLDOUT_START = "2025-04-27"


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


def calc_eq_buy_cost(notional: float, slippage: float = 0.0015) -> float:
    exch = 0.000035 * notional
    return (0.0010 + 0.00015 + slippage) * notional + exch * 1.18


def calc_eq_sell_cost(notional: float, slippage: float = 0.0015, dp_charge: float = 15.93) -> float:
    exch = 0.000035 * notional
    return (0.0010 + slippage) * notional + exch * 1.18 + dp_charge


def calc_etf_buy_cost(notional: float, slippage: float = 0.0002) -> float:
    exch = 0.000035 * notional
    return (0.00015 + slippage) * notional + exch * 1.18


def calc_etf_sell_cost(notional: float, slippage: float = 0.0002, dp_charge: float = 15.93) -> float:
    exch = 0.000035 * notional
    return slippage * notional + exch * 1.18 + dp_charge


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
        cols = {c.lower(): c for c in df.columns}
        if any(k not in cols for k in ("date", "open", "high", "low", "close")):
            continue
        rmap = {cols[k]: k for k in ("date", "open", "high", "low", "close")}
        has_vol = "volume" in cols
        if has_vol:
            rmap[cols["volume"]] = "volume"
        df = normalize_dates(df[list(rmap.keys())].rename(columns=rmap))
        df = df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        if df.empty:
            continue

        c = df["close"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        df["sma50"] = c.rolling(50, min_periods=50).mean()
        df["sma200"] = c.rolling(200, min_periods=200).mean()
        df["low25"] = l.rolling(25, min_periods=25).min().shift(1)
        df["low50"] = l.rolling(50, min_periods=50).min().shift(1)
        high252 = h.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        ret_3m, ret_6m = c.pct_change(63), c.pct_change(126)
        vol_6m = c.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        df["mom_score"] = (0.5 * ret_6m + 0.5 * ret_3m) / (vol_6m + 0.05)
        df["med_to_20_cr"] = ((c * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7) if has_vol else np.nan
        df["is_leader"] = (
            (sessions >= 250) & (c > df["sma50"]) & (c > df["sma200"]) & (c >= 0.80 * high252) & (ret_6m > 0.0)
        ).fillna(False)

        sub = df.loc[df["date"] >= min_dt]
        if sub.empty:
            continue

        sym_bars = {}
        for r in sub.itertuples(index=False):
            if not (np.isfinite(r.open) and r.open > 0 and np.isfinite(r.close) and r.close > 0):
                continue
            s50 = float(r.sma50) if np.isfinite(r.sma50) else np.nan
            sym_bars[r.date] = {
                "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
                "sma50": s50,
                "mom_score": float(r.mom_score) if np.isfinite(r.mom_score) else np.nan,
                "low25": float(r.low25) if np.isfinite(r.low25) else np.nan,
                "low50": float(r.low50) if np.isfinite(r.low50) else np.nan,
            }
            if r.date in dates_needed and np.isfinite(s50):
                breadth_total[r.date] = breadth_total.get(r.date, 0) + 1
                if float(r.close) > s50:
                    breadth_above[r.date] = breadth_above.get(r.date, 0) + 1
        ohlc_map[sym] = sym_bars

        lead = sub.loc[
            sub["date"].isin(dates_needed) & sub["is_leader"] & np.isfinite(sub["mom_score"]),
            ["date", "close", "sma50", "mom_score", "med_to_20_cr"],
        ].copy()
        if not lead.empty:
            lead["symbol"] = sym
            lead["sector"] = sector_map.get(sym, "Unknown")
            mom_chunks.append(lead)

    mom_by_date = (
        {dt: g.sort_values("mom_score", ascending=False) for dt, g in pd.concat(mom_chunks, ignore_index=True).groupby("date")}
        if mom_chunks else {}
    )
    breadth_map = {
        dt: (breadth_above.get(dt, 0) / breadth_total[dt]) if breadth_total.get(dt, 0) > 0 else 0.50
        for dt in dates_needed
    }
    return ohlc_map, mom_by_date, breadth_map


class LiquidTreasury:
    def __init__(self, liquid_pa: float = 0.062, min_deadband_rs: float = 50_000.0, deadband_pct: float = 0.03):
        self.daily_r = (1.0 + liquid_pa) ** (1.0 / 252.0) - 1.0
        self.min_deadband_rs = min_deadband_rs
        self.deadband_pct = deadband_pct
        self.liq_nav = 100.0
        self.units = {SLEEVE_ML: 0.0, SLEEVE_MOM: 0.0}

    def step(self) -> None:
        self.liq_nav *= (1.0 + self.daily_r)

    def value(self, slv: str) -> float:
        return self.units[slv] * self.liq_nav

    def raise_cash(self, slv: str, needed: float) -> float:
        if needed <= 0.0 or self.units[slv] <= 0.0:
            return 0.0
        gross_avail = self.units[slv] * self.liq_nav
        u = min(self.units[slv], min(gross_avail, needed * 1.002 + 20.0) / self.liq_nav)
        if u <= 0.0:
            return 0.0
        notional = u * self.liq_nav
        cost = calc_etf_sell_cost(notional)
        self.units[slv] -= u
        return max(0.0, notional - cost)

    def sweep(self, slv: str, cash: dict[str, float], sleeve_nav: float, max_slots: int) -> None:
        buffer_rs = min(sleeve_nav / max(max_slots, 1), max(50_000.0, 0.10 * (cash[slv] + self.value(slv))))
        deadband = max(self.min_deadband_rs, self.deadband_pct * sleeve_nav)
        excess = cash[slv] - buffer_rs
        if excess >= deadband:
            notional = excess / 1.0005
            cost = calc_etf_buy_cost(notional)
            if notional + cost <= cash[slv]:
                cash[slv] -= (notional + cost)
                self.units[slv] += notional / self.liq_nav


def execute_guardrail(cash, treasury, open_positions, closed_trades, ohlc_map, dt, dt_str, slip, dp_charge):
    def sleeve_eq(slv: str) -> float:
        inv = sum(p["qty"] * (ohlc_map.get(p["symbol"], {}).get(dt, {}).get("open", p["last_close"])) for p in open_positions if p["sleeve"] == slv)
        return cash[slv] + treasury.value(slv) + inv

    ml_eq, mom_eq = sleeve_eq(SLEEVE_ML), sleeve_eq(SLEEVE_MOM)
    tot_eq = ml_eq + mom_eq
    if tot_eq <= 0 or (max(ml_eq, mom_eq) / tot_eq) < 0.65:
        return
    over_slv = SLEEVE_ML if ml_eq >= mom_eq else SLEEVE_MOM
    under_slv = SLEEVE_MOM if over_slv == SLEEVE_ML else SLEEVE_ML
    need = max(ml_eq, mom_eq) - (tot_eq * 0.60)
    if need < 1000.0:
        return

    cm = min(cash[over_slv], need)
    cash[over_slv] -= cm
    cash[under_slv] += cm
    rem = need - cm

    if rem > 1000.0:
        raised = treasury.raise_cash(over_slv, rem)
        m2 = min(raised, rem)
        cash[under_slv] += m2
        cash[over_slv] += max(0.0, raised - m2)
        rem -= m2

    if rem > 1000.0:
        vals, tot_v = [], 0.0
        for p in open_positions:
            if p["sleeve"] != over_slv or p["qty"] <= 0:
                continue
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
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                net_p = max(0.0, sn - sc)
                cash[under_slv] += net_p
                abc = p["buy_cost"] * (sq / oq)
                p["buy_cost"] -= abc
                p["qty"] = oq - sq
                cb = sq * p["entry_px"] + abc
                closed_trades.append({
                    "sleeve": over_slv, "symbol": p["symbol"], "exit_date": dt_str,
                    "exit_reason": "rebal_guardrail_65_to_60", "net_pnl": net_p - cb,
                })
            open_positions[:] = [p for p in open_positions if p["qty"] > 0]


def subperiod_stats(series: pd.Series, start_dt: str, end_dt: str | None = None) -> tuple[float, float, float]:
    s = series.loc[series.index >= pd.Timestamp(start_dt)]
    if end_dt is not None:
        s = s.loc[s.index <= pd.Timestamp(end_dt)]
    if len(s) < 15 or float(s.iloc[0]) <= 0:
        return np.nan, np.nan, np.nan
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 0.01)
    cagr = ((float(s.iloc[-1]) / float(s.iloc[0])) ** (1.0 / yrs) - 1.0) * 100.0
    dd = float((s / s.cummax() - 1.0).min() * 100.0)
    calmar = (cagr / abs(dd)) if dd < 0 else 0.0
    return round(cagr, 2), round(dd, 2), round(calmar, 2)


BASE_CFG = {
    "initial_capital": 500_000.0,
    "ml_max_positions": 6, "ml_max_per_sector": 2,
    "prob_threshold": 0.20, "max_mae_limit": -0.095,
    "dd_brake_thresh": -0.07, "dd_brake_mae": -0.085,
    "min_turnover_cr_ml": 5.0, "horizon_sessions": 30, "target_pct": 0.25, "stop_pct_ml": 0.08,
    "mom_max_positions": 10, "mom_max_per_sector": 2, "mom_breadth_min": 0.35,
    "stop_pct_mom": 0.08, "min_turnover_cr_mom": 10.0,
    "sma50_exit_days": 2, "sma50_exit_buffer_pct": 0.02,
    "mom_score_fade_ratio": 0.45, "mom_min_hold_days": 5,
    "mom_cushion_pct": 0.20, "mom_stage2_pct": 0.50,
    "mom_pos_cap": 0.20, "mom_pos_cap_deadband": 1.02,
    "overlap_mode": None,  # None | "cap20" | "block"
    "slippage_one_way": 0.0015, "dp_charge": 15.93,
}

EXPERIMENTS = [
    ("V5_BASE",            {"mom_pos_cap_deadband": 1.02, "overlap_mode": None}),
    ("TRIM_DB_105",        {"mom_pos_cap_deadband": 1.05, "overlap_mode": None}),
    ("TRIM_DB_110",        {"mom_pos_cap_deadband": 1.10, "overlap_mode": None}),
    ("OVERLAP_CAP20",      {"mom_pos_cap_deadband": 1.02, "overlap_mode": "cap20"}),
    ("OVERLAP_BLOCK",      {"mom_pos_cap_deadband": 1.02, "overlap_mode": "block"}),
    ("COMBO_DB105_CAP20",  {"mom_pos_cap_deadband": 1.05, "overlap_mode": "cap20"}),
    ("COMBO_DB105_BLOCK",  {"mom_pos_cap_deadband": 1.05, "overlap_mode": "block"}),
]


def run_variant(label, overrides, all_dates, nifty_above_50, breadth_map, sig_by_date, ohlc_map, mom_by_date) -> dict:
    cfg = {**BASE_CFG, **overrides}
    slip, dp_charge = float(cfg["slippage_one_way"]), float(cfg["dp_charge"])
    init_cap = float(cfg["initial_capital"])
    overlap_mode = cfg["overlap_mode"]

    cash = {SLEEVE_ML: init_cap * 0.5, SLEEVE_MOM: init_cap * 0.5}
    treasury = LiquidTreasury()
    open_positions: list[dict] = []
    pending_buys: list[dict] = []
    closed_trades: list[dict] = []
    eq_rows: list[dict] = []
    prev_dt: pd.Timestamp | None = None
    peak_nav = init_cap
    max_stock_wt_pct = 0.0
    overlap_entries = 0

    for dt in all_dates:
        dt_str = str(dt.date())
        is_bull = dt in nifty_above_50
        breadth = breadth_map.get(dt, 0.50)

        if prev_dt is not None:
            treasury.step()

        # 1A. Pending SELLs & Trims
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
                sn = pos["qty"] * open_px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                cash[slv] += sn - sc
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                closed_trades.append({
                    "sleeve": slv, "symbol": pos["symbol"], "exit_date": dt_str,
                    "exit_reason": pos.get("exit_reason") or "sma50_v4_exit", "net_pnl": (sn - sc) - cb,
                })
            else:
                sq = min(pos["qty"] - 1, pos["pending_trim_qty"])
                pos["pending_trim_qty"] = 0
                if sq > 0:
                    oq = pos["qty"]
                    sn = sq * open_px
                    sc = calc_eq_sell_cost(sn, slip, dp_charge)
                    cash[slv] += sn - sc
                    abc = pos["buy_cost"] * (sq / oq)
                    pos["buy_cost"] -= abc
                    pos["qty"] = oq - sq
                    cb = sq * pos["entry_px"] + abc
                    closed_trades.append({
                        "sleeve": slv, "symbol": pos["symbol"], "exit_date": dt_str,
                        "exit_reason": "pos_cap_trim", "net_pnl": (sn - sc) - cb,
                    })
                rem_open.append(pos)
        open_positions = rem_open

        if prev_dt is not None:
            execute_guardrail(cash, treasury, open_positions, closed_trades, ohlc_map, dt, dt_str, slip, dp_charge)

        # 1B. Execute pending BUYs
        for order in pending_buys:
            slv = order["sleeve"]
            other_slv = SLEEVE_MOM if slv == SLEEVE_ML else SLEEVE_ML
            bar = ohlc_map.get(order["symbol"], {}).get(dt)
            if bar is None:
                continue
            open_px = bar["open"]
            other_held = any(p["sleeve"] == other_slv and p["symbol"] == order["symbol"] for p in open_positions)
            if overlap_mode == "block" and other_held:
                continue

            avail_tot = cash[slv] + treasury.value(slv)
            alloc = min(order["alloc_cash"], avail_tot * 0.995)
            qty = int(alloc // (open_px * (1.0 + 0.0012 + slip)))
            if qty <= 0:
                continue
            notional = qty * open_px
            bc = calc_eq_buy_cost(notional, slip)
            total_req = notional + bc
            if total_req > cash[slv]:
                cash[slv] += treasury.raise_cash(slv, total_req - cash[slv])
            if total_req > cash[slv]:
                continue
            cash[slv] -= total_req
            if other_held:
                overlap_entries += 1

            stop_pct = cfg["stop_pct_ml"] if slv == SLEEVE_ML else cfg["stop_pct_mom"]
            tgt_px = (open_px * (1.0 + cfg["target_pct"])) if slv == SLEEVE_ML else None
            open_positions.append({
                "sleeve": slv, "symbol": order["symbol"], "sector": order["sector"],
                "entry_px": open_px, "qty": qty, "buy_cost": bc,
                "stop_px": open_px * (1.0 - stop_pct), "target_px": tgt_px,
                "days_held": 0, "last_close": open_px, "cushion_stage": 0,
                "below_sma50_streak": 0, "exit_next_open": False, "exit_reason": None, "pending_trim_qty": 0,
            })
        pending_buys = []

        if prev_dt is not None:
            for slv, mslots in ((SLEEVE_ML, cfg["ml_max_positions"]), (SLEEVE_MOM, cfg["mom_max_positions"])):
                inv_o = sum(p["qty"] * (ohlc_map.get(p["symbol"], {}).get(dt, {}).get("open", p["last_close"])) for p in open_positions if p["sleeve"] == slv)
                treasury.sweep(slv, cash, cash[slv] + treasury.value(slv) + inv_o, mslots)

        # 2. Stops, Targets, Mom Exits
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
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                cash[slv] += sn - sc
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                closed_trades.append({
                    "sleeve": slv, "symbol": pos["symbol"], "exit_date": dt_str,
                    "exit_reason": reason, "net_pnl": (sn - sc) - cb,
                })
                continue

            if slv == SLEEVE_MOM:
                est_sn = pos["qty"] * c
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_r = (est_sn - calc_eq_sell_cost(est_sn, slip, dp_charge) - cb) / cb if cb > 0 else 0.0
                if pos["cushion_stage"] == 0 and net_r >= cfg["mom_cushion_pct"]:
                    pos["cushion_stage"], pos["below_sma50_streak"] = 1, 0
                if pos["cushion_stage"] == 1 and net_r >= cfg["mom_stage2_pct"]:
                    pos["cushion_stage"], pos["below_sma50_streak"] = 2, 0
                stg = pos["cushion_stage"]
                if stg == 0 and np.isfinite(bar["sma50"]):
                    if c < bar["sma50"]:
                        pos["below_sma50_streak"] += 1
                        if pos["below_sma50_streak"] >= cfg["sma50_exit_days"] or c <= bar["sma50"] * (1.0 - cfg["sma50_exit_buffer_pct"]):
                            pos["exit_next_open"], pos["exit_reason"] = True, "sma50_v4_exit"
                    else:
                        pos["below_sma50_streak"] = 0
                elif stg == 1 and np.isfinite(bar["low25"]) and c < bar["low25"]:
                    pos["exit_next_open"], pos["exit_reason"] = True, "cush1_donch25_exit"
                elif stg == 2 and np.isfinite(bar["low50"]) and c < bar["low50"]:
                    pos["exit_next_open"], pos["exit_reason"] = True, "cush2_donch50_exit"
            still_open.append(pos)
        open_positions = still_open

        # 2B. ScoreFade 45%
        mom_open = [p for p in open_positions if p["sleeve"] == SLEEVE_MOM]
        held_mom = {p["symbol"] for p in mom_open}
        top_repl = 0.0
        if dt in mom_by_date:
            dm = mom_by_date[dt]
            for r in dm[dm["med_to_20_cr"].fillna(cfg["min_turnover_cr_mom"]) >= cfg["min_turnover_cr_mom"]].itertuples(index=False):
                if r.symbol not in held_mom:
                    top_repl = float(r.mom_score)
                    break
        for pos in mom_open:
            if pos["exit_next_open"] or pos["days_held"] < cfg["mom_min_hold_days"] or pos["cushion_stage"] > 0:
                continue
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            cur_sc = bar["mom_score"] if bar is not None else np.nan
            if (not np.isfinite(cur_sc)) or cur_sc <= 0.0 or (top_repl > 0.0 and cur_sc < cfg["mom_score_fade_ratio"] * top_repl):
                pos["exit_next_open"], pos["exit_reason"] = True, "score_fade_45"

        # 3. EOD NAV, Single-Stock Concentration Audit & Mom 20% Cap
        inv_ml = sum(p["qty"] * p["last_close"] for p in open_positions if p["sleeve"] == SLEEVE_ML)
        inv_mom = sum(p["qty"] * p["last_close"] for p in mom_open)
        nav_ml = cash[SLEEVE_ML] + treasury.value(SLEEVE_ML) + inv_ml
        nav_mom = cash[SLEEVE_MOM] + treasury.value(SLEEVE_MOM) + inv_mom
        nav = nav_ml + nav_mom
        peak_nav = max(peak_nav, nav)
        cur_dd = (nav / peak_nav) - 1.0 if peak_nav > 0 else 0.0

        sym_vals: dict[str, float] = {}
        for p in open_positions:
            sym_vals[p["symbol"]] = sym_vals.get(p["symbol"], 0.0) + p["qty"] * p["last_close"]
        if nav > 0 and sym_vals:
            max_stock_wt_pct = max(max_stock_wt_pct, (max(sym_vals.values()) / nav) * 100.0)

        if nav_mom > 0:
            cap_rs = cfg["mom_pos_cap"] * nav_mom
            for pos in mom_open:
                if not pos["exit_next_open"] and pos["last_close"] > 0:
                    pv = pos["qty"] * pos["last_close"]
                    if pv > cap_rs * cfg["mom_pos_cap_deadband"]:
                        tq = int((pv - cap_rs) // pos["last_close"])
                        if 0 < tq < pos["qty"]:
                            pos["pending_trim_qty"] = tq

        eq_rows.append({"date": dt, "nav": nav})

        stay_sym_val: dict[str, float] = {}
        for p in open_positions:
            if p.get("exit_next_open"):
                continue
            stay_qty = p["qty"] - p.get("pending_trim_qty", 0)
            stay_sym_val[p["symbol"]] = stay_sym_val.get(p["symbol"], 0.0) + max(0, stay_qty) * p["last_close"]

        # 4A. Queue ML BUYs
        ml_open = [p for p in open_positions if p["sleeve"] == SLEEVE_ML]
        ml_free = int(cfg["ml_max_positions"]) - len(ml_open)
        if ml_free > 0 and dt in sig_by_date:
            mae_lim = cfg["dd_brake_mae"] if cur_dd <= cfg["dd_brake_thresh"] else cfg["max_mae_limit"]
            ds = sig_by_date[dt]
            elig = ds[(ds["p_hit"] >= cfg["prob_threshold"]) & (ds["ev_score"] > 0.0) & (ds["pred_mae"] >= mae_lim) & (ds["med_to_20_cr"].fillna(0.0) >= cfg["min_turnover_cr_ml"])]
            held_ml = {p["symbol"] for p in ml_open}
            sec_ml: dict[str, int] = {}
            for p in ml_open:
                sec_ml[p["sector"]] = sec_ml.get(p["sector"], 0) + 1
            base_slot = nav_ml / cfg["ml_max_positions"]
            avail = cash[SLEEVE_ML] + treasury.value(SLEEVE_ML)
            for r in elig.itertuples(index=False):
                if ml_free <= 0 or avail < base_slot * 0.25:
                    break
                if r.symbol in held_ml or sec_ml.get(r.sector, 0) >= cfg["ml_max_per_sector"]:
                    continue
                other_val = stay_sym_val.get(r.symbol, 0.0)
                if overlap_mode == "block" and other_val > 0:
                    continue
                alloc = min(base_slot, avail)
                if overlap_mode == "cap20" and nav > 0:
                    room = max(0.0, (0.20 * nav) - other_val)
                    alloc = min(alloc, room)
                    if alloc < base_slot * 0.25:
                        continue
                if int(alloc // (float(r.ref_close) * (1.0 + 0.0012 + slip))) <= 0:
                    continue
                pending_buys.append({"sleeve": SLEEVE_ML, "symbol": r.symbol, "sector": r.sector, "alloc_cash": alloc})
                held_ml.add(r.symbol)
                stay_sym_val[r.symbol] = other_val + alloc
                sec_ml[r.sector] = sec_ml.get(r.sector, 0) + 1
                avail -= alloc
                ml_free -= 1

        # 4B. Queue Mom BUYs
        mom_stay = [p for p in mom_open if not p["exit_next_open"]]
        mom_exit = [p for p in mom_open if p["exit_next_open"]]
        mom_free = int(cfg["mom_max_positions"]) - len(mom_stay)
        if mom_free > 0 and is_bull and breadth >= cfg["mom_breadth_min"] and dt in mom_by_date:
            dm = mom_by_date[dt]
            elig = dm[dm["med_to_20_cr"].fillna(cfg["min_turnover_cr_mom"]) >= cfg["min_turnover_cr_mom"]]
            blocked = {p["symbol"] for p in mom_open}
            sec_m: dict[str, int] = {}
            for p in mom_stay:
                sec_m[p["sector"]] = sec_m.get(p["sector"], 0) + 1
            est_proc = sum(max(0.0, p["qty"] * p["last_close"] - calc_eq_sell_cost(p["qty"] * p["last_close"], slip, dp_charge)) for p in mom_exit) + \
                       sum(max(0.0, p["pending_trim_qty"] * p["last_close"] - calc_eq_sell_cost(p["pending_trim_qty"] * p["last_close"], slip, dp_charge)) for p in mom_stay if p.get("pending_trim_qty", 0) > 0)
            base_slot = nav_mom / cfg["mom_max_positions"]
            avail = cash[SLEEVE_MOM] + treasury.value(SLEEVE_MOM) + est_proc
            for r in elig.itertuples(index=False):
                if mom_free <= 0 or avail < base_slot * 0.25:
                    break
                if r.symbol in blocked or sec_m.get(r.sector, 0) >= cfg["mom_max_per_sector"]:
                    continue
                other_val = stay_sym_val.get(r.symbol, 0.0)
                if overlap_mode == "block" and other_val > 0:
                    continue
                alloc = min(base_slot, avail)
                if overlap_mode == "cap20" and nav > 0:
                    room = max(0.0, (0.20 * nav) - other_val)
                    alloc = min(alloc, room)
                    if alloc < base_slot * 0.25:
                        continue
                if int(alloc // (float(r.close) * (1.0 + 0.0012 + slip))) <= 0:
                    continue
                pending_buys.append({"sleeve": SLEEVE_MOM, "symbol": r.symbol, "sector": r.sector, "alloc_cash": alloc})
                blocked.add(r.symbol)
                stay_sym_val[r.symbol] = other_val + alloc
                sec_m[r.sector] = sec_m.get(r.sector, 0) + 1
                avail -= alloc
                mom_free -= 1

        prev_dt = dt

    eq = pd.DataFrame(eq_rows).set_index("date")
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.01)
    final_nav = float(eq["nav"].iloc[-1])
    cagr = ((final_nav / init_cap) ** (1.0 / years) - 1.0) * 100.0
    max_dd = float((eq["nav"] / eq["nav"].cummax() - 1.0).min() * 100.0)
    rets = eq["nav"].pct_change().dropna()
    sharpe = float((rets.mean() / rets.std()) * np.sqrt(252.0)) if rets.std() > 0 else 0.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else 0.0
    ho_cagr, ho_dd, ho_calmar = subperiod_stats(eq["nav"], HOLDOUT_START, None)

    tr_df = pd.DataFrame(closed_trades)
    trim_ops = int((tr_df["exit_reason"] == "pos_cap_trim").sum()) if not tr_df.empty else 0
    total_rows = int(len(tr_df))

    return {
        "variant": label,
        "deadband": cfg["mom_pos_cap_deadband"],
        "overlap_mode": overlap_mode or "none",
        "final_L": round(final_nav / 1e5, 2),
        "cagr": round(cagr, 2),
        "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "ho_cagr": ho_cagr,
        "ho_dd": ho_dd,
        "ho_calmar": ho_calmar,
        "max_stock_wt_pct": round(max_stock_wt_pct, 1),
        "trim_ops": trim_ops,
        "overlap_entries": overlap_entries,
        "total_rows": total_rows,
    }


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 5R-7: V5 Execution Refinements Ablation.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    args = parser.parse_args()

    if not V5_SIGNALS.exists():
        raise FileNotFoundError(f"Missing {V5_SIGNALS}")
    v5_sig = normalize_dates(pd.read_parquet(V5_SIGNALS))
    if V5_CONFIG.exists():
        v5_cfg_file = json.loads(V5_CONFIG.read_text())
        BASE_CFG["prob_threshold"] = float(v5_cfg_file.get("selected_threshold", 0.20))

    v5_sig = v5_sig.loc[v5_sig["date"] >= pd.Timestamp(args.start_date)].copy()
    all_dates = sorted(v5_sig["date"].unique())

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    nifty_above_50 = set(bench_df.loc[bench_df["close"] > bench_df["sma50"], "date"])

    sector_map = v5_sig.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
    symbols = sorted(v5_sig["symbol"].unique())

    print(f"Loading market data ({len(symbols)} stocks, {len(all_dates)} sessions)...", flush=True)
    ohlc_map, mom_by_date, breadth_map = load_market_data(symbols, sector_map, set(all_dates))
    sig_by_date = {dt: grp.sort_values("ev_score", ascending=False) for dt, grp in v5_sig.groupby("date")}

    rows = [run_variant(lbl, ov, all_dates, nifty_above_50, breadth_map, sig_by_date, ohlc_map, mom_by_date) for lbl, ov in EXPERIMENTS]
    out_df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)

    print(f"\n=== Step 5R-7 V5 Execution Refinements ({time.time() - t0:.1f}s) ===")
    print(out_df.to_string(index=False))
    print(f"\nSaved to {OUT_CSV}")


if __name__ == "__main__":
    main()
