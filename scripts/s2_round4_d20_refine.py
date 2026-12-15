"""
S2 Research Round 4 — D20_NOSTOP Macro De-Risking, Profit-Lock Exits & Conviction Concentration

Locks on Round 3's standout (D20_NOSTOP_N050: 39.35% CAGR, 58.9% WR, 2.53 PF, 6.13 R-Cubed,
47.92% OOS Holdout CAGR at -8.15% DD) and tests 14 disciplined variants across 3 hypotheses:

  Baseline:
    1. BASE_D20_N050          : Exact Round 3 winner (20d hold, 0.50% N-sizing, 10 slots, Nifty50+B35, LIQUIDCASE)

  Group 1 — Macro Regime Portfolio De-Risking (Fix -30.8% crash DD without stock-level whipsaw stops):
    2. D20_EXIT_BREADTH25     : Liquidate open book at T+1 open if Nifty-500 Breadth < 25%
    3. D20_EXIT_BREADTH20     : Liquidate open book at T+1 open if Nifty-500 Breadth < 20%
    4. D20_EXIT_NIFTY_M2      : Liquidate open book at T+1 open if Nifty Close < 0.98 * SMA50
    5. D20_EXIT_NIFTY_M3      : Liquidate open book at T+1 open if Nifty Close < 0.97 * SMA50
    6. D20_HALF_BREADTH25     : Trim 50% of open positions (once per trade) if Breadth < 25%

  Group 2 — Profit-Lock Targets & Trailing Lock-In (Lock 10-15d surges before Day-20 giveback):
    7. D20_TGT_20             : +20% profit target (intraday/open), 20d time exit, no stop
    8. D20_TGT_25             : +25% profit target (intraday/open), 20d time exit, no stop
    9. D20_TGT_30             : +30% profit target (intraday/open), 20d time exit, no stop
   10. D20_TRAIL_10_LOCK2     : Once EOD close >= +10%, arm profit-lock stop at +2% above entry

  Group 3 — Conviction Concentration & Portfolio DD Brake (Push CAGR > 50% with MaxDD < 18%):
   11. D20_CONC8_N075         : 8 slots, 0.75% N-sizing, 20% stock cap
   12. D20_CONC6_N100         : 6 slots, 1.00% N-sizing, 25% stock cap
   13. D20_CONC8_MACRO_BRAKE  : 8 slots, 0.75% N-sizing + Breadth<25% macro exit + DD Brake (DD<=-8% -> half size)
   14. D20_COMBO_CONC8_T25    : 8 slots, 0.75% N-sizing + +25% target + Breadth<25% macro exit + DD Brake

All variants use:
  - Identical NSE delivery friction as V5 (0.10% STT both sides, 0.015% stamp, exch+SEBI+18% GST,
    Rs 15.93 DP charge, 15 bps one-way slippage) + LIQUIDCASE idle-cash sweep (~6.2% p.a.).
  - Strict zero-lookahead (all indicators, breadth, Nifty gates, and profit-lock triggers shifted by 1).
  - Curtis Faith's Chapter 12 Robust Metrics (RAR%, R-Cubed, R-Sharpe) + Apr 2025+ OOS Holdout.

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/raw/`.
  - Writes ONLY to `artifacts/s2/s2_round4_summary.csv` and `artifacts/s2/s2_round4_best_trades.csv`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
V5_SIGNALS_FOR_SECTORS = Path("data/signals_v5/daily_signals_v5.parquet")
OUT_SUMMARY = Path("artifacts/s2/s2_round4_summary.csv")
OUT_TRADES = Path("artifacts/s2/s2_round4_best_trades.csv")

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


def compute_wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    pdc = close.shift(1)
    tr = pd.concat([(high - low), (high - pdc).abs(), (pdc - low).abs()], axis=1).max(axis=1)
    arr = tr.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan, dtype=float)
    if len(arr) < period:
        return pd.Series(out, index=close.index)
    for i in range(period - 1, len(arr)):
        win = arr[i - period + 1 : i + 1]
        if np.all(np.isfinite(win)):
            out[i] = float(np.mean(win))
            for j in range(i + 1, len(arr)):
                out[j] = (((period - 1) * out[j - 1] + arr[j]) / period) if np.isfinite(arr[j]) else out[j - 1]
            break
    return pd.Series(out, index=close.index)


class LiquidCashSleeve:
    def __init__(self, enabled: bool = True, liquid_pa: float = 0.062):
        self.enabled = enabled
        self.daily_r = (1.0 + liquid_pa) ** (1.0 / 252.0) - 1.0
        self.nav = 100.0
        self.units = 0.0

    def step(self) -> None:
        if self.enabled:
            self.nav *= (1.0 + self.daily_r)

    def value(self) -> float:
        return self.units * self.nav if self.enabled else 0.0

    def raise_cash(self, needed: float) -> float:
        if not self.enabled or needed <= 0.0 or self.units <= 0.0:
            return 0.0
        gross_avail = self.units * self.nav
        u = min(self.units, min(gross_avail, needed * 1.002 + 20.0) / self.nav)
        if u <= 0.0:
            return 0.0
        notional = u * self.nav
        cost = calc_etf_sell_cost(notional)
        self.units -= u
        return max(0.0, notional - cost)

    def sweep(self, cash: float, total_nav: float) -> float:
        if not self.enabled:
            return cash
        buffer_rs = max(50_000.0, 0.10 * total_nav)
        deadband = max(50_000.0, 0.03 * total_nav)
        excess = cash - buffer_rs
        if excess >= deadband:
            notional = excess / 1.0005
            cost = calc_etf_buy_cost(notional)
            if notional + cost <= cash:
                cash -= (notional + cost)
                self.units += notional / self.nav
        return cash


def load_sector_map() -> dict[str, str]:
    if V5_SIGNALS_FOR_SECTORS.exists():
        try:
            sig = pd.read_parquet(V5_SIGNALS_FOR_SECTORS, columns=["symbol", "sector"])
            return sig.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
        except Exception:
            pass
    return {}


def load_market_data(start_date: str, min_turnover_cr: float = 10.0):
    sector_map = load_sector_map()
    start_ts = pd.Timestamp(start_date)
    ohlc_map: dict[str, dict[pd.Timestamp, dict]] = {}
    dates_set: set[pd.Timestamp] = set()
    breadth_above: dict[pd.Timestamp, int] = {}
    breadth_total: dict[pd.Timestamp, int] = {}

    parquet_files = sorted(RAW_STOCKS_DIR.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {RAW_STOCKS_DIR}")

    for p in parquet_files:
        sym = p.stem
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
        if len(df) < 210:
            continue

        h = df["high"].astype(float)
        l = df["low"].astype(float)
        c = df["close"].astype(float)

        atr20 = compute_wilder_atr(h, l, c, 20)
        sma50 = c.rolling(50, min_periods=50).mean()
        ema25 = c.ewm(span=25, adjust=False).mean()
        ema200 = c.ewm(span=200, adjust=False).mean()

        # Strictly shifted by 1 for zero-lookahead
        df["c_prev"] = c.shift(1)
        df["atr20_prev"] = atr20.shift(1)
        df["sma50_raw"] = sma50
        df["ema25_prev"] = ema25.shift(1)
        df["ema200_prev"] = ema200.shift(1)
        df["hi20_prev"] = h.rolling(20, min_periods=20).max().shift(1)
        df["strength_prev"] = ((c - c.shift(63)) / atr20.replace(0.0, np.nan)).shift(1)

        if has_vol:
            v = df["volume"].astype(float)
            df["med_to_cr"] = ((c * v).rolling(20, min_periods=10).median() / 1e7).shift(1)
        else:
            df["med_to_cr"] = min_turnover_cr

        sub = df.loc[df["date"] >= start_ts]
        if sub.empty:
            continue

        sym_bars = {}
        sec = sector_map.get(sym, "Unknown")
        for r in sub.itertuples(index=False):
            if not (np.isfinite(r.open) and r.open > 0 and np.isfinite(r.close) and r.close > 0):
                continue
            dt = r.date
            dates_set.add(dt)
            if np.isfinite(r.sma50_raw):
                breadth_total[dt] = breadth_total.get(dt, 0) + 1
                if float(r.close) > float(r.sma50_raw):
                    breadth_above[dt] = breadth_above.get(dt, 0) + 1

            sym_bars[dt] = {
                "symbol": sym, "sector": sec,
                "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
                "c_prev": float(r.c_prev) if np.isfinite(r.c_prev) else np.nan,
                "atr20": float(r.atr20_prev) if np.isfinite(r.atr20_prev) else np.nan,
                "ema25": float(r.ema25_prev) if np.isfinite(r.ema25_prev) else np.nan,
                "ema200": float(r.ema200_prev) if np.isfinite(r.ema200_prev) else np.nan,
                "hi20": float(r.hi20_prev) if np.isfinite(r.hi20_prev) else np.nan,
                "strength": float(r.strength_prev) if np.isfinite(r.strength_prev) else -999.0,
                "med_to_cr": float(r.med_to_cr) if np.isfinite(r.med_to_cr) else 0.0,
            }
        ohlc_map[sym] = sym_bars

    all_dates = sorted(dates_set)
    raw_breadth = {
        dt: (breadth_above.get(dt, 0) / breadth_total[dt]) if breadth_total.get(dt, 0) > 0 else 0.50
        for dt in all_dates
    }
    breadth_prev = {dt: (raw_breadth[all_dates[i - 1]] if i > 0 else 0.50) for i, dt in enumerate(all_dates)}
    return ohlc_map, all_dates, breadth_prev


def compute_robust_metrics(eq_series: pd.Series) -> tuple[float, float, float]:
    if len(eq_series) < 30 or float(eq_series.iloc[0]) <= 0:
        return np.nan, np.nan, np.nan

    t_yrs = ((eq_series.index - eq_series.index[0]).days / 365.25).to_numpy(dtype=float)
    y_log = np.log(eq_series.to_numpy(dtype=float))
    slope = float(np.polyfit(t_yrs, y_log, 1)[0])
    rar_pct = (np.exp(slope) - 1.0) * 100.0

    vals = eq_series.to_numpy(dtype=float)
    dts = eq_series.index
    peak_val, peak_dt = vals[0], dts[0]
    in_dd, cur_min_dd = False, 0.0
    dd_depths, dd_lengths = [], []
    for i in range(1, len(vals)):
        if vals[i] >= peak_val:
            if in_dd and cur_min_dd < 0:
                dd_depths.append(abs(cur_min_dd) * 100.0)
                dd_lengths.append(max(1, (dts[i] - peak_dt).days))
            peak_val, peak_dt, in_dd, cur_min_dd = vals[i], dts[i], False, 0.0
        else:
            in_dd = True
            cur_min_dd = min(cur_min_dd, (vals[i] / peak_val) - 1.0)
    if in_dd and cur_min_dd < 0:
        dd_depths.append(abs(cur_min_dd) * 100.0)
        dd_lengths.append(max(1, (dts[-1] - peak_dt).days))

    if dd_depths:
        avg_dd = float(np.mean(sorted(dd_depths, reverse=True)[:5]))
        avg_len_yr = float(np.mean(sorted(dd_lengths, reverse=True)[:5])) / 365.25
        denom = avg_dd * max(avg_len_yr, 0.05)
        r_cubed = rar_pct / denom if denom > 0 else 0.0
    else:
        r_cubed = 0.0

    monthly = eq_series.groupby(eq_series.index.to_period("M")).last().pct_change().dropna()
    m_std_ann = float(monthly.std() * np.sqrt(12.0) * 100.0) if len(monthly) >= 3 else 0.0
    r_sharpe = (rar_pct / m_std_ann) if m_std_ann > 0 else 0.0
    return round(rar_pct, 2), round(r_cubed, 2), round(r_sharpe, 2)


def subperiod_stats(series: pd.Series, start_dt: str) -> tuple[float, float, float]:
    s = series.loc[series.index >= pd.Timestamp(start_dt)]
    if len(s) < 15 or float(s.iloc[0]) <= 0:
        return np.nan, np.nan, np.nan
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 0.01)
    cagr = ((float(s.iloc[-1]) / float(s.iloc[0])) ** (1.0 / yrs) - 1.0) * 100.0
    dd = float((s / s.cummax() - 1.0).min() * 100.0)
    calmar = (cagr / abs(dd)) if dd < 0 else 0.0
    return round(cagr, 2), round(dd, 2), round(calmar, 2)


VARIANTS = [
    # --- Baseline ---
    {"name": "BASE_D20_N050",         "group": "0_Baseline",  "slots": 10, "risk_pct": 0.0050, "cap": 0.20, "macro_exit": "none",       "target_pct": 0.0,  "trail_arm": 0.0,  "dd_brake": False},
    # --- Group 1: Macro Regime Portfolio De-Risking ---
    {"name": "D20_EXIT_BREADTH25",    "group": "1_MacroExit", "slots": 10, "risk_pct": 0.0050, "cap": 0.20, "macro_exit": "breadth_25", "target_pct": 0.0,  "trail_arm": 0.0,  "dd_brake": False},
    {"name": "D20_EXIT_BREADTH20",    "group": "1_MacroExit", "slots": 10, "risk_pct": 0.0050, "cap": 0.20, "macro_exit": "breadth_20", "target_pct": 0.0,  "trail_arm": 0.0,  "dd_brake": False},
    {"name": "D20_EXIT_NIFTY_M2",     "group": "1_MacroExit", "slots": 10, "risk_pct": 0.0050, "cap": 0.20, "macro_exit": "nifty_m2",   "target_pct": 0.0,  "trail_arm": 0.0,  "dd_brake": False},
    {"name": "D20_EXIT_NIFTY_M3",     "group": "1_MacroExit", "slots": 10, "risk_pct": 0.0050, "cap": 0.20, "macro_exit": "nifty_m3",   "target_pct": 0.0,  "trail_arm": 0.0,  "dd_brake": False},
    {"name": "D20_HALF_BREADTH25",    "group": "1_MacroExit", "slots": 10, "risk_pct": 0.0050, "cap": 0.20, "macro_exit": "half_b25",   "target_pct": 0.0,  "trail_arm": 0.0,  "dd_brake": False},
    # --- Group 2: Profit-Lock Targets & Trailing Lock-In ---
    {"name": "D20_TGT_20",            "group": "2_ProfitLock","slots": 10, "risk_pct": 0.0050, "cap": 0.20, "macro_exit": "none",       "target_pct": 0.20, "trail_arm": 0.0,  "dd_brake": False},
    {"name": "D20_TGT_25",            "group": "2_ProfitLock","slots": 10, "risk_pct": 0.0050, "cap": 0.20, "macro_exit": "none",       "target_pct": 0.25, "trail_arm": 0.0,  "dd_brake": False},
    {"name": "D20_TGT_30",            "group": "2_ProfitLock","slots": 10, "risk_pct": 0.0050, "cap": 0.20, "macro_exit": "none",       "target_pct": 0.30, "trail_arm": 0.0,  "dd_brake": False},
    {"name": "D20_TRAIL_10_LOCK2",    "group": "2_ProfitLock","slots": 10, "risk_pct": 0.0050, "cap": 0.20, "macro_exit": "none",       "target_pct": 0.0,  "trail_arm": 0.10, "dd_brake": False},
    # --- Group 3: Conviction Concentration & DD Brake ---
    {"name": "D20_CONC8_N075",        "group": "3_ConcBrake", "slots": 8,  "risk_pct": 0.0075, "cap": 0.20, "macro_exit": "none",       "target_pct": 0.0,  "trail_arm": 0.0,  "dd_brake": False},
    {"name": "D20_CONC6_N100",        "group": "3_ConcBrake", "slots": 6,  "risk_pct": 0.0100, "cap": 0.25, "macro_exit": "none",       "target_pct": 0.0,  "trail_arm": 0.0,  "dd_brake": False},
    {"name": "D20_CONC8_MACRO_BRAKE", "group": "3_ConcBrake", "slots": 8,  "risk_pct": 0.0075, "cap": 0.20, "macro_exit": "breadth_25", "target_pct": 0.0,  "trail_arm": 0.0,  "dd_brake": True},
    {"name": "D20_COMBO_CONC8_T25",   "group": "3_ConcBrake", "slots": 8,  "risk_pct": 0.0075, "cap": 0.20, "macro_exit": "breadth_25", "target_pct": 0.25, "trail_arm": 0.0,  "dd_brake": True},
]


def run_variant(
    cfg: dict,
    ohlc_map: dict[str, dict[pd.Timestamp, dict]],
    all_dates: list[pd.Timestamp],
    nifty_ratio_prev: dict[pd.Timestamp, float],
    breadth_prev: dict[pd.Timestamp, float],
    initial_capital: float = 500_000.0,
    min_turnover_cr: float = 10.0,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
) -> tuple[dict, pd.DataFrame]:
    slots = int(cfg["slots"])
    max_sec = 2
    time_d = 20
    base_risk_pct = float(cfg["risk_pct"])
    max_stock_wt = float(cfg["cap"])
    macro_exit = cfg["macro_exit"]
    target_pct = float(cfg["target_pct"])
    trail_arm = float(cfg["trail_arm"])
    use_dd_brake = bool(cfg["dd_brake"])

    cash = initial_capital
    treasury = LiquidCashSleeve(enabled=True)
    peak_nav = initial_capital
    brake_active = False

    positions: dict[str, dict] = {}
    last_close: dict[str, float] = {}
    closed_trades: list[dict] = []
    eq_rows: list[dict] = []
    invested_days = 0

    symbols = sorted(ohlc_map.keys())

    for dt_idx, dt in enumerate(all_dates):
        dt_str = str(dt.date())
        if dt_idx > 0:
            treasury.step()

        b_prev = breadth_prev.get(dt, 0.50)
        n_rat = nifty_ratio_prev.get(dt, 1.0)

        macro_full_exit = (
            (macro_exit == "breadth_25" and b_prev < 0.25)
            or (macro_exit == "breadth_20" and b_prev < 0.20)
            or (macro_exit == "nifty_m2" and n_rat < 0.98)
            or (macro_exit == "nifty_m3" and n_rat < 0.97)
        )
        macro_half_trim = (macro_exit == "half_b25" and b_prev < 0.25)

        # 1. Check EXITS on open positions
        for sym in list(positions.keys()):
            bar = ohlc_map[sym].get(dt)
            if bar is None:
                continue
            pos = positions[sym]
            pos["days_held"] += 1
            o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]

            # Partial macro trim (50% once per trade at open)
            if macro_half_trim and not pos["trimmed"] and pos["qty"] >= 2:
                trim_qty = pos["qty"] // 2
                sn = trim_qty * o
                sc = calc_eq_sell_cost(sn, slippage, dp_charge)
                cash += max(0.0, sn - sc)
                frac = trim_qty / pos["qty"]
                cb_part = (trim_qty * pos["entry_px"]) + (pos["buy_cost"] * frac)
                net_pnl = (sn - sc) - cb_part
                closed_trades.append({
                    "variant": cfg["name"], "symbol": sym, "sector": pos["sector"],
                    "entry_date": pos["entry_date"], "exit_date": dt_str, "days_held": pos["days_held"],
                    "entry_px": round(pos["entry_px"], 2), "exit_px": round(o, 2), "qty": trim_qty,
                    "exit_reason": "macro_half_trim", "net_pnl": round(net_pnl, 2),
                    "net_ret_pct": round((net_pnl / cb_part) * 100.0, 2) if cb_part > 0 else 0.0,
                })
                pos["qty"] -= trim_qty
                pos["buy_cost"] *= (1.0 - frac)
                pos["trimmed"] = True

            ex_px, ex_r = None, None

            # (a) Full macro liquidation at open
            if macro_full_exit:
                ex_px, ex_r = o, f"macro_{macro_exit}"

            # (b) Profit-lock stop (armed on prior EOD close >= +trail_arm, zero lookahead)
            if ex_px is None and pos["lock_armed"]:
                lock_px = pos["entry_px"] * 1.02
                if o <= lock_px:
                    ex_px, ex_r = o, "profit_lock_gap"
                elif l <= lock_px:
                    ex_px, ex_r = lock_px, "profit_lock_2pct"

            # (c) Hard Profit Target (if enabled)
            if ex_px is None and target_pct > 0:
                tgt_px = pos["entry_px"] * (1.0 + target_pct)
                if o >= tgt_px:
                    ex_px, ex_r = o, f"tgt_{int(target_pct*100)}_gap"
                elif h >= tgt_px:
                    ex_px, ex_r = tgt_px, f"tgt_{int(target_pct*100)}"

            # (d) 20-day Time Exit at close
            if ex_px is None and pos["days_held"] >= time_d:
                ex_px, ex_r = c, f"time_{time_d}d"

            if ex_px is not None:
                sn = pos["qty"] * ex_px
                sc = calc_eq_sell_cost(sn, slippage, dp_charge)
                cash += max(0.0, sn - sc)
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_pnl = (sn - sc) - cb
                closed_trades.append({
                    "variant": cfg["name"], "symbol": sym, "sector": pos["sector"],
                    "entry_date": pos["entry_date"], "exit_date": dt_str, "days_held": pos["days_held"],
                    "entry_px": round(pos["entry_px"], 2), "exit_px": round(ex_px, 2), "qty": pos["qty"],
                    "exit_reason": ex_r, "net_pnl": round(net_pnl, 2),
                    "net_ret_pct": round((net_pnl / cb) * 100.0, 2) if cb > 0 else 0.0,
                })
                positions.pop(sym, None)
            else:
                # Arm profit-lock for NEXT session if today's EOD close clears +trail_arm
                if trail_arm > 0 and not pos["lock_armed"] and c >= pos["entry_px"] * (1.0 + trail_arm):
                    pos["lock_armed"] = True

            last_close[sym] = c

        # 2. Compute current NAV & DD Brake state (using prior peak)
        inv_open = sum(
            p["qty"] * (ohlc_map[s].get(dt, {}).get("open", last_close.get(s, p["entry_px"])))
            for s, p in positions.items()
        )
        cur_nav = cash + treasury.value() + inv_open
        cur_dd = (cur_nav / peak_nav) - 1.0 if peak_nav > 0 else 0.0
        if use_dd_brake:
            if cur_dd <= -0.08:
                brake_active = True
            elif cur_dd >= -0.04:
                brake_active = False
        eff_risk_pct = (base_risk_pct * 0.5) if brake_active else base_risk_pct

        # 3. Entry Gate: Nifty > 50 DMA & Breadth >= 35% (and not in macro_full_exit)
        gate_ok = (n_rat > 1.0) and (b_prev >= 0.35) and (not macro_full_exit)
        free_slots = slots - len(positions)

        if gate_ok and free_slots > 0:
            sec_counts: dict[str, int] = {}
            for p in positions.values():
                sec_counts[p["sector"]] = sec_counts.get(p["sector"], 0) + 1

            candidates = []
            for sym in symbols:
                if sym in positions:
                    continue
                bar = ohlc_map[sym].get(dt)
                if bar is None or bar["med_to_cr"] < min_turnover_cr:
                    continue
                e25, e200, hi20 = bar["ema25"], bar["ema200"], bar["hi20"]
                if not (np.isfinite(e25) and np.isfinite(e200) and np.isfinite(hi20) and e25 > e200):
                    continue
                o, h = bar["open"], bar["high"]
                if h > hi20:
                    trig_px = max(o, hi20)
                    candidates.append((bar["strength"], sym, bar["sector"], trig_px, bar["atr20"], bar["close"]))

            candidates.sort(key=lambda x: x[0], reverse=True)
            base_slot = cur_nav / slots

            for _, sym, sec, fill_px, a20, close_px in candidates:
                if free_slots <= 0:
                    break
                if sec_counts.get(sec, 0) >= max_sec:
                    continue
                avail_rs = cash + treasury.value()
                if avail_rs < base_slot * 0.25:
                    break
                if not (np.isfinite(a20) and a20 > 0):
                    continue

                raw_qty = int((eff_risk_pct * cur_nav) // a20)
                cap_rs = min(max_stock_wt * cur_nav, avail_rs * 0.995)
                qty = min(raw_qty, int(cap_rs // (fill_px * (1.0 + 0.0012 + slippage))))
                if qty <= 0:
                    continue

                notional = qty * fill_px
                bc = calc_eq_buy_cost(notional, slippage)
                req = notional + bc
                if req > cash:
                    cash += treasury.raise_cash(req - cash)
                if req > cash:
                    continue
                cash -= req

                positions[sym] = {
                    "sector": sec, "entry_date": dt_str, "entry_px": fill_px, "qty": qty,
                    "buy_cost": bc, "days_held": 0, "trimmed": False, "lock_armed": False,
                }
                last_close[sym] = close_px
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
                free_slots -= 1

        # 4. EOD NAV & LIQUIDCASE sweep
        if positions:
            invested_days += 1
        eod_inv = 0.0
        for sym, p in positions.items():
            bar = ohlc_map[sym].get(dt)
            px = bar["close"] if bar is not None else last_close.get(sym, p["entry_px"])
            last_close[sym] = px
            eod_inv += p["qty"] * px
        eod_nav = cash + treasury.value() + eod_inv
        cash = treasury.sweep(cash, eod_nav)
        eod_nav = cash + treasury.value() + eod_inv
        peak_nav = max(peak_nav, eod_nav)
        eq_rows.append({"date": dt, "nav": eod_nav})

    eq = pd.DataFrame(eq_rows).set_index("date")
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.01)
    final_nav = float(eq["nav"].iloc[-1])
    cagr = ((final_nav / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    max_dd = float((eq["nav"] / eq["nav"].cummax() - 1.0).min() * 100.0)
    rets = eq["nav"].pct_change().dropna()
    sharpe = float((rets.mean() / rets.std()) * np.sqrt(252.0)) if rets.std() > 0 else 0.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else 0.0
    ho_cagr, ho_dd, ho_calmar = subperiod_stats(eq["nav"], HOLDOUT_START)
    rar_pct, r_cubed, r_sharpe = compute_robust_metrics(eq["nav"])
    time_in_mkt = round((invested_days / max(len(all_dates), 1)) * 100.0, 1)

    tr_df = pd.DataFrame(closed_trades)
    if not tr_df.empty:
        n_trades = int(len(tr_df))
        win_pct = round(float((tr_df["net_pnl"] > 0).mean() * 100.0), 1)
        gw = float(tr_df.loc[tr_df["net_pnl"] > 0, "net_pnl"].sum())
        gl = abs(float(tr_df.loc[tr_df["net_pnl"] <= 0, "net_pnl"].sum()))
        pf = round(gw / gl, 2) if gl > 0 else 0.0
        avg_hold = round(float(tr_df["days_held"].mean()), 1)
    else:
        n_trades, win_pct, pf, avg_hold = 0, 0.0, 0.0, 0.0

    summary = {
        "variant": cfg["name"], "group": cfg["group"],
        "final_L": round(final_nav / 1e5, 2), "cagr": round(cagr, 2), "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2), "calmar": round(calmar, 2),
        "rar_pct": rar_pct, "r_cubed": r_cubed, "r_sharpe": r_sharpe,
        "ho_cagr": ho_cagr, "ho_dd": ho_dd, "ho_calmar": ho_calmar,
        "trades": n_trades, "win_pct": win_pct, "pf": pf, "avg_hold_d": avg_hold, "in_mkt_pct": time_in_mkt,
    }
    return summary, tr_df


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="S2 Round 4: D20_NOSTOP Macro De-Risking, Profit-Lock & Concentration.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    parser.add_argument("--min-turnover-cr", type=float, default=10.0)
    args = parser.parse_args()

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    # Shifted by 1 so day t uses t-1 EOD Nifty / SMA50 ratio (zero lookahead)
    bench_df["ratio_prev"] = (bench_df["close"] / bench_df["sma50"]).shift(1)
    nifty_ratio_prev = dict(zip(bench_df["date"], bench_df["ratio_prev"].fillna(1.0)))

    print(f"Loading Nifty 500 OHLCV from {RAW_STOCKS_DIR} (start={args.start_date})...", flush=True)
    ohlc_map, all_dates, breadth_prev = load_market_data(args.start_date, args.min_turnover_cr)
    print(f"Loaded {len(ohlc_map)} stocks across {len(all_dates)} sessions.", flush=True)

    rows = []
    best_calmar = -999.0
    best_trades = pd.DataFrame()
    best_name = ""

    for v in VARIANTS:
        print(f"  Running {v['name']} ({v['group']})...", flush=True)
        res, tr_df = run_variant(
            v, ohlc_map, all_dates, nifty_ratio_prev, breadth_prev,
            initial_capital=args.initial_capital, min_turnover_cr=args.min_turnover_cr,
        )
        rows.append(res)
        if res["calmar"] > best_calmar:
            best_calmar = res["calmar"]
            best_trades = tr_df
            best_name = v["name"]

    out_df = pd.DataFrame(rows).sort_values("calmar", ascending=False).reset_index(drop=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_SUMMARY, index=False)
    if not best_trades.empty:
        best_trades.to_csv(OUT_TRADES, index=False)

    print(f"\n=== S2 Round 4 Ablation ({time.time() - t0:.1f}s) ===")
    print("V5 Locked Reference: 74.85% CAGR | -13.16% MaxDD | 5.69 Calmar | 56.62% Holdout CAGR (-6.62% DD)\n")
    print(out_df.to_string(index=False))
    print(f"\nSaved summary -> {OUT_SUMMARY}")
    print(f"Saved best variant ({best_name}) tradebook -> {OUT_TRADES}")


if __name__ == "__main__":
    main()
