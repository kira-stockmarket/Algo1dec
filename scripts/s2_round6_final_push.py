"""
S2 Research Round 6 — Winner Extension, Dual-Champion Hybrid & Regime/Sector Refinement

Builds directly on Round 5's two zero-ML finalists:
  - BASE_DUAL_B25_CONC8 : 40.40% CAGR, -21.66% DD, 1.87 Calmar, 2.83 PF, 83.82% OOS Holdout
  - BASE_SENS_N35       : 42.13% CAGR, -22.62% DD, 1.99 Sharpe, 7.37 R-Cubed, 61.8% WR

Tests 14 disciplined variants across 4 groups:

  Group 0 — Round 5 Baselines:
    1. BASE_DUAL_B25_CONC8   : 8 slots, 0.75% N, DD Brake -8%/-4%, Nifty<0.970*SMA50 OR Breadth<25%
    2. BASE_SENS_N35         : 10 slots, 0.50% N, no brake, Nifty<0.965*SMA50

  Group 1 — Hybrid of Both Round 5 Champions (N35 + Breadth<25% + Concentration/Brake):
    3. R6_N35_B25_N050       : 10 slots, 0.50% N, no brake, Nifty<0.965*SMA50 OR Breadth<25%
    4. R6_N35_B25_CONC8_BRK  : 8 slots,  0.75% N, DD Brake, Nifty<0.965*SMA50 OR Breadth<25%
    5. R6_N35_B25_N065_BRK   : 10 slots, 0.65% N, DD Brake, Nifty<0.965*SMA50 OR Breadth<25%

  Group 2 — Day-20 Winner Extension (Exit flat/losers at Day 20; let strong winners run):
    6. R6_EXT_WIN10_TO30     : BASE_DUAL_B25_CONC8 + if Day-20 close >= +10%, hold to Day 30
    7. R6_EXT_WIN15_TO35     : BASE_DUAL_B25_CONC8 + if Day-20 close >= +15%, hold to Day 35
    8. R6_EXT_WIN10_TRAIL10  : BASE_DUAL_B25_CONC8 + if Day-20 close >= +10%, trail 10d Donchian low (max 45d)
    9. R6_N35_EXT_WIN10_TO30 : BASE_SENS_N35 + if Day-20 close >= +10%, hold to Day 30

  Group 3 — Breadth Gate, Dynamic Sizing, Sector Cap & Breakout Lookback:
   10. R6_BREADTH_ENTRY40    : BASE_DUAL_B25_CONC8 with stricter Breadth >= 40% entry gate
   11. R6_BREADTH_SCALED     : Dynamic N-sizing (0.50% N if Breadth<55%, 0.85% N if >=55%), 8 slots, N35+B25, DD Brake
   12. R6_SEC_CAP1           : BASE_DUAL_B25_CONC8 with max 1 stock per sector
   13. R6_SEC_CAP3           : BASE_DUAL_B25_CONC8 with max 3 stocks per sector
   14. R6_HI15_ENTRY         : BASE_DUAL_B25_CONC8 with 15-day Donchian breakout (hi15)

All variants use:
  - Identical NSE delivery friction as V5 (0.10% STT both sides, 0.015% stamp, exch+SEBI+18% GST,
    Rs 15.93 DP charge, 15 bps one-way slippage) + LIQUIDCASE idle-cash sweep (~6.2% p.a.).
  - Strict zero-lookahead (all indicators, Nifty/SMA50 ratio, breadth, and Donchian levels shifted by 1).
  - Curtis Faith's Chapter 12 Robust Metrics (RAR%, R-Cubed, R-Sharpe) + Apr 2025+ OOS Holdout.

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/raw/`.
  - Writes ONLY to `artifacts/s2/s2_round6_summary.csv`, `artifacts/s2/s2_round6_best_trades.csv`,
    and `artifacts/s2/s2_round6_best_equity.csv`.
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
OUT_SUMMARY = Path("artifacts/s2/s2_round6_summary.csv")
OUT_TRADES = Path("artifacts/s2/s2_round6_best_trades.csv")
OUT_EQUITY = Path("artifacts/s2/s2_round6_best_equity.csv")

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

        df["atr20_prev"] = atr20.shift(1)
        df["sma50_raw"] = sma50
        df["ema25_prev"] = ema25.shift(1)
        df["ema200_prev"] = ema200.shift(1)
        df["hi15_prev"] = h.rolling(15, min_periods=15).max().shift(1)
        df["hi20_prev"] = h.rolling(20, min_periods=20).max().shift(1)
        df["lo10_prev"] = l.rolling(10, min_periods=10).min().shift(1)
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
                "atr20": float(r.atr20_prev) if np.isfinite(r.atr20_prev) else np.nan,
                "ema25": float(r.ema25_prev) if np.isfinite(r.ema25_prev) else np.nan,
                "ema200": float(r.ema200_prev) if np.isfinite(r.ema200_prev) else np.nan,
                "hi15": float(r.hi15_prev) if np.isfinite(r.hi15_prev) else np.nan,
                "hi20": float(r.hi20_prev) if np.isfinite(r.hi20_prev) else np.nan,
                "lo10": float(r.lo10_prev) if np.isfinite(r.lo10_prev) else np.nan,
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
    # --- Group 0: Round 5 Baselines ---
    {"name": "BASE_DUAL_B25_CONC8",  "group": "0_Baseline",  "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    {"name": "BASE_SENS_N35",        "group": "0_Baseline",  "slots": 10, "max_sec": 2, "risk_pct": 0.0050, "nifty_cut": 0.965, "breadth_cut": 0.00, "b_entry": 0.35, "dd_brake": False, "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    # --- Group 1: Hybrid of Both Round 5 Champions ---
    {"name": "R6_N35_B25_N050",      "group": "1_Hybrid",    "slots": 10, "max_sec": 2, "risk_pct": 0.0050, "nifty_cut": 0.965, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": False, "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_N35_B25_CONC8_BRK", "group": "1_Hybrid",    "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.965, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_N35_B25_N065_BRK",  "group": "1_Hybrid",    "slots": 10, "max_sec": 2, "risk_pct": 0.0065, "nifty_cut": 0.965, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    # --- Group 2: Day-20 Winner Extension ---
    {"name": "R6_EXT_WIN10_TO30",    "group": "2_WinExtend", "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "fixed",   "ext_thr": 0.10, "ext_max_d": 30, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_EXT_WIN15_TO35",    "group": "2_WinExtend", "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "fixed",   "ext_thr": 0.15, "ext_max_d": 35, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_EXT_WIN10_TRAIL10", "group": "2_WinExtend", "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "trail10", "ext_thr": 0.10, "ext_max_d": 45, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_N35_EXT_WIN10_TO30","group": "2_WinExtend", "slots": 10, "max_sec": 2, "risk_pct": 0.0050, "nifty_cut": 0.965, "breadth_cut": 0.00, "b_entry": 0.35, "dd_brake": False, "ext_mode": "fixed",   "ext_thr": 0.10, "ext_max_d": 30, "hi_key": "hi20", "b_scale": False},
    # --- Group 3: Breadth Gate, Dynamic Sizing, Sector Cap & Lookback ---
    {"name": "R6_BREADTH_ENTRY40",   "group": "3_Structure", "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.40, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_BREADTH_SCALED",    "group": "3_Structure", "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.965, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": True},
    {"name": "R6_SEC_CAP1",          "group": "3_Structure", "slots": 8,  "max_sec": 1, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_SEC_CAP3",          "group": "3_Structure", "slots": 8,  "max_sec": 3, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_HI15_ENTRY",        "group": "3_Structure", "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi15", "b_scale": False},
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
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    slots = int(cfg["slots"])
    max_sec = int(cfg["max_sec"])
    base_time_d = 20
    base_risk_pct = float(cfg["risk_pct"])
    max_stock_wt = 0.20
    nifty_cut = float(cfg["nifty_cut"])
    breadth_cut = float(cfg["breadth_cut"])
    b_entry = float(cfg["b_entry"])
    use_dd_brake = bool(cfg["dd_brake"])
    ext_mode = cfg["ext_mode"]
    ext_thr = float(cfg["ext_thr"])
    ext_max_d = int(cfg["ext_max_d"])
    hi_key = cfg["hi_key"]
    use_b_scale = bool(cfg["b_scale"])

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
        macro_full_exit = (n_rat < nifty_cut) or (breadth_cut > 0.0 and b_prev < breadth_cut)

        # 1. Check EXITS on open positions
        for sym in list(positions.keys()):
            bar = ohlc_map[sym].get(dt)
            if bar is None:
                continue
            pos = positions[sym]
            pos["days_held"] += 1
            o, l, c = bar["open"], bar["low"], bar["close"]

            ex_px, ex_r = None, None
            if macro_full_exit:
                ex_px, ex_r = o, "macro_exit"

            # If already in Day-20+ winner-extension trail mode, check shifted 10-day Donchian low
            if ex_px is None and pos["extended"] and ext_mode == "trail10":
                lo10 = bar["lo10"]
                if np.isfinite(lo10):
                    if o <= lo10:
                        ex_px, ex_r = o, "ext_trail10_gap"
                    elif l <= lo10:
                        ex_px, ex_r = lo10, "ext_trail10"

            # Check Day-20 decision or max extended day
            if ex_px is None:
                if not pos["extended"] and pos["days_held"] >= base_time_d:
                    cur_ret = (c / pos["entry_px"]) - 1.0
                    if ext_mode != "none" and cur_ret >= ext_thr:
                        pos["extended"] = True
                    else:
                        ex_px, ex_r = c, "time_20d"
                elif pos["extended"] and pos["days_held"] >= ext_max_d:
                    ex_px, ex_r = c, f"ext_time_{ext_max_d}d"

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

            last_close[sym] = c

        # 2. Compute current NAV & DD Brake / Breadth-Scaled Risk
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

        if use_b_scale:
            step_risk = 0.0085 if b_prev >= 0.55 else 0.0050
        else:
            step_risk = base_risk_pct
        eff_risk_pct = (step_risk * 0.5) if brake_active else step_risk

        # 3. Entry Gate: Nifty > 50 DMA & Breadth >= b_entry
        gate_ok = (n_rat > 1.0) and (b_prev >= b_entry) and (not macro_full_exit)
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
                e25, e200 = bar["ema25"], bar["ema200"]
                hi_lvl = bar[hi_key]
                if not (np.isfinite(e25) and np.isfinite(e200) and np.isfinite(hi_lvl) and e25 > e200):
                    continue
                o, h = bar["open"], bar["high"]
                if h > hi_lvl:
                    trig_px = max(o, hi_lvl)
                    candidates.append((bar["strength"], sym, bar["sector"], trig_px, bar["atr20"], bar["close"]))

            candidates.sort(key=lambda x: x[0], reverse=True)
            base_slot = cur_nav / slots

            for _, sym, sec, fill_px, a20, close_px in candidates:
                if free_slots <= 0:
                    break
                if sec_counts.get(sec, 0) >= max_sec:
                    continue
                avail_rs = cash + treasury.value()
                if avail_rs < base_slot * 0.25 or not (np.isfinite(a20) and a20 > 0):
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
                    "buy_cost": bc, "days_held": 0, "extended": False,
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
        eq_rows.append({"date": dt, "nav": round(eod_nav, 2), "n_pos": len(positions), "brake": int(brake_active)})

    eq_df = pd.DataFrame(eq_rows)
    eq = eq_df.set_index("date")["nav"]
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.01)
    final_nav = float(eq.iloc[-1])
    cagr = ((final_nav / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    max_dd = float((eq / eq.cummax() - 1.0).min() * 100.0)
    rets = eq.pct_change().dropna()
    sharpe = float((rets.mean() / rets.std()) * np.sqrt(252.0)) if rets.std() > 0 else 0.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else 0.0
    ho_cagr, ho_dd, ho_calmar = subperiod_stats(eq, HOLDOUT_START)
    rar_pct, r_cubed, r_sharpe = compute_robust_metrics(eq)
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
    return summary, tr_df, eq_df


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="S2 Round 6: Winner Extension, Dual-Champion Hybrid & Structure Sweep.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    parser.add_argument("--min-turnover-cr", type=float, default=10.0)
    args = parser.parse_args()

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    bench_df["ratio_prev"] = (bench_df["close"] / bench_df["sma50"]).shift(1)
    nifty_ratio_prev = dict(zip(bench_df["date"], bench_df["ratio_prev"].fillna(1.0)))

    print(f"Loading Nifty 500 OHLCV from {RAW_STOCKS_DIR} (start={args.start_date})...", flush=True)
    ohlc_map, all_dates, breadth_prev = load_market_data(args.start_date, args.min_turnover_cr)
    print(f"Loaded {len(ohlc_map)} stocks across {len(all_dates)} sessions.", flush=True)

    rows = []
    best_calmar = -999.0
    best_trades = pd.DataFrame()
    best_eq = pd.DataFrame()
    best_name = ""

    for v in VARIANTS:
        print(f"  Running {v['name']} ({v['group']})...", flush=True)
        res, tr_df, eq_df = run_variant(
            v, ohlc_map, all_dates, nifty_ratio_prev, breadth_prev,
            initial_capital=args.initial_capital, min_turnover_cr=args.min_turnover_cr,
        )
        rows.append(res)
        if res["calmar"] > best_calmar:
            best_calmar = res["calmar"]
            best_trades = tr_df
            best_eq = eq_df
            best_name = v["name"]

    out_df = pd.DataFrame(rows).sort_values("calmar", ascending=False).reset_index(drop=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_SUMMARY, index=False)
    if not best_trades.empty:
        best_trades.to_csv(OUT_TRADES, index=False)
    if not best_eq.empty:
        best_eq.to_csv(OUT_EQUITY, index=False)

    print(f"\n=== S2 Round 6 Ablation ({time.time() - t0:.1f}s) ===")
    print("V5 Locked Reference: 74.85% CAGR | -13.16% MaxDD | 5.69 Calmar | 56.62% Holdout CAGR (-6.62% DD)\n")
    print(out_df.to_string(index=False))
    print(f"\nSaved summary -> {OUT_SUMMARY}")
    print(f"Saved best variant ({best_name}) tradebook -> {OUT_TRADES}")
    print(f"Saved best variant ({best_name}) equity curve -> {OUT_EQUITY}")


if __name__ == "__main__":
    main()
"""
S2 Research Round 6 — Winner Extension, Dual-Champion Hybrid & Regime/Sector Refinement

Builds directly on Round 5's two zero-ML finalists:
  - BASE_DUAL_B25_CONC8 : 40.40% CAGR, -21.66% DD, 1.87 Calmar, 2.83 PF, 83.82% OOS Holdout
  - BASE_SENS_N35       : 42.13% CAGR, -22.62% DD, 1.99 Sharpe, 7.37 R-Cubed, 61.8% WR

Tests 14 disciplined variants across 4 groups:

  Group 0 — Round 5 Baselines:
    1. BASE_DUAL_B25_CONC8   : 8 slots, 0.75% N, DD Brake -8%/-4%, Nifty<0.970*SMA50 OR Breadth<25%
    2. BASE_SENS_N35         : 10 slots, 0.50% N, no brake, Nifty<0.965*SMA50

  Group 1 — Hybrid of Both Round 5 Champions (N35 + Breadth<25% + Concentration/Brake):
    3. R6_N35_B25_N050       : 10 slots, 0.50% N, no brake, Nifty<0.965*SMA50 OR Breadth<25%
    4. R6_N35_B25_CONC8_BRK  : 8 slots,  0.75% N, DD Brake, Nifty<0.965*SMA50 OR Breadth<25%
    5. R6_N35_B25_N065_BRK   : 10 slots, 0.65% N, DD Brake, Nifty<0.965*SMA50 OR Breadth<25%

  Group 2 — Day-20 Winner Extension (Exit flat/losers at Day 20; let strong winners run):
    6. R6_EXT_WIN10_TO30     : BASE_DUAL_B25_CONC8 + if Day-20 close >= +10%, hold to Day 30
    7. R6_EXT_WIN15_TO35     : BASE_DUAL_B25_CONC8 + if Day-20 close >= +15%, hold to Day 35
    8. R6_EXT_WIN10_TRAIL10  : BASE_DUAL_B25_CONC8 + if Day-20 close >= +10%, trail 10d Donchian low (max 45d)
    9. R6_N35_EXT_WIN10_TO30 : BASE_SENS_N35 + if Day-20 close >= +10%, hold to Day 30

  Group 3 — Breadth Gate, Dynamic Sizing, Sector Cap & Breakout Lookback:
   10. R6_BREADTH_ENTRY40    : BASE_DUAL_B25_CONC8 with stricter Breadth >= 40% entry gate
   11. R6_BREADTH_SCALED     : Dynamic N-sizing (0.50% N if Breadth<55%, 0.85% N if >=55%), 8 slots, N35+B25, DD Brake
   12. R6_SEC_CAP1           : BASE_DUAL_B25_CONC8 with max 1 stock per sector
   13. R6_SEC_CAP3           : BASE_DUAL_B25_CONC8 with max 3 stocks per sector
   14. R6_HI15_ENTRY         : BASE_DUAL_B25_CONC8 with 15-day Donchian breakout (hi15)

All variants use:
  - Identical NSE delivery friction as V5 (0.10% STT both sides, 0.015% stamp, exch+SEBI+18% GST,
    Rs 15.93 DP charge, 15 bps one-way slippage) + LIQUIDCASE idle-cash sweep (~6.2% p.a.).
  - Strict zero-lookahead (all indicators, Nifty/SMA50 ratio, breadth, and Donchian levels shifted by 1).
  - Curtis Faith's Chapter 12 Robust Metrics (RAR%, R-Cubed, R-Sharpe) + Apr 2025+ OOS Holdout.

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/raw/`.
  - Writes ONLY to `artifacts/s2/s2_round6_summary.csv`, `artifacts/s2/s2_round6_best_trades.csv`,
    and `artifacts/s2/s2_round6_best_equity.csv`.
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
OUT_SUMMARY = Path("artifacts/s2/s2_round6_summary.csv")
OUT_TRADES = Path("artifacts/s2/s2_round6_best_trades.csv")
OUT_EQUITY = Path("artifacts/s2/s2_round6_best_equity.csv")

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

        df["atr20_prev"] = atr20.shift(1)
        df["sma50_raw"] = sma50
        df["ema25_prev"] = ema25.shift(1)
        df["ema200_prev"] = ema200.shift(1)
        df["hi15_prev"] = h.rolling(15, min_periods=15).max().shift(1)
        df["hi20_prev"] = h.rolling(20, min_periods=20).max().shift(1)
        df["lo10_prev"] = l.rolling(10, min_periods=10).min().shift(1)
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
                "atr20": float(r.atr20_prev) if np.isfinite(r.atr20_prev) else np.nan,
                "ema25": float(r.ema25_prev) if np.isfinite(r.ema25_prev) else np.nan,
                "ema200": float(r.ema200_prev) if np.isfinite(r.ema200_prev) else np.nan,
                "hi15": float(r.hi15_prev) if np.isfinite(r.hi15_prev) else np.nan,
                "hi20": float(r.hi20_prev) if np.isfinite(r.hi20_prev) else np.nan,
                "lo10": float(r.lo10_prev) if np.isfinite(r.lo10_prev) else np.nan,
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
    # --- Group 0: Round 5 Baselines ---
    {"name": "BASE_DUAL_B25_CONC8",  "group": "0_Baseline",  "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    {"name": "BASE_SENS_N35",        "group": "0_Baseline",  "slots": 10, "max_sec": 2, "risk_pct": 0.0050, "nifty_cut": 0.965, "breadth_cut": 0.00, "b_entry": 0.35, "dd_brake": False, "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    # --- Group 1: Hybrid of Both Round 5 Champions ---
    {"name": "R6_N35_B25_N050",      "group": "1_Hybrid",    "slots": 10, "max_sec": 2, "risk_pct": 0.0050, "nifty_cut": 0.965, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": False, "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_N35_B25_CONC8_BRK", "group": "1_Hybrid",    "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.965, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_N35_B25_N065_BRK",  "group": "1_Hybrid",    "slots": 10, "max_sec": 2, "risk_pct": 0.0065, "nifty_cut": 0.965, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    # --- Group 2: Day-20 Winner Extension ---
    {"name": "R6_EXT_WIN10_TO30",    "group": "2_WinExtend", "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "fixed",   "ext_thr": 0.10, "ext_max_d": 30, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_EXT_WIN15_TO35",    "group": "2_WinExtend", "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "fixed",   "ext_thr": 0.15, "ext_max_d": 35, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_EXT_WIN10_TRAIL10", "group": "2_WinExtend", "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "trail10", "ext_thr": 0.10, "ext_max_d": 45, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_N35_EXT_WIN10_TO30","group": "2_WinExtend", "slots": 10, "max_sec": 2, "risk_pct": 0.0050, "nifty_cut": 0.965, "breadth_cut": 0.00, "b_entry": 0.35, "dd_brake": False, "ext_mode": "fixed",   "ext_thr": 0.10, "ext_max_d": 30, "hi_key": "hi20", "b_scale": False},
    # --- Group 3: Breadth Gate, Dynamic Sizing, Sector Cap & Lookback ---
    {"name": "R6_BREADTH_ENTRY40",   "group": "3_Structure", "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.40, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_BREADTH_SCALED",    "group": "3_Structure", "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.965, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": True},
    {"name": "R6_SEC_CAP1",          "group": "3_Structure", "slots": 8,  "max_sec": 1, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_SEC_CAP3",          "group": "3_Structure", "slots": 8,  "max_sec": 3, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi20", "b_scale": False},
    {"name": "R6_HI15_ENTRY",        "group": "3_Structure", "slots": 8,  "max_sec": 2, "risk_pct": 0.0075, "nifty_cut": 0.970, "breadth_cut": 0.25, "b_entry": 0.35, "dd_brake": True,  "ext_mode": "none",    "ext_thr": 0.0,  "ext_max_d": 20, "hi_key": "hi15", "b_scale": False},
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
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    slots = int(cfg["slots"])
    max_sec = int(cfg["max_sec"])
    base_time_d = 20
    base_risk_pct = float(cfg["risk_pct"])
    max_stock_wt = 0.20
    nifty_cut = float(cfg["nifty_cut"])
    breadth_cut = float(cfg["breadth_cut"])
    b_entry = float(cfg["b_entry"])
    use_dd_brake = bool(cfg["dd_brake"])
    ext_mode = cfg["ext_mode"]
    ext_thr = float(cfg["ext_thr"])
    ext_max_d = int(cfg["ext_max_d"])
    hi_key = cfg["hi_key"]
    use_b_scale = bool(cfg["b_scale"])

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
        macro_full_exit = (n_rat < nifty_cut) or (breadth_cut > 0.0 and b_prev < breadth_cut)

        # 1. Check EXITS on open positions
        for sym in list(positions.keys()):
            bar = ohlc_map[sym].get(dt)
            if bar is None:
                continue
            pos = positions[sym]
            pos["days_held"] += 1
            o, l, c = bar["open"], bar["low"], bar["close"]

            ex_px, ex_r = None, None
            if macro_full_exit:
                ex_px, ex_r = o, "macro_exit"

            # If already in Day-20+ winner-extension trail mode, check shifted 10-day Donchian low
            if ex_px is None and pos["extended"] and ext_mode == "trail10":
                lo10 = bar["lo10"]
                if np.isfinite(lo10):
                    if o <= lo10:
                        ex_px, ex_r = o, "ext_trail10_gap"
                    elif l <= lo10:
                        ex_px, ex_r = lo10, "ext_trail10"

            # Check Day-20 decision or max extended day
            if ex_px is None:
                if not pos["extended"] and pos["days_held"] >= base_time_d:
                    cur_ret = (c / pos["entry_px"]) - 1.0
                    if ext_mode != "none" and cur_ret >= ext_thr:
                        pos["extended"] = True
                    else:
                        ex_px, ex_r = c, "time_20d"
                elif pos["extended"] and pos["days_held"] >= ext_max_d:
                    ex_px, ex_r = c, f"ext_time_{ext_max_d}d"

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

            last_close[sym] = c

        # 2. Compute current NAV & DD Brake / Breadth-Scaled Risk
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

        if use_b_scale:
            step_risk = 0.0085 if b_prev >= 0.55 else 0.0050
        else:
            step_risk = base_risk_pct
        eff_risk_pct = (step_risk * 0.5) if brake_active else step_risk

        # 3. Entry Gate: Nifty > 50 DMA & Breadth >= b_entry
        gate_ok = (n_rat > 1.0) and (b_prev >= b_entry) and (not macro_full_exit)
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
                e25, e200 = bar["ema25"], bar["ema200"]
                hi_lvl = bar[hi_key]
                if not (np.isfinite(e25) and np.isfinite(e200) and np.isfinite(hi_lvl) and e25 > e200):
                    continue
                o, h = bar["open"], bar["high"]
                if h > hi_lvl:
                    trig_px = max(o, hi_lvl)
                    candidates.append((bar["strength"], sym, bar["sector"], trig_px, bar["atr20"], bar["close"]))

            candidates.sort(key=lambda x: x[0], reverse=True)
            base_slot = cur_nav / slots

            for _, sym, sec, fill_px, a20, close_px in candidates:
                if free_slots <= 0:
                    break
                if sec_counts.get(sec, 0) >= max_sec:
                    continue
                avail_rs = cash + treasury.value()
                if avail_rs < base_slot * 0.25 or not (np.isfinite(a20) and a20 > 0):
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
                    "buy_cost": bc, "days_held": 0, "extended": False,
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
        eq_rows.append({"date": dt, "nav": round(eod_nav, 2), "n_pos": len(positions), "brake": int(brake_active)})

    eq_df = pd.DataFrame(eq_rows)
    eq = eq_df.set_index("date")["nav"]
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.01)
    final_nav = float(eq.iloc[-1])
    cagr = ((final_nav / initial_capital) ** (1.0 / years) - 1.0) * 100.0
    max_dd = float((eq / eq.cummax() - 1.0).min() * 100.0)
    rets = eq.pct_change().dropna()
    sharpe = float((rets.mean() / rets.std()) * np.sqrt(252.0)) if rets.std() > 0 else 0.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else 0.0
    ho_cagr, ho_dd, ho_calmar = subperiod_stats(eq, HOLDOUT_START)
    rar_pct, r_cubed, r_sharpe = compute_robust_metrics(eq)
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
    return summary, tr_df, eq_df


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="S2 Round 6: Winner Extension, Dual-Champion Hybrid & Structure Sweep.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    parser.add_argument("--min-turnover-cr", type=float, default=10.0)
    args = parser.parse_args()

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    bench_df["ratio_prev"] = (bench_df["close"] / bench_df["sma50"]).shift(1)
    nifty_ratio_prev = dict(zip(bench_df["date"], bench_df["ratio_prev"].fillna(1.0)))

    print(f"Loading Nifty 500 OHLCV from {RAW_STOCKS_DIR} (start={args.start_date})...", flush=True)
    ohlc_map, all_dates, breadth_prev = load_market_data(args.start_date, args.min_turnover_cr)
    print(f"Loaded {len(ohlc_map)} stocks across {len(all_dates)} sessions.", flush=True)

    rows = []
    best_calmar = -999.0
    best_trades = pd.DataFrame()
    best_eq = pd.DataFrame()
    best_name = ""

    for v in VARIANTS:
        print(f"  Running {v['name']} ({v['group']})...", flush=True)
        res, tr_df, eq_df = run_variant(
            v, ohlc_map, all_dates, nifty_ratio_prev, breadth_prev,
            initial_capital=args.initial_capital, min_turnover_cr=args.min_turnover_cr,
        )
        rows.append(res)
        if res["calmar"] > best_calmar:
            best_calmar = res["calmar"]
            best_trades = tr_df
            best_eq = eq_df
            best_name = v["name"]

    out_df = pd.DataFrame(rows).sort_values("calmar", ascending=False).reset_index(drop=True)
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_SUMMARY, index=False)
    if not best_trades.empty:
        best_trades.to_csv(OUT_TRADES, index=False)
    if not best_eq.empty:
        best_eq.to_csv(OUT_EQUITY, index=False)

    print(f"\n=== S2 Round 6 Ablation ({time.time() - t0:.1f}s) ===")
    print("V5 Locked Reference: 74.85% CAGR | -13.16% MaxDD | 5.69 Calmar | 56.62% Holdout CAGR (-6.62% DD)\n")
    print(out_df.to_string(index=False))
    print(f"\nSaved summary -> {OUT_SUMMARY}")
    print(f"Saved best variant ({best_name}) tradebook -> {OUT_TRADES}")
    print(f"Saved best variant ({best_name}) equity curve -> {OUT_EQUITY}")


if __name__ == "__main__":
    main()
