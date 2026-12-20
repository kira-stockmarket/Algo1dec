"""
S2 Research Round 9 — Standalone S2 (R6_BREADTH_SCALED) Win-Rate Optimization Suite

Locks on Round 6's standalone zero-ML champion:
  BASE_R6_BREADTH_SCALED: 42.69% CAGR | -18.72% MaxDD | 2.28 Calmar | 61.4% WR | 2.92 PF | 74.33% OOS Holdout

Tests 14 zero-ML levers designed specifically to filter out false breakouts and lift Win Rate
(targeting 65%–70%+ WR) while preserving CAGR, Calmar, Profit Factor, and R-Cubed:

  Group 0 — Baseline:
    1. BASE_R6_BREADTH_SCALED : Exact Round 6 standalone champion (8 slots, breadth-scaled N, N35+B25, DD brake)

  Group 1 — Breakout Quality & Anti-Chase Filters (Entry-Side False-Breakout Elimination):
    2. W9_CLOSE_CONFIRM       : EOD close > hi20 (t-1) -> enter T+1 open (kills intraday wick fakeouts)
    3. W9_ANTICHASE_12        : Reject overextended entries (prev_close <= 1.12 * ema25)
    4. W9_ANTICHASE_15        : Reject overextended entries (prev_close <= 1.15 * ema25)
    5. W9_RS_GT_NIFTY         : Stock 63d return > Nifty 63d return (true relative-strength leaders only)
    6. W9_VOL_120             : Accumulation volume confirmation (prev_vol >= 1.2 * vol_sma20)
    7. W9_ATR_CAP_45          : Volatility quality filter (atr20 / prev_close <= 4.5%, weeds out choppy flyers)

  Group 2 — Trend Alignment & Ranking Quality:
    8. W9_TREND_STACK         : Full stage-2 stack (prev_close > ema25 > sma50 > ema200 & sma50 rising 10d)
    9. W9_HIGH52_PROX85       : Within 15% of 52-week high (prev_close >= 0.85 * hi252)
   10. W9_MIN_STR_25          : Minimum Turtle Strength >= 2.5 (skip weak breakouts)

  Group 3 — Win-Rate Protecting Exit Tweaks (Zero Upside Cap):
   11. W9_BE_LOCK_10_TO_1     : Once trade reaches +10% (prev close), ratchet stop to +1% (never turn a winner red)
   12. W9_HOLD_25D            : 25-day hold instead of 20d (gives slow-starting breakouts 5 extra sessions)

  Group 4 — Clean Multi-Filter Combos (Max 2–3 Orthogonal Rules):
   13. W9_COMBO_QUALITY       : RS > Nifty + Anti-Chase <= 1.15*EMA25 + ATR% <= 4.5%
   14. W9_COMBO_QUALITY_BE    : W9_COMBO_QUALITY + (+10% -> +1% breakeven ratchet)

All variants use:
  - Identical NSE delivery friction (0.10% STT both sides, 0.015% stamp, exch+SEBI+18% GST,
    Rs 15.93 DP charge, 15 bps one-way slippage) + LIQUIDCASE idle-cash sweep (~6.2% p.a.).
  - Strict zero-lookahead (all indicators, Nifty/SMA50, RS, volume, and breakout levels shifted by 1).
  - Curtis Faith's Chapter 12 Robust Metrics (RAR%, R-Cubed, R-Sharpe) + Apr 2025+ OOS Holdout.

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/raw/`.
  - Writes ONLY to `artifacts/s2/s2_round9_winrate_summary.csv`, `artifacts/s2/s2_round9_best_trades.csv`,
    and `artifacts/s2/s2_round9_best_equity.csv`.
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
OUT_SUMMARY = Path("artifacts/s2/s2_round9_winrate_summary.csv")
OUT_TRADES = Path("artifacts/s2/s2_round9_best_trades.csv")
OUT_EQUITY = Path("artifacts/s2/s2_round9_best_equity.csv")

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
        if len(df) < 260:
            continue

        h = df["high"].astype(float)
        l = df["low"].astype(float)
        c = df["close"].astype(float)

        atr20 = compute_wilder_atr(h, l, c, 20)
        sma50 = c.rolling(50, min_periods=50).mean()
        ema25 = c.ewm(span=25, adjust=False).mean()
        ema200 = c.ewm(span=200, adjust=False).mean()
        hi20 = h.rolling(20, min_periods=20).max()
        hi252 = h.rolling(252, min_periods=200).max()

        df["c_prev"] = c.shift(1)
        df["atr20_prev"] = atr20.shift(1)
        df["atr_pct_prev"] = (atr20 / c.replace(0.0, np.nan)).shift(1)
        df["sma50_raw"] = sma50
        df["sma50_prev"] = sma50.shift(1)
        df["sma50_prev10"] = sma50.shift(11)
        df["ema25_prev"] = ema25.shift(1)
        df["ema200_prev"] = ema200.shift(1)
        df["hi20_prev"] = hi20.shift(1)
        df["hi20_prev2"] = hi20.shift(2)
        df["hi252_prev"] = hi252.shift(1)
        df["ret63_prev"] = c.pct_change(63).shift(1)
        df["strength_prev"] = ((c - c.shift(63)) / atr20.replace(0.0, np.nan)).shift(1)

        if has_vol:
            v = df["volume"].astype(float)
            df["med_to_cr"] = ((c * v).rolling(20, min_periods=10).median() / 1e7).shift(1)
            vol_sma20 = v.rolling(20, min_periods=10).mean().replace(0.0, np.nan)
            df["vol_ratio_prev"] = (v / vol_sma20).shift(1)
        else:
            df["med_to_cr"] = min_turnover_cr
            df["vol_ratio_prev"] = 1.5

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
                "atr_pct": float(r.atr_pct_prev) if np.isfinite(r.atr_pct_prev) else np.nan,
                "sma50": float(r.sma50_prev) if np.isfinite(r.sma50_prev) else np.nan,
                "sma50_10": float(r.sma50_prev10) if np.isfinite(r.sma50_prev10) else np.nan,
                "ema25": float(r.ema25_prev) if np.isfinite(r.ema25_prev) else np.nan,
                "ema200": float(r.ema200_prev) if np.isfinite(r.ema200_prev) else np.nan,
                "hi20": float(r.hi20_prev) if np.isfinite(r.hi20_prev) else np.nan,
                "hi20_prev2": float(r.hi20_prev2) if np.isfinite(r.hi20_prev2) else np.nan,
                "hi252": float(r.hi252_prev) if np.isfinite(r.hi252_prev) else np.nan,
                "ret63": float(r.ret63_prev) if np.isfinite(r.ret63_prev) else np.nan,
                "strength": float(r.strength_prev) if np.isfinite(r.strength_prev) else -999.0,
                "med_to_cr": float(r.med_to_cr) if np.isfinite(r.med_to_cr) else 0.0,
                "vol_ratio": float(r.vol_ratio_prev) if np.isfinite(r.vol_ratio_prev) else 1.0,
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
    {"name": "BASE_R6_BREADTH_SCALED", "group": "0_Baseline",  "close_conf": False, "max_ext": 0.0,  "rs_nifty": False, "min_vol": 0.0, "max_atr_pct": 0.0,   "trend_stack": False, "hi52_prox": 0.0,  "min_str": -99.0, "be_trig": 0.0,  "be_lock": 0.0,  "hold_d": 20},
    {"name": "W9_CLOSE_CONFIRM",       "group": "1_EntryQual", "close_conf": True,  "max_ext": 0.0,  "rs_nifty": False, "min_vol": 0.0, "max_atr_pct": 0.0,   "trend_stack": False, "hi52_prox": 0.0,  "min_str": -99.0, "be_trig": 0.0,  "be_lock": 0.0,  "hold_d": 20},
    {"name": "W9_ANTICHASE_12",        "group": "1_EntryQual", "close_conf": False, "max_ext": 1.12, "rs_nifty": False, "min_vol": 0.0, "max_atr_pct": 0.0,   "trend_stack": False, "hi52_prox": 0.0,  "min_str": -99.0, "be_trig": 0.0,  "be_lock": 0.0,  "hold_d": 20},
    {"name": "W9_ANTICHASE_15",        "group": "1_EntryQual", "close_conf": False, "max_ext": 1.15, "rs_nifty": False, "min_vol": 0.0, "max_atr_pct": 0.0,   "trend_stack": False, "hi52_prox": 0.0,  "min_str": -99.0, "be_trig": 0.0,  "be_lock": 0.0,  "hold_d": 20},
    {"name": "W9_RS_GT_NIFTY",         "group": "1_EntryQual", "close_conf": False, "max_ext": 0.0,  "rs_nifty": True,  "min_vol": 0.0, "max_atr_pct": 0.0,   "trend_stack": False, "hi52_prox": 0.0,  "min_str": -99.0, "be_trig": 0.0,  "be_lock": 0.0,  "hold_d": 20},
    {"name": "W9_VOL_120",             "group": "1_EntryQual", "close_conf": False, "max_ext": 0.0,  "rs_nifty": False, "min_vol": 1.2, "max_atr_pct": 0.0,   "trend_stack": False, "hi52_prox": 0.0,  "min_str": -99.0, "be_trig": 0.0,  "be_lock": 0.0,  "hold_d": 20},
    {"name": "W9_ATR_CAP_45",          "group": "1_EntryQual", "close_conf": False, "max_ext": 0.0,  "rs_nifty": False, "min_vol": 0.0, "max_atr_pct": 0.045, "trend_stack": False, "hi52_prox": 0.0,  "min_str": -99.0, "be_trig": 0.0,  "be_lock": 0.0,  "hold_d": 20},
    {"name": "W9_TREND_STACK",         "group": "2_TrendQual", "close_conf": False, "max_ext": 0.0,  "rs_nifty": False, "min_vol": 0.0, "max_atr_pct": 0.0,   "trend_stack": True,  "hi52_prox": 0.0,  "min_str": -99.0, "be_trig": 0.0,  "be_lock": 0.0,  "hold_d": 20},
    {"name": "W9_HIGH52_PROX85",       "group": "2_TrendQual", "close_conf": False, "max_ext": 0.0,  "rs_nifty": False, "min_vol": 0.0, "max_atr_pct": 0.0,   "trend_stack": False, "hi52_prox": 0.85, "min_str": -99.0, "be_trig": 0.0,  "be_lock": 0.0,  "hold_d": 20},
    {"name": "W9_MIN_STR_25",          "group": "2_TrendQual", "close_conf": False, "max_ext": 0.0,  "rs_nifty": False, "min_vol": 0.0, "max_atr_pct": 0.0,   "trend_stack": False, "hi52_prox": 0.0,  "min_str": 2.5,   "be_trig": 0.0,  "be_lock": 0.0,  "hold_d": 20},
    {"name": "W9_BE_LOCK_10_TO_1",     "group": "3_ExitWR",    "close_conf": False, "max_ext": 0.0,  "rs_nifty": False, "min_vol": 0.0, "max_atr_pct": 0.0,   "trend_stack": False, "hi52_prox": 0.0,  "min_str": -99.0, "be_trig": 0.10, "be_lock": 0.01, "hold_d": 20},
    {"name": "W9_HOLD_25D",            "group": "3_ExitWR",    "close_conf": False, "max_ext": 0.0,  "rs_nifty": False, "min_vol": 0.0, "max_atr_pct": 0.0,   "trend_stack": False, "hi52_prox": 0.0,  "min_str": -99.0, "be_trig": 0.0,  "be_lock": 0.0,  "hold_d": 25},
    {"name": "W9_COMBO_QUALITY",       "group": "4_Combo",     "close_conf": False, "max_ext": 1.15, "rs_nifty": True,  "min_vol": 0.0, "max_atr_pct": 0.045, "trend_stack": False, "hi52_prox": 0.0,  "min_str": -99.0, "be_trig": 0.0,  "be_lock": 0.0,  "hold_d": 20},
    {"name": "W9_COMBO_QUALITY_BE",    "group": "4_Combo",     "close_conf": False, "max_ext": 1.15, "rs_nifty": True,  "min_vol": 0.0, "max_atr_pct": 0.045, "trend_stack": False, "hi52_prox": 0.0,  "min_str": -99.0, "be_trig": 0.10, "be_lock": 0.01, "hold_d": 20},
]


def run_variant(
    cfg: dict,
    ohlc_map: dict[str, dict[pd.Timestamp, dict]],
    all_dates: list[pd.Timestamp],
    nifty_ratio_prev: dict[pd.Timestamp, float],
    nifty_ret63_prev: dict[pd.Timestamp, float],
    breadth_prev: dict[pd.Timestamp, float],
    initial_capital: float = 500_000.0,
    min_turnover_cr: float = 10.0,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    slots = 8
    max_sec = 2
    max_stock_wt = 0.20
    hold_d = int(cfg["hold_d"])
    close_conf = bool(cfg["close_conf"])
    max_ext = float(cfg["max_ext"])
    rs_nifty = bool(cfg["rs_nifty"])
    min_vol = float(cfg["min_vol"])
    max_atr_pct = float(cfg["max_atr_pct"])
    trend_stack = bool(cfg["trend_stack"])
    hi52_prox = float(cfg["hi52_prox"])
    min_str = float(cfg["min_str"])
    be_trig = float(cfg["be_trig"])
    be_lock = float(cfg["be_lock"])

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
        n_r63 = nifty_ret63_prev.get(dt, 0.0)
        macro_full_exit = (n_rat < 0.965) or (b_prev < 0.25)

        # 1. Check EXITS on open positions
        for sym in list(positions.keys()):
            bar = ohlc_map[sym].get(dt)
            if bar is None:
                continue
            pos = positions[sym]
            pos["days_held"] += 1
            o, l, c = bar["open"], bar["low"], bar["close"]

            if be_trig > 0.0 and not pos["be_armed"] and np.isfinite(bar["c_prev"]):
                if (bar["c_prev"] / pos["entry_px"]) - 1.0 >= be_trig:
                    pos["be_armed"] = True
                    pos["be_stop"] = pos["entry_px"] * (1.0 + be_lock)

            ex_px, ex_r = None, None
            if macro_full_exit:
                ex_px, ex_r = o, "macro_exit"

            if ex_px is None and pos["be_armed"] and np.isfinite(pos["be_stop"]):
                if o <= pos["be_stop"]:
                    ex_px, ex_r = o, "be_lock_gap"
                elif l <= pos["be_stop"]:
                    ex_px, ex_r = pos["be_stop"], "be_lock"

            if ex_px is None and pos["days_held"] >= hold_d:
                ex_px, ex_r = c, f"time_{hold_d}d"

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

        # 2. NAV & Breadth-Scaled Risk + DD Brake
        inv_open = sum(
            p["qty"] * (ohlc_map[s].get(dt, {}).get("open", last_close.get(s, p["entry_px"])))
            for s, p in positions.items()
        )
        cur_nav = cash + treasury.value() + inv_open
        cur_dd = (cur_nav / peak_nav) - 1.0 if peak_nav > 0 else 0.0
        if cur_dd <= -0.08:
            brake_active = True
        elif cur_dd >= -0.04:
            brake_active = False

        step_risk = 0.0085 if b_prev >= 0.55 else 0.0050
        eff_risk_pct = (step_risk * 0.5) if brake_active else step_risk

        # 3. Entry Gate: Nifty > 50 DMA & Breadth >= 35%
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
                e25, e200, hi20, c_prev = bar["ema25"], bar["ema200"], bar["hi20"], bar["c_prev"]
                if not (np.isfinite(e25) and np.isfinite(e200) and np.isfinite(hi20) and np.isfinite(c_prev) and e25 > e200):
                    continue

                if max_ext > 0.0 and c_prev > e25 * max_ext:
                    continue
                if rs_nifty and (not np.isfinite(bar["ret63"]) or bar["ret63"] <= n_r63):
                    continue
                if min_vol > 0.0 and bar["vol_ratio"] < min_vol:
                    continue
                if max_atr_pct > 0.0 and (not np.isfinite(bar["atr_pct"]) or bar["atr_pct"] > max_atr_pct):
                    continue
                if trend_stack:
                    s50, s50_10 = bar["sma50"], bar["sma50_10"]
                    if not (np.isfinite(s50) and np.isfinite(s50_10) and c_prev > e25 > s50 > e200 and s50 > s50_10):
                        continue
                if hi52_prox > 0.0 and (not np.isfinite(bar["hi252"]) or c_prev < bar["hi252"] * hi52_prox):
                    continue
                if bar["strength"] < min_str:
                    continue

                o, h = bar["open"], bar["high"]
                if close_conf:
                    hi20_p2 = bar["hi20_prev2"]
                    if np.isfinite(hi20_p2) and c_prev > hi20_p2:
                        candidates.append((bar["strength"], sym, bar["sector"], o, bar["atr20"], bar["close"]))
                else:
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
                    "buy_cost": bc, "days_held": 0, "be_armed": False, "be_stop": np.nan,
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
        wins = tr_df[tr_df["net_pnl"] > 0]
        losses = tr_df[tr_df["net_pnl"] <= 0]
        win_pct = round(float(len(wins) / n_trades * 100.0), 1)
        gw = float(wins["net_pnl"].sum())
        gl = abs(float(losses["net_pnl"].sum()))
        pf = round(gw / gl, 2) if gl > 0 else 0.0
        avg_w_pct = round(float(wins["net_ret_pct"].mean()), 2) if len(wins) else 0.0
        avg_l_pct = round(abs(float(losses["net_ret_pct"].mean())), 2) if len(losses) else 0.0
        rr_pct = round(avg_w_pct / avg_l_pct, 2) if avg_l_pct > 0 else 0.0
        avg_hold = round(float(tr_df["days_held"].mean()), 1)
    else:
        n_trades, win_pct, pf, rr_pct, avg_hold = 0, 0.0, 0.0, 0.0, 0.0

    summary = {
        "variant": cfg["name"], "group": cfg["group"],
        "final_L": round(final_nav / 1e5, 2), "cagr": round(cagr, 2), "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2), "calmar": round(calmar, 2),
        "rar_pct": rar_pct, "r_cubed": r_cubed, "r_sharpe": r_sharpe,
        "ho_cagr": ho_cagr, "ho_dd": ho_dd, "ho_calmar": ho_calmar,
        "trades": n_trades, "win_pct": win_pct, "pf": pf, "rr_pct": rr_pct,
        "avg_hold_d": avg_hold, "in_mkt_pct": time_in_mkt,
    }
    return summary, tr_df, eq_df


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="S2 Round 9: Standalone S2 Win-Rate Optimization Suite.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    parser.add_argument("--min-turnover-cr", type=float, default=10.0)
    args = parser.parse_args()

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    bench_df["ratio_prev"] = (bench_df["close"] / bench_df["sma50"]).shift(1)
    bench_df["ret63_prev"] = bench_df["close"].pct_change(63).shift(1)
    nifty_ratio_prev = dict(zip(bench_df["date"], bench_df["ratio_prev"].fillna(1.0)))
    nifty_ret63_prev = dict(zip(bench_df["date"], bench_df["ret63_prev"].fillna(0.0)))

    print(f"Loading Nifty 500 OHLCV from {RAW_STOCKS_DIR} (start={args.start_date})...", flush=True)
    ohlc_map, all_dates, breadth_prev = load_market_data(args.start_date, args.min_turnover_cr)
    print(f"Loaded {len(ohlc_map)} stocks across {len(all_dates)} sessions.", flush=True)

    rows = []
    best_score = -999.0
    best_trades = pd.DataFrame()
    best_eq = pd.DataFrame()
    best_name = ""

    for v in VARIANTS:
        print(f"  Running {v['name']} ({v['group']})...", flush=True)
        res, tr_df, eq_df = run_variant(
            v, ohlc_map, all_dates, nifty_ratio_prev, nifty_ret63_prev, breadth_prev,
            initial_capital=args.initial_capital, min_turnover_cr=args.min_turnover_cr,
        )
        rows.append(res)
        score = res["calmar"] if res["trades"] >= 150 else -999.0
        if score > best_score:
            best_score = score
            best_trades = tr_df
            best_eq = eq_df
            best_name = v["name"]

    out_df = pd.DataFrame(rows)
    base_row = out_df.loc[out_df["variant"] == "BASE_R6_BREADTH_SCALED"].iloc[0]
    out_df["wr_vs_base"] = (out_df["win_pct"] - base_row["win_pct"]).round(1)
    out_df["cagr_vs_base"] = (out_df["cagr"] - base_row["cagr"]).round(2)
    out_df = out_df.sort_values(["win_pct", "calmar"], ascending=[False, False]).reset_index(drop=True)

    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_SUMMARY, index=False)
    if not best_trades.empty:
        best_trades.to_csv(OUT_TRADES, index=False)
    if not best_eq.empty:
        best_eq.to_csv(OUT_EQUITY, index=False)

    print(f"\n=== S2 Round 9: Standalone Win-Rate Optimization ({time.time() - t0:.1f}s) ===")
    print("Sorted by Win Rate (descending):\n")
    print(out_df.to_string(index=False))
    print(f"\nSaved summary -> {OUT_SUMMARY}")
    print(f"Saved best-Calmar variant ({best_name}) tradebook -> {OUT_TRADES}")
    print(f"Saved best-Calmar variant ({best_name}) equity    -> {OUT_EQUITY}")


if __name__ == "__main__":
    main()
