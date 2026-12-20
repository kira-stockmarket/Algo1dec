"""
S4 Research Round 1 — Systematic Equity Books Shootout
(Andreas Clenow + Larry Connors + Nick Radge + Laurens Bensdorp Dual-Engine)

Tests 12 strictly zero-lookahead, zero-ML, 100% OHLCV-native strategies on NSE Nifty 500:

  Group 1 — Andreas Clenow ("Stocks on the Move"):
    1. CLENOW_90D_BOOK       : Exact book rules — 90d log-slope*R^2, Close>SMA100, no >15% 1d jump,
                               Nifty>SMA200, weekly rebalance (exit if rank < top 20% or < SMA100), inv-ATR20 sizing
    2. CLENOW_60D_FAST       : 60d log-slope*R^2 + Nifty>SMA50 & Breadth>=35% + macro exit (<0.965*SMA50 or B<25%)
    3. CLENOW_90D_EQ_CONC8   : Concentrated 8-slot Clenow 90d (equal-slot) + Nifty>SMA50 & Breadth>=35% + macro exit

  Group 2 — Larry Connors ("Short Term Trading Strategies That Work"):
    4. CONNORS_RSI2_LT10_5D  : Close>SMA200, RSI(2)<10 -> buy T+1 open, exit Close>SMA5 (max 10d time stop)
    5. CONNORS_RSI2_LT5_5D   : Deeper dip RSI(2)<5, Close>SMA200 -> exit Close>SMA5 (higher WR, less friction)
    6. CONNORS_RSI2_LT5_10D  : Deeper dip RSI(2)<5, Close>SMA200 -> wider exit Close>SMA10 (beats NSE delivery cost)
    7. CONNORS_CUM2_LT15_10D : 2-day cumulative RSI(2)<15, Close>SMA200 -> exit Close>SMA10

  Group 3 — Nick Radge ("Unholy Grails"):
    8. RADGE_BB100_3SD       : Exact book — Close>SMA100+3*SD100 (ranked by 100d ROC), exit Close<SMA100-1*SD100, Nifty>SMA200
    9. RADGE_BB100_2SD       : Faster NSE midcap variant — Close>SMA100+2*SD100, exit Close<SMA100-1*SD100, Nifty>SMA50 & B>=35%
   10. RADGE_BB50_2SD_MACRO  : 50d Bollinger (+2SD entry / -1SD exit) + Nifty/Breadth macro exit

  Group 4 — Laurens Bensdorp ("Automated Stock Trading Systems" Dual-Engine Combos):
   11. BENSDORP_50CL_50CN    : 50% Clenow 60d Momentum + 50% Connors RSI(2)<5 (10d exit) + LIQUIDCASE
   12. BENSDORP_70CL_30CN    : 70% Clenow 60d Momentum + 30% Connors RSI(2)<5 (10d exit) + LIQUIDCASE

BENCHMARK PIPELINE (Apples-to-Apples vs V5 Locked: 74.85% CAGR, -13.16% MaxDD):
  - Universe      : NSE Nifty 500 (`data/raw/stocks/*.parquet`), 20d median turnover >= Rs 10 Cr
  - Period        : 2021-01-01 to latest + Out-of-Sample Holdout (2025-04-27+)
  - Capital       : Rs 5,00,000 initial, automated LIQUIDCASE sweep (~6.2% p.a.)
  - NSE Friction  : 0.10% STT both sides, 0.015% stamp (buy), 0.0035%*1.18 exch+GST,
                    Rs 15.93 DP charge (sell), 15 bps one-way slippage
  - Zero Lookahead: Every indicator, regression slope, R^2, RSI(2), Bollinger Band, and regime
                    gate is strictly shifted by 1 bar; fills execute at T+1 Open.

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/raw/` and `data/signals_v5/`.
  - Writes ONLY to `artifacts/s4/s4_round1_summary.csv`, `artifacts/s4/s4_round1_best_trades.csv`,
    and `artifacts/s4/s4_round1_best_equity.csv`.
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

OUT_SUMMARY = Path("artifacts/s4/s4_round1_summary.csv")
OUT_TRADES = Path("artifacts/s4/s4_round1_best_trades.csv")
OUT_EQUITY = Path("artifacts/s4/s4_round1_best_equity.csv")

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


def compute_rsi2(close: pd.Series) -> pd.Series:
    """Wilder 2-period RSI for Larry Connors mean reversion."""
    diff = close.diff()
    up = diff.clip(lower=0.0).fillna(0.0).to_numpy(dtype=float)
    dn = (-diff.clip(upper=0.0)).fillna(0.0).to_numpy(dtype=float)
    n = len(up)
    avg_u = np.full(n, np.nan, dtype=float)
    avg_d = np.full(n, np.nan, dtype=float)
    if n >= 3:
        avg_u[2] = np.mean(up[1:3])
        avg_d[2] = np.mean(dn[1:3])
        for i in range(3, n):
            avg_u[i] = (avg_u[i - 1] + up[i]) * 0.5
            avg_d[i] = (avg_d[i - 1] + dn[i]) * 0.5
    rs = avg_u / (avg_d + 1e-9)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return pd.Series(rsi, index=close.index)


def compute_clenow_score(close: pd.Series, window: int = 90) -> pd.Series:
    """Fast vectorized Andreas Clenow Momentum: Annualized Exp Regression Slope * R^2."""
    log_c = np.log(close.replace(0.0, np.nan).to_numpy(dtype=float))
    n = len(log_c)
    out = np.full(n, np.nan, dtype=float)
    if n < window:
        return pd.Series(out, index=close.index)

    x = np.arange(window, dtype=float)
    xc = x - x.mean()
    sxx = float(np.dot(xc, xc))

    windows = np.lib.stride_tricks.sliding_window_view(log_c, window)
    valid = np.all(np.isfinite(windows), axis=1)
    if not np.any(valid):
        return pd.Series(out, index=close.index)

    w_ok = windows[valid]
    y_mean = w_ok.mean(axis=1, keepdims=True)
    yc = w_ok - y_mean
    sxy = yc @ xc
    syy = np.sum(yc * yc, axis=1)

    slope = sxy / sxx
    r2 = np.where(syy > 1e-12, np.clip((sxy * sxy) / (sxx * syy), 0.0, 1.0), 0.0)
    ann_ret = np.exp(np.clip(slope * 252.0, -5.0, 5.0)) - 1.0
    scores = ann_ret * r2

    res = np.full(len(valid), np.nan, dtype=float)
    res[valid] = scores
    out[window - 1 :] = res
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
        buffer_rs = max(25_000.0, 0.10 * total_nav)
        deadband = max(25_000.0, 0.03 * total_nav)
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
    cl90_by_dt: dict[pd.Timestamp, list[tuple[str, float]]] = {}
    cl60_by_dt: dict[pd.Timestamp, list[tuple[str, float]]] = {}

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
        if len(df) < 220:
            continue

        h = df["high"].astype(float)
        l = df["low"].astype(float)
        c = df["close"].astype(float)
        v = df["volume"].astype(float) if has_vol else pd.Series(1e6, index=df.index)

        sma5 = c.rolling(5, min_periods=5).mean()
        sma10 = c.rolling(10, min_periods=10).mean()
        sma50 = c.rolling(50, min_periods=50).mean()
        sma100 = c.rolling(100, min_periods=100).mean()
        sma200 = c.rolling(200, min_periods=200).mean()
        sd50 = c.rolling(50, min_periods=50).std(ddof=0)
        sd100 = c.rolling(100, min_periods=100).std(ddof=0)

        atr20 = compute_wilder_atr(h, l, c, 20)
        rsi2 = compute_rsi2(c)
        cum_rsi2 = rsi2 + rsi2.shift(1)

        cl90 = compute_clenow_score(c, 90)
        cl60 = compute_clenow_score(c, 60)
        max_abs_1d_90 = c.pct_change().abs().rolling(90, min_periods=20).max()
        roc100 = c.pct_change(100)

        # Shift ALL indicators strictly by 1 for ZERO LOOKAHEAD
        df["c_prev"] = c.shift(1)
        df["sma5_prev"] = sma5.shift(1)
        df["sma10_prev"] = sma10.shift(1)
        df["sma50_raw"] = sma50
        df["sma50_prev"] = sma50.shift(1)
        df["sma100_prev"] = sma100.shift(1)
        df["sma200_prev"] = sma200.shift(1)
        df["bb100_u3_prev"] = (sma100 + 3.0 * sd100).shift(1)
        df["bb100_u2_prev"] = (sma100 + 2.0 * sd100).shift(1)
        df["bb100_l1_prev"] = (sma100 - 1.0 * sd100).shift(1)
        df["bb50_u2_prev"] = (sma50 + 2.0 * sd50).shift(1)
        df["bb50_l1_prev"] = (sma50 - 1.0 * sd50).shift(1)
        df["atr20_prev"] = atr20.shift(1)
        df["rsi2_prev"] = rsi2.shift(1)
        df["cum_rsi2_prev"] = cum_rsi2.shift(1)
        df["cl90_prev"] = cl90.shift(1)
        df["cl60_prev"] = cl60.shift(1)
        df["max_jump90_prev"] = max_abs_1d_90.shift(1)
        df["roc100_prev"] = roc100.shift(1)
        df["med_to_cr"] = ((c * v).rolling(20, min_periods=10).median() / 1e7).shift(1) if has_vol else min_turnover_cr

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

            c90 = float(r.cl90_prev) if np.isfinite(r.cl90_prev) else np.nan
            c60 = float(r.cl60_prev) if np.isfinite(r.cl60_prev) else np.nan
            if np.isfinite(c90):
                cl90_by_dt.setdefault(dt, []).append((sym, c90))
            if np.isfinite(c60):
                cl60_by_dt.setdefault(dt, []).append((sym, c60))

            sym_bars[dt] = {
                "symbol": sym, "sector": sec,
                "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
                "c_prev": float(r.c_prev) if np.isfinite(r.c_prev) else np.nan,
                "sma5": float(r.sma5_prev) if np.isfinite(r.sma5_prev) else np.nan,
                "sma10": float(r.sma10_prev) if np.isfinite(r.sma10_prev) else np.nan,
                "sma50": float(r.sma50_prev) if np.isfinite(r.sma50_prev) else np.nan,
                "sma100": float(r.sma100_prev) if np.isfinite(r.sma100_prev) else np.nan,
                "sma200": float(r.sma200_prev) if np.isfinite(r.sma200_prev) else np.nan,
                "bb100_u3": float(r.bb100_u3_prev) if np.isfinite(r.bb100_u3_prev) else np.nan,
                "bb100_u2": float(r.bb100_u2_prev) if np.isfinite(r.bb100_u2_prev) else np.nan,
                "bb100_l1": float(r.bb100_l1_prev) if np.isfinite(r.bb100_l1_prev) else np.nan,
                "bb50_u2": float(r.bb50_u2_prev) if np.isfinite(r.bb50_u2_prev) else np.nan,
                "bb50_l1": float(r.bb50_l1_prev) if np.isfinite(r.bb50_l1_prev) else np.nan,
                "atr20": float(r.atr20_prev) if np.isfinite(r.atr20_prev) else np.nan,
                "rsi2": float(r.rsi2_prev) if np.isfinite(r.rsi2_prev) else 50.0,
                "cum_rsi2": float(r.cum_rsi2_prev) if np.isfinite(r.cum_rsi2_prev) else 100.0,
                "cl90": c90 if np.isfinite(c90) else -999.0,
                "cl60": c60 if np.isfinite(c60) else -999.0,
                "max_jump90": float(r.max_jump90_prev) if np.isfinite(r.max_jump90_prev) else 0.0,
                "roc100": float(r.roc100_prev) if np.isfinite(r.roc100_prev) else -999.0,
                "med_to_cr": float(r.med_to_cr) if np.isfinite(r.med_to_cr) else 0.0,
            }
        ohlc_map[sym] = sym_bars

    all_dates = sorted(dates_set)
    raw_breadth = {
        dt: (breadth_above.get(dt, 0) / breadth_total[dt]) if breadth_total.get(dt, 0) > 0 else 0.50
        for dt in all_dates
    }
    breadth_prev = {dt: (raw_breadth[all_dates[i - 1]] if i > 0 else 0.50) for i, dt in enumerate(all_dates)}

    # Precompute cross-sectional Clenow percentile ranks per date (strictly shifted t-1)
    def build_pct_map(raw_map: dict[pd.Timestamp, list[tuple[str, float]]]) -> dict[pd.Timestamp, dict[str, float]]:
        out_m: dict[pd.Timestamp, dict[str, float]] = {}
        for dt, pairs in raw_map.items():
            pairs.sort(key=lambda x: x[1])
            n = len(pairs)
            if n > 0:
                out_m[dt] = {sym: (idx + 1) / n for idx, (sym, _) in enumerate(pairs)}
        return out_m

    cl90_pct = build_pct_map(cl90_by_dt)
    cl60_pct = build_pct_map(cl60_by_dt)
    return ohlc_map, all_dates, breadth_prev, cl90_pct, cl60_pct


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


SINGLE_VARIANTS = [
    # --- Group 1: Andreas Clenow ("Stocks on the Move") ---
    {"name": "CLENOW_90D_BOOK",      "book": "1_Clenow",  "fam": "clenow",  "win": 90, "slots": 10, "sizing": "atr", "regime": "sma200", "macro_exit": False},
    {"name": "CLENOW_60D_FAST",      "book": "1_Clenow",  "fam": "clenow",  "win": 60, "slots": 10, "sizing": "atr", "regime": "b35",    "macro_exit": True},
    {"name": "CLENOW_90D_EQ_CONC8",  "book": "1_Clenow",  "fam": "clenow",  "win": 90, "slots": 8,  "sizing": "eq",  "regime": "b35",    "macro_exit": True},
    # --- Group 2: Larry Connors ("Short Term Trading Strategies That Work") ---
    {"name": "CONNORS_RSI2_LT10_5D", "book": "2_Connors", "fam": "connors", "rsi_thr": 10.0, "cum2": False, "exit_ma": "sma5",  "slots": 10},
    {"name": "CONNORS_RSI2_LT5_5D",  "book": "2_Connors", "fam": "connors", "rsi_thr": 5.0,  "cum2": False, "exit_ma": "sma5",  "slots": 10},
    {"name": "CONNORS_RSI2_LT5_10D", "book": "2_Connors", "fam": "connors", "rsi_thr": 5.0,  "cum2": False, "exit_ma": "sma10", "slots": 10},
    {"name": "CONNORS_CUM2_LT15_10D","book": "2_Connors", "fam": "connors", "rsi_thr": 15.0, "cum2": True,  "exit_ma": "sma10", "slots": 10},
    # --- Group 3: Nick Radge ("Unholy Grails") ---
    {"name": "RADGE_BB100_3SD",      "book": "3_Radge",   "fam": "radge",   "bb_u": "bb100_u3", "bb_l": "bb100_l1", "slots": 10, "regime": "sma200", "macro_exit": False},
    {"name": "RADGE_BB100_2SD",      "book": "3_Radge",   "fam": "radge",   "bb_u": "bb100_u2", "bb_l": "bb100_l1", "slots": 10, "regime": "b35",    "macro_exit": False},
    {"name": "RADGE_BB50_2SD_MACRO", "book": "3_Radge",   "fam": "radge",   "bb_u": "bb50_u2",  "bb_l": "bb50_l1",  "slots": 10, "regime": "b35",    "macro_exit": True},
]


def run_single_strategy(
    cfg: dict,
    ohlc_map: dict[str, dict[pd.Timestamp, dict]],
    all_dates: list[pd.Timestamp],
    nifty_r50_prev: dict[pd.Timestamp, float],
    nifty_r200_prev: dict[pd.Timestamp, float],
    breadth_prev: dict[pd.Timestamp, float],
    cl90_pct: dict[pd.Timestamp, dict[str, float]],
    cl60_pct: dict[pd.Timestamp, dict[str, float]],
    initial_capital: float = 500_000.0,
    min_turnover_cr: float = 10.0,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    fam = cfg["fam"]
    slots = int(cfg["slots"])
    max_sec = 2
    max_stock_wt = 0.20

    cash = initial_capital
    treasury = LiquidCashSleeve(enabled=True)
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
        n50 = nifty_r50_prev.get(dt, 1.0)
        n200 = nifty_r200_prev.get(dt, 1.0)
        is_rebal_day = (dt_idx % 5 == 0)  # Weekly rebalance for Clenow

        macro_exit_now = bool(cfg.get("macro_exit", False)) and ((n50 < 0.965) or (b_prev < 0.25))

        # ==================== 1. EXITS ====================
        for sym in list(positions.keys()):
            bar = ohlc_map[sym].get(dt)
            if bar is None:
                continue
            pos = positions[sym]
            pos["days_held"] += 1
            o, l, c = bar["open"], bar["low"], bar["close"]
            c_prev = bar["c_prev"]
            ex_px, ex_r = None, None

            if macro_exit_now:
                ex_px, ex_r = o, "macro_exit"
            elif fam == "clenow":
                # Weekly check: sell if below 100 DMA or dropped out of top 20% Clenow rank
                if is_rebal_day and np.isfinite(c_prev):
                    pct_m = cl90_pct.get(dt, {}) if cfg["win"] == 90 else cl60_pct.get(dt, {})
                    if np.isfinite(bar["sma100"]) and c_prev < bar["sma100"]:
                        ex_px, ex_r = o, "clenow_lt_sma100"
                    elif pct_m.get(sym, 0.0) < 0.80:
                        ex_px, ex_r = o, "clenow_rank_drop"
            elif fam == "connors":
                # Disaster stop -15% OR Close > exit_ma (5d / 10d SMA) OR 10d time stop
                sl_px = pos["entry_px"] * 0.85
                ma_val = bar[cfg["exit_ma"]]
                if o <= sl_px:
                    ex_px, ex_r = o, "disaster_sl_gap"
                elif l <= sl_px:
                    ex_px, ex_r = sl_px, "disaster_sl15"
                elif np.isfinite(c_prev) and np.isfinite(ma_val) and c_prev > ma_val:
                    ex_px, ex_r = o, f"connors_gt_{cfg['exit_ma']}"
                elif pos["days_held"] >= 10:
                    ex_px, ex_r = c, "connors_time10d"
            elif fam == "radge":
                bb_l = bar[cfg["bb_l"]]
                if np.isfinite(c_prev) and np.isfinite(bb_l) and c_prev < bb_l:
                    ex_px, ex_r = o, "radge_lt_lower_bb"

            if ex_px is not None:
                sn = pos["qty"] * ex_px
                sc = calc_eq_sell_cost(sn, slippage, dp_charge)
                cash += max(0.0, sn - sc)
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_pnl = (sn - sc) - cb
                closed_trades.append({
                    "variant": cfg["name"], "book": cfg["book"], "symbol": sym, "sector": pos["sector"],
                    "entry_date": pos["entry_date"], "exit_date": dt_str, "days_held": pos["days_held"],
                    "entry_px": round(pos["entry_px"], 2), "exit_px": round(ex_px, 2), "qty": pos["qty"],
                    "exit_reason": ex_r, "net_pnl": round(net_pnl, 2),
                    "net_ret_pct": round((net_pnl / cb) * 100.0, 2) if cb > 0 else 0.0,
                })
                positions.pop(sym, None)
            last_close[sym] = c

        # ==================== 2. NAV & 20% CAP TRIM ====================
        inv_open = sum(
            p["qty"] * (ohlc_map[s].get(dt, {}).get("open", last_close.get(s, p["entry_px"])))
            for s, p in positions.items()
        )
        cur_nav = cash + treasury.value() + inv_open

        cap_trig = max_stock_wt * 1.05 * cur_nav
        cap_tgt = max_stock_wt * cur_nav
        for sym, p in list(positions.items()):
            bar = ohlc_map[sym].get(dt)
            if bar is None:
                continue
            px = bar["open"]
            val = p["qty"] * px
            if val > cap_trig and p["qty"] > 1:
                trim_qty = int((val - cap_tgt) // px)
                if 0 < trim_qty < p["qty"]:
                    sn = trim_qty * px
                    sc = calc_eq_sell_cost(sn, slippage, dp_charge)
                    cash += max(0.0, sn - sc)
                    frac = trim_qty / p["qty"]
                    p["qty"] -= trim_qty
                    p["buy_cost"] *= (1.0 - frac)

        # ==================== 3. ENTRIES ====================
        free_slots = slots - len(positions)
        if fam == "clenow":
            reg_ok = (n200 > 1.0) if cfg["regime"] == "sma200" else ((n50 > 1.0) and (b_prev >= 0.35))
            can_enter = reg_ok and is_rebal_day and (not macro_exit_now) and (free_slots > 0)
        elif fam == "connors":
            # Connors buys dips in bull markets (Nifty > 200 DMA) every day
            can_enter = (n200 > 1.0) and (free_slots > 0)
        else:
            reg_ok = (n200 > 1.0) if cfg["regime"] == "sma200" else ((n50 > 1.0) and (b_prev >= 0.35))
            can_enter = reg_ok and (not macro_exit_now) and (free_slots > 0)

        if can_enter:
            sec_counts: dict[str, int] = {}
            for p in positions.values():
                sec_counts[p["sector"]] = sec_counts.get(p["sector"], 0) + 1

            cands = []
            for sym in symbols:
                if sym in positions:
                    continue
                bar = ohlc_map[sym].get(dt)
                if bar is None or bar["med_to_cr"] < min_turnover_cr:
                    continue
                c_prev = bar["c_prev"]
                if not (np.isfinite(c_prev) and c_prev > 0):
                    continue

                if fam == "clenow":
                    sc_val = bar["cl90"] if cfg["win"] == 90 else bar["cl60"]
                    pct_m = cl90_pct.get(dt, {}) if cfg["win"] == 90 else cl60_pct.get(dt, {})
                    if (
                        sc_val > 0.0 and pct_m.get(sym, 0.0) >= 0.80
                        and np.isfinite(bar["sma100"]) and c_prev > bar["sma100"]
                        and bar["max_jump90"] < 0.15
                    ):
                        cands.append((sc_val, sym, bar["sector"], bar["open"], bar["atr20"], bar["close"]))
                elif fam == "connors":
                    val_r = bar["cum_rsi2"] if cfg["cum2"] else bar["rsi2"]
                    if (
                        np.isfinite(bar["sma200"]) and c_prev > bar["sma200"]
                        and np.isfinite(bar["sma5"]) and c_prev < bar["sma5"]
                        and val_r < cfg["rsi_thr"]
                    ):
                        # Rank deepest oversold first (negate RSI so highest sorts first)
                        cands.append((-val_r, sym, bar["sector"], bar["open"], bar["atr20"], bar["close"]))
                elif fam == "radge":
                    bb_u = bar[cfg["bb_u"]]
                    if np.isfinite(bb_u) and c_prev > bb_u and bar["roc100"] > 0.0:
                        cands.append((bar["roc100"], sym, bar["sector"], bar["open"], bar["atr20"], bar["close"]))

            cands.sort(key=lambda x: x[0], reverse=True)
            slot_rs = cur_nav / slots
            for _, sym, sec, fill_px, a20, close_px in cands:
                if free_slots <= 0:
                    break
                if sec_counts.get(sec, 0) >= max_sec:
                    continue
                avail_rs = cash + treasury.value()
                if avail_rs < slot_rs * 0.25:
                    break

                if fam == "clenow" and cfg["sizing"] == "atr" and np.isfinite(a20) and a20 > 0:
                    # Clenow risk-parity sizing scaled for 10 slots (~0.25% daily ATR impact per slot)
                    raw_qty = int((0.0025 * cur_nav) // a20)
                    cap_rs = min(max_stock_wt * cur_nav, avail_rs * 0.995)
                    qty = min(raw_qty, int(cap_rs // (fill_px * (1.0 + 0.0012 + slippage))))
                else:
                    alloc = min(slot_rs, max_stock_wt * cur_nav, avail_rs * 0.995)
                    qty = int(alloc // (fill_px * (1.0 + 0.0012 + slippage)))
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
                    "buy_cost": bc, "days_held": 0,
                }
                last_close[sym] = close_px
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
                free_slots -= 1

        # ==================== 4. EOD MARK-TO-MARKET & LIQUIDCASE SWEEP ====================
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
        eq_rows.append({"date": dt, "nav": round(eod_nav, 2), "n_pos": len(positions)})

    eq_df = pd.DataFrame(eq_rows)
    tr_df = pd.DataFrame(closed_trades)
    summary = summarize_run(cfg["name"], cfg["book"], eq_df, tr_df, initial_capital, invested_days, len(all_dates))
    return summary, tr_df, eq_df


def summarize_run(
    name: str, book: str, eq_df: pd.DataFrame, tr_df: pd.DataFrame,
    initial_capital: float, invested_days: int, total_days: int
) -> dict:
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
    time_in_mkt = round((invested_days / max(total_days, 1)) * 100.0, 1)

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

    return {
        "variant": name, "book": book,
        "final_L": round(final_nav / 1e5, 2), "cagr": round(cagr, 2), "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2), "calmar": round(calmar, 2),
        "rar_pct": rar_pct, "r_cubed": r_cubed, "r_sharpe": r_sharpe,
        "ho_cagr": ho_cagr, "ho_dd": ho_dd, "ho_calmar": ho_calmar,
        "trades": n_trades, "win_pct": win_pct, "pf": pf, "rr_pct": rr_pct,
        "avg_hold_d": avg_hold, "in_mkt_pct": time_in_mkt,
    }


def build_bensdorp_blend(
    name: str, w_mom: float, eq_mom: pd.DataFrame, tr_mom: pd.DataFrame,
    eq_mr: pd.DataFrame, tr_mr: pd.DataFrame, initial_capital: float
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Combine Clenow Momentum + Connors Mean Reversion sleeves into a Bensdorp Dual-Engine portfolio."""
    s1 = eq_mom.set_index("date")["nav"] / initial_capital
    s2 = eq_mr.set_index("date")["nav"] / initial_capital
    r1 = s1.pct_change().fillna(0.0)
    r2 = s2.pct_change().fillna(0.0)
    comb_ret = w_mom * r1 + (1.0 - w_mom) * r2
    comb_nav = initial_capital * (1.0 + comb_ret).cumprod()
    eq_df = pd.DataFrame({"date": comb_nav.index, "nav": comb_nav.round(2).values})

    tr_c = pd.concat([tr_mom.assign(sleeve="CLENOW"), tr_mr.assign(sleeve="CONNORS")], ignore_index=True)
    if not tr_c.empty:
        tr_c["variant"] = name
        tr_c["book"] = "4_Bensdorp"
    inv_days = int(((eq_mom["n_pos"] > 0) | (eq_mr["n_pos"] > 0)).sum())
    summary = summarize_run(name, "4_Bensdorp", eq_df, tr_c, initial_capital, inv_days, len(eq_df))
    return summary, tr_c, eq_df


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="S4 Round 1: Clenow + Connors + Radge + Bensdorp Shootout.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    parser.add_argument("--min-turnover-cr", type=float, default=10.0)
    args = parser.parse_args()

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    bench_df["sma200"] = bench_df["close"].rolling(200, min_periods=200).mean()
    bench_df["r50_prev"] = (bench_df["close"] / bench_df["sma50"]).shift(1)
    bench_df["r200_prev"] = (bench_df["close"] / bench_df["sma200"]).shift(1)
    nifty_r50_prev = dict(zip(bench_df["date"], bench_df["r50_prev"].fillna(1.0)))
    nifty_r200_prev = dict(zip(bench_df["date"], bench_df["r200_prev"].fillna(1.0)))

    print(f"Loading Nifty 500 OHLCV & computing Clenow/Connors/Radge indicators (start={args.start_date})...", flush=True)
    ohlc_map, all_dates, breadth_prev, cl90_pct, cl60_pct = load_market_data(args.start_date, args.min_turnover_cr)
    print(f"Loaded {len(ohlc_map)} stocks across {len(all_dates)} sessions.", flush=True)

    rows = []
    eq_store: dict[str, pd.DataFrame] = {}
    tr_store: dict[str, pd.DataFrame] = {}

    for v in SINGLE_VARIANTS:
        print(f"  Running {v['name']} ({v['book']})...", flush=True)
        res, tr_df, eq_df = run_single_strategy(
            v, ohlc_map, all_dates, nifty_r50_prev, nifty_r200_prev, breadth_prev,
            cl90_pct, cl60_pct, initial_capital=args.initial_capital, min_turnover_cr=args.min_turnover_cr,
        )
        rows.append(res)
        eq_store[v["name"]] = eq_df
        tr_store[v["name"]] = tr_df

    for b_name, w_m in (("BENSDORP_50CL_50CN", 0.50), ("BENSDORP_70CL_30CN", 0.70)):
        print(f"  Building {b_name} (4_Bensdorp)...", flush=True)
        res, tr_df, eq_df = build_bensdorp_blend(
            b_name, w_m,
            eq_store["CLENOW_60D_FAST"], tr_store["CLENOW_60D_FAST"],
            eq_store["CONNORS_RSI2_LT5_10D"], tr_store["CONNORS_RSI2_LT5_10D"],
            args.initial_capital,
        )
        rows.append(res)
        eq_store[b_name] = eq_df
        tr_store[b_name] = tr_df

    out_df = pd.DataFrame(rows).sort_values("calmar", ascending=False).reset_index(drop=True)
    best_name = str(out_df.iloc[0]["variant"])

    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_SUMMARY, index=False)
    if not tr_store[best_name].empty:
        tr_store[best_name].to_csv(OUT_TRADES, index=False)
    eq_store[best_name].to_csv(OUT_EQUITY, index=False)

    r_cl = eq_store["CLENOW_60D_FAST"].set_index("date")["nav"].pct_change().dropna()
    r_cn = eq_store["CONNORS_RSI2_LT5_10D"].set_index("date")["nav"].pct_change().dropna()
    corr = float(r_cl.corr(r_cn)) if len(r_cl) > 10 else np.nan

    print(f"\n=== S4 Round 1: Systematic Books Shootout ({time.time() - t0:.1f}s) ===")
    print(f"Daily Return Correlation (Clenow 60d vs Connors RSI2<5): {corr:.3f}\n")
    print(out_df.to_string(index=False))
    print(f"\nSaved summary -> {OUT_SUMMARY}")
    print(f"Saved best variant ({best_name}) tradebook -> {OUT_TRADES}")
    print(f"Saved best variant ({best_name}) equity    -> {OUT_EQUITY}")


if __name__ == "__main__":
    main()
