"""
S3 Research Round 1 — Multi-Book Quantitative Shootout (Stine + Wilson + MacLean Fib)

Tests 12 strictly zero-lookahead, zero-ML strategies derived from:
  1. Jesse Stine — "Insider Buy Superstocks" (Base Breakouts > 30 WMA, BLT Pullbacks on 10 WMA
     Magic Line, Breakaway Gap Retest, Weekly Close < 10 WMA & Parabolic >60% Exits)
  2. Leon Wilson — "Breakthrough Trading" (34-Period Relative Adaptive Channels: Comparative
     Strength vs Nifty, Internal Strength, Directional Index, Volume Bias + 17-Week/85d Initial
     Highs + 3x ATR(21) Trailing Stop & Overbought-70 Exits)
  3. George MacLean — "Fibonacci & Gann Applications" (38.2%-61.8% Impulse Retracement Entries)
  4. Multi-Book Hybrids combining Wilson Relative Strength + Stine BLT + Fib Pullbacks

BENCHMARK EVALUATION PIPELINE (Apples-to-Apples vs V5 Locked: 74.85% CAGR, -13.16% MaxDD):
  - Universe      : NSE Nifty 500 (`data/raw/stocks/*.parquet`), 20d median turnover >= Rs 10 Cr
  - Period        : 2021-01-01 to latest + Out-of-Sample Holdout (2025-04-27+)
  - Portfolio     : Rs 5,00,000 initial capital, 10 slots, max 2/sector, 20% single-stock cap
  - Macro Gate    : Entries require Nifty > 50 DMA & Nifty-500 Breadth (% > 50 DMA) >= 35%
  - Idle Cash     : Automated LIQUIDCASE sweep (~6.2% p.a.)
  - NSE Friction  : 0.10% STT both sides, 0.015% stamp (buy), 0.0035%*1.18 exch+GST,
                    Rs 15.93 DP charge (sell), 15 bps one-way slippage
  - Zero Lookahead: Every indicator, channel, weekly close, and regime gate strictly shifted by 1.

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/raw/` and `data/signals_v5/`.
  - Writes ONLY to:
      - `artifacts/s3/s3_round1_summary.csv`
      - `artifacts/s3/s3_round1_best_trades.csv`
      - `artifacts/s3/s3_round1_best_equity.csv`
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

OUT_SUMMARY = Path("artifacts/s3/s3_round1_summary.csv")
OUT_TRADES = Path("artifacts/s3/s3_round1_best_trades.csv")
OUT_EQUITY = Path("artifacts/s3/s3_round1_best_equity.csv")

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


def wilder_smooth(arr: np.ndarray, period: int) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=float)
    if len(arr) < period:
        return out
    for i in range(period - 1, len(arr)):
        win = arr[i - period + 1 : i + 1]
        if np.all(np.isfinite(win)):
            out[i] = float(np.mean(win))
            for j in range(i + 1, len(arr)):
                out[j] = (((period - 1) * out[j - 1] + arr[j]) / period) if np.isfinite(arr[j]) else out[j - 1]
            break
    return out


def compute_rsi_series(series: pd.Series, period: int = 34) -> pd.Series:
    diff = series.diff()
    up = diff.clip(lower=0.0).fillna(0.0)
    down = (-diff.clip(upper=0.0)).fillna(0.0)
    # Leon Wilson Ch 2 EMA span = 2*period - 1 (Wilder equivalent)
    span = 2 * period - 1
    up_ma = up.ewm(span=span, adjust=False).mean()
    dn_ma = down.ewm(span=span, adjust=False).mean()
    return 100.0 - (100.0 / (1.0 + (up_ma / (dn_ma + 1e-9))))


def compute_dmi_index(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 34) -> pd.Series:
    """Leon Wilson Ch 4 Directional Index: 100 - 100 / (1 + PDI / MDI)."""
    up_move = high.diff()
    dn_move = -low.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    pdc = close.shift(1)
    tr = pd.concat([(high - low), (high - pdc).abs(), (pdc - low).abs()], axis=1).max(axis=1).to_numpy(dtype=float)

    tr_s = wilder_smooth(tr, period)
    p_s = wilder_smooth(plus_dm.astype(float), period)
    m_s = wilder_smooth(minus_dm.astype(float), period)
    pdi = np.where(tr_s > 0, 100.0 * p_s / tr_s, 0.0)
    mdi = np.where(tr_s > 0, 100.0 * m_s / tr_s, 0.0)
    idx = 100.0 - (100.0 / (1.0 + (pdi / (mdi + 1e-6))))
    return pd.Series(idx, index=close.index)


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


def load_market_data(start_date: str, nifty_close_map: dict[pd.Timestamp, float], min_turnover_cr: float = 10.0):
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
        if len(df) < 220:
            continue

        o = df["open"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        c = df["close"].astype(float)
        v = df["volume"].astype(float) if has_vol else pd.Series(1e6, index=df.index)

        # Core moving averages (10 WMA ~ 50 DMA, 30 WMA ~ 150 DMA)
        sma50 = c.rolling(50, min_periods=50).mean()
        sma150 = c.rolling(150, min_periods=150).mean()
        sma200 = c.rolling(200, min_periods=200).mean()

        # ATR(21) for Wilson 3x ATR trailing stop
        pdc = c.shift(1)
        tr = pd.concat([(h - l), (h - pdc).abs(), (pdc - l).abs()], axis=1).max(axis=1)
        atr21 = pd.Series(wilder_smooth(tr.to_numpy(dtype=float), 21), index=df.index)

        # ---- Jesse Stine Indicators ----
        # Tight base contraction: 20d range / 60d range & 10d range width
        hi20 = h.rolling(20, min_periods=20).max()
        lo20 = l.rolling(20, min_periods=20).min()
        hi60 = h.rolling(60, min_periods=60).max()
        lo60 = l.rolling(60, min_periods=60).min()
        hi10 = h.rolling(10, min_periods=10).max()
        lo10 = l.rolling(10, min_periods=10).min()
        base_width_60 = (hi60 - lo60) / lo60.replace(0.0, np.nan)
        tight10_pct = (hi10 - lo10) / c.replace(0.0, np.nan)
        vol20 = v.rolling(20, min_periods=10).mean().replace(0.0, np.nan)
        vol5 = v.rolling(5, min_periods=5).mean()
        vol_ratio = v / vol20
        vol_dry_ratio = vol5 / vol20
        ret63 = c.pct_change(63)
        ret20 = c.pct_change(20)
        # Breakaway thrust flag in last 3..15 sessions: single day >5% on >2x vol above 150DMA
        day_ret = c.pct_change()
        gap_thrust_day = ((day_ret >= 0.05) & (vol_ratio >= 2.0) & (c > sma150)).astype(float)
        # Most recent thrust bar low (forward-filled up to 15 days)
        thrust_low = l.where(gap_thrust_day > 0).ffill(limit=15)
        days_since_thrust = gap_thrust_day.rolling(15, min_periods=1).max()

        # Weekly close detection: mark when next trading day starts a new ISO week (so day t-1 was Friday/week-end)
        iso_wk = df["date"].dt.isocalendar().week.astype(int)
        iso_yr = df["date"].dt.isocalendar().year.astype(int)
        wk_id = iso_yr * 100 + iso_wk
        is_week_end = (wk_id != wk_id.shift(-1)).astype(int)

        # ---- Leon Wilson 34-Period Relative Adaptive Channels ----
        # 1. Comparative Strength Index (vs Nifty): RSI(Close / Nifty, 34)
        nifty_aligned = df["date"].map(nifty_close_map).ffill()
        rs_ratio = c / nifty_aligned.replace(0.0, np.nan)
        csc34 = compute_rsi_series(rs_ratio, 34)
        # 2. Internal Strength Index (34): 100 - 100/(1 + UpSum/DownSum)
        up_sum34 = c.diff().clip(lower=0.0).rolling(34, min_periods=34).sum()
        dn_sum34 = (-c.diff().clip(upper=0.0)).rolling(34, min_periods=34).sum()
        isi34 = 100.0 - (100.0 / (1.0 + (up_sum34 / (dn_sum34 + 1e-6))))
        # 3. Directional Price Channel Index (34)
        dpc34 = compute_dmi_index(h, l, c, 34)
        # 4. Volume Bias Channel Index (34)
        up_vol34 = v.where(c >= c.shift(1), 0.0).rolling(34, min_periods=34).sum()
        dn_vol34 = v.where(c <= c.shift(1), 0.0).rolling(34, min_periods=34).sum()
        vbc34 = 100.0 - (100.0 / (1.0 + (up_vol34 / (dn_vol34 + 1e-6))))
        # 17-week (~85-day) Initial High
        hi85 = h.rolling(85, min_periods=85).max()

        # ---- George MacLean Fibonacci 38.2%-61.8% Retracement of 63d Impulse ----
        hi63 = h.rolling(63, min_periods=63).max()
        lo63 = l.rolling(63, min_periods=63).min()
        impulse_pct = (hi63 / lo63.replace(0.0, np.nan)) - 1.0
        fib_retrace = (hi63 - c) / (hi63 - lo63).replace(0.0, np.nan)
        bull_rev_bar = ((c > o) & (c > h.shift(1))).astype(int)

        # ---- Shift ALL signals strictly by 1 bar for ZERO LOOKAHEAD ----
        df["c_prev"] = c.shift(1)
        df["h_prev"] = h.shift(1)
        df["l_prev"] = l.shift(1)
        df["sma50_raw"] = sma50
        df["sma50_prev"] = sma50.shift(1)
        df["sma50_prev10"] = sma50.shift(11)
        df["sma150_prev"] = sma150.shift(1)
        df["sma200_prev"] = sma200.shift(1)
        df["atr21_prev"] = atr21.shift(1)
        df["hi20_prev"] = hi20.shift(1)
        df["hi60_prev"] = hi60.shift(1)
        df["hi85_prev"] = hi85.shift(1)
        df["base_w60_prev"] = base_width_60.shift(1)
        df["tight10_prev"] = tight10_pct.shift(1)
        df["vol_rat_prev"] = vol_ratio.shift(1)
        df["vol_dry_prev"] = vol_dry_ratio.shift(1)
        df["ret63_prev"] = ret63.shift(1)
        df["ret20_prev"] = ret20.shift(1)
        df["thrust_low_prev"] = thrust_low.shift(1)
        df["has_thrust_prev"] = days_since_thrust.shift(1)
        df["was_wk_end_prev"] = is_week_end.shift(1)
        df["csc34_prev"] = csc34.shift(1)
        df["csc34_prev2"] = csc34.shift(2)
        df["isi34_prev"] = isi34.shift(1)
        df["dpc34_prev"] = dpc34.shift(1)
        df["vbc34_prev"] = vbc34.shift(1)
        df["imp_pct_prev"] = impulse_pct.shift(1)
        df["fib_ret_prev"] = fib_retrace.shift(1)
        df["bull_rev_prev"] = bull_rev_bar.shift(1)
        df["rank_score_prev"] = ((c - c.shift(63)) / atr21.replace(0.0, np.nan)).shift(1)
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

            sym_bars[dt] = {
                "symbol": sym, "sector": sec,
                "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
                "c_prev": float(r.c_prev) if np.isfinite(r.c_prev) else np.nan,
                "h_prev": float(r.h_prev) if np.isfinite(r.h_prev) else np.nan,
                "l_prev": float(r.l_prev) if np.isfinite(r.l_prev) else np.nan,
                "sma50": float(r.sma50_prev) if np.isfinite(r.sma50_prev) else np.nan,
                "sma50_10": float(r.sma50_prev10) if np.isfinite(r.sma50_prev10) else np.nan,
                "sma150": float(r.sma150_prev) if np.isfinite(r.sma150_prev) else np.nan,
                "sma200": float(r.sma200_prev) if np.isfinite(r.sma200_prev) else np.nan,
                "atr21": float(r.atr21_prev) if np.isfinite(r.atr21_prev) else np.nan,
                "hi20": float(r.hi20_prev) if np.isfinite(r.hi20_prev) else np.nan,
                "hi60": float(r.hi60_prev) if np.isfinite(r.hi60_prev) else np.nan,
                "hi85": float(r.hi85_prev) if np.isfinite(r.hi85_prev) else np.nan,
                "base_w60": float(r.base_w60_prev) if np.isfinite(r.base_w60_prev) else 9.0,
                "tight10": float(r.tight10_prev) if np.isfinite(r.tight10_prev) else 9.0,
                "vol_rat": float(r.vol_rat_prev) if np.isfinite(r.vol_rat_prev) else 0.0,
                "vol_dry": float(r.vol_dry_prev) if np.isfinite(r.vol_dry_prev) else 2.0,
                "ret63": float(r.ret63_prev) if np.isfinite(r.ret63_prev) else -1.0,
                "ret20": float(r.ret20_prev) if np.isfinite(r.ret20_prev) else -1.0,
                "thrust_low": float(r.thrust_low_prev) if np.isfinite(r.thrust_low_prev) else np.nan,
                "has_thrust": float(r.has_thrust_prev) if np.isfinite(r.has_thrust_prev) else 0.0,
                "was_wk_end": int(r.was_wk_end_prev) if np.isfinite(r.was_wk_end_prev) else 0,
                "csc34": float(r.csc34_prev) if np.isfinite(r.csc34_prev) else 50.0,
                "csc34_p2": float(r.csc34_prev2) if np.isfinite(r.csc34_prev2) else 50.0,
                "isi34": float(r.isi34_prev) if np.isfinite(r.isi34_prev) else 50.0,
                "dpc34": float(r.dpc34_prev) if np.isfinite(r.dpc34_prev) else 50.0,
                "vbc34": float(r.vbc34_prev) if np.isfinite(r.vbc34_prev) else 50.0,
                "imp_pct": float(r.imp_pct_prev) if np.isfinite(r.imp_pct_prev) else 0.0,
                "fib_ret": float(r.fib_ret_prev) if np.isfinite(r.fib_ret_prev) else -1.0,
                "bull_rev": int(r.bull_rev_prev) if np.isfinite(r.bull_rev_prev) else 0,
                "rank_score": float(r.rank_score_prev) if np.isfinite(r.rank_score_prev) else -999.0,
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
    # --- Group 1: Jesse Stine (Insider Buy Superstocks) ---
    {"name": "STINE_BASE_BO_10W",      "book": "1_Stine",  "entry": "stine_bo",     "exit": "stine_10w_para", "init_sl": 0.10, "atr_m": 0.0},
    {"name": "STINE_BLT_MAGIC",        "book": "1_Stine",  "entry": "stine_blt",    "exit": "stine_10w_para", "init_sl": 0.08, "atr_m": 0.0},
    {"name": "STINE_BLT_NO_CAP",       "book": "1_Stine",  "entry": "stine_blt",    "exit": "stine_10w_only", "init_sl": 0.08, "atr_m": 0.0},
    {"name": "STINE_GAP_RETEST",       "book": "1_Stine",  "entry": "stine_gap",    "exit": "stine_10w_only", "init_sl": 0.08, "atr_m": 0.0},
    # --- Group 2: Leon Wilson (Breakthrough Trading — 34-Period Relative Channels) ---
    {"name": "WILSON_CSC34_IH85",      "book": "2_Wilson", "entry": "wilson_csc",   "exit": "wilson_atr_ch",  "init_sl": 0.10, "atr_m": 3.0},
    {"name": "WILSON_CSC34_OB70",      "book": "2_Wilson", "entry": "wilson_csc",   "exit": "wilson_atr_ob",  "init_sl": 0.10, "atr_m": 3.0},
    {"name": "WILSON_ISI34_IH85",      "book": "2_Wilson", "entry": "wilson_isi",   "exit": "wilson_atr_ch",  "init_sl": 0.10, "atr_m": 3.0},
    {"name": "WILSON_DPC34_IH85",      "book": "2_Wilson", "entry": "wilson_dpc",   "exit": "wilson_atr_ch",  "init_sl": 0.10, "atr_m": 3.0},
    {"name": "WILSON_VBC34_IH85",      "book": "2_Wilson", "entry": "wilson_vbc",   "exit": "wilson_atr_ch",  "init_sl": 0.10, "atr_m": 3.0},
    # --- Group 3: George MacLean (Fibonacci) & Multi-Book Hybrids ---
    {"name": "FIB_PULLBACK_38_62",     "book": "3_Fib",    "entry": "fib_pullback", "exit": "atr_trail",      "init_sl": 0.08, "atr_m": 3.0},
    {"name": "HYBRID_WILSON_STINE_BLT","book": "4_Hybrid", "entry": "hyb_ws_blt",   "exit": "hyb_atr_10w",    "init_sl": 0.08, "atr_m": 3.0},
    {"name": "HYBRID_ALL3_SUPER",      "book": "4_Hybrid", "entry": "hyb_all3",     "exit": "hyb_2stage",     "init_sl": 0.08, "atr_m": 3.0},
]


def check_entry(entry_mode: str, bar: dict) -> tuple[bool, float, float]:
    """Return (triggered, fill_price, rank_score) strictly using shifted t-1 indicators."""
    c_prev = bar["c_prev"]
    s50 = bar["sma50"]
    s150 = bar["sma150"]
    if not (np.isfinite(c_prev) and np.isfinite(s50) and np.isfinite(s150) and c_prev > 0):
        return False, 0.0, -999.0

    o, h = bar["open"], bar["high"]
    score = bar["rank_score"]

    if entry_mode == "stine_bo":
        # Tight multi-week base (<35% 60d width), above 30 WMA (150 DMA), breaks 20d high with volume thrust
        if c_prev > s150 and bar["base_w60"] <= 0.35 and bar["vol_rat"] >= 1.5 and np.isfinite(bar["hi20"]) and h > bar["hi20"]:
            return True, max(o, bar["hi20"]), score
        return False, 0.0, -999.0

    if entry_mode == "stine_blt":
        # Buy Light & Tight near 10 WMA (50 DMA): Stage 2 (50>150, 50 rising), tight 10d range <= 11%,
        # drying volume (vol5 < 0.85*vol20), price within -2%..+6% of 50 DMA
        if (
            np.isfinite(bar["sma50_10"]) and s50 > s150 and s50 > bar["sma50_10"]
            and bar["ret63"] >= 0.12
            and 0.98 * s50 <= c_prev <= 1.06 * s50
            and bar["tight10"] <= 0.11
            and bar["vol_dry"] <= 0.85
        ):
            return True, o, score
        return False, 0.0, -999.0

    if entry_mode == "stine_gap":
        # Breakaway thrust in last 15d, pulls back within 4% of thrust bar low while holding above 150 DMA
        tl = bar["thrust_low"]
        if (
            bar["has_thrust"] > 0 and np.isfinite(tl) and c_prev > s150
            and tl * 0.98 <= c_prev <= tl * 1.05 and bar["vol_dry"] <= 0.90
        ):
            return True, o, score
        return False, 0.0, -999.0

    if entry_mode == "wilson_csc":
        # 34-period Comparative Strength bullish band (>55) + 17-week (85d) Initial High breakout
        if bar["csc34"] > 55.0 and c_prev > s50 and np.isfinite(bar["hi85"]) and h > bar["hi85"]:
            return True, max(o, bar["hi85"]), bar["csc34"] + score * 0.25
        return False, 0.0, -999.0

    if entry_mode == "wilson_isi":
        if bar["isi34"] > 55.0 and c_prev > s50 and np.isfinite(bar["hi85"]) and h > bar["hi85"]:
            return True, max(o, bar["hi85"]), bar["isi34"] + score * 0.25
        return False, 0.0, -999.0

    if entry_mode == "wilson_dpc":
        if bar["dpc34"] > 55.0 and c_prev > s50 and np.isfinite(bar["hi85"]) and h > bar["hi85"]:
            return True, max(o, bar["hi85"]), bar["dpc34"] + score * 0.25
        return False, 0.0, -999.0

    if entry_mode == "wilson_vbc":
        if bar["vbc34"] > 55.0 and c_prev > s50 and np.isfinite(bar["hi85"]) and h > bar["hi85"]:
            return True, max(o, bar["hi85"]), bar["vbc34"] + score * 0.25
        return False, 0.0, -999.0

    if entry_mode == "fib_pullback":
        # 63d impulse >= 25% above 150 DMA, retraced 38.2%-61.8%, bullish reversal bar on t-1 -> enter t open
        if c_prev > s150 and bar["imp_pct"] >= 0.25 and 0.35 <= bar["fib_ret"] <= 0.65 and bar["bull_rev"] == 1:
            return True, o, score
        return False, 0.0, -999.0

    if entry_mode == "hyb_ws_blt":
        # Wilson CSC34 > 55 & VBC34 > 55 leader bought on Stine BLT touch of 50 DMA
        if (
            bar["csc34"] > 55.0 and bar["vbc34"] > 55.0
            and np.isfinite(bar["sma50_10"]) and s50 > s150 and s50 > bar["sma50_10"]
            and 0.98 * s50 <= c_prev <= 1.07 * s50
            and bar["tight10"] <= 0.12 and bar["vol_dry"] <= 0.95
        ):
            return True, o, bar["csc34"] + score * 0.5
        return False, 0.0, -999.0

    if entry_mode == "hyb_all3":
        # Wilson CSC34 > 55 & VBC34 > 55 leader bought on EITHER Stine BLT OR MacLean Fib 38.2%-61.8% reversal
        if bar["csc34"] > 55.0 and bar["vbc34"] > 55.0 and c_prev > s150:
            is_blt = (
                np.isfinite(bar["sma50_10"]) and s50 > s150 and s50 > bar["sma50_10"]
                and 0.98 * s50 <= c_prev <= 1.07 * s50 and bar["tight10"] <= 0.12 and bar["vol_dry"] <= 0.95
            )
            is_fib = (bar["imp_pct"] >= 0.22 and 0.35 <= bar["fib_ret"] <= 0.65 and bar["bull_rev"] == 1)
            if is_blt or is_fib:
                return True, o, bar["csc34"] + score * 0.5
        return False, 0.0, -999.0

    return False, 0.0, -999.0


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
    slots = 10
    max_sec = 2
    max_stock_wt = 0.20
    entry_mode = cfg["entry"]
    exit_mode = cfg["exit"]
    init_sl = float(cfg["init_sl"])
    atr_m = float(cfg["atr_m"])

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
        n_rat = nifty_ratio_prev.get(dt, 1.0)

        # ==================== 1. EXITS ====================
        for sym in list(positions.keys()):
            bar = ohlc_map[sym].get(dt)
            if bar is None:
                continue
            pos = positions[sym]
            pos["days_held"] += 1
            o, l, c = bar["open"], bar["low"], bar["close"]
            c_prev, s50, a21 = bar["c_prev"], bar["sma50"], bar["atr21"]

            # Ratchet trailing stop strictly on t-1 EOD close/ATR (zero lookahead)
            if atr_m > 0.0 and np.isfinite(c_prev) and np.isfinite(a21) and a21 > 0:
                new_atr_stop = c_prev - atr_m * a21
                pos["trail_stop"] = max(pos["trail_stop"], new_atr_stop)

            ex_px, ex_r = None, None
            # Hard initial/trailing stop check
            eff_stop = pos["trail_stop"]
            if o <= eff_stop:
                ex_px, ex_r = o, "stop_gap"
            elif l <= eff_stop:
                ex_px, ex_r = eff_stop, "stop_hit"

            # Strategy-specific EOD(t-1) -> Open(t) structural exits
            if ex_px is None and pos["days_held"] >= 5 and np.isfinite(c_prev):
                if exit_mode in ("stine_10w_para", "stine_10w_only"):
                    # Weekly close below 10 WMA (50 DMA)
                    if bar["was_wk_end"] == 1 and np.isfinite(s50) and c_prev < s50:
                        ex_px, ex_r = o, "wk_close_lt_10wma"
                    elif exit_mode == "stine_10w_para" and np.isfinite(s50) and s50 > 0 and (c_prev / s50 - 1.0) >= 0.60 and pos["days_held"] >= 30:
                        ex_px, ex_r = o, "stine_parabolic60"
                elif exit_mode == "wilson_atr_ch":
                    ch_val = bar["csc34"] if "csc" in entry_mode else (bar["isi34"] if "isi" in entry_mode else (bar["dpc34"] if "dpc" in entry_mode else bar["vbc34"]))
                    if ch_val < 45.0:
                        ex_px, ex_r = o, "wilson_bear_band"
                elif exit_mode == "wilson_atr_ob":
                    if bar["csc34"] < 45.0:
                        ex_px, ex_r = o, "wilson_bear_band"
                    elif bar["csc34_p2"] >= 70.0 and bar["csc34"] < 70.0 and c_prev > pos["entry_px"] * 1.15:
                        ex_px, ex_r = o, "wilson_ob70_exit"
                elif exit_mode == "hyb_atr_10w":
                    if bar["was_wk_end"] == 1 and np.isfinite(s50) and c_prev < s50:
                        ex_px, ex_r = o, "wk_close_lt_10wma"
                elif exit_mode == "hyb_2stage":
                    if c_prev >= pos["entry_px"] * 1.25:
                        pos["stage2"] = True
                    if pos["stage2"] and bar["was_wk_end"] == 1 and np.isfinite(s50) and c_prev < s50:
                        ex_px, ex_r = o, "stage2_10wma"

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

        # ==================== 3. ENTRIES (Nifty > 50 DMA & Breadth >= 35%) ====================
        gate_ok = (n_rat > 1.0) and (b_prev >= 0.35)
        free_slots = slots - len(positions)

        if gate_ok and free_slots > 0:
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
                ok, fill_px, sc_val = check_entry(entry_mode, bar)
                if ok and np.isfinite(fill_px) and fill_px > 0:
                    cands.append((sc_val, sym, bar["sector"], fill_px, bar["close"]))

            cands.sort(key=lambda x: x[0], reverse=True)
            slot_rs = cur_nav / slots
            for _, sym, sec, fill_px, close_px in cands:
                if free_slots <= 0:
                    break
                if sec_counts.get(sec, 0) >= max_sec:
                    continue
                avail_rs = cash + treasury.value()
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
                    "buy_cost": bc, "days_held": 0, "trail_stop": fill_px * (1.0 - init_sl),
                    "stage2": False,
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
        "variant": cfg["name"], "book": cfg["book"],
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
    parser = argparse.ArgumentParser(description="S3 Round 1: Multi-Book Quantitative Shootout (Stine + Wilson + Fib).")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    parser.add_argument("--min-turnover-cr", type=float, default=10.0)
    args = parser.parse_args()

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    bench_df["ratio_prev"] = (bench_df["close"] / bench_df["sma50"]).shift(1)
    nifty_ratio_prev = dict(zip(bench_df["date"], bench_df["ratio_prev"].fillna(1.0)))
    nifty_close_map = dict(zip(bench_df["date"], bench_df["close"].astype(float)))

    print(f"Loading Nifty 500 OHLCV from {RAW_STOCKS_DIR} (start={args.start_date})...", flush=True)
    ohlc_map, all_dates, breadth_prev = load_market_data(args.start_date, nifty_close_map, args.min_turnover_cr)
    print(f"Loaded {len(ohlc_map)} stocks across {len(all_dates)} sessions.", flush=True)

    rows = []
    best_calmar = -999.0
    best_trades = pd.DataFrame()
    best_eq = pd.DataFrame()
    best_name = ""

    for v in VARIANTS:
        print(f"  Running {v['name']} ({v['book']})...", flush=True)
        res, tr_df, eq_df = run_variant(
            v, ohlc_map, all_dates, nifty_ratio_prev, breadth_prev,
            initial_capital=args.initial_capital, min_turnover_cr=args.min_turnover_cr,
        )
        rows.append(res)
        score = res["calmar"] if res["trades"] >= 40 else -999.0
        if score > best_calmar:
            best_calmar = score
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

    print(f"\n=== S3 Round 1: Multi-Book Shootout (Stine + Wilson + Fib) ({time.time() - t0:.1f}s) ===")
    print(out_df.to_string(index=False))
    print(f"\nSaved summary -> {OUT_SUMMARY}")
    print(f"Saved best variant ({best_name}) tradebook -> {OUT_TRADES}")
    print(f"Saved best variant ({best_name}) equity    -> {OUT_EQUITY}")


if __name__ == "__main__":
    main()
