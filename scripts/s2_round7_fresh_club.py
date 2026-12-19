"""
S2 Research Round 7 (Fresh Simulation) — V5 + S2 Empty-Slot Overflow & Zero-Overlap Suite

Generates 100% FRESH trades from scratch (no old tradebook replay) by combining:
  - V5 Momentum V4 Sleeve (50% capital, 10 slots, Nifty>50DMA & Breadth>=35%, -8% SL,
    2-stage Donchian 20d/40d trail, ScoreFade 45%, 20% cap w/ 1.05 trim deadband)
  - V5 ML / M22 Sleeve (50% capital, 6 slots, EV>0, -9.5% MAE gate tightening to -8.5%
    at -7% portfolio DD, +25% target / -8% SL / 30d time exit)
  - S2 Overflow (R6_BREADTH_SCALED: 20d Donchian breakout, EMA25>EMA200, Turtle Strength,
    20d time exit, Nifty<0.965*SMA50 OR Breadth<25% macro exit, breadth-scaled N-sizing)

STRICT CROSS-SLEEVE RULES:
  1. ML / M22 always executes BEFORE S2 and has absolute priority on its 6 slots.
  2. S2 trades ONLY apply when M22/ML slots are empty (or Mom slots in R7_S2_BOTH_SLEEVES).
  3. Strict ZERO OVERLAP across Momentum, M22/ML, and S2 at all times.
  4. Idle cash automatically sweeps into LIQUIDBEES (~6.2% p.a.) when no trade is active.
  5. 65% -> 60% idle-cash sleeve drift rebalance guardrail + identical NSE delivery friction.

Tests 10 variants:
  1. BASE_V5_ONLY       : Pure fresh V5 (Mom + ML + LIQUIDBEES, 0 S2 overflow)
  2. R7_S2_FILL_ALL     : S2 fills ALL empty M22/ML slots (up to 6), zero overlap
  3. R7_S2_CAP2         : S2 capped at max 2 empty M22/ML slots (conservative idle-cash booster)
  4. R7_S2_CAP3         : S2 capped at max 3 empty M22/ML slots
  5. R7_S2_CAP4         : S2 capped at max 4 empty M22/ML slots
  6. R7_S2_PREEMPT_ML   : S2 fills up to 6 empty slots; new ML signal preempts weakest S2 (held>=5d, ret<+8%)
  7. R7_S2_EQ_SLOT      : S2 overflow sized at equal M22 slot weight (ml_nav / 6)
  8. R7_S2_HIGH_CONV    : S2 overflow only on high-conviction breakouts (Strength >= 3.0 & Breadth >= 45%)
  9. R7_S2_HOLD15       : S2 overflow with faster 15-day time exit for quicker ML slot recycling
 10. R7_S2_BOTH_SLEEVES : S2 fills empty slots in BOTH M22/ML (max 4) and Momentum (max 4), zero overlap

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/raw/` and `data/signals_v5/`.
  - Writes ONLY to `artifacts/s2/s2_round7_fresh_summary.csv`, `artifacts/s2/s2_round7_fresh_best_trades.csv`,
    and `artifacts/s2/s2_round7_fresh_best_equity.csv`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
V5_SIGNALS_PARQUET = Path("data/signals_v5/daily_signals_v5.parquet")

OUT_SUMMARY = Path("artifacts/s2/s2_round7_fresh_summary.csv")
OUT_TRADES = Path("artifacts/s2/s2_round7_fresh_best_trades.csv")
OUT_EQUITY = Path("artifacts/s2/s2_round7_fresh_best_equity.csv")

HOLDOUT_START = "2025-04-27"


def normalize_dates(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    df = df.copy()
    df[col] = pd.to_datetime(df[col]).dt.normalize().astype("datetime64[ns]")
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


class LiquidBeesSleeve:
    """LIQUIDBEES treasury sweep (~6.2% p.a.) for idle sleeve cash."""
    def __init__(self, enabled: bool = True, liquid_pa: float = 0.062):
        self.enabled = enabled
        self.daily_r = (1.0 + liquid_pa) ** (1.0 / 252.0) - 1.0
        self.nav = 1000.0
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

    def sweep(self, cash: float, sleeve_nav: float) -> float:
        if not self.enabled:
            return cash
        buffer_rs = max(25_000.0, 0.10 * sleeve_nav)
        deadband = max(25_000.0, 0.03 * sleeve_nav)
        excess = cash - buffer_rs
        if excess >= deadband:
            notional = excess / 1.0005
            cost = calc_etf_buy_cost(notional)
            if notional + cost <= cash:
                cash -= (notional + cost)
                self.units += notional / self.nav
        return cash


def load_v5_signals_fresh(
    ml_target_pct: float = 0.25,
    ml_sl_pct: float = 0.08,
) -> tuple[dict[pd.Timestamp, list[dict]], dict[pd.Timestamp, list[dict]], dict[pd.Timestamp, dict[str, float]], dict[str, str]]:
    """Load V5 daily signals parquet with smart column detection and NO artificial p_hit cap.
    Uses EV > 0 (or computed EV = p_hit*target - (1-p_hit)*sl > 0) + MAE gate during simulation.
    """
    if not V5_SIGNALS_PARQUET.exists():
        raise FileNotFoundError(f"Required V5 signals parquet not found: {V5_SIGNALS_PARQUET}")

    df = pd.read_parquet(V5_SIGNALS_PARQUET)
    cols = {c.lower().strip(): c for c in df.columns}
    print(f"=== V5 Signals Schema Inspection ({V5_SIGNALS_PARQUET}) ===", flush=True)
    print(f"Rows: {len(df):,} | Columns: {list(df.columns)}", flush=True)

    dcol = next((cols[k] for k in ("date", "dt", "signal_date") if k in cols), None)
    scol = next((cols[k] for k in ("symbol", "ticker", "stock") if k in cols), None)
    if dcol is None or scol is None:
        raise ValueError(f"Signals parquet missing date/symbol columns: {list(df.columns)}")

    df = normalize_dates(df, dcol)

    sector_map: dict[str, str] = {}
    if "sector" in cols:
        sector_map = df.drop_duplicates(scol, keep="last").set_index(scol)[cols["sector"]].to_dict()

    prob_col = next(
        (cols[k] for k in ("p_hit", "prob_hit", "ml_prob", "p_win", "prob", "pred_prob", "p_target", "prob_up", "ml_p_hit") if k in cols),
        None,
    )
    ev_col = next(
        (cols[k] for k in ("ev", "ml_ev", "expected_value", "pred_ev", "ev_pct", "expected_return") if k in cols),
        None,
    )
    mae_col = next(
        (cols[k] for k in ("pred_mae", "mae", "ml_mae", "expected_mae", "mae_pred", "pred_mae_pct") if k in cols),
        None,
    )
    ml_flag_col = next(
        (cols[k] for k in ("ml_pass", "ml_signal", "ml_eligible", "ml_buy", "is_ml_signal") if k in cols),
        None,
    )
    mom_score_col = next(
        (cols[k] for k in ("mom_score", "v4_score", "momentum_score", "mom_rank_score", "composite_score", "rank_score", "score") if k in cols),
        None,
    )
    mom_pct_col = next(
        (cols[k] for k in ("mom_pct", "mom_rank_pct", "score_pct", "mom_percentile", "v4_pct") if k in cols),
        None,
    )
    mom_flag_col = next(
        (cols[k] for k in ("mom_pass", "mom_signal", "mom_eligible", "mom_buy", "is_mom_signal") if k in cols),
        None,
    )

    print(
        f"Mapped columns -> prob={prob_col}, ev={ev_col}, mae={mae_col}, ml_flag={ml_flag_col}, "
        f"mom_score={mom_score_col}, mom_pct={mom_pct_col}, mom_flag={mom_flag_col}",
        flush=True,
    )

    for cname in [c for c in (prob_col, ev_col, mae_col, mom_score_col, mom_pct_col) if c is not None]:
        ser = pd.to_numeric(df[cname], errors="coerce").dropna()
        if len(ser) > 0:
            print(
                f"  col `{cname}`: n={len(ser):,} | min={ser.min():.4f} | p25={ser.quantile(0.25):.4f} | "
                f"med={ser.median():.4f} | p75={ser.quantile(0.75):.4f} | max={ser.max():.4f}",
                flush=True,
            )

    prob_scale = 1.0
    if prob_col is not None:
        p_vals = pd.to_numeric(df[prob_col], errors="coerce").dropna()
        if len(p_vals) > 0 and p_vals.quantile(0.95) > 1.5:
            prob_scale = 0.01

    mae_scale = 1.0
    if mae_col is not None:
        m_vals = pd.to_numeric(df[mae_col], errors="coerce").dropna().abs()
        if len(m_vals) > 0 and m_vals.quantile(0.95) > 1.0:
            mae_scale = 0.01

    mom_pct_by_dt: dict[pd.Timestamp, dict[str, float]] = {}
    if mom_pct_col is not None:
        pct_vals = pd.to_numeric(df[mom_pct_col], errors="coerce")
        pct_scale = 0.01 if (pct_vals.dropna().quantile(0.95) > 1.5 if len(pct_vals.dropna()) else False) else 1.0
        df["mom_pct_norm"] = pct_vals * pct_scale
    elif mom_score_col is not None:
        df["mom_pct_norm"] = df.groupby(dcol)[mom_score_col].rank(pct=True)
    else:
        df["mom_pct_norm"] = np.nan

    ml_by_dt: dict[pd.Timestamp, list[dict]] = {}
    mom_by_dt: dict[pd.Timestamp, list[dict]] = {}

    for r in df.itertuples(index=False):
        dt = getattr(r, dcol)
        sym = str(getattr(r, scol)).strip()

        p_raw = getattr(r, prob_col) if prob_col else np.nan
        p_hit = float(p_raw) * prob_scale if pd.notna(p_raw) else np.nan

        ev_raw = getattr(r, ev_col) if ev_col else np.nan
        ev = float(ev_raw) if pd.notna(ev_raw) else np.nan
        if not np.isfinite(ev) and np.isfinite(p_hit):
            ev = p_hit * ml_target_pct - (1.0 - p_hit) * ml_sl_pct

        mae_raw = getattr(r, mae_col) if mae_col else np.nan
        mae = float(mae_raw) * mae_scale if pd.notna(mae_raw) else -0.05
        if np.isfinite(mae) and mae > 0.0:
            mae = -mae

        ml_ok = False
        if ml_flag_col is not None:
            ml_ok = bool(getattr(r, ml_flag_col))
        elif np.isfinite(ev):
            ml_ok = (ev > 0.0)
        elif np.isfinite(p_hit):
            ml_ok = (p_hit > (ml_sl_pct / (ml_target_pct + ml_sl_pct)))

        if ml_ok:
            score = ev if np.isfinite(ev) else (p_hit if np.isfinite(p_hit) else 0.0)
            ml_by_dt.setdefault(dt, []).append({"symbol": sym, "score": score, "mae": mae, "p_hit": p_hit})

        mpct = r.mom_pct_norm
        if pd.notna(mpct):
            mom_pct_by_dt.setdefault(dt, {})[sym] = float(mpct)

        if mom_score_col is not None or mom_flag_col is not None:
            m_ok = bool(getattr(r, mom_flag_col)) if mom_flag_col is not None else True
            m_sc = float(getattr(r, mom_score_col)) if mom_score_col and pd.notna(getattr(r, mom_score_col)) else (float(mpct) if pd.notna(mpct) else np.nan)
            if m_ok and np.isfinite(m_sc):
                mom_by_dt.setdefault(dt, []).append({"symbol": sym, "score": m_sc})

    avg_ml_day = np.mean([len(v) for v in ml_by_dt.values()]) if ml_by_dt else 0.0
    avg_mom_day = np.mean([len(v) for v in mom_by_dt.values()]) if mom_by_dt else 0.0
    print(f"Extracted signals: ML dates={len(ml_by_dt)} (avg {avg_ml_day:.1f}/day) | Mom dates={len(mom_by_dt)} (avg {avg_mom_day:.1f}/day)", flush=True)
    return ml_by_dt, mom_by_dt, mom_pct_by_dt, sector_map


def load_market_data(start_date: str, sector_map: dict[str, str], min_turnover_cr: float = 10.0):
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
        sma200 = c.rolling(200, min_periods=200).mean()
        ema25 = c.ewm(span=25, adjust=False).mean()
        ema200 = c.ewm(span=200, adjust=False).mean()

        df["c_prev"] = c.shift(1)
        df["atr20_prev"] = atr20.shift(1)
        df["sma50_raw"] = sma50
        df["sma50_prev"] = sma50.shift(1)
        df["sma200_prev"] = sma200.shift(1)
        df["ema25_prev"] = ema25.shift(1)
        df["ema200_prev"] = ema200.shift(1)
        df["hi20_prev"] = h.rolling(20, min_periods=20).max().shift(1)
        df["lo20_prev"] = l.rolling(20, min_periods=20).min().shift(1)
        df["lo40_prev"] = l.rolling(40, min_periods=40).min().shift(1)
        df["strength_prev"] = ((c - c.shift(63)) / atr20.replace(0.0, np.nan)).shift(1)
        df["mom_fallback"] = (c.pct_change(126) / (c.pct_change().rolling(63).std() * np.sqrt(252.0)).replace(0.0, np.nan)).shift(1)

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
                "sma50": float(r.sma50_prev) if np.isfinite(r.sma50_prev) else np.nan,
                "sma200": float(r.sma200_prev) if np.isfinite(r.sma200_prev) else np.nan,
                "ema25": float(r.ema25_prev) if np.isfinite(r.ema25_prev) else np.nan,
                "ema200": float(r.ema200_prev) if np.isfinite(r.ema200_prev) else np.nan,
                "hi20": float(r.hi20_prev) if np.isfinite(r.hi20_prev) else np.nan,
                "lo20": float(r.lo20_prev) if np.isfinite(r.lo20_prev) else np.nan,
                "lo40": float(r.lo40_prev) if np.isfinite(r.lo40_prev) else np.nan,
                "strength": float(r.strength_prev) if np.isfinite(r.strength_prev) else -999.0,
                "mom_fallback": float(r.mom_fallback) if np.isfinite(r.mom_fallback) else -999.0,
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
    {"name": "BASE_V5_ONLY",       "s2_ml_cap": 0, "s2_mom_cap": 0, "preempt": False, "s2_hold": 20, "s2_b_entry": 0.35, "s2_min_str": -99.0, "s2_sizing": "b_scaled"},
    {"name": "R7_S2_FILL_ALL",     "s2_ml_cap": 6, "s2_mom_cap": 0, "preempt": False, "s2_hold": 20, "s2_b_entry": 0.35, "s2_min_str": -99.0, "s2_sizing": "b_scaled"},
    {"name": "R7_S2_CAP2",         "s2_ml_cap": 2, "s2_mom_cap": 0, "preempt": False, "s2_hold": 20, "s2_b_entry": 0.35, "s2_min_str": -99.0, "s2_sizing": "b_scaled"},
    {"name": "R7_S2_CAP3",         "s2_ml_cap": 3, "s2_mom_cap": 0, "preempt": False, "s2_hold": 20, "s2_b_entry": 0.35, "s2_min_str": -99.0, "s2_sizing": "b_scaled"},
    {"name": "R7_S2_CAP4",         "s2_ml_cap": 4, "s2_mom_cap": 0, "preempt": False, "s2_hold": 20, "s2_b_entry": 0.35, "s2_min_str": -99.0, "s2_sizing": "b_scaled"},
    {"name": "R7_S2_PREEMPT_ML",   "s2_ml_cap": 6, "s2_mom_cap": 0, "preempt": True,  "s2_hold": 20, "s2_b_entry": 0.35, "s2_min_str": -99.0, "s2_sizing": "b_scaled"},
    {"name": "R7_S2_EQ_SLOT",      "s2_ml_cap": 6, "s2_mom_cap": 0, "preempt": False, "s2_hold": 20, "s2_b_entry": 0.35, "s2_min_str": -99.0, "s2_sizing": "eq_slot"},
    {"name": "R7_S2_HIGH_CONV",    "s2_ml_cap": 6, "s2_mom_cap": 0, "preempt": False, "s2_hold": 20, "s2_b_entry": 0.45, "s2_min_str": 3.0,   "s2_sizing": "b_scaled"},
    {"name": "R7_S2_HOLD15",       "s2_ml_cap": 6, "s2_mom_cap": 0, "preempt": False, "s2_hold": 15, "s2_b_entry": 0.35, "s2_min_str": -99.0, "s2_sizing": "b_scaled"},
    {"name": "R7_S2_BOTH_SLEEVES", "s2_ml_cap": 4, "s2_mom_cap": 4, "preempt": False, "s2_hold": 20, "s2_b_entry": 0.35, "s2_min_str": -99.0, "s2_sizing": "b_scaled"},
]


def run_fresh_simulation(
    cfg: dict,
    ohlc_map: dict[str, dict[pd.Timestamp, dict]],
    all_dates: list[pd.Timestamp],
    nifty_ratio_prev: dict[pd.Timestamp, float],
    breadth_prev: dict[pd.Timestamp, float],
    ml_signals_by_dt: dict[pd.Timestamp, list[dict]],
    mom_signals_by_dt: dict[pd.Timestamp, list[dict]],
    mom_pct_by_dt: dict[pd.Timestamp, dict[str, float]],
    initial_capital: float = 500_000.0,
    min_turnover_cr: float = 10.0,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    ml_slots = 6
    mom_slots = 10
    max_sec_per_sleeve = 2
    max_stock_wt = 0.20

    s2_ml_cap = int(cfg["s2_ml_cap"])
    s2_mom_cap = int(cfg["s2_mom_cap"])
    allow_preempt = bool(cfg["preempt"])
    s2_hold = int(cfg["s2_hold"])
    s2_b_entry = float(cfg["s2_b_entry"])
    s2_min_str = float(cfg["s2_min_str"])
    s2_sizing = cfg["s2_sizing"]

    ml_cash = initial_capital * 0.50
    mom_cash = initial_capital * 0.50
    ml_bees = LiquidBeesSleeve(enabled=True)
    mom_bees = LiquidBeesSleeve(enabled=True)

    ml_pos: dict[str, dict] = {}
    s2_ml_pos: dict[str, dict] = {}
    mom_pos: dict[str, dict] = {}
    s2_mom_pos: dict[str, dict] = {}
    last_close: dict[str, float] = {}

    peak_nav = initial_capital
    s2_brake = False
    closed_trades: list[dict] = []
    eq_rows: list[dict] = []
    ml_only_util_sum = 0.0
    ml_s2_util_sum = 0.0
    s2_overlap_blocked = 0
    s2_preempt_count = 0

    symbols = sorted(ohlc_map.keys())

    def all_held_symbols() -> set[str]:
        return set(ml_pos.keys()) | set(s2_ml_pos.keys()) | set(mom_pos.keys()) | set(s2_mom_pos.keys())

    def close_pos(book: dict[str, dict], sym: str, ex_px: float, ex_r: str, dt_str: str, sleeve_tag: str, is_ml_sleeve: bool) -> None:
        nonlocal ml_cash, mom_cash
        p = book.pop(sym)
        sn = p["qty"] * ex_px
        sc = calc_eq_sell_cost(sn, slippage, dp_charge)
        proceeds = max(0.0, sn - sc)
        if is_ml_sleeve:
            ml_cash += proceeds
        else:
            mom_cash += proceeds
        cb = p["qty"] * p["entry_px"] + p["buy_cost"]
        net_pnl = proceeds - cb
        closed_trades.append({
            "variant": cfg["name"], "sleeve": sleeve_tag, "symbol": sym, "sector": p["sector"],
            "entry_date": p["entry_date"], "exit_date": dt_str, "days_held": p["days_held"],
            "entry_px": round(p["entry_px"], 2), "exit_px": round(ex_px, 2), "qty": p["qty"],
            "exit_reason": ex_r, "net_pnl": round(net_pnl, 2),
            "net_ret_pct": round((net_pnl / cb) * 100.0, 2) if cb > 0 else 0.0,
        })

    for dt_idx, dt in enumerate(all_dates):
        dt_str = str(dt.date())
        prev_dt = all_dates[dt_idx - 1] if dt_idx > 0 else None
        if dt_idx > 0:
            ml_bees.step()
            mom_bees.step()

        b_prev = breadth_prev.get(dt, 0.50)
        n_rat = nifty_ratio_prev.get(dt, 1.0)
        s2_macro_exit = (n_rat < 0.965) or (b_prev < 0.25)

        # ==================== 1. EXITS (ML, MOM, S2) ====================
        for sym in list(ml_pos.keys()):
            bar = ohlc_map.get(sym, {}).get(dt)
            p = ml_pos[sym]
            p["days_held"] += 1
            if bar is None:
                continue
            o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
            sl_px = p["entry_px"] * 0.92
            tg_px = p["entry_px"] * 1.25
            ex_px, ex_r = None, None
            if o <= sl_px:
                ex_px, ex_r = o, "ml_sl_gap"
            elif l <= sl_px:
                ex_px, ex_r = sl_px, "ml_sl8"
            elif o >= tg_px:
                ex_px, ex_r = o, "ml_tgt_gap"
            elif h >= tg_px:
                ex_px, ex_r = tg_px, "ml_tgt25"
            elif p["days_held"] >= 30:
                ex_px, ex_r = c, "ml_time30"
            if ex_px is not None:
                close_pos(ml_pos, sym, ex_px, ex_r, dt_str, "ML", True)
            last_close[sym] = c

        prev_pct_map = mom_pct_by_dt.get(prev_dt, {}) if prev_dt is not None else {}
        for sym in list(mom_pos.keys()):
            bar = ohlc_map.get(sym, {}).get(dt)
            p = mom_pos[sym]
            p["days_held"] += 1
            if bar is None:
                continue
            o, l, c = bar["open"], bar["low"], bar["close"]
            sl_px = p["entry_px"] * 0.92
            ex_px, ex_r = None, None

            mpct = prev_pct_map.get(sym, np.nan)
            if p["days_held"] >= 5 and np.isfinite(mpct) and mpct < 0.45:
                ex_px, ex_r = o, "mom_scorefade45"

            if ex_px is None:
                if o <= sl_px:
                    ex_px, ex_r = o, "mom_sl_gap"
                elif l <= sl_px:
                    ex_px, ex_r = sl_px, "mom_sl8"
                else:
                    if not p["stage2"] and np.isfinite(bar["c_prev"]) and bar["c_prev"] >= p["entry_px"] * 1.15:
                        p["stage2"] = True
                    d_lo = bar["lo40"] if p["stage2"] else bar["lo20"]
                    if np.isfinite(d_lo) and p["days_held"] >= 5:
                        if o <= d_lo:
                            ex_px, ex_r = o, "mom_donch_gap"
                        elif l <= d_lo:
                            ex_px, ex_r = d_lo, "mom_donch"

            if ex_px is not None:
                close_pos(mom_pos, sym, ex_px, ex_r, dt_str, "MOM", False)
            last_close[sym] = c

        for book, stag, is_ml in ((s2_ml_pos, "S2_ML", True), (s2_mom_pos, "S2_MOM", False)):
            for sym in list(book.keys()):
                bar = ohlc_map.get(sym, {}).get(dt)
                p = book[sym]
                p["days_held"] += 1
                if bar is None:
                    continue
                o, c = bar["open"], bar["close"]
                ex_px, ex_r = None, None
                if s2_macro_exit:
                    ex_px, ex_r = o, "s2_macro_exit"
                elif p["days_held"] >= s2_hold:
                    ex_px, ex_r = c, f"s2_time_{s2_hold}d"
                if ex_px is not None:
                    close_pos(book, sym, ex_px, ex_r, dt_str, stag, is_ml)
                last_close[sym] = c

        # ==================== 2. NAV, 20% CAP TRIM (1.05 DEADBAND) & 65%->60% DRIFT ====================
        def book_val(book: dict[str, dict]) -> float:
            return sum(
                p["qty"] * ohlc_map.get(s, {}).get(dt, {}).get("open", last_close.get(s, p["entry_px"]))
                for s, p in book.items()
            )

        ml_nav = ml_cash + ml_bees.value() + book_val(ml_pos) + book_val(s2_ml_pos)
        mom_nav = mom_cash + mom_bees.value() + book_val(mom_pos) + book_val(s2_mom_pos)
        tot_nav = ml_nav + mom_nav

        for book, slv_nav, is_ml in ((mom_pos, mom_nav, False), (ml_pos, ml_nav, True)):
            cap_trig = max_stock_wt * 1.05 * slv_nav
            cap_tgt = max_stock_wt * slv_nav
            for sym, p in list(book.items()):
                bar = ohlc_map.get(sym, {}).get(dt)
                if bar is None:
                    continue
                px = bar["open"]
                val = p["qty"] * px
                if val > cap_trig and p["qty"] > 1:
                    trim_qty = int((val - cap_tgt) // px)
                    if trim_qty > 0 and trim_qty < p["qty"]:
                        sn = trim_qty * px
                        sc = calc_eq_sell_cost(sn, slippage, dp_charge)
                        if is_ml:
                            ml_cash += max(0.0, sn - sc)
                        else:
                            mom_cash += max(0.0, sn - sc)
                        frac = trim_qty / p["qty"]
                        p["qty"] -= trim_qty
                        p["buy_cost"] *= (1.0 - frac)

        ml_nav = ml_cash + ml_bees.value() + book_val(ml_pos) + book_val(s2_ml_pos)
        mom_nav = mom_cash + mom_bees.value() + book_val(mom_pos) + book_val(s2_mom_pos)
        tot_nav = ml_nav + mom_nav
        if tot_nav > 0:
            if ml_nav / tot_nav > 0.65:
                xfer = ml_nav - 0.60 * tot_nav
                avail = ml_cash + ml_bees.value()
                actual = min(xfer, max(0.0, avail - 25_000.0))
                if actual > 25_000.0:
                    if actual > ml_cash:
                        ml_cash += ml_bees.raise_cash(actual - ml_cash)
                    amt = min(actual, ml_cash)
                    ml_cash -= amt
                    mom_cash += amt
            elif mom_nav / tot_nav > 0.65:
                xfer = mom_nav - 0.60 * tot_nav
                avail = mom_cash + mom_bees.value()
                actual = min(xfer, max(0.0, avail - 25_000.0))
                if actual > 25_000.0:
                    if actual > mom_cash:
                        mom_cash += mom_bees.raise_cash(actual - mom_cash)
                    amt = min(actual, mom_cash)
                    mom_cash -= amt
                    ml_cash += amt

        ml_nav = ml_cash + ml_bees.value() + book_val(ml_pos) + book_val(s2_ml_pos)
        mom_nav = mom_cash + mom_bees.value() + book_val(mom_pos) + book_val(s2_mom_pos)
        tot_nav = ml_nav + mom_nav

        cur_dd = (tot_nav / peak_nav) - 1.0 if peak_nav > 0 else 0.0
        mae_gate = -0.085 if cur_dd <= -0.07 else -0.095
        if cur_dd <= -0.08:
            s2_brake = True
        elif cur_dd >= -0.04:
            s2_brake = False

        # ==================== 3. FRESH MOMENTUM V4 ENTRIES (ZERO OVERLAP) ====================
        held = all_held_symbols()
        mom_free = mom_slots - (len(mom_pos) + len(s2_mom_pos))
        if mom_free > 0 and (n_rat > 1.0) and (b_prev >= 0.35):
            mom_sec_counts: dict[str, int] = {}
            for p in list(mom_pos.values()) + list(s2_mom_pos.values()):
                mom_sec_counts[p["sector"]] = mom_sec_counts.get(p["sector"], 0) + 1

            mom_cands = []
            sig_list = mom_signals_by_dt.get(prev_dt, []) if prev_dt is not None else []
            if sig_list:
                for item in sig_list:
                    sym = item["symbol"]
                    if sym in held:
                        continue
                    bar = ohlc_map.get(sym, {}).get(dt)
                    if bar is None or bar["med_to_cr"] < min_turnover_cr:
                        continue
                    if np.isfinite(bar["sma50"]) and np.isfinite(bar["sma200"]) and bar["c_prev"] > bar["sma50"] > bar["sma200"]:
                        mom_cands.append((item["score"], sym, bar["sector"], bar["open"], bar["close"]))
            else:
                for sym in symbols:
                    if sym in held:
                        continue
                    bar = ohlc_map[sym].get(dt)
                    if bar is None or bar["med_to_cr"] < min_turnover_cr:
                        continue
                    if np.isfinite(bar["sma50"]) and np.isfinite(bar["sma200"]) and bar["c_prev"] > bar["sma50"] > bar["sma200"]:
                        mom_cands.append((bar["mom_fallback"], sym, bar["sector"], bar["open"], bar["close"]))

            mom_cands.sort(key=lambda x: x[0], reverse=True)
            mom_slot_rs = mom_nav / mom_slots
            for _, sym, sec, fill_px, close_px in mom_cands:
                if mom_free <= 0:
                    break
                if sym in held or mom_sec_counts.get(sec, 0) >= max_sec_per_sleeve:
                    continue
                avail = mom_cash + mom_bees.value()
                alloc = min(mom_slot_rs, max_stock_wt * mom_nav, avail * 0.995)
                qty = int(alloc // (fill_px * (1.0 + 0.0012 + slippage)))
                if qty <= 0:
                    continue
                notional = qty * fill_px
                bc = calc_eq_buy_cost(notional, slippage)
                req = notional + bc
                if req > mom_cash:
                    mom_cash += mom_bees.raise_cash(req - mom_cash)
                if req > mom_cash:
                    continue
                mom_cash -= req
                mom_pos[sym] = {
                    "sector": sec, "entry_date": dt_str, "entry_px": fill_px, "qty": qty,
                    "buy_cost": bc, "days_held": 0, "stage2": False,
                }
                last_close[sym] = close_px
                held.add(sym)
                mom_sec_counts[sec] = mom_sec_counts.get(sec, 0) + 1
                mom_free -= 1

        # ==================== 4. FRESH ML / M22 ENTRIES (PRIORITY OVER S2, ZERO OVERLAP) ====================
        ml_cands = []
        sig_list = ml_signals_by_dt.get(prev_dt, []) if prev_dt is not None else []
        for item in sig_list:
            sym = item["symbol"]
            if sym in held or item["mae"] < mae_gate:
                continue
            bar = ohlc_map.get(sym, {}).get(dt)
            if bar is None or bar["med_to_cr"] < 5.0:
                continue
            ml_cands.append((item["score"], sym, bar["sector"], bar["open"], bar["close"]))

        ml_cands.sort(key=lambda x: x[0], reverse=True)
        ml_sec_counts: dict[str, int] = {}
        for p in list(ml_pos.values()) + list(s2_ml_pos.values()):
            ml_sec_counts[p["sector"]] = ml_sec_counts.get(p["sector"], 0) + 1

        ml_slot_rs = ml_nav / ml_slots
        for _, sym, sec, fill_px, close_px in ml_cands:
            if sym in held:
                continue
            occupied_ml_total = len(ml_pos) + len(s2_ml_pos)
            if occupied_ml_total >= ml_slots and allow_preempt and len(s2_ml_pos) > 0:
                evict_sym, evict_ret = None, 999.0
                for s2_s, s2_p in s2_ml_pos.items():
                    if s2_p["days_held"] < 5:
                        continue
                    b_s2 = ohlc_map.get(s2_s, {}).get(dt)
                    if b_s2 is None:
                        continue
                    cur_r = (b_s2["open"] / s2_p["entry_px"]) - 1.0
                    if cur_r < 0.08 and cur_r < evict_ret:
                        evict_ret = cur_r
                        evict_sym = s2_s
                if evict_sym is not None:
                    ev_px = ohlc_map[evict_sym][dt]["open"]
                    ev_sec = s2_ml_pos[evict_sym]["sector"]
                    close_pos(s2_ml_pos, evict_sym, ev_px, "preempted_by_ml", dt_str, "S2_ML", True)
                    held.discard(evict_sym)
                    ml_sec_counts[ev_sec] = max(0, ml_sec_counts.get(ev_sec, 1) - 1)
                    s2_preempt_count += 1
                    occupied_ml_total = len(ml_pos) + len(s2_ml_pos)

            if occupied_ml_total >= ml_slots:
                break
            if ml_sec_counts.get(sec, 0) >= max_sec_per_sleeve:
                continue
            avail = ml_cash + ml_bees.value()
            alloc = min(ml_slot_rs, max_stock_wt * ml_nav, avail * 0.995)
            qty = int(alloc // (fill_px * (1.0 + 0.0012 + slippage)))
            if qty <= 0:
                continue
            notional = qty * fill_px
            bc = calc_eq_buy_cost(notional, slippage)
            req = notional + bc
            if req > ml_cash:
                ml_cash += ml_bees.raise_cash(req - ml_cash)
            if req > ml_cash:
                continue
            ml_cash -= req
            ml_pos[sym] = {
                "sector": sec, "entry_date": dt_str, "entry_px": fill_px, "qty": qty,
                "buy_cost": bc, "days_held": 0,
            }
            last_close[sym] = close_px
            held.add(sym)
            ml_sec_counts[sec] = ml_sec_counts.get(sec, 0) + 1

        # ==================== 5. FRESH S2 OVERFLOW INTO EMPTY SLOTS (ZERO OVERLAP) ====================
        s2_gate_ok = (n_rat > 1.0) and (b_prev >= s2_b_entry) and (not s2_macro_exit)
        free_s2_ml = min(max(0, ml_slots - len(ml_pos) - len(s2_ml_pos)), max(0, s2_ml_cap - len(s2_ml_pos)))
        free_s2_mom = min(max(0, mom_slots - len(mom_pos) - len(s2_mom_pos)), max(0, s2_mom_cap - len(s2_mom_pos)))

        if s2_gate_ok and (free_s2_ml > 0 or free_s2_mom > 0):
            s2_cands = []
            for sym in symbols:
                bar = ohlc_map[sym].get(dt)
                if bar is None or bar["med_to_cr"] < min_turnover_cr:
                    continue
                e25, e200, hi20 = bar["ema25"], bar["ema200"], bar["hi20"]
                if not (np.isfinite(e25) and np.isfinite(e200) and np.isfinite(hi20) and e25 > e200):
                    continue
                if bar["strength"] < s2_min_str:
                    continue
                o, h = bar["open"], bar["high"]
                if h > hi20:
                    if sym in held:
                        s2_overlap_blocked += 1
                        continue
                    s2_cands.append((bar["strength"], sym, bar["sector"], max(o, hi20), bar["atr20"], bar["close"]))

            s2_cands.sort(key=lambda x: x[0], reverse=True)
            step_risk = 0.0085 if b_prev >= 0.55 else 0.0050
            eff_s2_risk = (step_risk * 0.5) if s2_brake else step_risk

            if free_s2_ml > 0:
                for _, sym, sec, fill_px, a20, close_px in s2_cands:
                    if free_s2_ml <= 0:
                        break
                    if sym in held or ml_sec_counts.get(sec, 0) >= max_sec_per_sleeve:
                        continue
                    avail = ml_cash + ml_bees.value()
                    if avail < (ml_nav / ml_slots) * 0.25:
                        break
                    if s2_sizing == "b_scaled" and np.isfinite(a20) and a20 > 0:
                        raw_qty = int((eff_s2_risk * ml_nav) // a20)
                        cap_rs = min(max_stock_wt * ml_nav, avail * 0.995)
                        qty = min(raw_qty, int(cap_rs // (fill_px * (1.0 + 0.0012 + slippage))))
                    else:
                        alloc = min(ml_nav / ml_slots, max_stock_wt * ml_nav, avail * 0.995)
                        qty = int(alloc // (fill_px * (1.0 + 0.0012 + slippage)))
                    if qty <= 0:
                        continue
                    notional = qty * fill_px
                    bc = calc_eq_buy_cost(notional, slippage)
                    req = notional + bc
                    if req > ml_cash:
                        ml_cash += ml_bees.raise_cash(req - ml_cash)
                    if req > ml_cash:
                        continue
                    ml_cash -= req
                    s2_ml_pos[sym] = {
                        "sector": sec, "entry_date": dt_str, "entry_px": fill_px, "qty": qty,
                        "buy_cost": bc, "days_held": 0,
                    }
                    last_close[sym] = close_px
                    held.add(sym)
                    ml_sec_counts[sec] = ml_sec_counts.get(sec, 0) + 1
                    free_s2_ml -= 1

            if free_s2_mom > 0:
                mom_sec_counts2: dict[str, int] = {}
                for p in list(mom_pos.values()) + list(s2_mom_pos.values()):
                    mom_sec_counts2[p["sector"]] = mom_sec_counts2.get(p["sector"], 0) + 1
                for _, sym, sec, fill_px, a20, close_px in s2_cands:
                    if free_s2_mom <= 0:
                        break
                    if sym in held or mom_sec_counts2.get(sec, 0) >= max_sec_per_sleeve:
                        continue
                    avail = mom_cash + mom_bees.value()
                    if avail < (mom_nav / mom_slots) * 0.25:
                        break
                    if s2_sizing == "b_scaled" and np.isfinite(a20) and a20 > 0:
                        raw_qty = int((eff_s2_risk * mom_nav) // a20)
                        cap_rs = min(max_stock_wt * mom_nav, avail * 0.995)
                        qty = min(raw_qty, int(cap_rs // (fill_px * (1.0 + 0.0012 + slippage))))
                    else:
                        alloc = min(mom_nav / mom_slots, max_stock_wt * mom_nav, avail * 0.995)
                        qty = int(alloc // (fill_px * (1.0 + 0.0012 + slippage)))
                    if qty <= 0:
                        continue
                    notional = qty * fill_px
                    bc = calc_eq_buy_cost(notional, slippage)
                    req = notional + bc
                    if req > mom_cash:
                        mom_cash += mom_bees.raise_cash(req - mom_cash)
                    if req > mom_cash:
                        continue
                    mom_cash -= req
                    s2_mom_pos[sym] = {
                        "sector": sec, "entry_date": dt_str, "entry_px": fill_px, "qty": qty,
                        "buy_cost": bc, "days_held": 0,
                    }
                    last_close[sym] = close_px
                    held.add(sym)
                    mom_sec_counts2[sec] = mom_sec_counts2.get(sec, 0) + 1
                    free_s2_mom -= 1

        # ==================== 6. EOD MARK-TO-MARKET & LIQUIDBEES SWEEP ====================
        def eod_val(book: dict[str, dict]) -> float:
            tot = 0.0
            for s, p in book.items():
                bar = ohlc_map.get(s, {}).get(dt)
                px = bar["close"] if bar is not None else last_close.get(s, p["entry_px"])
                last_close[s] = px
                tot += p["qty"] * px
            return tot

        ml_eod_eq = eod_val(ml_pos) + eod_val(s2_ml_pos)
        mom_eod_eq = eod_val(mom_pos) + eod_val(s2_mom_pos)
        ml_eod_nav = ml_cash + ml_bees.value() + ml_eod_eq
        mom_eod_nav = mom_cash + mom_bees.value() + mom_eod_eq

        ml_cash = ml_bees.sweep(ml_cash, ml_eod_nav)
        mom_cash = mom_bees.sweep(mom_cash, mom_eod_nav)

        ml_eod_nav = ml_cash + ml_bees.value() + ml_eod_eq
        mom_eod_nav = mom_cash + mom_bees.value() + mom_eod_eq
        eod_nav = ml_eod_nav + mom_eod_nav
        peak_nav = max(peak_nav, eod_nav)

        ml_only_util_sum += len(ml_pos) / ml_slots
        ml_s2_util_sum += (len(ml_pos) + len(s2_ml_pos)) / ml_slots

        eq_rows.append({
            "date": dt, "nav": round(eod_nav, 2), "ml_nav": round(ml_eod_nav, 2),
            "mom_nav": round(mom_eod_nav, 2), "n_ml": len(ml_pos),
            "n_s2_ml": len(s2_ml_pos), "n_mom": len(mom_pos), "n_s2_mom": len(s2_mom_pos),
        })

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

    tr_df = pd.DataFrame(closed_trades)
    if not tr_df.empty:
        n_trades = int(len(tr_df))
        ml_trades = int((tr_df["sleeve"] == "ML").sum())
        mom_trades = int((tr_df["sleeve"] == "MOM").sum())
        s2_mask = tr_df["sleeve"].str.startswith("S2_")
        s2_trades = int(s2_mask.sum())
        s2_pnl_L = round(float(tr_df.loc[s2_mask, "net_pnl"].sum()) / 1e5, 2)
        win_pct = round(float((tr_df["net_pnl"] > 0).mean() * 100.0), 1)
        gw = float(tr_df.loc[tr_df["net_pnl"] > 0, "net_pnl"].sum())
        gl = abs(float(tr_df.loc[tr_df["net_pnl"] <= 0, "net_pnl"].sum()))
        pf = round(gw / gl, 2) if gl > 0 else 0.0
    else:
        n_trades, ml_trades, mom_trades, s2_trades, s2_pnl_L, win_pct, pf = 0, 0, 0, 0, 0.0, 0.0, 0.0

    n_days = max(len(all_dates), 1)
    summary = {
        "variant": cfg["name"],
        "final_L": round(final_nav / 1e5, 2), "cagr": round(cagr, 2), "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2), "calmar": round(calmar, 2),
        "rar_pct": rar_pct, "r_cubed": r_cubed, "r_sharpe": r_sharpe,
        "ho_cagr": ho_cagr, "ho_dd": ho_dd, "ho_calmar": ho_calmar,
        "trades": n_trades, "ml_tr": ml_trades, "mom_tr": mom_trades, "s2_tr": s2_trades,
        "s2_pnl_L": s2_pnl_L, "win_pct": win_pct, "pf": pf,
        "ml_util_pct": round(ml_only_util_sum / n_days * 100.0, 1),
        "ml_s2_util_pct": round(ml_s2_util_sum / n_days * 100.0, 1),
        "ovlp_blk": s2_overlap_blocked, "preempts": s2_preempt_count,
    }
    return summary, tr_df, eq_df


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="S2 Round 7 (Fresh): V5 + S2 Empty-Slot Overflow & Zero-Overlap.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    parser.add_argument("--min-turnover-cr", type=float, default=10.0)
    args = parser.parse_args()

    ml_sigs, mom_sigs, mom_pct_map, sector_map = load_v5_signals_fresh()

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    bench_df["ratio_prev"] = (bench_df["close"] / bench_df["sma50"]).shift(1)
    nifty_ratio_prev = dict(zip(bench_df["date"], bench_df["ratio_prev"].fillna(1.0)))

    print(f"Loading Nifty 500 OHLCV from {RAW_STOCKS_DIR} (start={args.start_date})...", flush=True)
    ohlc_map, all_dates, breadth_prev = load_market_data(args.start_date, sector_map, args.min_turnover_cr)
    print(f"Loaded {len(ohlc_map)} stocks across {len(all_dates)} sessions.", flush=True)

    rows = []
    best_calmar = -999.0
    best_trades = pd.DataFrame()
    best_eq = pd.DataFrame()
    best_name = ""

    for v in VARIANTS:
        print(f"  Running {v['name']}...", flush=True)
        res, tr_df, eq_df = run_fresh_simulation(
            v, ohlc_map, all_dates, nifty_ratio_prev, breadth_prev,
            ml_sigs, mom_sigs, mom_pct_map,
            initial_capital=args.initial_capital, min_turnover_cr=args.min_turnover_cr,
        )
        rows.append(res)
        if res["calmar"] > best_calmar:
            best_calmar = res["calmar"]
            best_trades = tr_df
            best_eq = eq_df
            best_name = v["name"]

    out_df = pd.DataFrame(rows)
    base_row = out_df.loc[out_df["variant"] == "BASE_V5_ONLY"].iloc[0]
    out_df["cagr_vs_v5"] = (out_df["cagr"] - base_row["cagr"]).round(2)
    out_df["dd_vs_v5"] = (out_df["max_dd"] - base_row["max_dd"]).round(2)
    out_df = out_df.sort_values("calmar", ascending=False).reset_index(drop=True)

    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_SUMMARY, index=False)
    if not best_trades.empty:
        best_trades.to_csv(OUT_TRADES, index=False)
    if not best_eq.empty:
        best_eq.to_csv(OUT_EQUITY, index=False)

    print(f"\n=== S2 Round 7 (100% Fresh Trades): V5 + S2 Empty-Slot Overflow ({time.time() - t0:.1f}s) ===")
    print(out_df.to_string(index=False))
    print(f"\nSaved summary -> {OUT_SUMMARY}")
    print(f"Saved best variant ({best_name}) tradebook -> {OUT_TRADES}")
    print(f"Saved best variant ({best_name}) equity    -> {OUT_EQUITY}")


if __name__ == "__main__":
    main()
