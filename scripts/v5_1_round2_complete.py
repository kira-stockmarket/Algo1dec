"""
V5.1 Round 2 — Complete Test & Variation Suite (Clenow Mom V4 + Strict ML Alignment)

Fixes the Round 1 proxy gap (tests strict `action == BUY` + parquet `target_ref`/`stop_ref`
exits) and runs an exhaustive 18-variant ablation across:

  Group 0 — Baselines:
    1. BASE_V5_PROXY       : Exact Round 1 BASE_V5 (loose ML ev>0|BUY, flat +25/-8) for continuity
    2. BASE_V5_STRICT_ML   : Mom V4 proxy + Strict `action == BUY` + `target_ref`/`stop_ref` exits

  Group 1 — Clenow Lookback & Anti-Spike Variations (Isolating the Mom V4 Edge):
    3. CLENOW_60D_AS15     : 60d Slope*R^2 + <15% 1d anti-spike
    4. CLENOW_90D_AS15     : 90d Slope*R^2 + <15% 1d anti-spike (Round 1 champion)
    5. CLENOW_120D_AS15    : 120d Slope*R^2 + <15% 1d anti-spike
    6. CLENOW_90D_AS12     : 90d Slope*R^2 + tighter <12% 1d anti-spike
    7. CLENOW_90D_NO_AS    : 90d Slope*R^2 with NO anti-spike (tests pure R^2 vs anti-spike)

  Group 2 — Clenow 90d Exit & Concentration Variations:
    8. CLENOW_90D_SF35     : ScoreFade lowered 45% -> 35% (lets smooth compounders run longer)
    9. CLENOW_90D_SL10     : Wider -10% initial hard stop on Mom sleeve (cuts midcap whipsaws)
   10. CLENOW_90D_CONC8    : Concentrated 8 Mom slots (instead of 10)

  Group 3 — ML Conviction Floor & Strict Alignment paired with CLENOW_90D_AS15 (No Breadth Throttle):
   11. V51_CL90_ML_STRICT  : Clenow 90d + Strict `action == BUY` + `target_ref`/`stop_ref`
   12. V51_CL90_ML_P20     : Clenow 90d + `p_hit >= 0.20` & `ev > 0` + `target_ref`/`stop_ref`
   13. V51_CL90_ML_P22     : Clenow 90d + `p_hit >= 0.22` & `ev > 0` + `target_ref`/`stop_ref`
   14. V51_CL90_ML_P25     : Clenow 90d + `p_hit >= 0.25` & `ev > 0` + `target_ref`/`stop_ref`
   15. V51_CL90_ML_P28     : Clenow 90d + `p_hit >= 0.28` & `ev > 0` + `target_ref`/`stop_ref`

  Group 4 — Full V5.1 Candidate Combos (Best Mom Tuning + Clean ML, Zero Breadth Throttle):
   16. V51_ULTIMATE_STRICT : Clenow 90d (8 slots, SF35, <15% AS) + Strict `action == BUY`
   17. V51_ULTIMATE_P22    : Clenow 90d (8 slots, SF35, <15% AS) + `p_hit >= 0.22`
   18. V51_ULTIMATE_P25    : Clenow 90d (8 slots, SF35, <15% AS) + `p_hit >= 0.25`

Also computes a complete Year-by-Year & Quarterly diagnostic breakdown for the winning variant.

STRICT GUARANTEES:
  - 100% fresh trades simulated from scratch, strictly zero-lookahead (all signals shifted by 1).
  - Identical NSE delivery friction (0.10% STT both sides, 0.015% stamp, exch+SEBI+18% GST,
    Rs 15.93 DP charge, 15 bps slippage) + LIQUIDBEES (~6.2% p.a.) idle-cash sweep.
  - Strict ZERO OVERLAP between Momentum and ML sleeves.
  - Strictly READ-ONLY on `data/raw/` and `data/signals_v5/`.
  - Writes ONLY to `artifacts/v5_1/v5_1_round2_*.csv`.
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

OUT_SUMMARY = Path("artifacts/v5_1/v5_1_round2_summary.csv")
OUT_TRADES = Path("artifacts/v5_1/v5_1_round2_best_trades.csv")
OUT_EQUITY = Path("artifacts/v5_1/v5_1_round2_best_equity.csv")
OUT_YEARLY = Path("artifacts/v5_1/v5_1_round2_yearly.csv")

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
    yc = w_ok - w_ok.mean(axis=1, keepdims=True)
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


def load_v5_ml_signals() -> tuple[dict[pd.Timestamp, list[dict]], dict[str, str]]:
    """Load V5 ML signals including `action`, `ev_score`, `p_hit`, `pred_mae`, `target_ref`, `stop_ref`."""
    if not V5_SIGNALS_PARQUET.exists():
        raise FileNotFoundError(f"Required V5 signals parquet not found: {V5_SIGNALS_PARQUET}")

    df = pd.read_parquet(V5_SIGNALS_PARQUET)
    cols = {c.lower().strip(): c for c in df.columns}
    dcol, scol = cols["date"], cols["symbol"]
    df = normalize_dates(df, dcol)

    sector_map: dict[str, str] = {}
    if "sector" in cols:
        sector_map = df.drop_duplicates(scol, keep="last").set_index(scol)[cols["sector"]].to_dict()

    ev_col = cols.get("ev_score") or cols.get("ev")
    prob_col = cols.get("p_hit")
    mae_col = cols.get("pred_mae") or cols.get("mae")
    to_col = cols.get("med_to_20_cr")
    act_col = cols.get("action")
    tgt_col = cols.get("target_ref")
    stp_col = cols.get("stop_ref")

    mask = pd.Series(False, index=df.index)
    if ev_col is not None:
        mask |= (pd.to_numeric(df[ev_col], errors="coerce") > 0.0)
    if act_col is not None:
        mask |= df[act_col].astype(str).str.upper().str.strip().isin(["BUY", "LONG", "ENTER", "1", "TRUE"])
    if prob_col is not None:
        mask |= (pd.to_numeric(df[prob_col], errors="coerce") >= 0.18)
    sub = df.loc[mask].copy()

    ml_by_dt: dict[pd.Timestamp, list[dict]] = {}
    n_buy = 0
    for r in sub.itertuples(index=False):
        dt = getattr(r, dcol)
        sym = str(getattr(r, scol)).strip()
        ev = float(getattr(r, ev_col)) if ev_col and pd.notna(getattr(r, ev_col)) else np.nan
        p_hit = float(getattr(r, prob_col)) if prob_col and pd.notna(getattr(r, prob_col)) else np.nan
        if np.isfinite(p_hit) and p_hit > 1.5:
            p_hit *= 0.01
        mae = float(getattr(r, mae_col)) if mae_col and pd.notna(getattr(r, mae_col)) else -0.05
        if np.isfinite(mae) and abs(mae) > 1.0:
            mae *= 0.01
        if np.isfinite(mae) and mae > 0.0:
            mae = -mae
        to_cr = float(getattr(r, to_col)) if to_col and pd.notna(getattr(r, to_col)) else 10.0
        is_buy_act = str(getattr(r, act_col)).upper().strip() in ("BUY", "LONG", "ENTER", "1", "TRUE") if act_col else True
        if is_buy_act:
            n_buy += 1
        tgt_ref = float(getattr(r, tgt_col)) if tgt_col and pd.notna(getattr(r, tgt_col)) else np.nan
        stp_ref = float(getattr(r, stp_col)) if stp_col and pd.notna(getattr(r, stp_col)) else np.nan
        score = ev if np.isfinite(ev) else (p_hit if np.isfinite(p_hit) else 0.0)
        ml_by_dt.setdefault(dt, []).append({
            "symbol": sym, "score": score, "ev": ev, "p_hit": p_hit,
            "mae": mae, "to_cr": to_cr, "is_buy": is_buy_act,
            "target_ref": tgt_ref, "stop_ref": stp_ref,
        })

    print(f"Loaded V5 ML pool: {len(sub):,} rows ({n_buy:,} explicit BUY) across {len(ml_by_dt)} dates", flush=True)
    return ml_by_dt, sector_map


def load_market_data(start_date: str, sector_map: dict[str, str], min_turnover_cr: float = 10.0):
    """Load Nifty 500 OHLCV and build daily cross-sectional Mom V4 + Clenow 60d/90d/120d ranks."""
    start_ts = pd.Timestamp(start_date)
    ohlc_map: dict[str, dict[pd.Timestamp, dict]] = {}
    dates_set: set[pd.Timestamp] = set()
    breadth_above: dict[pd.Timestamp, int] = {}
    breadth_total: dict[pd.Timestamp, int] = {}

    raw_ranks: dict[str, dict[pd.Timestamp, list[tuple[str, float]]]] = {
        "v4": {}, "cl60": {}, "cl90": {}, "cl120": {},
    }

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

        l = df["low"].astype(float)
        c = df["close"].astype(float)
        v = df["volume"].astype(float) if has_vol else pd.Series(1e6, index=df.index)

        sma50 = c.rolling(50, min_periods=50).mean()
        sma200 = c.rolling(200, min_periods=200).mean()

        vol63 = (c.pct_change().rolling(63, min_periods=40).std() * np.sqrt(252.0)).replace(0.0, np.nan)
        mom_comp = (0.35 * c.pct_change(63) + 0.40 * c.pct_change(126) + 0.25 * c.pct_change(252)) / vol63

        cl60 = compute_clenow_score(c, 60)
        cl90 = compute_clenow_score(c, 90)
        cl120 = compute_clenow_score(c, 120)
        max_jump90 = c.pct_change().abs().rolling(90, min_periods=20).max()

        # Shift ALL indicators strictly by 1 for zero lookahead
        df["c_prev"] = c.shift(1)
        df["sma50_raw"] = sma50
        df["sma50_prev"] = sma50.shift(1)
        df["sma200_prev"] = sma200.shift(1)
        df["lo20_prev"] = l.rolling(20, min_periods=20).min().shift(1)
        df["lo40_prev"] = l.rolling(40, min_periods=40).min().shift(1)
        df["v4_prev"] = mom_comp.shift(1)
        df["cl60_prev"] = cl60.shift(1)
        df["cl90_prev"] = cl90.shift(1)
        df["cl120_prev"] = cl120.shift(1)
        df["max_jump90_prev"] = max_jump90.shift(1)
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

            vals = {
                "v4": float(r.v4_prev) if np.isfinite(r.v4_prev) else np.nan,
                "cl60": float(r.cl60_prev) if np.isfinite(r.cl60_prev) else np.nan,
                "cl90": float(r.cl90_prev) if np.isfinite(r.cl90_prev) else np.nan,
                "cl120": float(r.cl120_prev) if np.isfinite(r.cl120_prev) else np.nan,
            }
            for k, val in vals.items():
                if np.isfinite(val):
                    raw_ranks[k].setdefault(dt, []).append((sym, val))

            sym_bars[dt] = {
                "symbol": sym, "sector": sec,
                "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
                "c_prev": float(r.c_prev) if np.isfinite(r.c_prev) else np.nan,
                "sma50": float(r.sma50_prev) if np.isfinite(r.sma50_prev) else np.nan,
                "sma200": float(r.sma200_prev) if np.isfinite(r.sma200_prev) else np.nan,
                "lo20": float(r.lo20_prev) if np.isfinite(r.lo20_prev) else np.nan,
                "lo40": float(r.lo40_prev) if np.isfinite(r.lo40_prev) else np.nan,
                "v4": vals["v4"] if np.isfinite(vals["v4"]) else -999.0,
                "cl60": vals["cl60"] if np.isfinite(vals["cl60"]) else -999.0,
                "cl90": vals["cl90"] if np.isfinite(vals["cl90"]) else -999.0,
                "cl120": vals["cl120"] if np.isfinite(vals["cl120"]) else -999.0,
                "max_jump90": float(r.max_jump90_prev) if np.isfinite(r.max_jump90_prev) else 0.0,
                "med_to_cr": float(r.med_to_cr) if np.isfinite(r.med_to_cr) else 0.0,
            }
        ohlc_map[sym] = sym_bars

    all_dates = sorted(dates_set)
    raw_breadth = {
        dt: (breadth_above.get(dt, 0) / breadth_total[dt]) if breadth_total.get(dt, 0) > 0 else 0.50
        for dt in all_dates
    }
    breadth_prev = {dt: (raw_breadth[all_dates[i - 1]] if i > 0 else 0.50) for i, dt in enumerate(all_dates)}

    pct_maps: dict[str, dict[pd.Timestamp, dict[str, float]]] = {}
    for k, raw_m in raw_ranks.items():
        res: dict[pd.Timestamp, dict[str, float]] = {}
        for dt, pairs in raw_m.items():
            pairs.sort(key=lambda x: x[1])
            n = len(pairs)
            if n > 0:
                res[dt] = {sym: (i + 1) / n for i, (sym, _) in enumerate(pairs)}
        pct_maps[k] = res

    return ohlc_map, all_dates, breadth_prev, pct_maps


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


def build_yearly_breakdown(eq_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    s = eq_df.set_index("date")["nav"]
    rows = []
    for yr, grp in s.groupby(s.index.year):
        if len(grp) < 5:
            continue
        prev_idx = s.index.get_loc(grp.index[0])
        start_v = float(s.iloc[prev_idx - 1]) if prev_idx > 0 else float(grp.iloc[0])
        end_v = float(grp.iloc[-1])
        ret_pct = ((end_v / start_v) - 1.0) * 100.0 if start_v > 0 else 0.0
        dd_pct = float((grp / grp.cummax() - 1.0).min() * 100.0)
        rows.append({
            "year": int(yr), "start_L": round(start_v / 1e5, 2), "end_L": round(end_v / 1e5, 2),
            "ret_pct": round(ret_pct, 2), "max_dd_pct": round(dd_pct, 2),
        })
    q = s.groupby(s.index.to_period("Q")).last().pct_change().dropna()
    pos_q = f"{int((q > 0).sum())}/{len(q)}" if len(q) > 0 else "0/0"
    return pd.DataFrame(rows), pos_q


VARIANTS = [
    # --- Group 0: Baselines ---
    {"name": "BASE_V5_PROXY",       "group": "0_Base",    "mom_k": "v4",    "as_cap": 0.00, "sf": 0.45, "mom_sl": 0.08, "mom_slots": 10, "ml_mode": "proxy",  "ml_min_p": 0.00, "use_refs": False},
    {"name": "BASE_V5_STRICT_ML",   "group": "0_Base",    "mom_k": "v4",    "as_cap": 0.00, "sf": 0.45, "mom_sl": 0.08, "mom_slots": 10, "ml_mode": "strict", "ml_min_p": 0.00, "use_refs": True},
    # --- Group 1: Clenow Lookback & Anti-Spike Variations ---
    {"name": "CLENOW_60D_AS15",     "group": "1_Clenow",  "mom_k": "cl60",  "as_cap": 0.15, "sf": 0.45, "mom_sl": 0.08, "mom_slots": 10, "ml_mode": "proxy",  "ml_min_p": 0.00, "use_refs": False},
    {"name": "CLENOW_90D_AS15",     "group": "1_Clenow",  "mom_k": "cl90",  "as_cap": 0.15, "sf": 0.45, "mom_sl": 0.08, "mom_slots": 10, "ml_mode": "proxy",  "ml_min_p": 0.00, "use_refs": False},
    {"name": "CLENOW_120D_AS15",    "group": "1_Clenow",  "mom_k": "cl120", "as_cap": 0.15, "sf": 0.45, "mom_sl": 0.08, "mom_slots": 10, "ml_mode": "proxy",  "ml_min_p": 0.00, "use_refs": False},
    {"name": "CLENOW_90D_AS12",     "group": "1_Clenow",  "mom_k": "cl90",  "as_cap": 0.12, "sf": 0.45, "mom_sl": 0.08, "mom_slots": 10, "ml_mode": "proxy",  "ml_min_p": 0.00, "use_refs": False},
    {"name": "CLENOW_90D_NO_AS",    "group": "1_Clenow",  "mom_k": "cl90",  "as_cap": 0.00, "sf": 0.45, "mom_sl": 0.08, "mom_slots": 10, "ml_mode": "proxy",  "ml_min_p": 0.00, "use_refs": False},
    # --- Group 2: Clenow 90d Exit & Concentration Variations ---
    {"name": "CLENOW_90D_SF35",     "group": "2_MomTune", "mom_k": "cl90",  "as_cap": 0.15, "sf": 0.35, "mom_sl": 0.08, "mom_slots": 10, "ml_mode": "proxy",  "ml_min_p": 0.00, "use_refs": False},
    {"name": "CLENOW_90D_SL10",     "group": "2_MomTune", "mom_k": "cl90",  "as_cap": 0.15, "sf": 0.45, "mom_sl": 0.10, "mom_slots": 10, "ml_mode": "proxy",  "ml_min_p": 0.00, "use_refs": False},
    {"name": "CLENOW_90D_CONC8",    "group": "2_MomTune", "mom_k": "cl90",  "as_cap": 0.15, "sf": 0.45, "mom_sl": 0.08, "mom_slots": 8,  "ml_mode": "proxy",  "ml_min_p": 0.00, "use_refs": False},
    # --- Group 3: Clenow 90d + Clean ML Alignment & Conviction Floor (No Breadth Throttle) ---
    {"name": "V51_CL90_ML_STRICT",  "group": "3_MLAlign", "mom_k": "cl90",  "as_cap": 0.15, "sf": 0.45, "mom_sl": 0.08, "mom_slots": 10, "ml_mode": "strict", "ml_min_p": 0.00, "use_refs": True},
    {"name": "V51_CL90_ML_P20",     "group": "3_MLAlign", "mom_k": "cl90",  "as_cap": 0.15, "sf": 0.45, "mom_sl": 0.08, "mom_slots": 10, "ml_mode": "p_hit",  "ml_min_p": 0.20, "use_refs": True},
    {"name": "V51_CL90_ML_P22",     "group": "3_MLAlign", "mom_k": "cl90",  "as_cap": 0.15, "sf": 0.45, "mom_sl": 0.08, "mom_slots": 10, "ml_mode": "p_hit",  "ml_min_p": 0.22, "use_refs": True},
    {"name": "V51_CL90_ML_P25",     "group": "3_MLAlign", "mom_k": "cl90",  "as_cap": 0.15, "sf": 0.45, "mom_sl": 0.08, "mom_slots": 10, "ml_mode": "p_hit",  "ml_min_p": 0.25, "use_refs": True},
    {"name": "V51_CL90_ML_P28",     "group": "3_MLAlign", "mom_k": "cl90",  "as_cap": 0.15, "sf": 0.45, "mom_sl": 0.08, "mom_slots": 10, "ml_mode": "p_hit",  "ml_min_p": 0.28, "use_refs": True},
    # --- Group 4: Full V5.1 Candidate Combos ---
    {"name": "V51_ULTIMATE_STRICT", "group": "4_Combo",   "mom_k": "cl90",  "as_cap": 0.15, "sf": 0.35, "mom_sl": 0.08, "mom_slots": 8,  "ml_mode": "strict", "ml_min_p": 0.00, "use_refs": True},
    {"name": "V51_ULTIMATE_P22",    "group": "4_Combo",   "mom_k": "cl90",  "as_cap": 0.15, "sf": 0.35, "mom_sl": 0.08, "mom_slots": 8,  "ml_mode": "p_hit",  "ml_min_p": 0.22, "use_refs": True},
    {"name": "V51_ULTIMATE_P25",    "group": "4_Combo",   "mom_k": "cl90",  "as_cap": 0.15, "sf": 0.35, "mom_sl": 0.08, "mom_slots": 8,  "ml_mode": "p_hit",  "ml_min_p": 0.25, "use_refs": True},
]


def run_v5_variant(
    cfg: dict,
    ohlc_map: dict[str, dict[pd.Timestamp, dict]],
    all_dates: list[pd.Timestamp],
    nifty_r50_prev: dict[pd.Timestamp, float],
    breadth_prev: dict[pd.Timestamp, float],
    ml_signals_by_dt: dict[pd.Timestamp, list[dict]],
    pct_maps: dict[str, dict[pd.Timestamp, dict[str, float]]],
    initial_capital: float = 500_000.0,
    min_turnover_cr: float = 10.0,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    mom_slots = int(cfg["mom_slots"])
    ml_slots = 6
    max_sec = 2
    max_stock_wt = 0.20

    mom_k = cfg["mom_k"]
    as_cap = float(cfg["as_cap"])
    sf_thr = float(cfg["sf"])
    mom_sl = float(cfg["mom_sl"])
    ml_mode = cfg["ml_mode"]
    ml_min_p = float(cfg["ml_min_p"])
    use_refs = bool(cfg["use_refs"])

    mom_cash = initial_capital * 0.50
    ml_cash = initial_capital * 0.50
    mom_bees = LiquidBeesSleeve(enabled=True)
    ml_bees = LiquidBeesSleeve(enabled=True)

    mom_pos: dict[str, dict] = {}
    ml_pos: dict[str, dict] = {}
    last_close: dict[str, float] = {}

    peak_nav = initial_capital
    closed_trades: list[dict] = []
    eq_rows: list[dict] = []
    ml_util_sum = 0.0
    mom_util_sum = 0.0
    symbols = sorted(ohlc_map.keys())
    mom_pct_by_dt = pct_maps[mom_k]

    def close_pos(book: dict[str, dict], sym: str, ex_px: float, ex_r: str, dt_str: str, sleeve_tag: str) -> None:
        nonlocal mom_cash, ml_cash
        p = book.pop(sym)
        sn = p["qty"] * ex_px
        sc = calc_eq_sell_cost(sn, slippage, dp_charge)
        proceeds = max(0.0, sn - sc)
        if sleeve_tag == "MOM":
            mom_cash += proceeds
        else:
            ml_cash += proceeds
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
            mom_bees.step()
            ml_bees.step()

        b_prev = breadth_prev.get(dt, 0.50)
        n50 = nifty_r50_prev.get(dt, 1.0)

        # ==================== 1. EXITS ====================
        # 1a. ML Exits
        for sym in list(ml_pos.keys()):
            bar = ohlc_map.get(sym, {}).get(dt)
            p = ml_pos[sym]
            p["days_held"] += 1
            if bar is None:
                continue
            o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
            sl_px = p["stop_px"]
            tg_px = p["target_px"]
            ex_px, ex_r = None, None
            if o <= sl_px:
                ex_px, ex_r = o, "ml_sl_gap"
            elif l <= sl_px:
                ex_px, ex_r = sl_px, "ml_sl"
            elif o >= tg_px:
                ex_px, ex_r = o, "ml_tgt_gap"
            elif h >= tg_px:
                ex_px, ex_r = tg_px, "ml_tgt"
            elif p["days_held"] >= 30:
                ex_px, ex_r = c, "ml_time30"
            if ex_px is not None:
                close_pos(ml_pos, sym, ex_px, ex_r, dt_str, "ML")
            last_close[sym] = c

        # 1b. Mom Exits
        m_pct_map = mom_pct_by_dt.get(dt, {})
        for sym in list(mom_pos.keys()):
            bar = ohlc_map.get(sym, {}).get(dt)
            p = mom_pos[sym]
            p["days_held"] += 1
            if bar is None:
                continue
            o, l, c = bar["open"], bar["low"], bar["close"]
            c_prev = bar["c_prev"]
            sl_px = p["entry_px"] * (1.0 - mom_sl)
            ex_px, ex_r = None, None

            if p["days_held"] >= 5:
                eff_pct = m_pct_map.get(sym, np.nan)
                if np.isfinite(eff_pct) and eff_pct < sf_thr:
                    ex_px, ex_r = o, f"mom_sf{int(sf_thr*100)}"

            if ex_px is None:
                if o <= sl_px:
                    ex_px, ex_r = o, "mom_sl_gap"
                elif l <= sl_px:
                    ex_px, ex_r = sl_px, "mom_sl"
                else:
                    if not p["stage2"] and np.isfinite(c_prev) and c_prev >= p["entry_px"] * 1.15:
                        p["stage2"] = True
                    if p["days_held"] >= 5:
                        d_lo = bar["lo40"] if p["stage2"] else bar["lo20"]
                        if np.isfinite(d_lo):
                            if o <= d_lo:
                                ex_px, ex_r = o, "mom_donch_gap"
                            elif l <= d_lo:
                                ex_px, ex_r = d_lo, "mom_donch"

            if ex_px is not None:
                close_pos(mom_pos, sym, ex_px, ex_r, dt_str, "MOM")
            last_close[sym] = c

        # ==================== 2. NAV, 20% CAP TRIM, 65%->60% DRIFT ====================
        def book_val(book: dict[str, dict]) -> float:
            return sum(
                p["qty"] * ohlc_map.get(s, {}).get(dt, {}).get("open", last_close.get(s, p["entry_px"]))
                for s, p in book.items()
            )

        mom_nav = mom_cash + mom_bees.value() + book_val(mom_pos)
        ml_nav = ml_cash + ml_bees.value() + book_val(ml_pos)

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
                    if 0 < trim_qty < p["qty"]:
                        sn = trim_qty * px
                        sc = calc_eq_sell_cost(sn, slippage, dp_charge)
                        if is_ml:
                            ml_cash += max(0.0, sn - sc)
                        else:
                            mom_cash += max(0.0, sn - sc)
                        frac = trim_qty / p["qty"]
                        p["qty"] -= trim_qty
                        p["buy_cost"] *= (1.0 - frac)

        mom_nav = mom_cash + mom_bees.value() + book_val(mom_pos)
        ml_nav = ml_cash + ml_bees.value() + book_val(ml_pos)
        tot_nav = mom_nav + ml_nav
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

        mom_nav = mom_cash + mom_bees.value() + book_val(mom_pos)
        ml_nav = ml_cash + ml_bees.value() + book_val(ml_pos)
        tot_nav = mom_nav + ml_nav

        cur_dd = (tot_nav / peak_nav) - 1.0 if peak_nav > 0 else 0.0
        mae_gate = -0.085 if cur_dd <= -0.07 else -0.095

        # ==================== 3. MOM ENTRIES (ZERO OVERLAP) ====================
        held = set(mom_pos.keys()) | set(ml_pos.keys())
        mom_free = mom_slots - len(mom_pos)
        if mom_free > 0 and (n50 > 1.0) and (b_prev >= 0.35):
            mom_sec: dict[str, int] = {}
            for p in mom_pos.values():
                mom_sec[p["sector"]] = mom_sec.get(p["sector"], 0) + 1

            mom_cands = []
            for sym in symbols:
                if sym in held:
                    continue
                bar = ohlc_map[sym].get(dt)
                if bar is None or bar["med_to_cr"] < min_turnover_cr:
                    continue
                if as_cap > 0.0 and bar["max_jump90"] >= as_cap:
                    continue
                if not (np.isfinite(bar["sma50"]) and np.isfinite(bar["sma200"]) and bar["c_prev"] > bar["sma50"] > bar["sma200"]):
                    continue

                rk = m_pct_map.get(sym, 0.0)
                sc_val = bar[mom_k]
                if rk >= 0.70 and sc_val > 0.0:
                    mom_cands.append((sc_val, sym, bar["sector"], bar["open"], bar["close"]))

            mom_cands.sort(key=lambda x: x[0], reverse=True)
            mom_slot_rs = mom_nav / mom_slots
            for _, sym, sec, fill_px, close_px in mom_cands:
                if mom_free <= 0:
                    break
                if sym in held or mom_sec.get(sec, 0) >= max_sec:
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
                mom_sec[sec] = mom_sec.get(sec, 0) + 1
                mom_free -= 1

        # ==================== 4. ML ENTRIES (ZERO OVERLAP) ====================
        ml_free = ml_slots - len(ml_pos)
        if ml_free > 0 and prev_dt is not None:
            ml_sec: dict[str, int] = {}
            for p in ml_pos.values():
                ml_sec[p["sector"]] = ml_sec.get(p["sector"], 0) + 1

            ml_cands = []
            for item in ml_signals_by_dt.get(prev_dt, []):
                sym = item["symbol"]
                if sym in held or item["mae"] < mae_gate or item["to_cr"] < 5.0:
                    continue

                if ml_mode == "strict":
                    if not item["is_buy"]:
                        continue
                elif ml_mode == "p_hit":
                    if not (np.isfinite(item["p_hit"]) and item["p_hit"] >= ml_min_p):
                        continue
                    if np.isfinite(item["ev"]) and item["ev"] <= 0.0:
                        continue
                else:
                    if not (item["is_buy"] or (np.isfinite(item["ev"]) and item["ev"] > 0.0)):
                        continue

                bar = ohlc_map.get(sym, {}).get(dt)
                if bar is None:
                    continue
                ml_cands.append((item["score"], sym, bar["sector"], bar["open"], bar["close"], item["target_ref"], item["stop_ref"]))

            ml_cands.sort(key=lambda x: x[0], reverse=True)
            ml_slot_rs = ml_nav / ml_slots
            for _, sym, sec, fill_px, close_px, t_ref, s_ref in ml_cands:
                if ml_free <= 0:
                    break
                if sym in held or ml_sec.get(sec, 0) >= max_sec:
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

                # Use parquet target_ref / stop_ref when enabled and sensible, else flat +25% / -8%
                if use_refs and np.isfinite(t_ref) and t_ref > fill_px * 1.03:
                    tgt_px = t_ref
                else:
                    tgt_px = fill_px * 1.25
                if use_refs and np.isfinite(s_ref) and 0 < s_ref < fill_px * 0.98:
                    stp_px = s_ref
                else:
                    stp_px = fill_px * 0.92

                ml_pos[sym] = {
                    "sector": sec, "entry_date": dt_str, "entry_px": fill_px, "qty": qty,
                    "buy_cost": bc, "days_held": 0, "target_px": tgt_px, "stop_px": stp_px,
                }
                last_close[sym] = close_px
                held.add(sym)
                ml_sec[sec] = ml_sec.get(sec, 0) + 1
                ml_free -= 1

        # ==================== 5. EOD MARK-TO-MARKET & LIQUIDBEES SWEEP ====================
        def eod_val(book: dict[str, dict]) -> float:
            tot = 0.0
            for s, p in book.items():
                bar = ohlc_map.get(s, {}).get(dt)
                px = bar["close"] if bar is not None else last_close.get(s, p["entry_px"])
                last_close[s] = px
                tot += p["qty"] * px
            return tot

        mom_eq = eod_val(mom_pos)
        ml_eq = eod_val(ml_pos)

        mom_eod = mom_cash + mom_bees.value() + mom_eq
        mom_cash = mom_bees.sweep(mom_cash, mom_eod)
        mom_eod = mom_cash + mom_bees.value() + mom_eq

        ml_eod = ml_cash + ml_bees.value() + ml_eq
        ml_cash = ml_bees.sweep(ml_cash, ml_eod)
        ml_eod = ml_cash + ml_bees.value() + ml_eq

        eod_nav = mom_eod + ml_eod
        peak_nav = max(peak_nav, eod_nav)
        ml_util_sum += len(ml_pos) / ml_slots
        mom_util_sum += len(mom_pos) / mom_slots

        eq_rows.append({
            "date": dt, "nav": round(eod_nav, 2), "mom_nav": round(mom_eod, 2),
            "ml_nav": round(ml_eod, 2), "n_mom": len(mom_pos), "n_ml": len(ml_pos),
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
    _, pos_q = build_yearly_breakdown(eq_df)

    tr_df = pd.DataFrame(closed_trades)
    if not tr_df.empty:
        n_trades = int(len(tr_df))
        mom_tr = int((tr_df["sleeve"] == "MOM").sum())
        ml_tr = int((tr_df["sleeve"] == "ML").sum())
        wins = tr_df[tr_df["net_pnl"] > 0]
        losses = tr_df[tr_df["net_pnl"] <= 0]
        win_pct = round(float(len(wins) / n_trades * 100.0), 1)
        gw = float(wins["net_pnl"].sum())
        gl = abs(float(losses["net_pnl"].sum()))
        pf = round(gw / gl, 2) if gl > 0 else 0.0
        mom_sub = tr_df[tr_df["sleeve"] == "MOM"]
        mgw = float(mom_sub.loc[mom_sub["net_pnl"] > 0, "net_pnl"].sum())
        mgl = abs(float(mom_sub.loc[mom_sub["net_pnl"] <= 0, "net_pnl"].sum()))
        mom_pf = round(mgw / mgl, 2) if mgl > 0 else 0.0
        ml_sub = tr_df[tr_df["sleeve"] == "ML"]
        lgw = float(ml_sub.loc[ml_sub["net_pnl"] > 0, "net_pnl"].sum())
        lgl = abs(float(ml_sub.loc[ml_sub["net_pnl"] <= 0, "net_pnl"].sum()))
        ml_pf = round(lgw / lgl, 2) if lgl > 0 else 0.0
    else:
        n_trades, mom_tr, ml_tr, win_pct, pf, mom_pf, ml_pf = 0, 0, 0, 0.0, 0.0, 0.0, 0.0

    n_days = max(len(all_dates), 1)
    summary = {
        "variant": cfg["name"], "group": cfg["group"],
        "final_L": round(final_nav / 1e5, 2), "cagr": round(cagr, 2), "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2), "calmar": round(calmar, 2),
        "rar_pct": rar_pct, "r_cubed": r_cubed, "r_sharpe": r_sharpe,
        "ho_cagr": ho_cagr, "ho_dd": ho_dd, "ho_calmar": ho_calmar,
        "pos_q": pos_q, "trades": n_trades, "mom_tr": mom_tr, "ml_tr": ml_tr,
        "win_pct": win_pct, "pf": pf, "mom_pf": mom_pf, "ml_pf": ml_pf,
        "mom_util": round(mom_util_sum / n_days * 100.0, 1),
        "ml_util": round(ml_util_sum / n_days * 100.0, 1),
    }
    return summary, tr_df, eq_df


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="V5.1 Round 2: Complete Test & Variation Suite.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    parser.add_argument("--min-turnover-cr", type=float, default=10.0)
    args = parser.parse_args()

    ml_sigs, sector_map = load_v5_ml_signals()

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    bench_df["r50_prev"] = (bench_df["close"] / bench_df["sma50"]).shift(1)
    nifty_r50_prev = dict(zip(bench_df["date"], bench_df["r50_prev"].fillna(1.0)))

    print(f"Loading Nifty 500 OHLCV & computing V4 + Clenow 60/90/120d ranks (start={args.start_date})...", flush=True)
    ohlc_map, all_dates, breadth_prev, pct_maps = load_market_data(
        args.start_date, sector_map, args.min_turnover_cr
    )
    print(f"Loaded {len(ohlc_map)} stocks across {len(all_dates)} sessions.", flush=True)

    rows = []
    best_score = -999.0
    best_trades = pd.DataFrame()
    best_eq = pd.DataFrame()
    best_name = ""

    for v in VARIANTS:
        print(f"  Running {v['name']} ({v['group']})...", flush=True)
        res, tr_df, eq_df = run_v5_variant(
            v, ohlc_map, all_dates, nifty_r50_prev, breadth_prev,
            ml_sigs, pct_maps,
            initial_capital=args.initial_capital, min_turnover_cr=args.min_turnover_cr,
        )
        rows.append(res)
        if res["calmar"] > best_score:
            best_score = res["calmar"]
            best_trades = tr_df
            best_eq = eq_df
            best_name = v["name"]

    out_df = pd.DataFrame(rows)
    base_row = out_df.loc[out_df["variant"] == "BASE_V5_PROXY"].iloc[0]
    out_df["cagr_vs_base"] = (out_df["cagr"] - base_row["cagr"]).round(2)
    out_df["dd_vs_base"] = (out_df["max_dd"] - base_row["max_dd"]).round(2)
    out_df["ho_vs_base"] = (out_df["ho_cagr"] - base_row["ho_cagr"]).round(2)
    out_df = out_df.sort_values(["calmar", "cagr"], ascending=[False, False]).reset_index(drop=True)

    yearly_df, _ = build_yearly_breakdown(best_eq)

    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_SUMMARY, index=False)
    if not best_trades.empty:
        best_trades.to_csv(OUT_TRADES, index=False)
    if not best_eq.empty:
        best_eq.to_csv(OUT_EQUITY, index=False)
    if not yearly_df.empty:
        yearly_df.to_csv(OUT_YEARLY, index=False)

    print(f"\n=== V5.1 Round 2: Complete Test & Variation Suite ({time.time() - t0:.1f}s) ===")
    print(out_df.to_string(index=False))
    print(f"\n=== Yearly Breakdown for Best-Calmar Variant: {best_name} ===")
    print(yearly_df.to_string(index=False))
    print(f"\nSaved summary -> {OUT_SUMMARY}")
    print(f"Saved yearly  -> {OUT_YEARLY}")
    print(f"Saved trades  -> {OUT_TRADES}")
    print(f"Saved equity  -> {OUT_EQUITY}")


if __name__ == "__main__":
    main()
