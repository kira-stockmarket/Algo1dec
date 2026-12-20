"""
S2 Research Round 8 — Exact V5 Schema Binding + Zero-Crowding S2 Overflow & 3-Sleeve Suite

Fixes the two Round 7 bottlenecks revealed by schema inspection:
  1. Exact V5 ML Signals Mapping: Binds directly to `ev_score`, `p_hit`, `pred_mae`,
     `cs_rank`, `action`, `med_to_20_cr` in `data/signals_v5/daily_signals_v5.parquet`.
  2. True Mom V4 Cross-Sectional ScoreFade 45%: Computes daily cross-sectional
     multi-horizon risk-adjusted momentum rank (63d/126d/252d return / 63d vol,
     strictly shifted by 1) across all Nifty 500 stocks so ScoreFade 45% fires cleanly.

Tests 10 variants comparing Pure V5 against Zero-Crowding S2 Overflow & Dedicated 3-Sleeve:
  1. BASE_V5_ONLY          : Pure fresh V5 (50% Mom V4 + 50% ML30 + LIQUIDBEES)
  2. R8_INSTANT_PREEMPT_EQ : S2 fills empty M22 slots (equal-slot); new ML signal IMMEDIATELY
                             evicts weakest S2 (no 5d lock, no +8% block) -> 0 ML trades lost
  3. R8_INSTANT_PREEMPT_N  : Same instant ML preemption with R6 breadth-scaled N-sizing
  4. R8_CAP4_PREEMPT_EQ    : S2 capped at 4 empty M22 slots + instant ML preemption + eq-slot
  5. R8_CAP3_PREEMPT_EQ    : S2 capped at 3 empty M22 slots + instant ML preemption + eq-slot
  6. R8_CAP3_EQ_NOPREEMPT  : S2 capped at 3 empty M22 slots, equal-slot, no preemption
  7. R8_CAP4_EQ_NOPREEMPT  : S2 capped at 4 empty M22 slots, equal-slot, no preemption
  8. R8_EQ_SLOT_ALL        : Round 7 Calmar winner (S2 fills all 6 empty M22 slots, eq-slot)
  9. R8_3SLEEVE_45_40_15   : Dedicated 3-sleeve (45% Mom / 40% ML / 15% S2), strict 0 overlap
 10. R8_3SLEEVE_40_40_20   : Dedicated 3-sleeve (40% Mom / 40% ML / 20% S2), strict 0 overlap

STRICT GUARANTEES:
  - 100% fresh trades simulated from scratch (no old tradebook replay).
  - Strict ZERO OVERLAP across Momentum, ML/M22, and S2 at all times.
  - Idle cash automatically sweeps into LIQUIDBEES (~6.2% p.a.).
  - Strictly READ-ONLY on `data/raw/` and `data/signals_v5/`.
  - Writes ONLY to `artifacts/s2/s2_round8_summary.csv`, `artifacts/s2/s2_round8_best_trades.csv`,
    and `artifacts/s2/s2_round8_best_equity.csv`.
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

OUT_SUMMARY = Path("artifacts/s2/s2_round8_summary.csv")
OUT_TRADES = Path("artifacts/s2/s2_round8_best_trades.csv")
OUT_EQUITY = Path("artifacts/s2/s2_round8_best_equity.csv")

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
        buffer_rs = max(20_000.0, 0.10 * sleeve_nav)
        deadband = max(20_000.0, 0.03 * sleeve_nav)
        excess = cash - buffer_rs
        if excess >= deadband:
            notional = excess / 1.0005
            cost = calc_etf_buy_cost(notional)
            if notional + cost <= cash:
                cash -= (notional + cost)
                self.units += notional / self.nav
        return cash


def load_v5_ml_signals() -> tuple[dict[pd.Timestamp, list[dict]], dict[str, str]]:
    if not V5_SIGNALS_PARQUET.exists():
        raise FileNotFoundError(f"Required V5 signals parquet not found: {V5_SIGNALS_PARQUET}")

    df = pd.read_parquet(V5_SIGNALS_PARQUET)
    cols = {c.lower().strip(): c for c in df.columns}
    print(f"=== V5 ML Signals ({V5_SIGNALS_PARQUET}): {len(df):,} rows ===", flush=True)
    if "action" in cols:
        print("  `action` value counts:", df[cols["action"]].value_counts(dropna=False).head(8).to_dict(), flush=True)
    if "ev_score" in cols:
        s = pd.to_numeric(df[cols["ev_score"]], errors="coerce").dropna()
        print(f"  `ev_score`: min={s.min():.4f} | med={s.median():.4f} | p90={s.quantile(0.90):.4f} | max={s.max():.4f} | >0: {(s > 0).sum():,}", flush=True)

    dcol = cols["date"]
    scol = cols["symbol"]
    df = normalize_dates(df, dcol)

    sector_map: dict[str, str] = {}
    if "sector" in cols:
        sector_map = df.drop_duplicates(scol, keep="last").set_index(scol)[cols["sector"]].to_dict()

    ev_col = cols.get("ev_score") or cols.get("ev")
    prob_col = cols.get("p_hit")
    mae_col = cols.get("pred_mae") or cols.get("mae")
    to_col = cols.get("med_to_20_cr")
    act_col = cols.get("action")

    if act_col is not None:
        act_str = df[act_col].astype(str).str.upper().str.strip()
        buy_mask = act_str.isin(["BUY", "LONG", "ENTER", "1", "TRUE"])
        if buy_mask.sum() > 0:
            sub = df.loc[buy_mask].copy()
            print(f"  Using explicit `action` BUY rows: {len(sub):,} rows across {sub[dcol].nunique()} dates", flush=True)
        elif ev_col is not None:
            sub = df.loc[pd.to_numeric(df[ev_col], errors="coerce") > 0.0].copy()
            print(f"  Using `ev_score > 0` rows: {len(sub):,} rows across {sub[dcol].nunique()} dates", flush=True)
        else:
            sub = df.copy()
    elif ev_col is not None:
        sub = df.loc[pd.to_numeric(df[ev_col], errors="coerce") > 0.0].copy()
    else:
        sub = df.copy()

    ml_by_dt: dict[pd.Timestamp, list[dict]] = {}
    for r in sub.itertuples(index=False):
        dt = getattr(r, dcol)
        sym = str(getattr(r, scol)).strip()
        ev = float(getattr(r, ev_col)) if ev_col and pd.notna(getattr(r, ev_col)) else np.nan
        p_hit = float(getattr(r, prob_col)) if prob_col and pd.notna(getattr(r, prob_col)) else np.nan
        mae = float(getattr(r, mae_col)) if mae_col and pd.notna(getattr(r, mae_col)) else -0.05
        if np.isfinite(mae) and abs(mae) > 1.0:
            mae *= 0.01
        if np.isfinite(mae) and mae > 0.0:
            mae = -mae
        to_cr = float(getattr(r, to_col)) if to_col and pd.notna(getattr(r, to_col)) else 10.0
        score = ev if np.isfinite(ev) else (p_hit if np.isfinite(p_hit) else 0.0)
        if np.isfinite(ev) and ev <= 0.0:
            continue
        ml_by_dt.setdefault(dt, []).append({"symbol": sym, "score": score, "mae": mae, "to_cr": to_cr})

    avg_d = np.mean([len(v) for v in ml_by_dt.values()]) if ml_by_dt else 0.0
    print(f"  Final ML candidate pool: {len(ml_by_dt)} dates (avg {avg_d:.1f} signals/day)", flush=True)
    return ml_by_dt, sector_map


def load_market_data_and_mom_ranks(start_date: str, sector_map: dict[str, str], min_turnover_cr: float = 10.0):
    start_ts = pd.Timestamp(start_date)
    ohlc_map: dict[str, dict[pd.Timestamp, dict]] = {}
    dates_set: set[pd.Timestamp] = set()
    breadth_above: dict[pd.Timestamp, int] = {}
    breadth_total: dict[pd.Timestamp, int] = {}
    mom_raw_by_dt: dict[pd.Timestamp, list[tuple[str, float]]] = {}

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
        sma200 = c.rolling(200, min_periods=200).mean()
        ema25 = c.ewm(span=25, adjust=False).mean()
        ema200 = c.ewm(span=200, adjust=False).mean()

        vol63 = (c.pct_change().rolling(63, min_periods=40).std() * np.sqrt(252.0)).replace(0.0, np.nan)
        m3 = c.pct_change(63)
        m6 = c.pct_change(126)
        m12 = c.pct_change(252)
        mom_comp = (0.35 * m3 + 0.40 * m6 + 0.25 * m12) / vol63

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
        df["mom_score_prev"] = mom_comp.shift(1)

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

            ms = float(r.mom_score_prev) if np.isfinite(r.mom_score_prev) else np.nan
            if np.isfinite(ms):
                mom_raw_by_dt.setdefault(dt, []).append((sym, ms))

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
                "mom_score": ms if np.isfinite(ms) else -999.0,
                "med_to_cr": float(r.med_to_cr) if np.isfinite(r.med_to_cr) else 0.0,
            }
        ohlc_map[sym] = sym_bars

    all_dates = sorted(dates_set)
    raw_breadth = {
        dt: (breadth_above.get(dt, 0) / breadth_total[dt]) if breadth_total.get(dt, 0) > 0 else 0.50
        for dt in all_dates
    }
    breadth_prev = {dt: (raw_breadth[all_dates[i - 1]] if i > 0 else 0.50) for i, dt in enumerate(all_dates)}

    mom_pct_by_dt: dict[pd.Timestamp, dict[str, float]] = {}
    for dt, pairs in mom_raw_by_dt.items():
        if not pairs:
            continue
        pairs.sort(key=lambda x: x[1])
        n = len(pairs)
        mom_pct_by_dt[dt] = {sym: (idx + 1) / n for idx, (sym, _) in enumerate(pairs)}

    return ohlc_map, all_dates, breadth_prev, mom_pct_by_dt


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
    {"name": "BASE_V5_ONLY",          "arch": "overflow", "w_mom": 0.50, "w_ml": 0.50, "w_s2": 0.00, "s2_cap": 0, "preempt": "none",    "s2_sizing": "eq_slot"},
    {"name": "R8_INSTANT_PREEMPT_EQ", "arch": "overflow", "w_mom": 0.50, "w_ml": 0.50, "w_s2": 0.00, "s2_cap": 6, "preempt": "instant", "s2_sizing": "eq_slot"},
    {"name": "R8_INSTANT_PREEMPT_N",  "arch": "overflow", "w_mom": 0.50, "w_ml": 0.50, "w_s2": 0.00, "s2_cap": 6, "preempt": "instant", "s2_sizing": "b_scaled"},
    {"name": "R8_CAP4_PREEMPT_EQ",    "arch": "overflow", "w_mom": 0.50, "w_ml": 0.50, "w_s2": 0.00, "s2_cap": 4, "preempt": "instant", "s2_sizing": "eq_slot"},
    {"name": "R8_CAP3_PREEMPT_EQ",    "arch": "overflow", "w_mom": 0.50, "w_ml": 0.50, "w_s2": 0.00, "s2_cap": 3, "preempt": "instant", "s2_sizing": "eq_slot"},
    {"name": "R8_CAP3_EQ_NOPREEMPT",  "arch": "overflow", "w_mom": 0.50, "w_ml": 0.50, "w_s2": 0.00, "s2_cap": 3, "preempt": "none",    "s2_sizing": "eq_slot"},
    {"name": "R8_CAP4_EQ_NOPREEMPT",  "arch": "overflow", "w_mom": 0.50, "w_ml": 0.50, "w_s2": 0.00, "s2_cap": 4, "preempt": "none",    "s2_sizing": "eq_slot"},
    {"name": "R8_EQ_SLOT_ALL",        "arch": "overflow", "w_mom": 0.50, "w_ml": 0.50, "w_s2": 0.00, "s2_cap": 6, "preempt": "none",    "s2_sizing": "eq_slot"},
    {"name": "R8_3SLEEVE_45_40_15",   "arch": "3sleeve",  "w_mom": 0.45, "w_ml": 0.40, "w_s2": 0.15, "s2_cap": 8, "preempt": "none",    "s2_sizing": "b_scaled"},
    {"name": "R8_3SLEEVE_40_40_20",   "arch": "3sleeve",  "w_mom": 0.40, "w_ml": 0.40, "w_s2": 0.20, "s2_cap": 8, "preempt": "none",    "s2_sizing": "b_scaled"},
]


def run_variant(
    cfg: dict,
    ohlc_map: dict[str, dict[pd.Timestamp, dict]],
    all_dates: list[pd.Timestamp],
    nifty_ratio_prev: dict[pd.Timestamp, float],
    breadth_prev: dict[pd.Timestamp, float],
    ml_signals_by_dt: dict[pd.Timestamp, list[dict]],
    mom_pct_by_dt: dict[pd.Timestamp, dict[str, float]],
    initial_capital: float = 500_000.0,
    min_turnover_cr: float = 10.0,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    arch = cfg["arch"]
    ml_slots = 6
    mom_slots = 10
    s2_cap = int(cfg["s2_cap"])
    preempt_mode = cfg["preempt"]
    s2_sizing = cfg["s2_sizing"]
    max_sec = 2
    max_stock_wt = 0.20

    mom_cash = initial_capital * float(cfg["w_mom"])
    ml_cash = initial_capital * float(cfg["w_ml"])
    s2_cash = initial_capital * float(cfg["w_s2"])

    mom_bees = LiquidBeesSleeve(enabled=True)
    ml_bees = LiquidBeesSleeve(enabled=True)
    s2_bees = LiquidBeesSleeve(enabled=(arch == "3sleeve"))

    mom_pos: dict[str, dict] = {}
    ml_pos: dict[str, dict] = {}
    s2_pos: dict[str, dict] = {}
    last_close: dict[str, float] = {}

    peak_nav = initial_capital
    s2_brake = False
    closed_trades: list[dict] = []
    eq_rows: list[dict] = []
    ml_only_util_sum = 0.0
    ml_s2_util_sum = 0.0
    ovlp_blk = 0
    preempts = 0

    symbols = sorted(ohlc_map.keys())

    def all_held() -> set[str]:
        return set(mom_pos.keys()) | set(ml_pos.keys()) | set(s2_pos.keys())

    def close_pos(book: dict[str, dict], sym: str, ex_px: float, ex_r: str, dt_str: str, sleeve_tag: str) -> None:
        nonlocal mom_cash, ml_cash, s2_cash
        p = book.pop(sym)
        sn = p["qty"] * ex_px
        sc = calc_eq_sell_cost(sn, slippage, dp_charge)
        proceeds = max(0.0, sn - sc)
        if sleeve_tag == "MOM":
            mom_cash += proceeds
        elif sleeve_tag == "ML" or (sleeve_tag == "S2" and arch == "overflow"):
            ml_cash += proceeds
        else:
            s2_cash += proceeds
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
            if arch == "3sleeve":
                s2_bees.step()

        b_prev = breadth_prev.get(dt, 0.50)
        n_rat = nifty_ratio_prev.get(dt, 1.0)
        s2_macro_exit = (n_rat < 0.965) or (b_prev < 0.25)

        # ==================== 1. EXITS ====================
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
                close_pos(ml_pos, sym, ex_px, ex_r, dt_str, "ML")
            last_close[sym] = c

        pct_map = mom_pct_by_dt.get(dt, {})
        for sym in list(mom_pos.keys()):
            bar = ohlc_map.get(sym, {}).get(dt)
            p = mom_pos[sym]
            p["days_held"] += 1
            if bar is None:
                continue
            o, l, c = bar["open"], bar["low"], bar["close"]
            sl_px = p["entry_px"] * 0.92
            ex_px, ex_r = None, None
            mpct = pct_map.get(sym, np.nan)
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
                close_pos(mom_pos, sym, ex_px, ex_r, dt_str, "MOM")
            last_close[sym] = c

        for sym in list(s2_pos.keys()):
            bar = ohlc_map.get(sym, {}).get(dt)
            p = s2_pos[sym]
            p["days_held"] += 1
            if bar is None:
                continue
            o, c = bar["open"], bar["close"]
            ex_px, ex_r = None, None
            if s2_macro_exit:
                ex_px, ex_r = o, "s2_macro_exit"
            elif p["days_held"] >= 20:
                ex_px, ex_r = c, "s2_time_20d"
            if ex_px is not None:
                close_pos(s2_pos, sym, ex_px, ex_r, dt_str, "S2")
            last_close[sym] = c

        # ==================== 2. NAV, 20% CAP TRIM & 65%->60% DRIFT ====================
        def book_val(book: dict[str, dict]) -> float:
            return sum(
                p["qty"] * ohlc_map.get(s, {}).get(dt, {}).get("open", last_close.get(s, p["entry_px"]))
                for s, p in book.items()
            )

        mom_nav = mom_cash + mom_bees.value() + book_val(mom_pos)
        if arch == "overflow":
            ml_nav = ml_cash + ml_bees.value() + book_val(ml_pos) + book_val(s2_pos)
            s2_nav = 0.0
        else:
            ml_nav = ml_cash + ml_bees.value() + book_val(ml_pos)
            s2_nav = s2_cash + s2_bees.value() + book_val(s2_pos)
        tot_nav = mom_nav + ml_nav + s2_nav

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

        if arch == "overflow" and tot_nav > 0:
            mom_nav = mom_cash + mom_bees.value() + book_val(mom_pos)
            ml_nav = ml_cash + ml_bees.value() + book_val(ml_pos) + book_val(s2_pos)
            tot_nav = mom_nav + ml_nav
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
        ml_nav = ml_cash + ml_bees.value() + book_val(ml_pos) + (book_val(s2_pos) if arch == "overflow" else 0.0)
        s2_nav = (s2_cash + s2_bees.value() + book_val(s2_pos)) if arch == "3sleeve" else ml_nav
        tot_nav = mom_nav + ml_nav + (s2_nav if arch == "3sleeve" else 0.0)

        cur_dd = (tot_nav / peak_nav) - 1.0 if peak_nav > 0 else 0.0
        mae_gate = -0.085 if cur_dd <= -0.07 else -0.095
        if cur_dd <= -0.08:
            s2_brake = True
        elif cur_dd >= -0.04:
            s2_brake = False

        # ==================== 3. MOM V4 ENTRIES (ZERO OVERLAP) ====================
        held = all_held()
        mom_free = mom_slots - len(mom_pos)
        if mom_free > 0 and (n_rat > 1.0) and (b_prev >= 0.35):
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
                if np.isfinite(bar["sma50"]) and np.isfinite(bar["sma200"]) and bar["c_prev"] > bar["sma50"] > bar["sma200"]:
                    if bar["mom_score"] > -900.0 and pct_map.get(sym, 0.0) >= 0.70:
                        mom_cands.append((bar["mom_score"], sym, bar["sector"], bar["open"], bar["close"]))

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

        # ==================== 4. ML / M22 ENTRIES (ABSOLUTE PRIORITY, INSTANT PREEMPTION) ====================
        ml_cands = []
        sig_list = ml_signals_by_dt.get(prev_dt, []) if prev_dt is not None else []
        for item in sig_list:
            sym = item["symbol"]
            if sym in held or item["mae"] < mae_gate or item["to_cr"] < 5.0:
                continue
            bar = ohlc_map.get(sym, {}).get(dt)
            if bar is None:
                continue
            ml_cands.append((item["score"], sym, bar["sector"], bar["open"], bar["close"]))

        ml_cands.sort(key=lambda x: x[0], reverse=True)
        ml_sec: dict[str, int] = {}
        for p in list(ml_pos.values()) + (list(s2_pos.values()) if arch == "overflow" else []):
            ml_sec[p["sector"]] = ml_sec.get(p["sector"], 0) + 1

        ml_slot_rs = ml_nav / ml_slots
        for _, sym, sec, fill_px, close_px in ml_cands:
            if sym in held:
                continue
            occupied_ml = len(ml_pos) + (len(s2_pos) if arch == "overflow" else 0)
            if arch == "overflow" and occupied_ml >= ml_slots and preempt_mode == "instant" and len(s2_pos) > 0:
                evict_sym, evict_ret = None, 999.0
                for s2_s, s2_p in s2_pos.items():
                    b_s2 = ohlc_map.get(s2_s, {}).get(dt)
                    if b_s2 is None:
                        continue
                    cur_r = (b_s2["open"] / s2_p["entry_px"]) - 1.0
                    if cur_r < evict_ret:
                        evict_ret = cur_r
                        evict_sym = s2_s
                if evict_sym is not None:
                    ev_px = ohlc_map[evict_sym][dt]["open"]
                    ev_sec = s2_pos[evict_sym]["sector"]
                    close_pos(s2_pos, evict_sym, ev_px, "preempted_instant", dt_str, "S2")
                    held.discard(evict_sym)
                    ml_sec[ev_sec] = max(0, ml_sec.get(ev_sec, 1) - 1)
                    preempts += 1
                    occupied_ml = len(ml_pos) + len(s2_pos)

            if occupied_ml >= ml_slots:
                break
            if ml_sec.get(sec, 0) >= max_sec:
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
            ml_sec[sec] = ml_sec.get(sec, 0) + 1

        # ==================== 5. S2 ENTRIES (OVERFLOW OR DEDICATED 3RD SLEEVE, ZERO OVERLAP) ====================
        s2_gate_ok = (n_rat > 1.0) and (b_prev >= 0.35) and (not s2_macro_exit)
        if arch == "overflow":
            free_s2 = min(max(0, ml_slots - len(ml_pos) - len(s2_pos)), max(0, s2_cap - len(s2_pos)))
        else:
            free_s2 = max(0, s2_cap - len(s2_pos))

        if s2_gate_ok and free_s2 > 0:
            s2_cands = []
            for sym in symbols:
                bar = ohlc_map[sym].get(dt)
                if bar is None or bar["med_to_cr"] < min_turnover_cr:
                    continue
                e25, e200, hi20 = bar["ema25"], bar["ema200"], bar["hi20"]
                if not (np.isfinite(e25) and np.isfinite(e200) and np.isfinite(hi20) and e25 > e200):
                    continue
                o, h = bar["open"], bar["high"]
                if h > hi20:
                    if sym in held:
                        ovlp_blk += 1
                        continue
                    s2_cands.append((bar["strength"], sym, bar["sector"], max(o, hi20), bar["atr20"], bar["close"]))

            s2_cands.sort(key=lambda x: x[0], reverse=True)
            step_risk = 0.0085 if b_prev >= 0.55 else 0.0050
            eff_s2_risk = (step_risk * 0.5) if s2_brake else step_risk

            if arch == "3sleeve":
                s2_sec: dict[str, int] = {}
                for p in s2_pos.values():
                    s2_sec[p["sector"]] = s2_sec.get(p["sector"], 0) + 1
            else:
                s2_sec = ml_sec

            for _, sym, sec, fill_px, a20, close_px in s2_cands:
                if free_s2 <= 0:
                    break
                if sym in held or s2_sec.get(sec, 0) >= max_sec:
                    continue
                pool_nav = ml_nav if arch == "overflow" else s2_nav
                pool_slots = ml_slots if arch == "overflow" else s2_cap
                avail = (ml_cash + ml_bees.value()) if arch == "overflow" else (s2_cash + s2_bees.value())
                if avail < (pool_nav / pool_slots) * 0.25:
                    break

                if s2_sizing == "b_scaled" and np.isfinite(a20) and a20 > 0:
                    raw_qty = int((eff_s2_risk * pool_nav) // a20)
                    cap_rs = min(max_stock_wt * pool_nav, avail * 0.995)
                    qty = min(raw_qty, int(cap_rs // (fill_px * (1.0 + 0.0012 + slippage))))
                else:
                    alloc = min(pool_nav / pool_slots, max_stock_wt * pool_nav, avail * 0.995)
                    qty = int(alloc // (fill_px * (1.0 + 0.0012 + slippage)))
                if qty <= 0:
                    continue

                notional = qty * fill_px
                bc = calc_eq_buy_cost(notional, slippage)
                req = notional + bc
                if arch == "overflow":
                    if req > ml_cash:
                        ml_cash += ml_bees.raise_cash(req - ml_cash)
                    if req > ml_cash:
                        continue
                    ml_cash -= req
                else:
                    if req > s2_cash:
                        s2_cash += s2_bees.raise_cash(req - s2_cash)
                    if req > s2_cash:
                        continue
                    s2_cash -= req

                s2_pos[sym] = {
                    "sector": sec, "entry_date": dt_str, "entry_px": fill_px, "qty": qty,
                    "buy_cost": bc, "days_held": 0,
                }
                last_close[sym] = close_px
                held.add(sym)
                s2_sec[sec] = s2_sec.get(sec, 0) + 1
                free_s2 -= 1

        # ==================== 6. EOD MARK-TO-MARKET & LIQUIDBEES SWEEP ====================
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
        s2_eq = eod_val(s2_pos)

        mom_eod = mom_cash + mom_bees.value() + mom_eq
        mom_cash = mom_bees.sweep(mom_cash, mom_eod)
        mom_eod = mom_cash + mom_bees.value() + mom_eq

        if arch == "overflow":
            ml_eod = ml_cash + ml_bees.value() + ml_eq + s2_eq
            ml_cash = ml_bees.sweep(ml_cash, ml_eod)
            ml_eod = ml_cash + ml_bees.value() + ml_eq + s2_eq
            s2_eod = 0.0
        else:
            ml_eod = ml_cash + ml_bees.value() + ml_eq
            ml_cash = ml_bees.sweep(ml_cash, ml_eod)
            ml_eod = ml_cash + ml_bees.value() + ml_eq
            s2_eod = s2_cash + s2_bees.value() + s2_eq
            s2_cash = s2_bees.sweep(s2_cash, s2_eod)
            s2_eod = s2_cash + s2_bees.value() + s2_eq

        eod_nav = mom_eod + ml_eod + s2_eod
        peak_nav = max(peak_nav, eod_nav)

        ml_only_util_sum += len(ml_pos) / ml_slots
        ml_s2_util_sum += (len(ml_pos) + (len(s2_pos) if arch == "overflow" else 0)) / ml_slots

        eq_rows.append({
            "date": dt, "nav": round(eod_nav, 2), "mom_nav": round(mom_eod, 2),
            "ml_nav": round(ml_eod, 2), "s2_nav": round(s2_eod, 2),
            "n_mom": len(mom_pos), "n_ml": len(ml_pos), "n_s2": len(s2_pos),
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
        ml_tr = int((tr_df["sleeve"] == "ML").sum())
        mom_tr = int((tr_df["sleeve"] == "MOM").sum())
        s2_tr = int((tr_df["sleeve"] == "S2").sum())
        s2_pnl_L = round(float(tr_df.loc[tr_df["sleeve"] == "S2", "net_pnl"].sum()) / 1e5, 2)
        win_pct = round(float((tr_df["net_pnl"] > 0).mean() * 100.0), 1)
        gw = float(tr_df.loc[tr_df["net_pnl"] > 0, "net_pnl"].sum())
        gl = abs(float(tr_df.loc[tr_df["net_pnl"] <= 0, "net_pnl"].sum()))
        pf = round(gw / gl, 2) if gl > 0 else 0.0
    else:
        n_trades, ml_tr, mom_tr, s2_tr, s2_pnl_L, win_pct, pf = 0, 0, 0, 0, 0.0, 0.0, 0.0

    n_days = max(len(all_dates), 1)
    summary = {
        "variant": cfg["name"], "arch": arch,
        "final_L": round(final_nav / 1e5, 2), "cagr": round(cagr, 2), "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2), "calmar": round(calmar, 2),
        "rar_pct": rar_pct, "r_cubed": r_cubed, "r_sharpe": r_sharpe,
        "ho_cagr": ho_cagr, "ho_dd": ho_dd, "ho_calmar": ho_calmar,
        "trades": n_trades, "ml_tr": ml_tr, "mom_tr": mom_tr, "s2_tr": s2_tr,
        "s2_pnl_L": s2_pnl_L, "win_pct": win_pct, "pf": pf,
        "ml_util_pct": round(ml_only_util_sum / n_days * 100.0, 1),
        "ml_s2_util_pct": round(ml_s2_util_sum / n_days * 100.0, 1),
        "ovlp_blk": ovlp_blk, "preempts": preempts,
    }
    return summary, tr_df, eq_df


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="S2 Round 8: Exact V5 Schema + Instant Preemption & 3-Sleeve Suite.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    parser.add_argument("--min-turnover-cr", type=float, default=10.0)
    args = parser.parse_args()

    ml_sigs, sector_map = load_v5_ml_signals()

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    bench_df["ratio_prev"] = (bench_df["close"] / bench_df["sma50"]).shift(1)
    nifty_ratio_prev = dict(zip(bench_df["date"], bench_df["ratio_prev"].fillna(1.0)))

    print(f"Loading Nifty 500 OHLCV & computing cross-sectional Mom V4 ranks (start={args.start_date})...", flush=True)
    ohlc_map, all_dates, breadth_prev, mom_pct_map = load_market_data_and_mom_ranks(
        args.start_date, sector_map, args.min_turnover_cr
    )
    print(f"Loaded {len(ohlc_map)} stocks across {len(all_dates)} sessions.", flush=True)

    rows = []
    best_calmar = -999.0
    best_trades = pd.DataFrame()
    best_eq = pd.DataFrame()
    best_name = ""

    for v in VARIANTS:
        print(f"  Running {v['name']} ({v['arch']})...", flush=True)
        res, tr_df, eq_df = run_variant(
            v, ohlc_map, all_dates, nifty_ratio_prev, breadth_prev,
            ml_sigs, mom_pct_map,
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

    print(f"\n=== S2 Round 8: Exact V5 + Zero-Crowding S2 & 3-Sleeve ({time.time() - t0:.1f}s) ===")
    print(out_df.to_string(index=False))
    print(f"\nSaved summary -> {OUT_SUMMARY}")
    print(f"Saved best variant ({best_name}) tradebook -> {OUT_TRADES}")
    print(f"Saved best variant ({best_name}) equity    -> {OUT_EQUITY}")


if __name__ == "__main__":
    main()
