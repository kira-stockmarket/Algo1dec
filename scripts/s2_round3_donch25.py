"""
S2 Research Round 3 — DONCH_TIME25 Drawdown Compression, Quality Filters & Stability Sweep

Builds directly on Round 2's breakthrough (DONCH_TIME25_NOSTOP: 37.93% CAGR, 52.07% OOS Holdout,
2.08 PF across 264 trades) and tests 13 disciplined variants across 3 hypotheses:

  Group 1 — Drawdown Compression (Sizing & Catastrophic Tail Stops):
    1. BASE_D25_N075       : Round 2 winner baseline (0.75% N-sizing, no stop, Nifty50+B35)
    2. D25_SIZE_N050       : 0.50% N-sizing (Faith Ch. 10 conservative volatility sizing)
    3. D25_SIZE_EQ10       : Equal-weight 10 slots (10% each, 20% cap)
    4. D25_TAIL_STOP12     : Wide -12% catastrophic hard stop (0.50% N-sizing)
    5. D25_TAIL_STOP15     : Wide -15% catastrophic hard stop (0.50% N-sizing)
    6. D25_TAIL_4ATR       : Wide 4xATR(14) volatility tail stop (0.50% N-sizing)

  Group 2 — Breakout Quality & Ranking (all 0.50% N-sizing, zero-lookahead):
    7. D25_RANK_52WHIGH    : Rank 20d breakouts by 52W-high proximity (c_prev / hi252)
    8. D25_VOL_SURGE15     : EOD 20d close breakout + volume surge (vol >= 1.5x 20d avg), T+1 open
    9. D25_TIGHT_COIL      : Relaxed VCP coil (ATR5/ATR20 < 0.90 & Close >= 0.80*Hi252) + 20d breakout
   10. D25_GATE_NIFTY200   : Looser regime gate (Nifty > 200 DMA only) to catch early-recovery breakouts

  Group 3 — Hold-Window Neighborhood Stability (Curtis Faith's anti-cliff check, 0.50% N-sizing):
   11. D15_NOSTOP_N050     : 15-session hold
   12. D20_NOSTOP_N050     : 20-session hold
   13. D30_NOSTOP_N050     : 30-session hold

All variants use:
  - Identical NSE delivery friction as V5 (0.10% STT both sides, 0.015% stamp, exch+SEBI+18% GST,
    Rs 15.93 DP charge, 15 bps one-way slippage) + LIQUIDCASE idle-cash sweep (~6.2% p.a.).
  - Strict zero-lookahead (all indicators shifted by 1; EOD breakout checked on t-1 for T+1 open).
  - Curtis Faith's Chapter 12 Robust Metrics (RAR%, R-Cubed, R-Sharpe) + Apr 2025+ OOS Holdout.

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/raw/`.
  - Writes ONLY to `artifacts/s2/s2_round3_summary.csv` and `artifacts/s2/s2_round3_best_trades.csv`.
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
OUT_SUMMARY = Path("artifacts/s2/s2_round3_summary.csv")
OUT_TRADES = Path("artifacts/s2/s2_round3_best_trades.csv")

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


def compute_wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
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

        atr5 = compute_wilder_atr(h, l, c, 5)
        atr14 = compute_wilder_atr(h, l, c, 14)
        atr20 = compute_wilder_atr(h, l, c, 20)

        sma50 = c.rolling(50, min_periods=50).mean()
        ema25 = c.ewm(span=25, adjust=False).mean()
        ema200 = c.ewm(span=200, adjust=False).mean()

        # All decision indicators shifted by 1 for zero-lookahead
        df["c_prev"] = c.shift(1)
        df["atr14_prev"] = atr14.shift(1)
        df["atr20_prev"] = atr20.shift(1)
        df["vol_coil_prev"] = (atr5 / atr20.replace(0.0, np.nan)).shift(1)
        df["sma50_raw"] = sma50
        df["ema25_prev"] = ema25.shift(1)
        df["ema200_prev"] = ema200.shift(1)

        # Intraday breakout level for day t: prior 20-day high ending on t-1
        df["hi20_prev"] = h.rolling(20, min_periods=20).max().shift(1)
        # EOD breakout check on t-1: c_prev > prior 20-day high ending on t-2
        df["hi20_prev2"] = h.rolling(20, min_periods=20).max().shift(2)
        df["hi252_prev"] = h.rolling(252, min_periods=200).max().shift(1)

        # Ranking features (shifted by 1)
        df["strength_prev"] = ((c - c.shift(63)) / atr20.replace(0.0, np.nan)).shift(1)
        df["prox_52w_prev"] = (c / h.rolling(252, min_periods=200).max().replace(0.0, np.nan)).shift(1)

        if has_vol:
            v = df["volume"].astype(float)
            df["med_to_cr"] = ((c * v).rolling(20, min_periods=10).median() / 1e7).shift(1)
            df["vol_ratio_prev"] = (v / v.rolling(20, min_periods=10).mean().replace(0.0, np.nan)).shift(1)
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
                "atr14": float(r.atr14_prev) if np.isfinite(r.atr14_prev) else np.nan,
                "atr20": float(r.atr20_prev) if np.isfinite(r.atr20_prev) else np.nan,
                "vol_coil": float(r.vol_coil_prev) if np.isfinite(r.vol_coil_prev) else np.nan,
                "ema25": float(r.ema25_prev) if np.isfinite(r.ema25_prev) else np.nan,
                "ema200": float(r.ema200_prev) if np.isfinite(r.ema200_prev) else np.nan,
                "hi20": float(r.hi20_prev) if np.isfinite(r.hi20_prev) else np.nan,
                "hi20_p2": float(r.hi20_prev2) if np.isfinite(r.hi20_prev2) else np.nan,
                "hi252": float(r.hi252_prev) if np.isfinite(r.hi252_prev) else np.nan,
                "strength": float(r.strength_prev) if np.isfinite(r.strength_prev) else -999.0,
                "prox_52w": float(r.prox_52w_prev) if np.isfinite(r.prox_52w_prev) else -1.0,
                "med_to_cr": float(r.med_to_cr) if np.isfinite(r.med_to_cr) else 0.0,
                "vol_ratio": float(r.vol_ratio_prev) if np.isfinite(r.vol_ratio_prev) else 0.0,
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
    # --- Group 1: Drawdown Compression (Sizing & Catastrophic Tail Stops) ---
    {"name": "BASE_D25_N075",     "group": "1_DD_Control", "time_d": 25, "sizing": "vol_n", "risk_pct": 0.0075, "stop_pct": 0.0,  "stop_atr": 0.0, "rank": "strength", "filter": "none",       "gate": "nifty50_b35"},
    {"name": "D25_SIZE_N050",     "group": "1_DD_Control", "time_d": 25, "sizing": "vol_n", "risk_pct": 0.0050, "stop_pct": 0.0,  "stop_atr": 0.0, "rank": "strength", "filter": "none",       "gate": "nifty50_b35"},
    {"name": "D25_SIZE_EQ10",     "group": "1_DD_Control", "time_d": 25, "sizing": "equal", "risk_pct": 0.0050, "stop_pct": 0.0,  "stop_atr": 0.0, "rank": "strength", "filter": "none",       "gate": "nifty50_b35"},
    {"name": "D25_TAIL_STOP12",   "group": "1_DD_Control", "time_d": 25, "sizing": "vol_n", "risk_pct": 0.0050, "stop_pct": 0.12, "stop_atr": 0.0, "rank": "strength", "filter": "none",       "gate": "nifty50_b35"},
    {"name": "D25_TAIL_STOP15",   "group": "1_DD_Control", "time_d": 25, "sizing": "vol_n", "risk_pct": 0.0050, "stop_pct": 0.15, "stop_atr": 0.0, "rank": "strength", "filter": "none",       "gate": "nifty50_b35"},
    {"name": "D25_TAIL_4ATR",     "group": "1_DD_Control", "time_d": 25, "sizing": "vol_n", "risk_pct": 0.0050, "stop_pct": 0.0,  "stop_atr": 4.0, "rank": "strength", "filter": "none",       "gate": "nifty50_b35"},
    # --- Group 2: Entry Ranking & Breakout Quality Filters ---
    {"name": "D25_RANK_52WHIGH",  "group": "2_Quality",    "time_d": 25, "sizing": "vol_n", "risk_pct": 0.0050, "stop_pct": 0.0,  "stop_atr": 0.0, "rank": "prox_52w", "filter": "none",       "gate": "nifty50_b35"},
    {"name": "D25_VOL_SURGE15",   "group": "2_Quality",    "time_d": 25, "sizing": "vol_n", "risk_pct": 0.0050, "stop_pct": 0.0,  "stop_atr": 0.0, "rank": "strength", "filter": "eod_vol15",  "gate": "nifty50_b35"},
    {"name": "D25_TIGHT_COIL",    "group": "2_Quality",    "time_d": 25, "sizing": "vol_n", "risk_pct": 0.0050, "stop_pct": 0.0,  "stop_atr": 0.0, "rank": "strength", "filter": "coil_090",   "gate": "nifty50_b35"},
    {"name": "D25_GATE_NIFTY200", "group": "2_Quality",    "time_d": 25, "sizing": "vol_n", "risk_pct": 0.0050, "stop_pct": 0.0,  "stop_atr": 0.0, "rank": "strength", "filter": "none",       "gate": "nifty200"},
    # --- Group 3: Hold-Window Neighborhood Stability (Anti-Cliff Check) ---
    {"name": "D15_NOSTOP_N050",   "group": "3_Stability",  "time_d": 15, "sizing": "vol_n", "risk_pct": 0.0050, "stop_pct": 0.0,  "stop_atr": 0.0, "rank": "strength", "filter": "none",       "gate": "nifty50_b35"},
    {"name": "D20_NOSTOP_N050",   "group": "3_Stability",  "time_d": 20, "sizing": "vol_n", "risk_pct": 0.0050, "stop_pct": 0.0,  "stop_atr": 0.0, "rank": "strength", "filter": "none",       "gate": "nifty50_b35"},
    {"name": "D30_NOSTOP_N050",   "group": "3_Stability",  "time_d": 30, "sizing": "vol_n", "risk_pct": 0.0050, "stop_pct": 0.0,  "stop_atr": 0.0, "rank": "strength", "filter": "none",       "gate": "nifty50_b35"},
]


def run_variant(
    cfg: dict,
    ohlc_map: dict[str, dict[pd.Timestamp, dict]],
    all_dates: list[pd.Timestamp],
    nifty_above_50_prev: set[pd.Timestamp],
    nifty_above_200_prev: set[pd.Timestamp],
    breadth_prev: dict[pd.Timestamp, float],
    initial_capital: float = 500_000.0,
    min_turnover_cr: float = 10.0,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
) -> tuple[dict, pd.DataFrame]:
    slots = 10
    max_sec = 2
    max_stock_wt = 0.20
    time_d = int(cfg["time_d"])
    sizing = cfg["sizing"]
    risk_pct = float(cfg["risk_pct"])
    stop_pct = float(cfg["stop_pct"])
    stop_atr = float(cfg["stop_atr"])
    rank_key = cfg["rank"]
    flt = cfg["filter"]
    gate_type = cfg["gate"]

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

        # 1. Check EXITS on open positions
        for sym in list(positions.keys()):
            bar = ohlc_map[sym].get(dt)
            if bar is None:
                continue
            pos = positions[sym]
            pos["days_held"] += 1
            o, l, c = bar["open"], bar["low"], bar["close"]

            ex_px, ex_r = None, None
            if np.isfinite(pos["stop_px"]):
                if o <= pos["stop_px"]:
                    ex_px, ex_r = o, "tail_stop_gap"
                elif l <= pos["stop_px"]:
                    ex_px, ex_r = pos["stop_px"], "tail_stop"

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

            last_close[sym] = c

        # 2. Compute current NAV
        inv_open = sum(
            p["qty"] * (ohlc_map[s].get(dt, {}).get("open", last_close.get(s, p["entry_px"])))
            for s, p in positions.items()
        )
        cur_nav = cash + treasury.value() + inv_open

        # 3. Regime gate & NEW ENTRIES
        if gate_type == "nifty50_b35":
            gate_ok = (dt in nifty_above_50_prev) and (breadth_prev.get(dt, 0.50) >= 0.35)
        elif gate_type == "nifty200":
            gate_ok = (dt in nifty_above_200_prev)
        else:
            gate_ok = True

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
                if not (np.isfinite(e25) and np.isfinite(e200) and e25 > e200):
                    continue

                o, h, cp = bar["open"], bar["high"], bar["c_prev"]
                trig_px = None

                if flt == "eod_vol15":
                    # Strict zero-lookahead: t-1 close broke prior 20d high with >=1.5x vol -> enter at day t open
                    hi20_p2 = bar["hi20_p2"]
                    if np.isfinite(cp) and np.isfinite(hi20_p2) and cp > hi20_p2 and bar["vol_ratio"] >= 1.5:
                        trig_px = o
                else:
                    hi20 = bar["hi20"]
                    if np.isfinite(hi20) and h > hi20:
                        if flt == "coil_090":
                            coil, hi252 = bar["vol_coil"], bar["hi252"]
                            if np.isfinite(coil) and np.isfinite(hi252) and np.isfinite(cp) and coil < 0.90 and cp >= 0.80 * hi252:
                                trig_px = max(o, hi20)
                        else:
                            trig_px = max(o, hi20)

                if trig_px is not None and trig_px > 0:
                    score = bar["prox_52w"] if rank_key == "prox_52w" else bar["strength"]
                    candidates.append((score, sym, bar["sector"], trig_px, bar["atr14"], bar["atr20"], bar["close"]))

            candidates.sort(key=lambda x: x[0], reverse=True)
            base_slot = cur_nav / slots

            for _, sym, sec, fill_px, a14, a20, close_px in candidates:
                if free_slots <= 0:
                    break
                if sec_counts.get(sec, 0) >= max_sec:
                    continue
                avail_rs = cash + treasury.value()
                if avail_rs < base_slot * 0.25:
                    break

                if sizing == "vol_n" and np.isfinite(a20) and a20 > 0:
                    raw_qty = int((risk_pct * cur_nav) // a20)
                    cap_rs = min(max_stock_wt * cur_nav, avail_rs * 0.995)
                    qty = min(raw_qty, int(cap_rs // (fill_px * (1.0 + 0.0012 + slippage))))
                else:
                    alloc = min(base_slot, max_stock_wt * cur_nav, avail_rs * 0.995)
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

                stop_px = np.nan
                if stop_pct > 0:
                    stop_px = fill_px * (1.0 - stop_pct)
                elif stop_atr > 0 and np.isfinite(a14) and a14 > 0:
                    stop_px = fill_px - stop_atr * a14

                positions[sym] = {
                    "sector": sec, "entry_date": dt_str, "entry_px": fill_px, "qty": qty,
                    "buy_cost": bc, "stop_px": stop_px, "days_held": 0,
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
    parser = argparse.ArgumentParser(description="S2 Round 3: DONCH_TIME25 Drawdown Compression & Quality Sweep.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    parser.add_argument("--min-turnover-cr", type=float, default=10.0)
    args = parser.parse_args()

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    bench_df["sma200"] = bench_df["close"].rolling(200, min_periods=200).mean()
    nifty_above_50_prev = set(bench_df.loc[(bench_df["close"] > bench_df["sma50"]).shift(1).fillna(False), "date"])
    nifty_above_200_prev = set(bench_df.loc[(bench_df["close"] > bench_df["sma200"]).shift(1).fillna(False), "date"])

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
            v, ohlc_map, all_dates, nifty_above_50_prev, nifty_above_200_prev, breadth_prev,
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

    print(f"\n=== S2 Round 3 Ablation ({time.time() - t0:.1f}s) ===")
    print("V5 Locked Reference: 74.85% CAGR | -13.16% MaxDD | 5.69 Calmar | 56.62% Holdout CAGR (-6.62% DD)\n")
    print(out_df.to_string(index=False))
    print(f"\nSaved summary -> {OUT_SUMMARY}")
    print(f"Saved best variant ({best_name}) tradebook -> {OUT_TRADES}")


if __name__ == "__main__":
    main()
