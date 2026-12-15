"""
Way of the Turtle (Curtis M. Faith) — Complete NSE Nifty 500 Backtest Suite

Implements the exact Original Turtle Trading Rules (Bonus Chapter) AND the
Chapter 10 Turtle-Style Systems, adapted cleanly for unleveraged long-only
NSE cash equity delivery with realistic Indian transaction costs:
  - 0.10% STT (buy & sell), 0.015% Stamp Duty (buy), Exchange+SEBI+18% GST,
    ₹15.93 DP charge (sell), 15 bps one-way slippage (identical to V5).
  - Optional LIQUIDCASE idle-cash sweep (~6.2% p.a.) on gated variants.
  - Strict zero-lookahead: signals evaluated at EOD t (or intraday breakout
    against prior-day shifted Donchian highs/lows), executed realistically.

Evaluates 9 variants side-by-side against V5 benchmarks (Full 2021-2026 +
Apr 2025+ OOS Holdout) and computes Curtis Faith's Chapter 12 Robust Metrics:
  - RAR% (Regressed Annual Return)
  - R-Cubed / RRRR (RAR% / length-adjusted average top-5 drawdowns)
  - R-Sharpe (RAR% / annualized monthly return volatility)

ISOLATION GUARANTEE:
  - Strictly READ-ONLY on `data/raw/`.
  - Writes ONLY to `artifacts/s2/turtle_backtest_summary.csv` and
    `artifacts/s2/turtle_best_trades.csv`.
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
OUT_SUMMARY = Path("artifacts/s2/turtle_backtest_summary.csv")
OUT_TRADES = Path("artifacts/s2/turtle_best_trades.csv")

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


def compute_wilder_n(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    """Exact Turtle N formula (Bonus Chapter p. 252):
    TR = max(H-L, |H-PDC|, |PDC-L|)
    N_0 = SMA_20(TR), N_t = (19 * N_{t-1} + TR_t) / 20
    """
    pdc = close.shift(1)
    tr = pd.concat([(high - low), (high - pdc).abs(), (pdc - low).abs()], axis=1).max(axis=1)
    arr = tr.to_numpy(dtype=float)
    n_out = np.full(len(arr), np.nan, dtype=float)
    if len(arr) < period:
        return pd.Series(n_out, index=close.index)
    # Find first valid window of length `period`
    for i in range(period - 1, len(arr)):
        win = arr[i - period + 1 : i + 1]
        if np.all(np.isfinite(win)):
            n_out[i] = float(np.mean(win))
            for j in range(i + 1, len(arr)):
                if np.isfinite(arr[j]):
                    n_out[j] = ((period - 1) * n_out[j - 1] + arr[j]) / period
                else:
                    n_out[j] = n_out[j - 1]
            break
    return pd.Series(n_out, index=close.index)


class LiquidCashSleeve:
    """Optional LIQUIDCASE treasury sweep (~6.2% p.a.) for idle cash."""
    def __init__(self, enabled: bool = False, liquid_pa: float = 0.062):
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
        if len(df) < 60:
            continue

        o = df["open"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        c = df["close"].astype(float)

        # Core Turtle Indicators (all strictly shifted where used for next-day / intraday triggers)
        df["N"] = compute_wilder_n(h, l, c, 20)
        df["N_prev"] = df["N"].shift(1)

        # Shifted Donchian channels (prior k sessions' extremes — zero lookahead)
        df["hi20"] = h.rolling(20, min_periods=20).max().shift(1)
        df["hi55"] = h.rolling(55, min_periods=55).max().shift(1)
        df["lo10"] = l.rolling(10, min_periods=10).min().shift(1)
        df["lo20"] = l.rolling(20, min_periods=20).min().shift(1)

        # Turtle Strength Formula (Bonus Ch. p. 271): (Close - Close_63d_ago) / N
        df["strength"] = ((c - c.shift(63)) / df["N"]).shift(1)

        # Chapter 10 Indicators (all shifted by 1 for T+1 open execution)
        df["ema25"] = c.ewm(span=25, adjust=False).mean().shift(1)
        df["ema100"] = c.ewm(span=100, adjust=False).mean().shift(1)
        df["ema200"] = c.ewm(span=200, adjust=False).mean().shift(1)
        df["ema350"] = c.ewm(span=350, adjust=False).mean().shift(1)
        df["sma50"] = c.rolling(50, min_periods=50).mean()
        df["sma350"] = c.rolling(350, min_periods=350).mean().shift(1)
        df["std350"] = c.rolling(350, min_periods=350).std().shift(1)
        df["c_prev"] = c.shift(1)

        # Rolling 20-day median rupee turnover (Cr), shifted by 1
        if has_vol:
            df["med_to_cr"] = ((c * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7).shift(1)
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
            s50 = float(r.sma50) if np.isfinite(r.sma50) else np.nan
            if np.isfinite(s50):
                breadth_total[dt] = breadth_total.get(dt, 0) + 1
                if float(r.close) > s50:
                    breadth_above[dt] = breadth_above.get(dt, 0) + 1

            sym_bars[dt] = {
                "symbol": sym, "sector": sec,
                "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
                "c_prev": float(r.c_prev) if np.isfinite(r.c_prev) else np.nan,
                "N_prev": float(r.N_prev) if np.isfinite(r.N_prev) else np.nan,
                "hi20": float(r.hi20) if np.isfinite(r.hi20) else np.nan,
                "hi55": float(r.hi55) if np.isfinite(r.hi55) else np.nan,
                "lo10": float(r.lo10) if np.isfinite(r.lo10) else np.nan,
                "lo20": float(r.lo20) if np.isfinite(r.lo20) else np.nan,
                "strength": float(r.strength) if np.isfinite(r.strength) else -999.0,
                "ema25": float(r.ema25) if np.isfinite(r.ema25) else np.nan,
                "ema100": float(r.ema100) if np.isfinite(r.ema100) else np.nan,
                "ema200": float(r.ema200) if np.isfinite(r.ema200) else np.nan,
                "ema350": float(r.ema350) if np.isfinite(r.ema350) else np.nan,
                "sma350": float(r.sma350) if np.isfinite(r.sma350) else np.nan,
                "std350": float(r.std350) if np.isfinite(r.std350) else np.nan,
                "med_to_cr": float(r.med_to_cr) if np.isfinite(r.med_to_cr) else 0.0,
            }
        ohlc_map[sym] = sym_bars

    all_dates = sorted(dates_set)
    # Shift breadth by 1 session so day t's gate uses t-1 EOD breadth (zero lookahead)
    raw_breadth = {
        dt: (breadth_above.get(dt, 0) / breadth_total[dt]) if breadth_total.get(dt, 0) > 0 else 0.50
        for dt in all_dates
    }
    breadth_prev = {}
    for idx, dt in enumerate(all_dates):
        breadth_prev[dt] = raw_breadth[all_dates[idx - 1]] if idx > 0 else 0.50

    return ohlc_map, all_dates, breadth_prev


def compute_robust_metrics(eq_series: pd.Series) -> tuple[float, float, float]:
    """Curtis Faith's Chapter 12 Robust Performance Measures:
      - RAR%: Regressed Annual Return (OLS on log NAV)
      - R-Cubed (RRRR): RAR% / (Avg Top-5 DD% * Avg Top-5 DD Length / 365)
      - R-Sharpe: RAR% / Annualized Monthly Return StdDev
    """
    if len(eq_series) < 30 or float(eq_series.iloc[0]) <= 0:
        return np.nan, np.nan, np.nan

    # 1. RAR% via linear regression on log(equity) vs years elapsed
    t_yrs = ((eq_series.index - eq_series.index[0]).days / 365.25).to_numpy(dtype=float)
    y_log = np.log(eq_series.to_numpy(dtype=float))
    slope = float(np.polyfit(t_yrs, y_log, 1)[0])
    rar_pct = (np.exp(slope) - 1.0) * 100.0

    # 2. Extract distinct drawdown episodes (peak -> trough -> recovery/end)
    vals = eq_series.to_numpy(dtype=float)
    dts = eq_series.index
    peak_val = vals[0]
    peak_dt = dts[0]
    in_dd = False
    cur_min_dd = 0.0
    dd_depths: list[float] = []
    dd_lengths: list[int] = []

    for i in range(1, len(vals)):
        if vals[i] >= peak_val:
            if in_dd and cur_min_dd < 0:
                dd_depths.append(abs(cur_min_dd) * 100.0)
                dd_lengths.append(max(1, (dts[i] - peak_dt).days))
            peak_val = vals[i]
            peak_dt = dts[i]
            in_dd = False
            cur_min_dd = 0.0
        else:
            in_dd = True
            cur_min_dd = min(cur_min_dd, (vals[i] / peak_val) - 1.0)
    if in_dd and cur_min_dd < 0:
        dd_depths.append(abs(cur_min_dd) * 100.0)
        dd_lengths.append(max(1, (dts[-1] - peak_dt).days))

    if dd_depths:
        top5_d = sorted(dd_depths, reverse=True)[:5]
        top5_l = sorted(dd_lengths, reverse=True)[:5]
        avg_dd = float(np.mean(top5_d))
        avg_len_yr = float(np.mean(top5_l)) / 365.25
        denom = avg_dd * max(avg_len_yr, 0.05)
        r_cubed = rar_pct / denom if denom > 0 else 0.0
    else:
        r_cubed = 0.0

    # 3. R-Sharpe = RAR% / Annualized Monthly Return StdDev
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
    # 1. Original Turtle System 1 (20d entry, 10d exit, 2N stop, Last-Trade Filter + 55d failsafe, 4-unit pyramiding)
    {
        "name": "TURTLE_S1_CLASSIC", "mode": "turtle_s1",
        "risk_pct": 0.01, "stop_n": 2.0, "max_units_sym": 4, "max_units_sec": 6, "max_units_tot": 12,
        "pyramid_step_n": 0.5, "dd_notional_cut": True, "nifty_gate": False, "liquid_sweep": False,
        "whipsaw_stop": False, "max_stock_wt": 0.25,
    },
    # 2. Original Turtle System 2 (55d entry, 20d exit, 2N stop, no last-trade filter, 4-unit pyramiding)
    {
        "name": "TURTLE_S2_CLASSIC", "mode": "turtle_s2",
        "risk_pct": 0.01, "stop_n": 2.0, "max_units_sym": 4, "max_units_sec": 6, "max_units_tot": 12,
        "pyramid_step_n": 0.5, "dd_notional_cut": True, "nifty_gate": False, "liquid_sweep": False,
        "whipsaw_stop": False, "max_stock_wt": 0.25,
    },
    # 3. Turtle System 2 with Curtis Faith's Whipsaw Stop (0.5N independent stops per unit)
    {
        "name": "TURTLE_S2_WHIPSAW", "mode": "turtle_s2",
        "risk_pct": 0.01, "stop_n": 0.5, "max_units_sym": 4, "max_units_sec": 6, "max_units_tot": 12,
        "pyramid_step_n": 0.5, "dd_notional_cut": True, "nifty_gate": False, "liquid_sweep": False,
        "whipsaw_stop": True, "max_stock_wt": 0.25,
    },
    # 4. Turtle System 1 + NSE Regime Gate (Nifty > 50 DMA & Breadth >= 35%) + LIQUIDCASE Idle-Cash Sweep
    {
        "name": "TURTLE_S1_NSE_GATED", "mode": "turtle_s1",
        "risk_pct": 0.01, "stop_n": 2.0, "max_units_sym": 4, "max_units_sec": 6, "max_units_tot": 12,
        "pyramid_step_n": 0.5, "dd_notional_cut": True, "nifty_gate": True, "liquid_sweep": True,
        "whipsaw_stop": False, "max_stock_wt": 0.25,
    },
    # 5. Chapter 10: Donchian Trend (20d entry, 10d exit, 2N stop, EMA25 > EMA350 filter, 0.5% N-sizing)
    {
        "name": "DONCHIAN_TREND_CH10", "mode": "donchian_trend",
        "risk_pct": 0.005, "stop_n": 2.0, "max_units_sym": 1, "max_units_sec": 3, "max_units_tot": 12,
        "pyramid_step_n": 99.0, "dd_notional_cut": False, "nifty_gate": False, "liquid_sweep": False,
        "whipsaw_stop": False, "max_stock_wt": 0.20,
    },
    # 6. Chapter 10: Donchian Trend with 80-Day Time Exit (EMA25 > EMA350, no stop — Faith's surprise winner)
    {
        "name": "DONCHIAN_TIME80_CH10", "mode": "donchian_time", "time_exit_days": 80,
        "risk_pct": 0.005, "stop_n": 0.0, "max_units_sym": 1, "max_units_sec": 3, "max_units_tot": 12,
        "pyramid_step_n": 99.0, "dd_notional_cut": False, "nifty_gate": False, "liquid_sweep": False,
        "whipsaw_stop": False, "max_stock_wt": 0.20,
    },
    # 7. Short-to-Mid-Term Donchian Time Exit (20-day hold, EMA25 > EMA200, 2N stop, Nifty+Breadth+LIQUIDCASE)
    {
        "name": "DONCHIAN_TIME20_SWING", "mode": "donchian_time20", "time_exit_days": 20,
        "risk_pct": 0.0075, "stop_n": 2.0, "max_units_sym": 1, "max_units_sec": 2, "max_units_tot": 10,
        "pyramid_step_n": 99.0, "dd_notional_cut": False, "nifty_gate": True, "liquid_sweep": True,
        "whipsaw_stop": False, "max_stock_wt": 0.20,
    },
    # 8. Chapter 10: ATR Channel Breakout (Close > SMA350 + 7*ATR entry, Close < SMA350 exit)
    {
        "name": "ATR_CBO_CH10", "mode": "atr_cbo",
        "risk_pct": 0.005, "stop_n": 0.0, "max_units_sym": 1, "max_units_sec": 3, "max_units_tot": 12,
        "pyramid_step_n": 99.0, "dd_notional_cut": False, "nifty_gate": False, "liquid_sweep": False,
        "whipsaw_stop": False, "max_stock_wt": 0.20,
    },
    # 9. Chapter 10: Bollinger Breakout (Close > SMA350 + 2.5*StdDev entry, Close < SMA350 exit)
    {
        "name": "BOLLINGER_CBO_CH10", "mode": "bollinger_cbo",
        "risk_pct": 0.005, "stop_n": 0.0, "max_units_sym": 1, "max_units_sec": 3, "max_units_tot": 12,
        "pyramid_step_n": 99.0, "dd_notional_cut": False, "nifty_gate": False, "liquid_sweep": False,
        "whipsaw_stop": False, "max_stock_wt": 0.20,
    },
]


def run_turtle_variant(
    cfg: dict,
    ohlc_map: dict[str, dict[pd.Timestamp, dict]],
    all_dates: list[pd.Timestamp],
    nifty_above_50_prev: set[pd.Timestamp],
    breadth_prev: dict[pd.Timestamp, float],
    initial_capital: float = 500_000.0,
    min_turnover_cr: float = 10.0,
    slippage: float = 0.0015,
    dp_charge: float = 15.93,
) -> tuple[dict, pd.DataFrame]:
    mode = cfg["mode"]
    risk_pct = float(cfg["risk_pct"])
    stop_n = float(cfg["stop_n"])
    max_u_sym = int(cfg["max_units_sym"])
    max_u_sec = int(cfg["max_units_sec"])
    max_u_tot = int(cfg["max_units_tot"])
    pyr_step = float(cfg["pyramid_step_n"])
    use_dd_cut = bool(cfg["dd_notional_cut"])
    use_nifty_gate = bool(cfg["nifty_gate"])
    whipsaw = bool(cfg["whipsaw_stop"])
    max_stock_wt = float(cfg["max_stock_wt"])
    time_exit_days = int(cfg.get("time_exit_days", 0))

    cash = initial_capital
    treasury = LiquidCashSleeve(enabled=bool(cfg["liquid_sweep"]))
    peak_nav = initial_capital

    # Open positions keyed by symbol -> list of unit dicts
    # Each unit: {entry_date, entry_px, qty, buy_cost, stop_px, n_entry, days_held}
    positions: dict[str, list[dict]] = {}
    pos_sector: dict[str, str] = {}
    last_close: dict[str, float] = {}

    # For System 1 Last-Trade Filter: track theoretical/actual last S1 breakout per symbol
    # True = last S1 breakout was a winner (so skip next 20d breakout unless 55d failsafe)
    s1_last_winner: dict[str, bool] = {}
    s1_shadow: dict[str, dict] = {}  # Tracks skipped S1 breakouts to know if they won/lost

    closed_trades: list[dict] = []
    eq_rows: list[dict] = []

    def total_units() -> int:
        return sum(len(u) for u in positions.values())

    def sector_units(sec: str) -> int:
        return sum(len(u) for s, u in positions.items() if pos_sector.get(s) == sec)

    def notional_equity(cur_nav: float) -> float:
        """Exact Turtle DD adjustment: every 10% drop below peak cuts sizing equity by 20%."""
        if not use_dd_cut or peak_nav <= 0:
            return cur_nav
        dd_pct = max(0.0, (peak_nav - cur_nav) / peak_nav)
        steps = int(dd_pct // 0.10)
        return cur_nav * (0.80 ** steps)

    symbols = sorted(ohlc_map.keys())

    for dt_idx, dt in enumerate(all_dates):
        dt_str = str(dt.date())
        if dt_idx > 0:
            treasury.step()

        # 1. Update last_close and check EXITS (Stops, Donchian Low, Channel Mid, Time Exit)
        for sym in list(positions.keys()):
            bar = ohlc_map[sym].get(dt)
            if bar is None:
                continue
            o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
            units = positions[sym]

            # Increment days held for existing units
            for u in units:
                u["days_held"] += 1

            # Check channel/time exit triggers first (exit all units together)
            full_exit_px, full_reason = None, None
            if mode in ("turtle_s1", "donchian_trend"):
                lo_exit = bar["lo10"]
                if np.isfinite(lo_exit):
                    if o <= lo_exit:
                        full_exit_px, full_reason = o, "donch10_gap"
                    elif l <= lo_exit:
                        full_exit_px, full_reason = lo_exit, "donch10_exit"
            elif mode == "turtle_s2":
                lo_exit = bar["lo20"]
                if np.isfinite(lo_exit):
                    if o <= lo_exit:
                        full_exit_px, full_reason = o, "donch20_gap"
                    elif l <= lo_exit:
                        full_exit_px, full_reason = lo_exit, "donch20_exit"
            elif mode in ("atr_cbo", "bollinger_cbo"):
                if np.isfinite(bar["c_prev"]) and np.isfinite(bar["sma350"]) and bar["c_prev"] < bar["sma350"]:
                    full_exit_px, full_reason = o, "sma350_cross_exit"
            elif mode in ("donchian_time", "donchian_time20"):
                if time_exit_days > 0 and units[0]["days_held"] >= time_exit_days:
                    full_exit_px, full_reason = c, f"time_{time_exit_days}d_exit"

            # Check hard stops (if enabled)
            surviving_units = []
            stopped_any = False
            for u in units:
                u_exit_px, u_reason = None, None
                if stop_n > 0 and np.isfinite(u["stop_px"]):
                    if o <= u["stop_px"]:
                        u_exit_px, u_reason = o, "stop_gap"
                    elif l <= u["stop_px"]:
                        u_exit_px, u_reason = u["stop_px"], "stop_2N" if not whipsaw else "stop_whipsaw"

                # Conservative priority: if both stop and channel exit hit on same bar, take the worse (lower) price
                if u_exit_px is not None and full_exit_px is not None:
                    if u_exit_px <= full_exit_px:
                        ex_px, ex_r = u_exit_px, u_reason
                    else:
                        ex_px, ex_r = full_exit_px, full_reason
                elif u_exit_px is not None:
                    ex_px, ex_r = u_exit_px, u_reason
                elif full_exit_px is not None:
                    ex_px, ex_r = full_exit_px, full_reason
                else:
                    ex_px, ex_r = None, None

                if ex_px is not None:
                    sn = u["qty"] * ex_px
                    sc = calc_eq_sell_cost(sn, slippage, dp_charge)
                    cash += max(0.0, sn - sc)
                    cb = u["qty"] * u["entry_px"] + u["buy_cost"]
                    net_pnl = (sn - sc) - cb
                    closed_trades.append({
                        "variant": cfg["name"], "symbol": sym, "sector": pos_sector.get(sym, "Unknown"),
                        "entry_date": u["entry_date"], "exit_date": dt_str, "days_held": u["days_held"],
                        "entry_px": round(u["entry_px"], 2), "exit_px": round(ex_px, 2), "qty": u["qty"],
                        "exit_reason": ex_r, "net_pnl": round(net_pnl, 2),
                        "net_ret_pct": round((net_pnl / cb) * 100.0, 2) if cb > 0 else 0.0,
                    })
                    if mode == "turtle_s1":
                        s1_last_winner[sym] = (net_pnl > 0.0)
                    stopped_any = True
                else:
                    surviving_units.append(u)

            if surviving_units:
                positions[sym] = surviving_units
            else:
                positions.pop(sym, None)
                pos_sector.pop(sym, None)

            # Update S1 shadow tracker (if any)
            last_close[sym] = c

        # Update shadow trades for System 1 Last-Trade Filter
        if mode == "turtle_s1":
            for sym in list(s1_shadow.keys()):
                bar = ohlc_map[sym].get(dt)
                if bar is None:
                    continue
                sh = s1_shadow[sym]
                if bar["low"] <= sh["stop_px"]:
                    s1_last_winner[sym] = False
                    s1_shadow.pop(sym, None)
                elif np.isfinite(bar["lo10"]) and bar["low"] <= bar["lo10"]:
                    s1_last_winner[sym] = (bar["lo10"] > sh["entry_px"])
                    s1_shadow.pop(sym, None)

        # Compute current NAV (mark-to-open/last_close for sizing)
        inv_val = sum(
            sum(u["qty"] for u in units) * (ohlc_map[s].get(dt, {}).get("open", last_close.get(s, units[0]["entry_px"])))
            for s, units in positions.items()
        )
        cur_nav = cash + treasury.value() + inv_val
        peak_nav = max(peak_nav, cur_nav)
        size_eq = notional_equity(cur_nav)

        # 2. PYRAMIDING existing Turtle positions (add 1 unit every +0.5N up to max_u_sym)
        if max_u_sym > 1:
            for sym in list(positions.keys()):
                units = positions[sym]
                if len(units) >= max_u_sym or total_units() >= max_u_tot:
                    continue
                sec = pos_sector.get(sym, "Unknown")
                if sector_units(sec) >= max_u_sec:
                    continue
                bar = ohlc_map[sym].get(dt)
                if bar is None or not np.isfinite(bar["N_prev"]) or bar["N_prev"] <= 0:
                    continue
                o, h = bar["open"], bar["high"]
                n_val = bar["N_prev"]

                while len(units) < max_u_sym and total_units() < max_u_tot and sector_units(sec) < max_u_sec:
                    last_u = units[-1]
                    add_trigger = last_u["entry_px"] + pyr_step * n_val
                    if h < add_trigger:
                        break
                    fill_px = max(o, add_trigger)
                    # Volatility-adjusted unit sizing
                    raw_qty = int((risk_pct * size_eq) // n_val)
                    # Cap single-stock total weight at max_stock_wt of NAV
                    cur_sym_val = sum(u["qty"] for u in units) * fill_px
                    room_rs = max(0.0, max_stock_wt * cur_nav - cur_sym_val)
                    avail_rs = cash + treasury.value()
                    max_aff_qty = int(min(room_rs, avail_rs * 0.995) // (fill_px * (1.0 + 0.0012 + slippage)))
                    qty = min(raw_qty, max_aff_qty)
                    if qty <= 0:
                        break
                    notional = qty * fill_px
                    bc = calc_eq_buy_cost(notional, slippage)
                    req = notional + bc
                    if req > cash:
                        cash += treasury.raise_cash(req - cash)
                    if req > cash:
                        break
                    cash -= req

                    new_stop = (fill_px - stop_n * n_val) if stop_n > 0 else np.nan
                    if not whipsaw and stop_n > 0:
                        # Classic Turtle rule: raise all earlier units' stops to 2N below latest added unit
                        for u in units:
                            u["stop_px"] = max(u["stop_px"], new_stop)
                    units.append({
                        "entry_date": dt_str, "entry_px": fill_px, "qty": qty, "buy_cost": bc,
                        "stop_px": new_stop, "n_entry": n_val, "days_held": 0,
                    })

        # 3. NEW ENTRIES (ranked by Turtle Strength = (Close - Close_63d) / N, Bonus Ch. p. 271)
        gate_ok = True
        if use_nifty_gate:
            gate_ok = (dt in nifty_above_50_prev) and (breadth_prev.get(dt, 0.50) >= 0.35)

        if gate_ok and total_units() < max_u_tot:
            candidates = []
            for sym in symbols:
                if sym in positions:
                    continue
                bar = ohlc_map[sym].get(dt)
                if bar is None:
                    continue
                if bar["med_to_cr"] < min_turnover_cr:
                    continue
                n_val = bar["N_prev"]
                if not np.isfinite(n_val) or n_val <= 0:
                    continue

                o, h = bar["open"], bar["high"]
                trig_px = None

                if mode == "turtle_s1":
                    hi20, hi55 = bar["hi20"], bar["hi55"]
                    last_won = s1_last_winner.get(sym, False)
                    if not last_won and np.isfinite(hi20) and h > hi20:
                        trig_px = max(o, hi20)
                    elif last_won:
                        # Record shadow breakout if 20d hit (to update last_winner), and check 55d failsafe
                        if np.isfinite(hi20) and h > hi20 and sym not in s1_shadow:
                            sh_px = max(o, hi20)
                            s1_shadow[sym] = {"entry_px": sh_px, "stop_px": sh_px - 2.0 * n_val}
                        if np.isfinite(hi55) and h > hi55:
                            trig_px = max(o, hi55)
                            s1_shadow.pop(sym, None)

                elif mode == "turtle_s2":
                    hi55 = bar["hi55"]
                    if np.isfinite(hi55) and h > hi55:
                        trig_px = max(o, hi55)

                elif mode in ("donchian_trend", "donchian_time"):
                    hi20, e25, e350 = bar["hi20"], bar["ema25"], bar["ema350"]
                    if np.isfinite(hi20) and np.isfinite(e25) and np.isfinite(e350) and e25 > e350 and h > hi20:
                        trig_px = max(o, hi20)

                elif mode == "donchian_time20":
                    hi20, e25, e200 = bar["hi20"], bar["ema25"], bar["ema200"]
                    if np.isfinite(hi20) and np.isfinite(e25) and np.isfinite(e200) and e25 > e200 and h > hi20:
                        trig_px = max(o, hi20)

                elif mode == "atr_cbo":
                    cp, s350 = bar["c_prev"], bar["sma350"]
                    if np.isfinite(cp) and np.isfinite(s350) and cp > (s350 + 7.0 * n_val):
                        trig_px = o

                elif mode == "bollinger_cbo":
                    cp, s350, sd350 = bar["c_prev"], bar["sma350"], bar["std350"]
                    if np.isfinite(cp) and np.isfinite(s350) and np.isfinite(sd350) and cp > (s350 + 2.5 * sd350):
                        trig_px = o

                if trig_px is not None and trig_px > 0:
                    candidates.append((bar["strength"], sym, bar["sector"], trig_px, n_val, bar["close"]))

            # Buy Strength first (Turtle rule, p. 271)
            candidates.sort(key=lambda x: x[0], reverse=True)

            for _, sym, sec, fill_px, n_val, close_px in candidates:
                if total_units() >= max_u_tot:
                    break
                if sector_units(sec) >= max_u_sec:
                    continue
                raw_qty = int((risk_pct * size_eq) // n_val)
                avail_rs = cash + treasury.value()
                cap_rs = min(max_stock_wt * cur_nav, avail_rs * 0.995)
                max_aff_qty = int(cap_rs // (fill_px * (1.0 + 0.0012 + slippage)))
                qty = min(raw_qty, max_aff_qty)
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

                stop_px = (fill_px - stop_n * n_val) if stop_n > 0 else np.nan
                positions[sym] = [{
                    "entry_date": dt_str, "entry_px": fill_px, "qty": qty, "buy_cost": bc,
                    "stop_px": stop_px, "n_entry": n_val, "days_held": 0,
                }]
                pos_sector[sym] = sec
                last_close[sym] = close_px

        # 4. EOD Mark-to-Market & Optional LIQUIDCASE Sweep
        eod_inv = 0.0
        for sym, units in positions.items():
            bar = ohlc_map[sym].get(dt)
            px = bar["close"] if bar is not None else last_close.get(sym, units[0]["entry_px"])
            last_close[sym] = px
            eod_inv += sum(u["qty"] for u in units) * px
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

    tr_df = pd.DataFrame(closed_trades)
    if not tr_df.empty:
        n_trades = int(len(tr_df))
        win_pct = round(float((tr_df["net_pnl"] > 0).mean() * 100.0), 1)
        gross_w = float(tr_df.loc[tr_df["net_pnl"] > 0, "net_pnl"].sum())
        gross_l = abs(float(tr_df.loc[tr_df["net_pnl"] <= 0, "net_pnl"].sum()))
        pf = round(gross_w / gross_l, 2) if gross_l > 0 else 0.0
        avg_hold = round(float(tr_df["days_held"].mean()), 1)
    else:
        n_trades, win_pct, pf, avg_hold = 0, 0.0, 0.0, 0.0

    summary = {
        "variant": cfg["name"],
        "final_L": round(final_nav / 1e5, 2),
        "cagr": round(cagr, 2),
        "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "rar_pct": rar_pct,
        "r_cubed": r_cubed,
        "r_sharpe": r_sharpe,
        "ho_cagr": ho_cagr,
        "ho_dd": ho_dd,
        "ho_calmar": ho_calmar,
        "trades": n_trades,
        "win_pct": win_pct,
        "pf": pf,
        "avg_hold_d": avg_hold,
    }
    return summary, tr_df


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Way of the Turtle — NSE Nifty 500 Backtest Suite.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--initial-capital", type=float, default=500_000.0)
    parser.add_argument("--min-turnover-cr", type=float, default=10.0)
    args = parser.parse_args()

    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    # Shift Nifty > 50 DMA by 1 day so day t uses t-1 close (zero lookahead)
    bench_df["above_50_prev"] = (bench_df["close"] > bench_df["sma50"]).shift(1).fillna(False)
    nifty_above_50_prev = set(bench_df.loc[bench_df["above_50_prev"], "date"])

    print(f"Loading Nifty 500 OHLCV from {RAW_STOCKS_DIR} (start={args.start_date})...", flush=True)
    ohlc_map, all_dates, breadth_prev = load_market_data(args.start_date, args.min_turnover_cr)
    print(f"Loaded {len(ohlc_map)} stocks across {len(all_dates)} sessions.", flush=True)

    rows = []
    best_calmar = -999.0
    best_trades = pd.DataFrame()
    best_name = ""

    for v in VARIANTS:
        print(f"  Running {v['name']}...", flush=True)
        res, tr_df = run_turtle_variant(
            v, ohlc_map, all_dates, nifty_above_50_prev, breadth_prev,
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

    print(f"\n=== Way of the Turtle — NSE Nifty 500 Backtest ({time.time() - t0:.1f}s) ===")
    print("V5 Locked Reference: 74.85% CAGR | -13.16% MaxDD | 5.69 Calmar | 56.62% Holdout CAGR (-6.62% DD)\n")
    print(out_df.to_string(index=False))
    print(f"\nSaved summary -> {OUT_SUMMARY}")
    print(f"Saved best variant ({best_name}) tradebook -> {OUT_TRADES}")


if __name__ == "__main__":
    main()
