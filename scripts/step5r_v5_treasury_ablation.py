"""
Step 5R-5 — Full-Fledged Native V5 vs V4 + 3-Tier Treasury (Idle Cash) System & Interactive Chart Dashboard

Compares:
  1. V4 Baseline (22d / +20% / -8%, `data/signals/daily_signals.parquet`)
  2. Native V5   (30d / +25% / -8% + DD7 Brake + Breadth>=35%, `data/signals_v5/daily_signals_v5.parquet`)
  3. Native V5 (Relaxed 30d MAE -10.5% / -9.2% check, since 30d MAE is naturally deeper than 22d)

Across 4 Idle Cash / Treasury Deployment Tiers (Sleeve C):
  - T0_Cash0pct        : 0% idle cash (raw equity-only baseline)
  - T1_LiquidOnly      : Excess idle cash > 1-slot buffer parked in LIQUIDCASE (~6.2% p.a., 0% STT, ₹50k deadband)
  - T2_Liquid_Gold     : Up to 45% of excess cash in GOLDBEES when GOLDBEES > 50 DMA; rest in LIQUIDCASE
  - T3_Liquid_GoldGilt : Up to 50% of excess cash split across GOLDBEES + LTGILTBEES (each > 50 DMA); >=50% in LIQUIDCASE

Execution Realism (Zerodha India):
  - Equity trades: 0.10% STT, stamp, exch/SEBI, GST, 0.15% one-way slippage, ₹15.93 DP on sell
  - Treasury ETFs (LIQUIDCASE / GOLDBEES / LTGILTBEES): 0% STT, exch/SEBI/GST, 0.05% slippage, ₹15.93 DP on sell
  - Priority Liquidation Order when equity buys need cash: Broker Cash -> LIQUIDCASE -> LTGILTBEES -> GOLDBEES
  - Sweep Deadband: ₹50,000 minimum transfer to prevent micro-churn

Outputs (Strictly Isolated — Live & Shadow V4 Untouched):
  - `data/raw/treasury/GOLDBEES.parquet` & `LTGILTBEES.parquet` (cached via yfinance)
  - `artifacts/v5/step5r_v5_treasury_comparison.csv`
  - `docs/v5_comparison.html` (interactive Chart.js comparison & drawdown dashboard)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

V4_SIGNALS = Path("data/signals/daily_signals.parquet")
V5_SIGNALS = Path("data/signals_v5/daily_signals_v5.parquet")
V5_CONFIG = Path("artifacts/v5/step3_config_v5.json")
RAW_STOCKS_DIR = Path("data/raw/stocks")
BENCHMARK_PARQUET = Path("data/raw/nifty_benchmark.parquet")
TREASURY_DIR = Path("data/raw/treasury")

OUT_CSV = Path("artifacts/v5/step5r_v5_treasury_comparison.csv")
OUT_HTML = Path("docs/v5_comparison.html")

SLEEVE_ML = "ML"
SLEEVE_MOM = "Mom V4"
HOLDOUT_START = "2025-04-27"


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize().astype("datetime64[ns]")
    return df


def calc_eq_buy_cost(notional: float, slippage: float = 0.0015) -> float:
    stt = 0.0010 * notional
    stamp = 0.00015 * notional
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return stt + stamp + exch_sebi + gst + (slippage * notional)


def calc_eq_sell_cost(notional: float, slippage: float = 0.0015, dp_charge: float = 15.93) -> float:
    stt = 0.0010 * notional
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return stt + exch_sebi + gst + (slippage * notional) + dp_charge


def calc_etf_buy_cost(notional: float, slippage: float = 0.0005) -> float:
    # Debt/Gold/Liquid ETFs have 0% STT on NSE delivery
    stamp = 0.00015 * notional
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return stamp + exch_sebi + gst + (slippage * notional)


def calc_etf_sell_cost(notional: float, slippage: float = 0.0005, dp_charge: float = 15.93) -> float:
    exch_sebi = 0.000035 * notional
    gst = 0.18 * exch_sebi
    return exch_sebi + gst + (slippage * notional) + dp_charge


def fetch_or_load_treasury_etf(
    ticker_ns: str, cache_name: str, all_dates: list[pd.Timestamp], fallback_pa: float
) -> dict[pd.Timestamp, tuple[float, float, float]]:
    """
    Returns map[dt] = (open_px, close_px, sma50_close) for a Treasury ETF.
    Tries cached parquet -> yfinance download -> synthetic fallback curve if offline.
    """
    TREASURY_DIR.mkdir(parents=True, exist_ok=True)
    p = TREASURY_DIR / f"{cache_name}.parquet"
    df = pd.DataFrame()

    if p.exists():
        try:
            df = normalize_dates(pd.read_parquet(p))
        except Exception:
            df = pd.DataFrame()

    need_fetch = df.empty or (df["date"].max() < max(all_dates) - pd.Timedelta(days=5))
    if need_fetch:
        try:
            import yfinance as yf

            start_s = (min(all_dates) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
            raw = yf.download(ticker_ns, start=start_s, auto_adjust=True, progress=False)
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = [c[0] for c in raw.columns]
                raw = raw.reset_index()
                cols_lower = {c.lower(): c for c in raw.columns}
                dcol = cols_lower.get("date", raw.columns[0])
                fetched = pd.DataFrame(
                    {
                        "date": pd.to_datetime(raw[dcol]).dt.tz_localize(None).dt.normalize(),
                        "open": pd.to_numeric(raw[cols_lower["open"]], errors="coerce"),
                        "close": pd.to_numeric(raw[cols_lower["close"]], errors="coerce"),
                    }
                ).dropna()
                if not fetched.empty:
                    df = fetched.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
                    df.to_parquet(p, index=False)
        except Exception as e:
            print(f"  [Treasury] Could not fetch {ticker_ns} ({e}); using cached/fallback.", flush=True)

    if df.empty:
        dates_idx = pd.Index(sorted(all_dates))
        r_d = (1.0 + fallback_pa) ** (1.0 / 252.0) - 1.0
        px = 100.0 * ((1.0 + r_d) ** np.arange(len(dates_idx)))
        return {dt: (float(px[i]), float(px[i]), float(px[i] * 0.99)) for i, dt in enumerate(dates_idx)}

    df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    df["sma50"] = df["close"].rolling(50, min_periods=30).mean()
    full_idx = pd.Index(sorted(set(df["date"]) | set(all_dates)))
    aligned = df.set_index("date").reindex(full_idx).ffill().bfill()
    return {
        dt: (
            float(aligned.loc[dt, "open"]),
            float(aligned.loc[dt, "close"]),
            float(aligned.loc[dt, "sma50"]) if np.isfinite(aligned.loc[dt, "sma50"]) else np.nan,
        )
        for dt in all_dates
    }


def load_market_data(symbols: list[str], sector_map: dict[str, str], dates_needed: set[pd.Timestamp]):
    ohlc_map: dict[str, dict[pd.Timestamp, dict]] = {}
    mom_chunks: list[pd.DataFrame] = []
    breadth_above: dict[pd.Timestamp, int] = {}
    breadth_total: dict[pd.Timestamp, int] = {}
    min_dt = min(dates_needed)

    for sym in symbols:
        p = RAW_STOCKS_DIR / f"{sym}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        cols_lower = {c.lower(): c for c in df.columns}
        req = ["date", "open", "high", "low", "close"]
        if any(k not in cols_lower for k in req):
            continue

        rename_map = {cols_lower[k]: k for k in req}
        has_vol = "volume" in cols_lower
        if has_vol:
            rename_map[cols_lower["volume"]] = "volume"

        df = df[list(rename_map.keys())].rename(columns=rename_map)
        df = normalize_dates(df).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        if df.empty:
            continue

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        df["sma50"] = close.rolling(50, min_periods=50).mean()
        df["sma200"] = close.rolling(200, min_periods=200).mean()
        df["low25"] = low.rolling(25, min_periods=25).min().shift(1)
        df["low50"] = low.rolling(50, min_periods=50).min().shift(1)
        high252 = high.rolling(252, min_periods=200).max()
        sessions = np.arange(1, len(df) + 1)

        ret_3m = close.pct_change(63)
        ret_6m = close.pct_change(126)
        vol_6m = close.pct_change().rolling(126, min_periods=100).std() * np.sqrt(252.0)
        df["mom_score"] = (0.5 * ret_6m + 0.5 * ret_3m) / (vol_6m + 0.05)

        if has_vol:
            df["med_to_20_cr"] = (close * df["volume"].astype(float)).rolling(20, min_periods=10).median() / 1e7
        else:
            df["med_to_20_cr"] = np.nan

        df["is_leader"] = (
            (sessions >= 250)
            & (close > df["sma50"])
            & (close > df["sma200"])
            & (close >= 0.80 * high252)
            & (ret_6m > 0.0)
        ).fillna(False)

        sub = df.loc[df["date"] >= min_dt]
        if sub.empty:
            continue

        sym_bars = {}
        for row in sub.itertuples(index=False):
            if not (np.isfinite(row.open) and row.open > 0 and np.isfinite(row.close) and row.close > 0):
                continue
            s50 = float(row.sma50) if np.isfinite(row.sma50) else np.nan
            sym_bars[row.date] = {
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "sma50": s50,
                "mom_score": float(row.mom_score) if np.isfinite(row.mom_score) else np.nan,
                "low25": float(row.low25) if np.isfinite(row.low25) else np.nan,
                "low50": float(row.low50) if np.isfinite(row.low50) else np.nan,
            }
            if row.date in dates_needed and np.isfinite(s50):
                breadth_total[row.date] = breadth_total.get(row.date, 0) + 1
                if float(row.close) > s50:
                    breadth_above[row.date] = breadth_above.get(row.date, 0) + 1
        ohlc_map[sym] = sym_bars

        lead_sub = sub.loc[
            sub["date"].isin(dates_needed) & sub["is_leader"] & np.isfinite(sub["mom_score"]),
            ["date", "close", "sma50", "mom_score", "med_to_20_cr"],
        ].copy()
        if not lead_sub.empty:
            lead_sub["symbol"] = sym
            lead_sub["sector"] = sector_map.get(sym, "Unknown")
            mom_chunks.append(lead_sub)

    mom_by_date = (
        {dt: grp.sort_values("mom_score", ascending=False) for dt, grp in pd.concat(mom_chunks, ignore_index=True).groupby("date")}
        if mom_chunks
        else {}
    )
    breadth_map = {
        dt: (breadth_above.get(dt, 0) / breadth_total[dt]) if breadth_total.get(dt, 0) > 0 else 0.50
        for dt in dates_needed
    }
    return ohlc_map, mom_by_date, breadth_map


class TreasurySleeve:
    """
    Sleeve C — Idle Cash / Treasury Deployment Engine.
    Manages LIQUIDCASE (6.2% p.a. growth NAV), GOLDBEES, and LTGILTBEES
    with Zerodha ETF costs, ₹50k sweep deadband, and priority liquidation.
    """

    def __init__(
        self,
        tier: str,
        gold_map: dict[pd.Timestamp, tuple[float, float, float]],
        gilt_map: dict[pd.Timestamp, tuple[float, float, float]],
        liquid_pa: float = 0.062,
        deadband_rs: float = 50_000.0,
    ):
        self.tier = tier
        self.gold_map = gold_map
        self.gilt_map = gilt_map
        self.liquid_daily_r = (1.0 + liquid_pa) ** (1.0 / 252.0) - 1.0
        self.deadband_rs = deadband_rs

        self.liq_nav = 100.0
        self.holdings = {
            SLEEVE_ML: {"liq": 0.0, "gold": 0, "gilt": 0},
            SLEEVE_MOM: {"liq": 0.0, "gold": 0, "gilt": 0},
        }
        self.total_etf_costs = 0.0
        self.rebal_ops = 0

    def step_liquid_nav(self) -> None:
        self.liq_nav *= (1.0 + self.liquid_daily_r)

    def value_at(self, slv: str, dt: pd.Timestamp, use_open: bool = False) -> float:
        if self.tier == "T0_Cash0pct":
            return 0.0
        h = self.holdings[slv]
        idx = 0 if use_open else 1
        g_px = self.gold_map[dt][idx] if dt in self.gold_map else 0.0
        gi_px = self.gilt_map[dt][idx] if dt in self.gilt_map else 0.0
        return (h["liq"] * self.liq_nav) + (h["gold"] * g_px) + (h["gilt"] * gi_px)

    def breakdown_at(self, dt: pd.Timestamp) -> tuple[float, float, float]:
        if self.tier == "T0_Cash0pct":
            return 0.0, 0.0, 0.0
        g_px = self.gold_map[dt][1] if dt in self.gold_map else 0.0
        gi_px = self.gilt_map[dt][1] if dt in self.gilt_map else 0.0
        liq_v = sum(self.holdings[s]["liq"] for s in (SLEEVE_ML, SLEEVE_MOM)) * self.liq_nav
        gold_v = sum(self.holdings[s]["gold"] for s in (SLEEVE_ML, SLEEVE_MOM)) * g_px
        gilt_v = sum(self.holdings[s]["gilt"] for s in (SLEEVE_ML, SLEEVE_MOM)) * gi_px
        return liq_v, gold_v, gilt_v

    def raise_cash_at_open(self, slv: str, cash_needed: float, dt: pd.Timestamp) -> float:
        """Liquidates Treasury ETFs in priority order: LIQUIDCASE -> LTGILTBEES -> GOLDBEES."""
        if self.tier == "T0_Cash0pct" or cash_needed <= 0.0:
            return 0.0
        raised = 0.0
        h = self.holdings[slv]

        # 1) LIQUIDCASE first
        if h["liq"] > 0 and raised < cash_needed:
            rem = cash_needed - raised
            gross_avail = h["liq"] * self.liq_nav
            sell_gross = min(gross_avail, rem * 1.003 + 20.0)
            units = min(h["liq"], sell_gross / self.liq_nav)
            if units > 0:
                notional = units * self.liq_nav
                cost = calc_etf_sell_cost(notional, slippage=0.0002)
                h["liq"] -= units
                self.total_etf_costs += cost
                self.rebal_ops += 1
                raised += max(0.0, notional - cost)

        # 2) LTGILTBEES second
        if h["gilt"] > 0 and raised < cash_needed and dt in self.gilt_map:
            rem = cash_needed - raised
            px = self.gilt_map[dt][0]
            if px > 0:
                qty = min(h["gilt"], int(np.ceil((rem * 1.003 + 20.0) / px)))
                if qty > 0:
                    notional = qty * px
                    cost = calc_etf_sell_cost(notional, slippage=0.0005)
                    h["gilt"] -= qty
                    self.total_etf_costs += cost
                    self.rebal_ops += 1
                    raised += max(0.0, notional - cost)

        # 3) GOLDBEES last (preserve trending hedge)
        if h["gold"] > 0 and raised < cash_needed and dt in self.gold_map:
            rem = cash_needed - raised
            px = self.gold_map[dt][0]
            if px > 0:
                qty = min(h["gold"], int(np.ceil((rem * 1.003 + 20.0) / px)))
                if qty > 0:
                    notional = qty * px
                    cost = calc_etf_sell_cost(notional, slippage=0.0005)
                    h["gold"] -= qty
                    self.total_etf_costs += cost
                    self.rebal_ops += 1
                    raised += max(0.0, notional - cost)

        return raised

    def sweep_at_open(
        self,
        slv: str,
        cash: dict[str, float],
        sleeve_nav: float,
        max_slots: int,
        dt: pd.Timestamp,
        prev_dt: pd.Timestamp | None,
    ) -> None:
        if self.tier == "T0_Cash0pct" or prev_dt is None:
            return

        h = self.holdings[slv]
        buffer_rs = min(
            sleeve_nav / max(max_slots, 1),
            max(50_000.0, 0.10 * (cash[slv] + self.value_at(slv, dt, use_open=True))),
        )

        # Prior-close 50-DMA trend signals (zero look-ahead)
        gold_bull = False
        if prev_dt in self.gold_map and np.isfinite(self.gold_map[prev_dt][2]):
            gold_bull = self.gold_map[prev_dt][1] > self.gold_map[prev_dt][2]
        gilt_bull = False
        if prev_dt in self.gilt_map and np.isfinite(self.gilt_map[prev_dt][2]):
            gilt_bull = self.gilt_map[prev_dt][1] > self.gilt_map[prev_dt][2]

        # Exit Gold or Gilt if 50-DMA trend broke
        if h["gold"] > 0 and not gold_bull and dt in self.gold_map:
            px = self.gold_map[dt][0]
            notional = h["gold"] * px
            cost = calc_etf_sell_cost(notional, slippage=0.0005)
            cash[slv] += max(0.0, notional - cost)
            h["gold"] = 0
            self.total_etf_costs += cost
            self.rebal_ops += 1

        if h["gilt"] > 0 and not gilt_bull and dt in self.gilt_map:
            px = self.gilt_map[dt][0]
            notional = h["gilt"] * px
            cost = calc_etf_sell_cost(notional, slippage=0.0005)
            cash[slv] += max(0.0, notional - cost)
            h["gilt"] = 0
            self.total_etf_costs += cost
            self.rebal_ops += 1

        cur_treasury = self.value_at(slv, dt, use_open=True)
        deployable = max(0.0, (cash[slv] + cur_treasury) - buffer_rs)
        if deployable < self.deadband_rs:
            return

        w_gold, w_gilt = 0.0, 0.0
        if self.tier == "T2_Liquid_Gold" and gold_bull:
            w_gold = 0.45
        elif self.tier == "T3_Liquid_GoldGilt":
            if gold_bull and gilt_bull:
                w_gold, w_gilt = 0.25, 0.25
            elif gold_bull:
                w_gold = 0.40
            elif gilt_bull:
                w_gilt = 0.35
        w_liq = 1.0 - w_gold - w_gilt

        g_px = self.gold_map[dt][0] if dt in self.gold_map else 0.0
        gi_px = self.gilt_map[dt][0] if dt in self.gilt_map else 0.0
        tgt_gold_v = deployable * w_gold
        tgt_gilt_v = deployable * w_gilt

        if w_gold > 0 and g_px > 0 and (tgt_gold_v - h["gold"] * g_px) >= self.deadband_rs:
            need_g = tgt_gold_v - h["gold"] * g_px
            avail_c = max(0.0, cash[slv] - buffer_rs)
            if avail_c < need_g:
                cash[slv] += self.raise_cash_at_open(slv, need_g - avail_c, dt)
                avail_c = max(0.0, cash[slv] - buffer_rs)
            qty = int(min(need_g, avail_c) // (g_px * 1.001))
            if qty > 0:
                notional = qty * g_px
                cost = calc_etf_buy_cost(notional, slippage=0.0005)
                if notional + cost <= cash[slv]:
                    cash[slv] -= (notional + cost)
                    h["gold"] += qty
                    self.total_etf_costs += cost
                    self.rebal_ops += 1

        if w_gilt > 0 and gi_px > 0 and (tgt_gilt_v - h["gilt"] * gi_px) >= self.deadband_rs:
            need_gi = tgt_gilt_v - h["gilt"] * gi_px
            avail_c = max(0.0, cash[slv] - buffer_rs)
            if avail_c < need_gi:
                cash[slv] += self.raise_cash_at_open(slv, need_gi - avail_c, dt)
                avail_c = max(0.0, cash[slv] - buffer_rs)
            qty = int(min(need_gi, avail_c) // (gi_px * 1.001))
            if qty > 0:
                notional = qty * gi_px
                cost = calc_etf_buy_cost(notional, slippage=0.0005)
                if notional + cost <= cash[slv]:
                    cash[slv] -= (notional + cost)
                    h["gilt"] += qty
                    self.total_etf_costs += cost
                    self.rebal_ops += 1

        excess_cash = cash[slv] - buffer_rs
        if w_liq > 0 and excess_cash >= self.deadband_rs:
            notional = excess_cash / 1.0005
            cost = calc_etf_buy_cost(notional, slippage=0.0002)
            if notional + cost <= cash[slv]:
                cash[slv] -= (notional + cost)
                h["liq"] += notional / self.liq_nav
                self.total_etf_costs += cost
                self.rebal_ops += 1


def execute_guardrail(
    cash: dict[str, float],
    treasury: TreasurySleeve,
    open_positions: list[dict],
    closed_trades: list[dict],
    ohlc_map: dict,
    dt: pd.Timestamp,
    dt_str: str,
    slip: float,
    dp_charge: float,
    trigger_over_wt: float,
    target_over_wt: float,
) -> None:
    def sleeve_eq(slv: str) -> float:
        inv = 0.0
        for p in open_positions:
            if p["sleeve"] != slv:
                continue
            b = ohlc_map.get(p["symbol"], {}).get(dt)
            px = b["open"] if b is not None else p["last_close"]
            inv += p["qty"] * px
        return cash[slv] + treasury.value_at(slv, dt, use_open=True) + inv

    ml_eq = sleeve_eq(SLEEVE_ML)
    mom_eq = sleeve_eq(SLEEVE_MOM)
    tot_eq = ml_eq + mom_eq
    if tot_eq <= 0 or (max(ml_eq, mom_eq) / tot_eq) < trigger_over_wt:
        return

    over_slv = SLEEVE_ML if ml_eq >= mom_eq else SLEEVE_MOM
    under_slv = SLEEVE_MOM if over_slv == SLEEVE_ML else SLEEVE_ML
    need = max(ml_eq, mom_eq) - (tot_eq * target_over_wt)
    if need < 1000.0:
        return

    # 1) Move broker cash first
    cash_move = min(cash[over_slv], need)
    cash[over_slv] -= cash_move
    cash[under_slv] += cash_move
    rem = need - cash_move

    # 2) Liquidate overweight sleeve's Treasury ETFs before touching equity positions
    if rem > 1000.0:
        raised = treasury.raise_cash_at_open(over_slv, rem, dt)
        move2 = min(raised, rem)
        cash[under_slv] += move2
        cash[over_slv] += max(0.0, raised - move2)
        rem -= move2

    # 3) Pro-rata equity trims only if still needed
    if rem > 1000.0:
        over_pos = [p for p in open_positions if p["sleeve"] == over_slv and p["qty"] > 0]
        vals = []
        tot_v = 0.0
        for p in over_pos:
            b = ohlc_map.get(p["symbol"], {}).get(dt)
            if b is None:
                continue
            v = p["qty"] * b["open"]
            vals.append((p, b["open"], v))
            tot_v += v
        if tot_v > 0:
            frac = min(1.0, rem / tot_v)
            for p, px, _ in vals:
                sq = min(p["qty"], int(round(p["qty"] * frac)))
                if sq <= 0:
                    continue
                oq = p["qty"]
                sn = sq * px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                net_p = max(0.0, sn - sc)
                cash[under_slv] += net_p
                abc = p["buy_cost"] * (sq / oq)
                p["buy_cost"] -= abc
                p["qty"] = oq - sq
                cb = sq * p["entry_px"] + abc
                net_pnl = net_p - cb
                closed_trades.append(
                    {
                        "sleeve": over_slv,
                        "symbol": p["symbol"],
                        "exit_date": dt_str,
                        "exit_reason": "rebal_guardrail_65_to_60",
                        "net_pnl": net_pnl,
                        "net_ret": (net_pnl / cb) if cb > 0 else 0.0,
                    }
                )
            open_positions[:] = [p for p in open_positions if p["qty"] > 0]


def subperiod_stats(series: pd.Series, start_dt: str, end_dt: str | None = None) -> tuple[float, float, float]:
    s = series.loc[series.index >= pd.Timestamp(start_dt)]
    if end_dt is not None:
        s = s.loc[s.index <= pd.Timestamp(end_dt)]
    if len(s) < 15 or float(s.iloc[0]) <= 0:
        return np.nan, np.nan, np.nan
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 0.01)
    cagr = ((float(s.iloc[-1]) / float(s.iloc[0])) ** (1.0 / yrs) - 1.0) * 100.0
    dd = float((s / s.cummax() - 1.0).min() * 100.0)
    calmar = (cagr / abs(dd)) if dd < 0 else 0.0
    return round(cagr, 2), round(dd, 2), round(calmar, 2)


def run_simulation(
    label: str,
    model_tag: str,
    tier: str,
    cfg: dict,
    all_dates: list[pd.Timestamp],
    nifty_above_50: set[pd.Timestamp],
    breadth_map: dict[pd.Timestamp, float],
    sig_by_date: dict[pd.Timestamp, pd.DataFrame],
    ohlc_map: dict,
    mom_by_date: dict[pd.Timestamp, pd.DataFrame],
    gold_map: dict,
    gilt_map: dict,
) -> tuple[dict, pd.DataFrame]:
    slip = float(cfg["slippage_one_way"])
    dp_charge = float(cfg["dp_charge"])
    horizon = int(cfg["horizon_sessions"])
    target_pct = float(cfg["target_pct"])
    stop_pct_ml = float(cfg["stop_pct_ml"])
    init_cap = float(cfg["initial_capital"])

    cash = {SLEEVE_ML: init_cap * 0.5, SLEEVE_MOM: init_cap * 0.5}
    treasury = TreasurySleeve(tier=tier, gold_map=gold_map, gilt_map=gilt_map)
    open_positions: list[dict] = []
    pending_buys: list[dict] = []
    closed_trades: list[dict] = []
    eq_rows: list[dict] = []
    prev_dt: pd.Timestamp | None = None
    peak_nav = init_cap

    for dt in all_dates:
        dt_str = str(dt.date())
        is_bull = dt in nifty_above_50
        breadth = breadth_map.get(dt, 0.50)

        if prev_dt is not None:
            treasury.step_liquid_nav()

        # 1A. Pending SELLs & V4 20% Cap Trims
        rem_open = []
        for pos in open_positions:
            if not pos.get("exit_next_open") and pos.get("pending_trim_qty", 0) <= 0:
                rem_open.append(pos)
                continue
            slv = pos["sleeve"]
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                rem_open.append(pos)
                continue
            open_px = bar["open"]
            if pos.get("exit_next_open"):
                pos["days_held"] += 1
                sq = pos["qty"]
                sn = sq * open_px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                cash[slv] += sn - sc
                cb = sq * pos["entry_px"] + pos["buy_cost"]
                net_pnl = (sn - sc) - cb
                closed_trades.append(
                    {
                        "sleeve": slv,
                        "symbol": pos["symbol"],
                        "exit_date": dt_str,
                        "exit_reason": pos.get("exit_reason") or "sma50_v4_exit",
                        "net_pnl": net_pnl,
                        "net_ret": (net_pnl / cb) if cb > 0 else 0.0,
                    }
                )
            else:
                sq = min(pos["qty"] - 1, pos["pending_trim_qty"])
                pos["pending_trim_qty"] = 0
                if sq > 0:
                    oq = pos["qty"]
                    sn = sq * open_px
                    sc = calc_eq_sell_cost(sn, slip, dp_charge)
                    cash[slv] += sn - sc
                    abc = pos["buy_cost"] * (sq / oq)
                    pos["buy_cost"] -= abc
                    pos["qty"] = oq - sq
                    cb = sq * pos["entry_px"] + abc
                    net_pnl = (sn - sc) - cb
                    closed_trades.append(
                        {
                            "sleeve": slv,
                            "symbol": pos["symbol"],
                            "exit_date": dt_str,
                            "exit_reason": "pos_cap_trim",
                            "net_pnl": net_pnl,
                            "net_ret": (net_pnl / cb) if cb > 0 else 0.0,
                        }
                    )
                rem_open.append(pos)
        open_positions = rem_open

        # 1A-bis. Guardrail_65_to_60
        if prev_dt is not None:
            execute_guardrail(
                cash, treasury, open_positions, closed_trades, ohlc_map, dt, dt_str, slip, dp_charge,
                trigger_over_wt=float(cfg["rebal_trigger_over_wt"]),
                target_over_wt=float(cfg["rebal_target_over_wt"]),
            )

        # 1B. Execute pending equity BUYs (auto-liquidating Treasury if broker cash is short)
        for order in pending_buys:
            slv = order["sleeve"]
            bar = ohlc_map.get(order["symbol"], {}).get(dt)
            if bar is None:
                continue
            open_px = bar["open"]
            avail_tot = cash[slv] + treasury.value_at(slv, dt, use_open=True)
            alloc = min(order["alloc_cash"], avail_tot * 0.995)
            qty = int(alloc // (open_px * (1.0 + 0.0012 + slip)))
            if qty <= 0:
                continue
            notional = qty * open_px
            bc = calc_eq_buy_cost(notional, slip)
            total_req = notional + bc
            if total_req > cash[slv]:
                cash[slv] += treasury.raise_cash_at_open(slv, total_req - cash[slv], dt)
            if total_req > cash[slv]:
                continue
            cash[slv] -= total_req
            stop_pct = stop_pct_ml if slv == SLEEVE_ML else float(cfg["stop_pct_mom"])
            tgt_px = (open_px * (1.0 + target_pct)) if slv == SLEEVE_ML else None
            open_positions.append(
                {
                    "sleeve": slv,
                    "symbol": order["symbol"],
                    "sector": order["sector"],
                    "entry_px": open_px,
                    "qty": qty,
                    "buy_cost": bc,
                    "stop_px": open_px * (1.0 - stop_pct),
                    "target_px": tgt_px,
                    "days_held": 0,
                    "last_close": open_px,
                    "cushion_stage": 0,
                    "below_sma50_streak": 0,
                    "exit_next_open": False,
                    "exit_reason": None,
                    "pending_trim_qty": 0,
                }
            )
        pending_buys = []

        # 1C. Sweep excess idle cash into Sleeve C Treasury ETFs
        if prev_dt is not None:
            inv_ml_o = sum(
                p["qty"] * (ohlc_map.get(p["symbol"], {}).get(dt, {}).get("open", p["last_close"]))
                for p in open_positions if p["sleeve"] == SLEEVE_ML
            )
            inv_mom_o = sum(
                p["qty"] * (ohlc_map.get(p["symbol"], {}).get(dt, {}).get("open", p["last_close"]))
                for p in open_positions if p["sleeve"] == SLEEVE_MOM
            )
            treasury.sweep_at_open(
                SLEEVE_ML, cash, cash[SLEEVE_ML] + treasury.value_at(SLEEVE_ML, dt, True) + inv_ml_o,
                int(cfg["ml_max_positions"]), dt, prev_dt,
            )
            treasury.sweep_at_open(
                SLEEVE_MOM, cash, cash[SLEEVE_MOM] + treasury.value_at(SLEEVE_MOM, dt, True) + inv_mom_o,
                int(cfg["mom_max_positions"]), dt, prev_dt,
            )

        # 2. Intraday Stops, ML Targets/Horizon, and Mom V4 EOD Exits
        still_open = []
        for pos in open_positions:
            slv = pos["sleeve"]
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            if bar is None:
                still_open.append(pos)
                continue
            o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
            pos["days_held"] += 1
            pos["last_close"] = c

            exit_px, reason = None, None
            if pos["days_held"] == 1:
                if l <= pos["stop_px"]:
                    exit_px, reason = pos["stop_px"], "stop"
                elif pos["target_px"] is not None and h >= pos["target_px"]:
                    exit_px, reason = pos["target_px"], "target"
            else:
                if o <= pos["stop_px"]:
                    exit_px, reason = o, "stop_gap"
                elif pos["target_px"] is not None and o >= pos["target_px"]:
                    exit_px, reason = o, "target_gap"
                elif l <= pos["stop_px"]:
                    exit_px, reason = pos["stop_px"], "stop"
                elif pos["target_px"] is not None and h >= pos["target_px"]:
                    exit_px, reason = pos["target_px"], "target"

            if exit_px is None and slv == SLEEVE_ML and pos["days_held"] >= horizon:
                exit_px, reason = c, "time"

            if exit_px is not None:
                sn = pos["qty"] * exit_px
                sc = calc_eq_sell_cost(sn, slip, dp_charge)
                cash[slv] += sn - sc
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_pnl = (sn - sc) - cb
                closed_trades.append(
                    {
                        "sleeve": slv,
                        "symbol": pos["symbol"],
                        "exit_date": dt_str,
                        "exit_reason": reason,
                        "net_pnl": net_pnl,
                        "net_ret": (net_pnl / cb) if cb > 0 else 0.0,
                    }
                )
                continue

            if slv == SLEEVE_MOM:
                est_sn = pos["qty"] * c
                est_sc = calc_eq_sell_cost(est_sn, slip, dp_charge)
                cb = pos["qty"] * pos["entry_px"] + pos["buy_cost"]
                net_r = (est_sn - est_sc - cb) / cb if cb > 0 else 0.0
                if pos["cushion_stage"] == 0 and net_r >= cfg["mom_cushion_pct"]:
                    pos["cushion_stage"] = 1
                    pos["below_sma50_streak"] = 0
                if pos["cushion_stage"] == 1 and net_r >= cfg["mom_stage2_pct"]:
                    pos["cushion_stage"] = 2
                    pos["below_sma50_streak"] = 0

                stg = pos["cushion_stage"]
                if stg == 0:
                    sma50 = bar["sma50"]
                    if np.isfinite(sma50):
                        if c < sma50:
                            pos["below_sma50_streak"] += 1
                            if pos["below_sma50_streak"] >= cfg["sma50_exit_days"] or c <= sma50 * (1.0 - cfg["sma50_exit_buffer_pct"]):
                                pos["exit_next_open"] = True
                                pos["exit_reason"] = "sma50_v4_exit"
                        else:
                            pos["below_sma50_streak"] = 0
                elif stg == 1:
                    if np.isfinite(bar["low25"]) and c < bar["low25"]:
                        pos["exit_next_open"] = True
                        pos["exit_reason"] = "cush1_donch25_exit"
                else:
                    if np.isfinite(bar["low50"]) and c < bar["low50"]:
                        pos["exit_next_open"] = True
                        pos["exit_reason"] = "cush2_donch50_exit"
            still_open.append(pos)
        open_positions = still_open

        # 2B. ScoreFade 45%
        mom_open = [p for p in open_positions if p["sleeve"] == SLEEVE_MOM]
        held_mom = {p["symbol"] for p in mom_open}
        top_repl = 0.0
        if dt in mom_by_date:
            dm = mom_by_date[dt]
            dm = dm[dm["med_to_20_cr"].fillna(cfg["min_turnover_cr_mom"]) >= cfg["min_turnover_cr_mom"]]
            for row in dm.itertuples(index=False):
                if row.symbol not in held_mom:
                    top_repl = float(row.mom_score)
                    break

        for pos in mom_open:
            if pos["exit_next_open"] or pos["days_held"] < cfg["mom_min_hold_days"] or pos["cushion_stage"] > 0:
                continue
            bar = ohlc_map.get(pos["symbol"], {}).get(dt)
            cur_sc = bar["mom_score"] if bar is not None else np.nan
            if (not np.isfinite(cur_sc)) or (cur_sc <= 0.0) or (top_repl > 0.0 and cur_sc < cfg["mom_score_fade_ratio"] * top_repl):
                pos["exit_next_open"] = True
                pos["exit_reason"] = "score_fade_45"

        # 3. EOD NAV, DD tracking & V4 20% Sleeve Cap
        inv_ml = sum(p["qty"] * p["last_close"] for p in open_positions if p["sleeve"] == SLEEVE_ML)
        inv_mom = sum(p["qty"] * p["last_close"] for p in mom_open)
        tr_ml = treasury.value_at(SLEEVE_ML, dt, use_open=False)
        tr_mom = treasury.value_at(SLEEVE_MOM, dt, use_open=False)
        nav_ml = cash[SLEEVE_ML] + tr_ml + inv_ml
        nav_mom = cash[SLEEVE_MOM] + tr_mom + inv_mom
        nav = nav_ml + nav_mom
        peak_nav = max(peak_nav, nav)
        cur_dd = (nav / peak_nav) - 1.0 if peak_nav > 0 else 0.0

        if nav_mom > 0:
            cap_rs = cfg["mom_pos_cap"] * nav_mom
            for pos in mom_open:
                if pos["exit_next_open"] or pos["last_close"] <= 0:
                    continue
                pv = pos["qty"] * pos["last_close"]
                if pv > cap_rs * cfg["mom_pos_cap_deadband"]:
                    tq = int((pv - cap_rs) // pos["last_close"])
                    if 0 < tq < pos["qty"]:
                        pos["pending_trim_qty"] = tq

        liq_v, gold_v, gilt_v = treasury.breakdown_at(dt)
        eq_util = ((inv_ml + inv_mom) / nav) if nav > 0 else 0.0
        tot_util = ((inv_ml + inv_mom + liq_v + gold_v + gilt_v) / nav) if nav > 0 else 0.0
        eq_rows.append(
            {
                "date": dt,
                "nav": nav,
                "dd": cur_dd * 100.0,
                "eq_util": eq_util * 100.0,
                "tot_util": tot_util * 100.0,
                "liq": liq_v,
                "gold": gold_v,
                "gilt": gilt_v,
            }
        )

        # 4A. Queue ML BUYs
        ml_open = [p for p in open_positions if p["sleeve"] == SLEEVE_ML]
        ml_free = int(cfg["ml_max_positions"]) - len(ml_open)
        if ml_free > 0 and dt in sig_by_date:
            mae_lim = float(cfg["max_mae_limit"])
            if cfg.get("dd_brake_thresh") is not None and cur_dd <= float(cfg["dd_brake_thresh"]):
                mae_lim = max(mae_lim, float(cfg["dd_brake_mae"]))

            ds = sig_by_date[dt]
            elig = ds[
                (ds["p_hit"] >= float(cfg["prob_threshold"]))
                & (ds["ev_score"] > 0.0)
                & (ds["pred_mae"] >= mae_lim)
                & (ds["med_to_20_cr"].fillna(0.0) >= float(cfg["min_turnover_cr_ml"]))
            ]
            held_ml = {p["symbol"] for p in ml_open}
            sec_ml: dict[str, int] = {}
            for p in ml_open:
                sec_ml[p["sector"]] = sec_ml.get(p["sector"], 0) + 1
            base_slot = nav_ml / int(cfg["ml_max_positions"])
            avail = cash[SLEEVE_ML] + tr_ml
            for row in elig.itertuples(index=False):
                if ml_free <= 0 or avail < base_slot * 0.25:
                    break
                if row.symbol in held_ml or sec_ml.get(row.sector, 0) >= int(cfg["ml_max_per_sector"]):
                    continue
                alloc = min(base_slot, avail)
                if int(alloc // (float(row.ref_close) * (1.0 + 0.0012 + slip))) <= 0:
                    continue
                pending_buys.append({"sleeve": SLEEVE_ML, "symbol": row.symbol, "sector": row.sector, "alloc_cash": alloc})
                held_ml.add(row.symbol)
                sec_ml[row.sector] = sec_ml.get(row.sector, 0) + 1
                avail -= alloc
                ml_free -= 1

        # 4B. Queue Mom BUYs
        mom_stay = [p for p in mom_open if not p["exit_next_open"]]
        mom_exit = [p for p in mom_open if p["exit_next_open"]]
        mom_free = int(cfg["mom_max_positions"]) - len(mom_stay)
        mom_ok = is_bull and (cfg.get("mom_breadth_min") is None or breadth >= float(cfg["mom_breadth_min"]))
        if mom_free > 0 and mom_ok and dt in mom_by_date:
            dm = mom_by_date[dt]
            elig = dm[dm["med_to_20_cr"].fillna(cfg["min_turnover_cr_mom"]) >= cfg["min_turnover_cr_mom"]]
            blocked = {p["symbol"] for p in mom_open}
            sec_m: dict[str, int] = {}
            for p in mom_stay:
                sec_m[p["sector"]] = sec_m.get(p["sector"], 0) + 1
            est_proc = sum(
                max(0.0, p["qty"] * p["last_close"] - calc_eq_sell_cost(p["qty"] * p["last_close"], slip, dp_charge))
                for p in mom_exit
            ) + sum(
                max(0.0, p["pending_trim_qty"] * p["last_close"] - calc_eq_sell_cost(p["pending_trim_qty"] * p["last_close"], slip, dp_charge))
                for p in mom_stay
                if p.get("pending_trim_qty", 0) > 0
            )
            base_slot = nav_mom / int(cfg["mom_max_positions"])
            avail = cash[SLEEVE_MOM] + tr_mom + est_proc
            for row in elig.itertuples(index=False):
                if mom_free <= 0 or avail < base_slot * 0.25:
                    break
                if row.symbol in blocked or sec_m.get(row.sector, 0) >= int(cfg["mom_max_per_sector"]):
                    continue
                alloc = min(base_slot, avail)
                if int(alloc // (float(row.close) * (1.0 + 0.0012 + slip))) <= 0:
                    continue
                pending_buys.append({"sleeve": SLEEVE_MOM, "symbol": row.symbol, "sector": row.sector, "alloc_cash": alloc})
                blocked.add(row.symbol)
                sec_m[row.sector] = sec_m.get(row.sector, 0) + 1
                avail -= alloc
                mom_free -= 1

        prev_dt = dt

    eq = pd.DataFrame(eq_rows).set_index("date")
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.01)
    final_nav = float(eq["nav"].iloc[-1])
    cagr = ((final_nav / init_cap) ** (1.0 / years) - 1.0) * 100.0
    max_dd = float((eq["nav"] / eq["nav"].cummax() - 1.0).min() * 100.0)
    rets = eq["nav"].pct_change().dropna()
    sharpe = float((rets.mean() / rets.std()) * np.sqrt(252.0)) if rets.std() > 0 else 0.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0 else 0.0

    cagr_24_26, dd_24_26, _ = subperiod_stats(eq["nav"], "2024-01-01", None)
    ho_cagr, ho_dd, ho_calmar = subperiod_stats(eq["nav"], HOLDOUT_START, None)

    tr_df = pd.DataFrame(closed_trades)
    q1_26_L, ml_n, ml_pf = 0.0, 0, 0.0
    if not tr_df.empty:
        tr_df["exit_dt"] = pd.to_datetime(tr_df["exit_date"])
        q_real = tr_df.groupby(tr_df["exit_dt"].dt.to_period("Q"))["net_pnl"].sum()
        q1_26_L = float(q_real.get(pd.Period("2026Q1", freq="Q"), 0.0) / 1e5)
        ml_tr = tr_df[(tr_df["sleeve"] == SLEEVE_ML) & (~tr_df["exit_reason"].str.startswith("rebal_"))]
        ml_n = int(len(ml_tr))
        gp = float(ml_tr.loc[ml_tr["net_pnl"] > 0, "net_pnl"].sum())
        gl = abs(float(ml_tr.loc[ml_tr["net_pnl"] < 0, "net_pnl"].sum()))
        ml_pf = (gp / gl) if gl > 0 else 0.0

    metrics = {
        "variant": label,
        "engine": model_tag,
        "treasury": tier,
        "final_L": round(final_nav / 1e5, 2),
        "cagr": round(cagr, 2),
        "max_dd": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "cagr_24_26": cagr_24_26,
        "dd_24_26": dd_24_26,
        "ho_cagr": ho_cagr,
        "ho_dd": ho_dd,
        "ho_calmar": ho_calmar,
        "q1_26_L": round(q1_26_L, 2),
        "eq_util_pct": round(float(eq["eq_util"].mean()), 1),
        "tot_util_pct": round(float(eq["tot_util"].mean()), 1),
        "ml_n": ml_n,
        "ml_pf": round(ml_pf, 2),
        "etf_ops": treasury.rebal_ops,
        "etf_cost_k": round(treasury.total_etf_costs / 1000.0, 1),
    }
    return metrics, eq


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V4 vs Native V5 + 3-Tier Treasury Comparison</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
:root{
  --bg:#ffffff;--surf:#ffffff;--fg:#2f3440;--mut:#737987;--line:#e6e8ec;
  --acc:#1d5fd0;--up:#16803c;--dn:#d6402b;--f:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
}
:root[data-theme="dark"]{
  --bg:#15171c;--surf:#1a1d24;--fg:#e4e6eb;--mut:#969cab;--line:#2c3039;
  --acc:#6c9cff;--up:#4cc774;--dn:#ff7664;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13.5px/1.45 var(--f);font-variant-numeric:tabular-nums;padding:24px 16px 40px}
main{max-width:1180px;margin:auto;display:flex;flex-direction:column;gap:20px}
header{display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:12px}
h1{font-size:21px;font-weight:600;margin:0 0 4px}
h2{font-size:15px;font-weight:600;margin:0 0 8px}
.mut{color:var(--mut)}.up{color:var(--up);font-weight:600}.dn{color:var(--dn);font-weight:600}
button{font:inherit;font-size:12px;color:var(--fg);background:none;border:1px solid var(--line);border-radius:4px;padding:5px 11px;cursor:pointer}
button[aria-pressed="true"]{border-color:var(--acc);color:var(--acc);font-weight:600}
.bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px}
.card{border:1px solid var(--line);border-radius:4px;padding:12px 14px;background:var(--surf)}
.card .lbl{font-size:11.5px;color:var(--mut);display:block}
.card b{display:block;font-size:18px;font-weight:600;margin-top:4px}
.card .sub{font-size:11.5px;color:var(--mut);display:block;margin-top:3px}
.chart-box{border:1px solid var(--line);border-radius:4px;padding:14px;background:var(--surf)}
.chart-wrap{height:290px;position:relative;margin-top:10px}
.chart-wrap.sm{height:220px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:900px){.grid2{grid-template-columns:1fr}}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:12px;white-space:nowrap}
th,td{padding:7px 8px;text-align:right;border-bottom:1px solid var(--line)}
th{color:var(--mut);font-weight:500;font-size:11.5px}
th:first-child,td:first-child,th.l,td.l{text-align:left}
tr.best{background:rgba(34,197,94,.08)}
</style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>V4 vs Native V5 + 3-Tier Idle Cash Treasury — Comparison Console</h1>
      <div class="mut" id="sub"></div>
    </div>
    <button id="themeBtn" type="button">Light mode</button>
  </header>

  <div class="cards" id="kpis"></div>

  <section class="chart-box">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
      <div>
        <h2 style="margin:0">Equity Curve Comparison (₹5L Starting Capital)</h2>
        <div class="mut" style="font-size:12px">Compares V4 vs Native V5 across 0% Cash, Liquid, Liquid+Gold, and Liquid+Gold+Gilt</div>
      </div>
      <div class="bar" id="rangeBar"></div>
    </div>
    <div class="chart-wrap"><canvas id="navChart"></canvas></div>
  </section>

  <div class="grid2">
    <section class="chart-box">
      <h2>Underwater Drawdown Curve (%)</h2>
      <div class="chart-wrap sm"><canvas id="ddChart"></canvas></div>
    </section>
    <section class="chart-box">
      <h2>Capital Utilisation: Equity Only vs Equity + Treasury (%)</h2>
      <div class="chart-wrap sm"><canvas id="utilChart"></canvas></div>
    </section>
  </div>

  <section class="chart-box">
    <h2>Full-Period (2021–2026) &amp; Strict Holdout (Apr 2025 – Oct 2026) Matrix</h2>
    <div class="scroll"><table id="tbl"></table></div>
  </section>
</main>

<script>
const P = __PAYLOAD_JSON__;
const ROWS = P.rows;
const SERIES = P.series;
const DATES = P.dates;
let range = "ALL", cNav = null, cDd = null, cUtil = null;

const $ = id => document.getElementById(id);
const inrL = v => "₹" + Number(v).toFixed(2) + "L";
const isDark = () => document.documentElement.getAttribute("data-theme") === "dark";

function toggleTheme(){
  document.documentElement.setAttribute("data-theme", isDark() ? "light" : "dark");
  $("themeBtn").textContent = isDark() ? "Light mode" : "Dark mode";
  renderCharts();
}
document.documentElement.setAttribute("data-theme", "dark");
$("themeBtn").textContent = "Light mode";
$("themeBtn").onclick = toggleTheme;

$("sub").textContent = `Generated ${P.generated_at} • Holdout starts ${P.holdout_start} • Zerodha delivery + ETF costs included`;

const best = ROWS.slice().sort((a,b) => b.calmar - a.calmar)[0];
const bestHo = ROWS.slice().sort((a,b) => (b.ho_calmar||0) - (a.ho_calmar||0))[0];
const v4Base = ROWS.find(r => r.variant === "V4_T0_Cash0pct") || ROWS[0];
const v5Base = ROWS.find(r => r.variant === "V5_T0_Cash0pct") || ROWS[0];

$("kpis").innerHTML = [
  ["Best Overall Calmar", best.variant, `${inrL(best.final_L)} · ${best.cagr}% CAGR · ${best.max_dd}% DD · Calmar ${best.calmar}`],
  ["Best Holdout (Apr'25+)", bestHo.variant, `Holdout ${bestHo.ho_cagr}% CAGR · ${bestHo.ho_dd}% DD · Calmar ${bestHo.ho_calmar}`],
  ["V4 vs Native V5 (0% Cash)", `${v5Base.cagr}% vs ${v4Base.cagr}%`, `Holdout: V5 ${v5Base.ho_cagr}% vs V4 ${v4Base.ho_cagr}%`],
  ["Capital Utilisation Lift", `${best.eq_util_pct}% → ${best.tot_util_pct}%`, `Sleeve C Treasury ops: ${best.etf_ops} (Cost ₹${best.etf_cost_k}k)`],
].map(([l,v,s]) => `<div class="card"><span class="lbl">${l}</span><b>${v}</b><span class="sub">${s}</span></div>`).join("");

function setRange(r){
  range = r;
  renderRangeBtns();
  renderCharts();
}

function renderRangeBtns(){
  $("rangeBar").innerHTML = "";
  [["ALL","All (2021–26)"],["24_26","2024–2026"],["HO","Holdout (Apr'25+)"]].forEach(([k,lbl]) => {
    const b = document.createElement("button");
    b.textContent = lbl;
    b.setAttribute("aria-pressed", range === k);
    b.onclick = () => setRange(k);
    $("rangeBar").appendChild(b);
  });
}

const PALETTE = ["#9ca3af","#38bdf8","#22c55e","#f59e0b","#ec4899","#a855f7","#14b8a6","#ef4444"];

function renderCharts(){
  const dark = isDark();
  const txt = dark ? "#969cab" : "#737987";
  const grid = dark ? "rgba(255,255,255,0.08)" : "rgba(0,0,0,0.08)";

  let startIdx = 0;
  if(range === "24_26") startIdx = Math.max(0, DATES.findIndex(d => d >= "2024-01-01"));
  else if(range === "HO") startIdx = Math.max(0, DATES.findIndex(d => d >= P.holdout_start));

  const xLabels = DATES.slice(startIdx);
  const navDatasets = Object.keys(SERIES).map((k, i) => {
    const raw = SERIES[k].nav.slice(startIdx);
    const base = raw[0] || 1;
    const vals = range === "ALL" ? raw : raw.map(v => +(v / base * 100).toFixed(2));
    return {
      label: k,
      data: vals,
      borderColor: PALETTE[i % PALETTE.length],
      borderWidth: k.includes("V5_") ? 2.2 : 1.5,
      borderDash: k.startsWith("V4_") ? [5, 3] : [],
      pointRadius: 0,
      tension: 0.12
    };
  });

  if(cNav) cNav.destroy();
  cNav = new Chart($("navChart").getContext("2d"), {
    type: "line",
    data: { labels: xLabels, datasets: navDatasets },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { labels: { color: txt, boxWidth: 12, font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: txt, maxTicksLimit: 8 }, grid: { display: false } },
        y: {
          ticks: { color: txt, callback: v => range === "ALL" ? "₹" + (v/1e5).toFixed(0) + "L" : v.toFixed(0) },
          grid: { color: grid }
        }
      }
    }
  });

  const ddDatasets = Object.keys(SERIES).map((k, i) => ({
    label: k,
    data: SERIES[k].dd.slice(startIdx),
    borderColor: PALETTE[i % PALETTE.length],
    borderWidth: k.includes("V5_") ? 1.8 : 1.2,
    borderDash: k.startsWith("V4_") ? [4, 3] : [],
    pointRadius: 0,
    tension: 0.12
  }));

  if(cDd) cDd.destroy();
  cDd = new Chart($("ddChart").getContext("2d"), {
    type: "line",
    data: { labels: xLabels, datasets: ddDatasets },
    options: {
      responsive: true, maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: txt, maxTicksLimit: 6 }, grid: { display: false } },
        y: { ticks: { color: txt, callback: v => v.toFixed(0) + "%" }, grid: { color: grid } }
      }
    }
  });

  if(cUtil) cUtil.destroy();
  cUtil = new Chart($("utilChart").getContext("2d"), {
    type: "bar",
    data: {
      labels: ROWS.map(r => r.variant),
      datasets: [
        { label: "Equity Only %", data: ROWS.map(r => r.eq_util_pct), backgroundColor: "#3b82f6" },
        { label: "Equity + Treasury %", data: ROWS.map(r => r.tot_util_pct), backgroundColor: "#22c55e" }
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: txt, boxWidth: 12, font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: txt, font: { size: 10 } }, grid: { display: false } },
        y: { max: 100, ticks: { color: txt, callback: v => v + "%" }, grid: { color: grid } }
      }
    }
  });
}

$("tbl").innerHTML =
  "<tr><th class='l'>Variant</th><th>Final NAV</th><th>CAGR</th><th>Max DD</th><th>Sharpe</th><th>Calmar</th><th>24–26 CAGR</th><th>Holdout CAGR</th><th>Holdout DD</th><th>Holdout Calmar</th><th>Q1'26 (₹L)</th><th>Eq / Tot Util</th><th>ML Trades / PF</th><th>ETF Cost</th></tr>"
  + ROWS.map(r => `<tr class="${r.variant === best.variant ? 'best' : ''}">
      <td class="l"><b>${r.variant}</b></td>
      <td>${inrL(r.final_L)}</td>
      <td class="up">${r.cagr.toFixed(2)}%</td>
      <td class="dn">${r.max_dd.toFixed(2)}%</td>
      <td>${r.sharpe.toFixed(2)}</td>
      <td><b>${r.calmar.toFixed(2)}</b></td>
      <td>${r.cagr_24_26 != null ? r.cagr_24_26.toFixed(2) + "%" : "–"}</td>
      <td class="up">${r.ho_cagr != null ? r.ho_cagr.toFixed(2) + "%" : "–"}</td>
      <td class="dn">${r.ho_dd != null ? r.ho_dd.toFixed(2) + "%" : "–"}</td>
      <td><b>${r.ho_calmar != null ? r.ho_calmar.toFixed(2) : "–"}</b></td>
      <td class="${r.q1_26_L < 0 ? 'dn' : 'up'}">${r.q1_26_L.toFixed(2)}</td>
      <td>${r.eq_util_pct}% / <b>${r.tot_util_pct}%</b></td>
      <td>${r.ml_n} / ${r.ml_pf.toFixed(2)}</td>
      <td>₹${r.etf_cost_k}k (${r.etf_ops})</td>
    </tr>`).join("");

renderRangeBtns();
renderCharts();
</script>
</body>
</html>
"""


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Step 5R-5: V4 vs Native V5 + 3-Tier Treasury Engine Comparison.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    args = parser.parse_args()

    if not V4_SIGNALS.exists():
        raise FileNotFoundError(f"Missing {V4_SIGNALS}")
    if not V5_SIGNALS.exists():
        raise FileNotFoundError(f"Missing {V5_SIGNALS}. Run Step 3-V5 retrain first.")

    v4_sig = normalize_dates(pd.read_parquet(V4_SIGNALS))
    v5_sig = normalize_dates(pd.read_parquet(V5_SIGNALS))
    v5_cfg_file = json.loads(V5_CONFIG.read_text()) if V5_CONFIG.exists() else {}
    v5_p_thr = float(v5_cfg_file.get("selected_threshold", 0.20))

    start_ts = pd.Timestamp(args.start_date)
    v4_sig = v4_sig.loc[v4_sig["date"] >= start_ts].copy()
    v5_sig = v5_sig.loc[v5_sig["date"] >= start_ts].copy()

    common_dates = sorted(set(v4_sig["date"].unique()) & set(v5_sig["date"].unique()))
    bench_df = normalize_dates(pd.read_parquet(BENCHMARK_PARQUET)).sort_values("date").reset_index(drop=True)
    bench_df["sma50"] = bench_df["close"].rolling(50, min_periods=50).mean()
    nifty_above_50 = set(bench_df.loc[bench_df["close"] > bench_df["sma50"], "date"])

    sector_map = v5_sig.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"].to_dict()
    symbols = sorted(set(v4_sig["symbol"].unique()) | set(v5_sig["symbol"].unique()))

    print(f"Loading market data ({len(symbols)} stocks, {len(common_dates)} common sessions)...", flush=True)
    ohlc_map, mom_by_date, breadth_map = load_market_data(symbols, sector_map, set(common_dates))
    v4_sig_by_dt = {dt: grp.sort_values("ev_score", ascending=False) for dt, grp in v4_sig.groupby("date")}
    v5_sig_by_dt = {dt: grp.sort_values("ev_score", ascending=False) for dt, grp in v5_sig.groupby("date")}

    print("Loading Treasury ETFs (GOLDBEES.NS & LTGILTBEES.NS)...", flush=True)
    gold_map = fetch_or_load_treasury_etf("GOLDBEES.NS", "GOLDBEES", common_dates, fallback_pa=0.12)
    gilt_map = fetch_or_load_treasury_etf("LTGILTBEES.NS", "LTGILTBEES", common_dates, fallback_pa=0.075)

    base_shared = {
        "initial_capital": 500_000.0,
        "ml_max_positions": 6,
        "ml_max_per_sector": 2,
        "min_turnover_cr_ml": 5.0,
        "stop_pct_ml": 0.08,
        "mom_max_positions": 10,
        "mom_max_per_sector": 2,
        "stop_pct_mom": 0.08,
        "min_turnover_cr_mom": 10.0,
        "sma50_exit_days": 2,
        "sma50_exit_buffer_pct": 0.02,
        "mom_score_fade_ratio": 0.45,
        "mom_min_hold_days": 5,
        "mom_cushion_pct": 0.20,
        "mom_stage2_pct": 0.50,
        "mom_pos_cap": 0.20,
        "mom_pos_cap_deadband": 1.02,
        "rebal_trigger_over_wt": 0.65,
        "rebal_target_over_wt": 0.60,
        "slippage_one_way": 0.0015,
        "dp_charge": 15.93,
    }

    cfg_v4 = {
        **base_shared,
        "horizon_sessions": 22,
        "target_pct": 0.20,
        "prob_threshold": 0.22,
        "max_mae_limit": -0.095,
        "dd_brake_thresh": None,
        "dd_brake_mae": -0.095,
        "mom_breadth_min": None,
    }
    cfg_v5 = {
        **base_shared,
        "horizon_sessions": 30,
        "target_pct": 0.25,
        "prob_threshold": v5_p_thr,
        "max_mae_limit": -0.095,
        "dd_brake_thresh": -0.07,
        "dd_brake_mae": -0.085,
        "mom_breadth_min": 0.35,
    }
    cfg_v5_mae10 = {
        **cfg_v5,
        "max_mae_limit": -0.105,
        "dd_brake_mae": -0.092,
    }

    matrix = [
        ("V4_T0_Cash0pct",        "V4",      "T0_Cash0pct",        cfg_v4,       v4_sig_by_dt),
        ("V4_T1_LiquidOnly",      "V4",      "T1_LiquidOnly",      cfg_v4,       v4_sig_by_dt),
        ("V4_T2_Liquid_Gold",     "V4",      "T2_Liquid_Gold",     cfg_v4,       v4_sig_by_dt),
        ("V5_T0_Cash0pct",        "V5_Nat",  "T0_Cash0pct",        cfg_v5,       v5_sig_by_dt),
        ("V5_T1_LiquidOnly",      "V5_Nat",  "T1_LiquidOnly",      cfg_v5,       v5_sig_by_dt),
        ("V5_T2_Liquid_Gold",     "V5_Nat",  "T2_Liquid_Gold",     cfg_v5,       v5_sig_by_dt),
        ("V5_T3_Liquid_GoldGilt", "V5_Nat",  "T3_Liquid_GoldGilt", cfg_v5,       v5_sig_by_dt),
        ("V5_MAE105_T2_LiqGold",  "V5_M105", "T2_Liquid_Gold",     cfg_v5_mae10, v5_sig_by_dt),
    ]

    rows = []
    series_payload = {}
    dates_str = [str(d.date()) for d in common_dates]

    for lbl, tag, tier, c, sdict in matrix:
        m, eq_df = run_simulation(
            lbl, tag, tier, c, common_dates, nifty_above_50, breadth_map, sdict, ohlc_map, mom_by_date, gold_map, gilt_map
        )
        rows.append(m)
        idx_pos = list(range(0, len(eq_df), 5))
        if idx_pos[-1] != len(eq_df) - 1:
            idx_pos.append(len(eq_df) - 1)
        sub_eq = eq_df.iloc[idx_pos]
        series_payload[lbl] = {
            "nav": [round(float(v), 0) for v in sub_eq["nav"]],
            "dd": [round(float(v), 2) for v in sub_eq["dd"]],
        }

    idx_pos = list(range(0, len(dates_str), 5))
    if idx_pos[-1] != len(dates_str) - 1:
        idx_pos.append(len(dates_str) - 1)
    sampled_dates = [dates_str[i] for i in idx_pos]

    out_df = pd.DataFrame(rows).sort_values("calmar", ascending=False).reset_index(drop=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)

    ist_now = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M IST")
    html_payload = {
        "generated_at": ist_now,
        "holdout_start": HOLDOUT_START,
        "dates": sampled_dates,
        "rows": out_df.to_dict(orient="records"),
        "series": series_payload,
    }
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    html_doc = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(html_payload, separators=(",", ":")).replace("</", "<\\/"))
    OUT_HTML.write_text(html_doc, encoding="utf-8")

    print(f"\n=== Step 5R-5 Native V5 vs V4 + 3-Tier Treasury ({time.time() - t0:.1f}s | V5 p_hit>={v5_p_thr:.2f}) ===")
    print(out_df.to_string(index=False))
    print(f"\nSaved CSV -> {OUT_CSV} | Interactive Chart Dashboard -> {OUT_HTML}")


if __name__ == "__main__":
    main()
